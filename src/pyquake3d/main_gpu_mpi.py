"""Run the MPI fault simulation with CUDA H-matrix products when available."""

import os
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import argparse
from pathlib import Path

from pyquake3d import config, readmsh
from pyquake3d.config import comm, rank
from pyquake3d.Hmatrix import Hmatrix
from pyquake3d.QDsim_gpu_mpi import QDsim_gpumpi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-g', '--inputgeo', default='para/BP5-FTC/bp5t.msh')
    parser.add_argument('-p', '--inputpara', default='para/BP5-FTC/parameter.txt')

    args = None
    exit_code = None
    if rank == 0:
        try:
            args = parser.parse_args()
        except SystemExit as exc:
            exit_code = exc.code
    exit_code = comm.bcast(exit_code, root=0)
    if exit_code is not None:
        raise SystemExit(exit_code)

    sim = matrix = error = None
    if rank == 0:
        try:
            print(f'Input msh geometry file: {args.inputgeo}', flush=True)
            print(f'Input parameter file: {args.inputpara}', flush=True)
            nodes, elements = readmsh.read_gmsh(args.inputgeo)
            parameters = config.readPara(str(Path(args.inputpara).resolve()))
            sim = QDsim_gpumpi(elements, nodes, parameters)
            matrix = Hmatrix(sim.xg, sim.nodelst, sim.elelst, sim.eleVec, parameters)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    error = comm.bcast(error, root=0)
    if error:
        raise RuntimeError(error)

    matrix = comm.bcast(matrix, root=0)
    sim = comm.bcast(sim, root=0)
    sim.deploy_Hmatrix(matrix)
    sim.calc_greenfuncs_mpi()
    sim.init_torchtensor()
    if all(comm.allgather(sim.Hmatrix_tensor is not None)):
        verify_matvec(sim)
    sim.start()


def verify_matvec(sim):
    """Check each rank's resident blocks once before starting the RK timer."""
    import numpy as np
    error = None
    try:
        u, v = np.random.default_rng(42).standard_normal((2, len(sim.eleVec)))
        options = {}
        if sim.Lt_jud:
            positions = np.empty(len(u), dtype=np.intp)
            positions[sim.local_index] = np.arange(len(sim.local_index))
            options = dict(row_indices=[positions[b.row_cluster] for b in sim.local_blocks],
                           row_count=len(sim.local_index))
        ref = np.asarray(sim.tree_block.blocks_process_MVM(u, v, sim.local_blocks, **options))
        if not sim.Lt_jud and sim._tensor_receivers is not None:
            ref = ref[:, sim._tensor_receivers]
        def check(actual, expected):
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise FloatingPointError("Nonfinite H-matrix product")
            scale = np.max(np.abs(expected), initial=0.)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=scale*1e-12)
        check(sim._tensor_product(u, v), ref[:2 if sim.fix_Tn else 3])
        if not sim.fix_Tn:
            check(sim._tensor_product(u, v, normal_only=True), ref[2:3])
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    sim._check_gpu_setup(error)
    if rank == 0:
        print("FP64 H-matrix CPU/CUDA product check passed on all ranks.", flush=True)


if __name__ == '__main__':
    main()
