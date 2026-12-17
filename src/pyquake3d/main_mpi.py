"""Run the MPI fault simulation on CPUs."""

import os
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from pathlib import Path

from pyquake3d import config, readmsh
from pyquake3d.config import comm, rank
from pyquake3d.Hmatrix import Hmatrix
from pyquake3d.QDsim import QDsim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-g', '--inputgeo', default='para/BP5-QD/bp5t.msh')
    parser.add_argument('-p', '--inputpara', default='para/BP5-QD/parameter.txt')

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
            sim = QDsim(elements, nodes, parameters)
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
    sim.start()


if __name__ == '__main__':
    main()
