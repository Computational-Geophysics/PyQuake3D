"""Build elastic volume-to-volume and volume-to-fault H-matrix kernels."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

# Set before importing numerical libraries in this module.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-g', '--inputgeo', required=True)
    parser.add_argument('-p', '--inputpara', required=True)
    parser.add_argument('--fault-group', default='VerticalFault')
    parser.add_argument('--volume-group', default='HostVolume')
    parser.add_argument('--rtol', type=float, default=1e-5, help='ACA relative tolerance estimate.')
    parser.add_argument('--mini-leaf', type=int, default=16)
    parser.add_argument('--max-block-elements', type=int, default=64)
    parser.add_argument('--aca-max-rank', type=int, default=None)
    parser.add_argument('--gauss-order', type=int, default=7)
    parser.add_argument('--tanh-precision', type=float, default=0.01)
    parser.add_argument('--tanh-bound', type=float, default=3.0)
    parser.add_argument('--output-dir', help='Default: <Corefunc directory>/volume_hmatrix.')
    parser.add_argument('--no-save', action='store_true', help='Build in memory without saving.')
    parser.add_argument('--progress-interval', type=float, default=5.0,
                        help='Seconds between rank-local progress lines (default: 5).')
    parser.add_argument('--quiet', action='store_true', help='Disable live block progress; keep final summaries.')
    return parser


def load_inputs(fnamegeo, fnamePara, *, for_simulation=False,
                fault_group='VerticalFault', volume_group='HostVolume'):
    """Rank-zero mesh loading, retaining one-based connectivity from meshio wrapper."""
    from pyquake3d import config, readmsh

    Para = config.readPara(fnamePara)
    # The solver expects the same raw*1000 input as read_gmsh and applies
    # Scale_km itself. Standalone kernels instead require final metre units.
    scale = 1000.0 if for_simulation or Para['Scale_km'] else 1.0
    groups = readmsh.read_gmsh_sep(fnamegeo, scale=scale)
    for name, cell_type in ((fault_group, 'triangle'), (volume_group, 'tetra')):
        if name not in groups or cell_type not in groups[name]['elements']:
            raise ValueError(f'Mesh requires physical group {name!r} with {cell_type} cells; '
                             f'available groups: {list(groups)}')
    fault = groups[fault_group]
    volume = groups[volume_group]
    return (Para, fault['nodes'], fault['elements']['triangle'],
            volume['nodes'], volume['elements']['tetra'])


def _collective_error(comm, error):
    errors = [message for message in comm.allgather(error) if message]
    if errors:
        raise RuntimeError('; '.join(errors))


def build_volume_kernels(args, comm):
    """Collectively build and return {'volume_to_volume': Hvv, 'volume_to_fault': Hvf}.

    When saving is enabled, every rank writes its own block shard. Rank zero
    writes mesh arrays and a manifest only after both operators finish.
    """
    import numpy as np
    from pyquake3d.VolumeHmatrix import VolumeToVolumeHmatrix, VolumeToTriangleHmatrix

    rank, size = comm.Get_rank(), comm.Get_size()
    payload, error = None, None
    if rank == 0:
        try:
            payload = load_inputs(args.inputgeo, args.inputpara,
                                  fault_group=args.fault_group, volume_group=args.volume_group)
        except Exception as exc:
            error = 'Input loading failed: %s: %s' % (type(exc).__name__, exc)
    # Propagate a rank-zero I/O failure before broadcasting mesh data.
    error = comm.bcast(error, root=0)
    if error:
        raise RuntimeError(error)
    Para, fault_nodes, fault_triangles, volume_nodes, tetrahedra = comm.bcast(payload, root=0)
    if rank == 0:
        print('Input geometry:', args.inputgeo, flush=True)
        print('Input parameters:', args.inputpara, flush=True)
        print(f'MPI ranks: {size}; fault triangles: {len(fault_triangles)}; '
              f'volume tetrahedra: {len(tetrahedra)}', flush=True)
        print('Volume source kernel: computeStressTetrahedronMixedQuad (half-space).', flush=True)

    options = dict(compression='aca', rtol=args.rtol, mini_leaf=args.mini_leaf,
                   max_block_elements=args.max_block_elements, aca_max_rank=args.aca_max_rank,
                   gauss_order=args.gauss_order, tanh_precision=args.tanh_precision,
                   tanh_bound=args.tanh_bound)
    save = Para['save Corefunc'] and not args.no_save
    output_dir = Path(args.output_dir or str(Path(Para['Corefunc directory']) / 'volume_hmatrix'))
    error = None
    if save and rank == 0:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            error = 'Cannot create output directory: %s' % exc
    _collective_error(comm, error)

    definitions = [
        ('volume_to_volume', VolumeToVolumeHmatrix,
         (volume_nodes, tetrahedra, volume_nodes, tetrahedra)),
        ('volume_to_fault', VolumeToTriangleHmatrix,
         (fault_nodes, fault_triangles, volume_nodes, tetrahedra)),
    ]
    operators, summaries = {}, {}
    for name, cls, meshes in definitions:
        if rank == 0:
            print(f'Building {name} with ACA...', flush=True)
        started = perf_counter()
        operator, error = None, None
        try:
            operator = cls(*meshes, Para, **options)
        except Exception as exc:
            error = 'rank %d, %s initialization: %s' % (rank, name, exc)
        _collective_error(comm, error)
        operator.build(comm, progress=not args.quiet,
                       progress_interval=args.progress_interval, label=name)
        operators[name] = operator
        local = dict(blocks=len(operator.local_blocks),
                     aca=sum(b.compression == 'aca' for b in operator.local_blocks),
                     bytes=sum(a.nbytes for b in operator.local_blocks
                               for a in (b.A, b.B, b.dense) if a is not None),
                     seconds=perf_counter() - started)
        stats = comm.gather(local, root=0)
        if rank == 0:
            stored = sum(item['bytes'] for item in stats)
            dense_bytes = int(operator.shape[0]) * int(operator.shape[1]) * 8
            summaries[name] = dict(shape=list(operator.shape), ranks=stats,
                                   stored_bytes=stored, dense_bytes=dense_bytes)
            print(f'{name}: shape={operator.shape}, '
                  f'blocks/rank={[item["blocks"] for item in stats]}, '
                  f'ACA blocks={sum(item["aca"] for item in stats)}, '
                  f'storage={stored/2**20:.2f} MiB ({stored/dense_bytes:.2%} of dense), '
                  f'build={max(item["seconds"] for item in stats):.2f} s', flush=True)
        error = None
        if save:
            try:
                import joblib
                joblib.dump(dict(operator=name, rank=rank, mpi_size=size,
                                 shape=operator.shape, options=options,
                                 local_blocks=operator.local_blocks),
                            output_dir / f'{name}.rank{rank:05d}.joblib')
            except Exception as exc:
                error = 'rank %d, saving %s: %s' % (rank, name, exc)
        _collective_error(comm, error)

    error = None
    if save and rank == 0:
        try:
            np.savez(output_dir / 'meshes.npz', fault_nodes=fault_nodes,
                     fault_triangles=fault_triangles, volume_nodes=volume_nodes,
                     tetrahedra=tetrahedra)
            manifest = dict(format_version=1, mpi_size=size, inputgeo=str(args.inputgeo),
                            inputpara=str(args.inputpara), parameters=Para, options=options,
                            coordinates='east,north,up; metres', index_base=1,
                            source_components=['xx', 'yy', 'zz', 'xy', 'xz', 'yz'],
                            volume_output_components=['xx', 'yy', 'zz', 'xy', 'xz', 'yz'],
                            fault_output_components=['strike', 'dip', 'normal (tension positive)'],
                            output_units='Pa', operators=summaries)
            with (output_dir / 'manifest.json').open('w', encoding='utf-8') as stream:
                json.dump(manifest, stream, indent=2)
            print('Saved H-matrix block shards and meshes to:', output_dir, flush=True)
        except Exception as exc:
            error = 'Saving mesh/manifest failed: %s' % exc
    _collective_error(comm, error)
    return operators


def main():
    args = create_parser().parse_args()
    from mpi4py import MPI
    from pyquake3d.config import comm
    try:
        build_volume_kernels(args, comm)
    except Exception as exc:
        if comm.Get_rank() == 0:
            print('Volume run failed:', exc, flush=True)
        MPI.COMM_WORLD.Abort(1)


if __name__ == '__main__':
    main()
