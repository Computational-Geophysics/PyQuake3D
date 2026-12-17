"""QDsim with distributed, previously saved volume interaction operators.

Construct on EVERY rank; only rank 0 needs the geometry/Para arguments.
QDsim initialization (including its file output) runs on rank 0, then its state
is broadcast. load_volume_core_mpi and both matvec methods are collective.
The saved matrices must match this simulation's mesh, moduli and fault basis.
"""

import json
import warnings
from pathlib import Path
import os
import joblib
import numpy as np
from mpi4py import MPI
from datetime import datetime
from pyquake3d.QDsim import QDsim
from pyquake3d.config import comm


class QDsim_volume_mpi(QDsim):
    """Volume eigenstrain -> volume stress / fault traction, reduced to rank 0.

    Source components: [xx, yy, zz, xy, xz, yz], tensor eigenstrain in ENU.
    Internal volume output: six stress components at tetrahedron centroids, Pa.
    Saved/printed/plotted stress diagnostics use MPa (rates use MPa/s).
    Fault output: [strike, dip, normal] traction, Pa, normal tension-positive.
    These routines do not update the parent solver's Tno/Tt or time evolution.
    """

    def __init__(self, elelst=None, nodelst=None, Para=None, elelstV=None, nodelstV=None):
        error = None
        if comm.Get_rank() == 0:
            try:
                if elelstV is None or nodelstV is None:
                    raise ValueError('Volume nodes and tetrahedra are required on rank 0.')
                self._validate_volume_configuration(Para)
                super().__init__(elelst, nodelst, Para)
                # Match the parent's input convention: read_gmsh defaults to
                # multiplying raw coordinates by 1000; Scale_km=False undoes it.
                self.volume_nodes = np.asarray(nodelstV, dtype=float).copy()
                if not Para['Scale_km']:
                    self.volume_nodes /= 1000.0
                self.volume_tetrahedra = np.asarray(elelstV, dtype=np.int64).copy()
                if self.volume_tetrahedra.min() == 0:
                    self.volume_tetrahedra += 1
                self.xgV = self.volume_nodes[self.volume_tetrahedra - 1].mean(axis=1)
                print(f'[Volume mesh][rank 0] Elements: {len(self.volume_tetrahedra)}; '
                      f'nodes: {len(self.volume_nodes)}', flush=True)
            except Exception as exc:
                error = f'QDsim initialization failed: {type(exc).__name__}: {exc}'
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError(error)
        state = comm.bcast(self.__dict__ if comm.Get_rank() == 0 else None, root=0)
        self.__dict__.update(state)
        self.volume_to_volume_blocks = []
        self.volume_to_fault_blocks = []
        self.volume_stress_response = None
        self.fault_traction_response = None
        self._volume_core_loaded = False

    @staticmethod
    def _validate_volume_configuration(parameters):
        """Reject unsupported physics before initialization or time stepping."""
        if parameters.get('If FTC', False):
            raise ValueError('QDsim_volume_mpi does not support FTC; disable If FTC.')
        if not parameters.get('Half space', True):
            message = 'QDsim_volume_mpi supports half-space only; full-space simulation terminated.'
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            raise ValueError(message)

    @staticmethod
    def _check_errors(error):
        errors = [message for message in comm.allgather(error) if message]
        if errors:
            raise RuntimeError('; '.join(errors))

    def calc_volume_greenfuncs_mpi(self, directory=None, *, rtol=1e-5,
                                  mini_leaf=16, max_block_elements=64,
                                  aca_max_rank=None, gauss_order=7,
                                  tanh_precision=0.01, tanh_bound=3.0,
                                  progress=True, progress_interval=5.0,
                                  fault_to_volume_directory=None):
        """Collectively check VV, VF and FV independently, loading or building each.

        Call on every rank. A complete cache is loaded with the existing
        loader (including its compatibility checks). Missing metadata or any
        missing shard triggers rebuilding only that operator with the current
        MPI size. Invalid existing metadata/kernels raise instead of silently
        overwriting them. Build options apply only when creating kernels.
        """
        rank, size = comm.Get_rank(), comm.Get_size()
        names = ('volume_to_volume', 'volume_to_fault')
        decision, error = None, None
        if rank == 0:
            try:
                path = Path(directory or Path(self.Corefunc_directory) / 'volume_hmatrix').resolve()
                ready = {name: False for name in names}
                manifest = None
                if (path / 'manifest.json').is_file() and (path / 'meshes.npz').is_file():
                    with (path / 'manifest.json').open(encoding='utf-8') as stream:
                        manifest = json.load(stream)
                    if manifest['format_version'] != 1 or manifest['mpi_size'] < 1:
                        raise ValueError('Unsupported or invalid H-matrix manifest.')
                    ready = {name: name in manifest['operators'] and all(
                        (path / f'{name}.rank{s:05d}.joblib').is_file()
                        for s in range(manifest['operators'][name].get('mpi_size', manifest['mpi_size'])))
                        for name in names}
                decision = str(path), ready, manifest
            except Exception as exc:
                error = f'Volume core check: {type(exc).__name__}: {exc}'
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError(error)
        directory, ready, manifest = comm.bcast(decision, root=0)
        if rank == 0:
            for name in names:
                print(f'[{name}] ' + ('Loading saved kernels.' if ready[name] else
                                     'Missing/incomplete cache; building kernels.'), flush=True)
        if manifest is not None:
            # Validate shared metadata and load only complete operators before writing.
            self.load_volume_core_mpi(directory, _operators=tuple(n for n in names if ready[n]))
        if all(ready.values()):
            return self.calc_fault_to_volume_greenfuncs_mpi(
                fault_to_volume_directory, rtol=rtol, mini_leaf=mini_leaf,
                max_block_elements=max_block_elements, aca_max_rank=aca_max_rank,
                progress=progress, progress_interval=progress_interval)

        from pyquake3d.VolumeHmatrix import VolumeToVolumeHmatrix, VolumeToTriangleHmatrix

        path = Path(directory)
        error = None
        if rank == 0:
            try:
                path.mkdir(parents=True, exist_ok=True)
                if manifest is not None:
                    # Preserve complete operators; incomplete ones are not advertised.
                    manifest['operators'] = {n: v for n, v in manifest['operators'].items()
                                             if ready.get(n, False)}
                    with (path / 'manifest.json').open('w', encoding='utf-8') as stream:
                        json.dump(manifest, stream, indent=2)
            except Exception as exc:
                error = f'Creating volume core directory: {exc}'
        self._check_errors(error)
        self._volume_core_loaded = False
        options = dict(compression='aca', rtol=rtol, mini_leaf=mini_leaf,
                       max_block_elements=max_block_elements, aca_max_rank=aca_max_rank,
                       gauss_order=gauss_order, tanh_precision=tanh_precision,
                       tanh_bound=tanh_bound)
        summaries = {} if manifest is None else dict(manifest['operators'])
        for name, cls, meshes in (
                (names[0], VolumeToVolumeHmatrix,
                 (self.volume_nodes, self.volume_tetrahedra,
                  self.volume_nodes, self.volume_tetrahedra)),
                (names[1], VolumeToTriangleHmatrix,
                 (self.nodelst, self.elelst, self.volume_nodes, self.volume_tetrahedra))):
            if ready[name]:
                continue
            operator, error = None, None
            try:
                operator = cls(*meshes, self.Para0, **options)
            except Exception as exc:
                error = f'rank {rank}, {name} initialization: {exc}'
            self._check_errors(error)
            operator.build(comm, progress=progress, progress_interval=progress_interval, label=name)
            error = None
            try:
                joblib.dump(dict(operator=name, rank=rank, mpi_size=size,
                                 shape=operator.shape, options=options,
                                 local_blocks=operator.local_blocks),
                            path / f'{name}.rank{rank:05d}.joblib')
            except Exception as exc:
                error = f'rank {rank}, saving {name}: {exc}'
            self._check_errors(error)
            summaries[name] = dict(shape=list(operator.shape), mpi_size=size, options=options)
            del operator
        error = None
        if rank == 0:
            try:
                np.savez(path / 'meshes.npz', fault_nodes=self.nodelst,
                         fault_triangles=self.elelst, volume_nodes=self.volume_nodes,
                         tetrahedra=self.volume_tetrahedra)
                manifest = dict(format_version=1, mpi_size=(size if manifest is None else manifest['mpi_size']), index_base=1,
                                parameters=self.Para0, options=options, operators=summaries,
                                coordinates='east,north,up; metres', output_units='Pa',
                                source_components=['xx', 'yy', 'zz', 'xy', 'xz', 'yz'],
                                volume_output_components=['xx', 'yy', 'zz', 'xy', 'xz', 'yz'],
                                fault_output_components=['strike', 'dip', 'normal (tension positive)'])
                with (path / 'manifest.json').open('w', encoding='utf-8') as stream:
                    json.dump(manifest, stream, indent=2)
            except Exception as exc:
                error = f'Saving volume core metadata: {exc}'
        self._check_errors(error)
        self.load_volume_core_mpi(directory)
        self.calc_fault_to_volume_greenfuncs_mpi(
            fault_to_volume_directory, rtol=rtol, mini_leaf=mini_leaf,
            max_block_elements=max_block_elements, aca_max_rank=aca_max_rank,
            progress=progress, progress_interval=progress_interval)

    def load_volume_core_mpi(self, directory=None, *, _operators=None):
        """Load ALL saved shards, distributed among the current MPI processes.

        Saved shard s belongs to current rank s % comm.size. The current MPI
        size may differ from the size used to build the matrices; ranks with
        no assigned shards still join matvec collectives. Arrays are loaded
        eagerly into local memory, so future matvecs do not reload files.
        No blocks are gathered on rank 0. All ranks need filesystem access.
        """
        rank, size = comm.Get_rank(), comm.Get_size()
        self._volume_core_loaded = False
        self.volume_to_volume_blocks = []
        self.volume_to_fault_blocks = []
        self.volume_stress_response = self.fault_traction_response = None
        metadata, error = None, None
        if rank == 0:
            try:
                path = Path(directory or Path(self.Corefunc_directory) / 'volume_hmatrix').resolve()
                with (path / 'manifest.json').open(encoding='utf-8') as stream:
                    manifest = json.load(stream)
                if manifest['format_version'] != 1 or manifest['mpi_size'] < 1:
                    raise ValueError('Unsupported or invalid H-matrix manifest.')
                with np.load(path / 'meshes.npz') as meshes:
                    base = manifest['index_base']
                    fault = meshes['fault_triangles'] - base
                    volume = meshes['tetrahedra'] - base
                    centers = meshes['volume_nodes'][volume].mean(axis=1)
                    if not np.array_equal(fault, self.elelst - 1):
                        raise ValueError('Saved fault connectivity differs from QDsim.')
                    if (meshes['fault_nodes'].shape != self.nodelst.shape or
                            not np.allclose(meshes['fault_nodes'], self.nodelst, rtol=0, atol=1e-8)):
                        raise ValueError('Saved fault coordinates differ from QDsim (check Scale_km).')
                    if centers.shape != self.xgV.shape or not np.allclose(centers, self.xgV, rtol=0, atol=1e-8):
                        raise ValueError('Saved volume centroids differ from QDsim.')
                    nv, nf = len(volume), len(fault)
                for key in ('Shear modulus', 'Lame constants', 'Node_order'):
                    if manifest['parameters'][key] != self.Para0[key]:
                        raise ValueError(f'Saved matrix parameter differs from QDsim: {key}')
                metadata = str(path), manifest, nv, nf
            except Exception as exc:
                error = f'Volume core metadata: {type(exc).__name__}: {exc}'
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError(error)
        directory, manifest, nv, nf = comm.bcast(metadata, root=0)
        loaded = {'volume_to_volume': [], 'volume_to_fault': []}
        error = None
        try:
            for name, nrows in (('volume_to_volume', 6*nv), ('volume_to_fault', 3*nf)):
                if _operators is not None and name not in _operators:
                    continue
                saved_size = manifest['operators'][name].get('mpi_size', manifest['mpi_size'])
                if saved_size < 1:
                    raise ValueError(f'{name}: invalid saved MPI size.')
                expected_shape = (nrows, 6*nv)
                if tuple(manifest['operators'][name]['shape']) != expected_shape:
                    raise ValueError(f'{name}: manifest shape does not match mesh.')
                for saved_rank in range(rank, saved_size, size):
                    path = Path(directory) / f'{name}.rank{saved_rank:05d}.joblib'
                    shard = joblib.load(path, mmap_mode=None)
                    if (shard['operator'] != name or shard['rank'] != saved_rank or
                            shard['mpi_size'] != saved_size or tuple(shard['shape']) != expected_shape):
                        raise ValueError(f'Invalid shard metadata: {path}')
                    loaded[name].extend(shard['local_blocks'])
                    print(f'[{name}][rank {rank}] loaded saved shard {saved_rank}/{saved_size-1}: '
                          f'{len(shard["local_blocks"])} blocks', flush=True)
        except Exception as exc:
            error = f'rank {rank}, volume core loading: {type(exc).__name__}: {exc}'
        self._check_errors(error)
        self.volume_to_volume_blocks = loaded['volume_to_volume']
        self.volume_to_fault_blocks = loaded['volume_to_fault']
        self.volume_core_directory = directory
        self.volume_element_count, self.fault_element_count = nv, nf
        self._volume_core_loaded = (_operators is None or
                                    set(_operators) == {'volume_to_volume', 'volume_to_fault'})

    def _volume_matvec(self, eigenstrain, blocks, nreceivers, ndof, result_attribute):
        rank = comm.Get_rank()
        if not self._volume_core_loaded:
            raise RuntimeError('Call load_volume_core_mpi first.')
        setattr(self, result_attribute, None)
        values = np.asarray(eigenstrain, dtype=np.float64)
        nv = self.volume_element_count
        if values.shape not in ((nv, 6), (6*nv,)) or not np.isfinite(values).all():
            raise ValueError(f'Rank {rank}: expected finite local eigenstrain with shape ({nv}, 6) or ({6*nv},).')
        values = values.reshape(nv, 6)
        local_result = np.zeros((nreceivers, ndof), dtype=np.float64)
        for block in blocks:
            vector = values[block.col_cluster].ravel()
            product = (block.dense @ vector if block.dense is not None
                       else block.A @ (block.B @ vector))
            local_result[block.row_cluster] += product.reshape(-1, ndof)
        # Check collectively before Reduce so one overflowing rank cannot strand others.
        errors = comm.allgather(None if np.isfinite(local_result).all() else
                                f'Rank {rank}: nonfinite matrix-vector product.')
        if any(errors):
            raise ValueError(next(error for error in errors if error))
        result = np.empty_like(local_result) if rank == 0 else None
        comm.Reduce(local_result, result, op=MPI.SUM, root=0)
        setattr(self, result_attribute, result)
        return result

    def calc_fault_to_volume_greenfuncs_mpi(self, directory=None, *, rtol=1e-5,
                                           mini_leaf=16, max_block_elements=64,
                                           aca_max_rank=None, progress=True,
                                           progress_interval=5.0):
        """Load a complete F->V cache, otherwise build/save it using MPI + ACA.

        Call on every rank. The separate cache defaults to
        <Corefunc directory>/fault_to_volume_hmatrix. Missing shards rebuild
        this operator only; existing V->V/V->F caches are untouched.
        """
        rank, size = comm.Get_rank(), comm.Get_size()
        decision, error = None, None
        if rank == 0:
            try:
                path = Path(directory or Path(self.Corefunc_directory) /
                            'fault_to_volume_hmatrix').resolve()
                ready = False
                if (path / 'metadata.joblib').is_file():
                    metadata = joblib.load(path / 'metadata.joblib')
                    if metadata['format_version'] != 1 or metadata['mpi_size'] < 1:
                        raise ValueError('Invalid fault-to-volume metadata.')
                    ready = all((path / f'fault_to_volume.rank{s:05d}.joblib').is_file()
                                for s in range(metadata['mpi_size']))
                decision = str(path), ready
            except Exception as exc:
                error = f'Fault-to-volume cache check: {exc}'
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError(error)
        directory, ready = comm.bcast(decision, root=0)
        if ready:
            return self.load_fault_to_volume_core_mpi(directory)

        from pyquake3d.VolumeHmatrix import FaultToVolumeHmatrix

        self._fault_to_volume_core_loaded = False
        path = Path(directory)
        error = None
        if rank == 0:
            try:
                path.mkdir(parents=True, exist_ok=True)
                (path / 'metadata.joblib').unlink(missing_ok=True)
                print('[fault_to_volume] Building kernels with MPI + ACA...', flush=True)
            except Exception as exc:
                error = f'Creating fault-to-volume cache: {exc}'
        self._check_errors(error)
        options = dict(compression='aca', rtol=rtol, mini_leaf=mini_leaf,
                       max_block_elements=max_block_elements, aca_max_rank=aca_max_rank)
        operator, error = None, None
        try:
            operator = FaultToVolumeHmatrix(self.volume_nodes, self.volume_tetrahedra,
                                            self.nodelst, self.elelst, self.Para0, **options)
        except Exception as exc:
            error = f'rank {rank}, fault-to-volume initialization: {exc}'
        self._check_errors(error)
        operator.build_mpi(comm, progress=progress, progress_interval=progress_interval)
        error = None
        try:
            joblib.dump(dict(operator='fault_to_volume', rank=rank, mpi_size=size,
                             shape=operator.shape, local_blocks=operator.local_blocks),
                        path / f'fault_to_volume.rank{rank:05d}.joblib')
        except Exception as exc:
            error = f'rank {rank}, saving fault-to-volume: {exc}'
        self._check_errors(error)
        error = None
        if rank == 0:
            try:
                joblib.dump(dict(format_version=1, mpi_size=size, shape=operator.shape,
                                 options=options, parameters=self.Para0,
                                 fault_nodes=self.nodelst, fault_triangles=self.elelst,
                                 volume_nodes=self.volume_nodes, tetrahedra=self.volume_tetrahedra),
                            path / 'metadata.joblib')
            except Exception as exc:
                error = f'Saving fault-to-volume metadata: {exc}'
        self._check_errors(error)
        self.fault_to_volume_blocks = operator.local_blocks
        self.fault_to_volume_shape = operator.shape
        self.fault_to_volume_core_directory = str(path)
        self.fault_to_volume_stress_response = None
        self._fault_to_volume_core_loaded = True

    def load_fault_to_volume_core_mpi(self, directory=None):
        """Load F->V shards into rank-local memory, allowing a new MPI size."""
        rank, size = comm.Get_rank(), comm.Get_size()
        self._fault_to_volume_core_loaded = False
        self.fault_to_volume_blocks = []
        self.fault_to_volume_stress_response = None
        payload, error = None, None
        if rank == 0:
            try:
                path = Path(directory or Path(self.Corefunc_directory) /
                            'fault_to_volume_hmatrix').resolve()
                metadata = joblib.load(path / 'metadata.joblib')
                shape = (6*len(self.volume_tetrahedra), 3*len(self.elelst))
                if (metadata['format_version'] != 1 or metadata['mpi_size'] < 1 or
                        tuple(metadata['shape']) != shape):
                    raise ValueError('Invalid fault-to-volume metadata.')
                for key, current in (('fault_nodes', self.nodelst),
                                     ('fault_triangles', self.elelst),
                                     ('volume_nodes', self.volume_nodes),
                                     ('tetrahedra', self.volume_tetrahedra)):
                    if not np.array_equal(metadata[key], current):
                        raise ValueError(f'Saved fault-to-volume mesh differs: {key}')
                for key in ('Shear modulus', 'Lame constants', 'Half space'):
                    if metadata['parameters'][key] != self.Para0[key]:
                        raise ValueError(f'Saved fault-to-volume parameter differs: {key}')
                payload = str(path), metadata['mpi_size'], shape
            except Exception as exc:
                error = f'Fault-to-volume metadata: {exc}'
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError(error)
        directory, saved_size, shape = comm.bcast(payload, root=0)
        blocks, error = [], None
        try:
            for saved_rank in range(rank, saved_size, size):
                shard = joblib.load(Path(directory) /
                                    f'fault_to_volume.rank{saved_rank:05d}.joblib', mmap_mode=None)
                if (shard['operator'] != 'fault_to_volume' or shard['rank'] != saved_rank or
                        shard['mpi_size'] != saved_size or tuple(shard['shape']) != shape):
                    raise ValueError(f'Invalid fault-to-volume shard {saved_rank}.')
                blocks.extend(shard['local_blocks'])
                print(f'[fault_to_volume][rank {rank}] loaded shard {saved_rank}: '
                      f'{len(shard["local_blocks"])} blocks', flush=True)
        except Exception as exc:
            error = f'rank {rank}, loading fault-to-volume: {exc}'
        self._check_errors(error)
        self.fault_to_volume_blocks = blocks
        self.fault_to_volume_shape = shape
        self.fault_to_volume_core_directory = directory
        self._fault_to_volume_core_loaded = True

    def fault_to_volume_matvec(self, slip):
        """Map (Nfault,3) slip in metres to (Nvolume,6) stress in Pa.

        Input columns are [strike, dip, tensile opening]. Supply identical
        full input on every rank. Slip rates in m/s produce stress rates in
        Pa/s. Output components are [xx,yy,zz,xy,xz,yz] in ENU.
        Rank 0 returns/stores fault_to_volume_stress_response; other ranks
        return None. No compliance conversion or strain output is performed.
        User-facing stress diagnostics convert Pa to MPa at output only.
        Callers must abort the MPI run on a local validation failure to avoid
        waiting peers in Reduce.
        """
        if not getattr(self, '_fault_to_volume_core_loaded', False):
            raise RuntimeError('Build or load fault-to-volume kernels first.')
        self.fault_to_volume_stress_response = None
        self.fault_to_volume_strain_response = None
        nrows, ncols = self.fault_to_volume_shape
        values = np.asarray(slip, dtype=np.float64)
        if values.shape not in ((ncols//3, 3), (ncols,)) or not np.isfinite(values).all():
            raise ValueError(f'Expected finite slip with shape ({ncols//3}, 3) or ({ncols},).')
        values = values.reshape(-1, 3)
        local_result = np.zeros((nrows//6, 6))
        for block in self.fault_to_volume_blocks:
            vector = values[block.col_cluster].ravel()
            product = (block.dense @ vector if block.dense is not None else
                       block.A @ (block.B @ vector))
            local_result[block.row_cluster] += product.reshape(-1, 6)
        if not np.isfinite(local_result).all():
            raise ValueError('Nonfinite fault-to-volume matrix-vector product.')
        result = np.empty_like(local_result) if comm.Get_rank() == 0 else None
        comm.Reduce(local_result, result, op=MPI.SUM, root=0)
        self.fault_to_volume_stress_response = result
        return result

    def volume_to_volume_matvec(self, eigenstrain):
        """Each rank uses its local (Nv,6) strain and resident matrix blocks.

        Supply the same full strain array on every rank. No broadcast or task
        assignment occurs here; the only communication is the final Reduce.
        Local validation failures raise locally; callers must abort the MPI
        run if one rank fails, so peers are not left waiting in Reduce.
        Stored in self.volume_stress_response on rank 0; None on other ranks.
        """
        return self._volume_matvec(eigenstrain, self.volume_to_volume_blocks,
                                   getattr(self, 'volume_element_count', 0), 6,
                                   'volume_stress_response')

    def volume_to_fault_matvec(self, eigenstrain):
        """Each rank uses its local (Nv,6) strain and resident matrix blocks.

        Same input/communication/error contract as volume_to_volume_matvec.
        Stored in self.fault_traction_response on rank 0; None on other ranks.
        Normal traction is tension-positive; QDsim Tno uses compression-positive
        MPa, so an eventual Tno update must use -result[:,2] * 1e-6.
        """
        return self._volume_matvec(eigenstrain, self.volume_to_fault_blocks,
                                   getattr(self, 'fault_element_count', 0), 3,
                                   'fault_traction_response')
