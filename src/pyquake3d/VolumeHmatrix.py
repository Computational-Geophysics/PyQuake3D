"""Rectangular H-matrices coupling tetrahedral volumes and triangular faults.

This follows Hmatrix.py's cluster/block decomposition, but has independent
receiver and source trees and geometry-dependent degrees of freedom. It does
not use the triangle-only C++ ACA routine. Far-field blocks use kernel-sampled
ACA by default; near-field blocks remain dense. Dense SVD is optional.

Public coordinates are (east, north, up), in metres, with z <= 0. Eigenstrain
uses tensor components (xx, yy, zz, xy, xz, yz), NOT engineering shear strain.
The volume kernel uses (north, east, depth) and (11,12,13,22,23,33). Both the
input eigenstrain and output stress are rotated, not merely re-ordered.
Tractions are (strike, dip, normal), in Pa, with tension-positive normal
traction as in Hmatrix.calculate_local_traction. Negate the normal component
when adding to a compression-positive normal-stress variable such as Tno.
Volume receivers return (xx, yy, zz, xy, xz, yz) stress in Pa. Triangle sources
use (strike slip, dip slip, tensile opening), in metres, as in TDstressHS/FS.
"""

import warnings
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np


_ENU_TO_NED = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
_PUBLIC_COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_KERNEL_COMPONENTS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def _unpack(values, components):
    tensor = np.zeros(values.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(components):
        tensor[..., i, j] = values[..., k]
        tensor[..., j, i] = values[..., k]
    return tensor


def _vertices(nodes, elements, width, index_base):
    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not np.isfinite(nodes).all():
        raise ValueError("Nodes must be a finite (N, 3) array in metres.")
    if elements.ndim != 2 or elements.shape[1] != width or not len(elements):
        raise ValueError("Connectivity must be a nonempty (N, %d) array." % width)
    if not np.issubdtype(elements.dtype, np.integer):
        raise ValueError("Connectivity must have integer dtype.")
    indices = elements.astype(np.int64) - index_base
    if indices.min() < 0 or indices.max() >= len(nodes):
        raise ValueError("Connectivity is out of range for the specified index_base.")
    vertices = nodes[indices].copy()
    if np.any(vertices[..., 2] > 0):
        raise ValueError("The volume half-space kernel requires ENU z <= 0.")
    edges = vertices[:, 1:] - vertices[:, :1]
    scale = np.max(np.linalg.norm(edges, axis=2), axis=1)
    if width == 3:
        measure = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    else:
        measure = np.abs(np.linalg.det(edges))
    if np.any(measure <= 1e-14 * scale ** (width - 1)):
        raise ValueError("Mesh contains degenerate elements.")
    return vertices


@dataclass
class VolumeCluster:
    indices: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    children: tuple = ()


@dataclass
class VolumeBlock:
    row_cluster: np.ndarray
    col_cluster: np.ndarray
    admissible: bool
    children: list = field(default_factory=list)
    A: object = None
    B: object = None
    dense: object = None
    compression: str = 'unbuilt'
    kernel_evaluations: int = 0

    def is_leaf(self):
        return not self.children


class _BlockSampler:
    """Cache sampled receiver rows and source columns, never a full block.

    A native call returns every output component at a receiver, so cache the
    whole receiver's row group. Columns reuse those rows and vice versa.
    evaluations counts source-component/receiver pairs, not Python calls.
    """

    def __init__(self, operator, block):
        self.operator, self.block = operator, block
        self.p, self.q = operator.receiver_dof, operator.source_dof
        self.nr, self.nc = len(block.row_cluster), len(block.col_cluster)
        self.rows, self.cols = {}, {}
        self.evaluations = 0

    def _evaluate(self, receivers, column):
        source, component = divmod(column, self.q)
        self.evaluations += len(receivers)
        result = self.operator._kernel_column(
            self.block.row_cluster[receivers], self.block.col_cluster[source], component)
        progress = getattr(self.operator, '_build_progress', None)
        if progress is not None:
            progress(len(receivers))
        return result

    def row(self, index):
        receiver, component = divmod(index, self.p)
        if receiver not in self.rows:
            group = np.empty((self.p, self.nc*self.q))
            for j in range(self.nc*self.q):
                group[:, j] = (self.cols[j][receiver*self.p:(receiver+1)*self.p]
                               if j in self.cols else self._evaluate(np.array([receiver]), j))
            self.rows[receiver] = group
        return self.rows[receiver][component]

    def column(self, index):
        if index not in self.cols:
            column = np.empty((self.nr, self.p))
            missing = np.array([i for i in range(self.nr) if i not in self.rows], dtype=int)
            if len(missing):
                column[missing] = self._evaluate(missing, index).reshape(-1, self.p)
            for receiver, group in self.rows.items():
                column[receiver] = group[:, index]
            self.cols[index] = column.ravel()
        return self.cols[index]

    def dense(self):
        return np.column_stack([self.column(j) for j in range(self.nc*self.q)])


class MeshInteractionHmatrix:
    """Map source eigenstrain/slip to receiver stress/traction at centroids.

    Parameters mirror the mesh/parameter inputs in Hmatrix.py. Connectivity
    defaults to the one-based arrays returned by read_gmsh_sep; set
    index_base=0 explicitly for meshio arrays. No coordinate scaling is done.
    ``Para`` supplies 'Shear modulus', 'Lame constants', and optionally
    'Node_order'. source_type and receiver_type are 'volume' or 'triangle'.
    Volume sources always use the half-space volume kernel. Triangle sources
    use TDstressHS by default, or TDstressFS when Para['Half space'] is False.
    Use 'Half space': True for physically consistent bidirectional coupling.

    Construct on every rank with identical inputs, then call build(comm) and
    matvec(source_values) collectively for MPI. Omit comm for serial operation.
    The full input vector must be available on each rank; the output is summed
    onto every rank. This is a standalone operator, not a QDsim time integrator.

    compression='aca' samples rows/columns using partial pivoting, with extra
    receiver-row checks before accepting convergence. rtol is an estimated
    relative tolerance, not a certified global error bound. compression='svd'
    retains dense SVD with a per-block Frobenius truncation bound. rtol=0 uses
    dense blocks. ACA falls back to dense if rank/storage limits are reached.
    max_block_elements caps each block's source and receiver counts
    during assembly (temporary scalar matrix size <= 36 * cap**2 doubles,
    plus SVD workspace).
    aca_max_rank=None permits any rank that saves storage. aca_check_rows is
    the number of spatially spread receiver elements checked (all components).
    It guards against premature convergence but cannot detect every localized
    residual. Increase it or compare against compression='svd' for validation.
    """

    def __init__(self, receiver_nodes, receiver_elements, source_nodes, source_elements,
                 Para, *, receiver_type, source_type,
                 index_base=1, mini_leaf=16, eta=2.0, rtol=1e-5,
                 max_block_elements=64, gauss_order=7,
                 tanh_precision=0.01, tanh_bound=3.0,
                 compression='aca', aca_max_rank=None, aca_check_rows=4):
        if compression not in ('aca', 'svd', 'dense'):
            raise ValueError("compression must be 'aca', 'svd', or 'dense'.")
        if aca_max_rank is not None and (not isinstance(aca_max_rank, (int, np.integer))
                                         or aca_max_rank < 1):
            raise ValueError('aca_max_rank must be a positive integer or None.')
        if not isinstance(aca_check_rows, (int, np.integer)) or aca_check_rows < 1:
            raise ValueError('aca_check_rows must be a positive integer.')
        self.compression = compression
        self.aca_max_rank, self.aca_check_rows = aca_max_rank, aca_check_rows
        if receiver_type not in ('triangle', 'volume') or source_type not in ('triangle', 'volume'):
            raise ValueError("Mesh types must be 'triangle' or 'volume'.")
        self.receiver_type, self.source_type = receiver_type, source_type
        self.receiver_dof = 3 if receiver_type == 'triangle' else 6
        self.source_dof = 3 if source_type == 'triangle' else 6
        self.half_space = Para.get('Half space', True)
        if not isinstance(self.half_space, (bool, np.bool_)):
            raise ValueError("Para['Half space'] must be a boolean.")
        if not self.half_space:
            message = 'VolumeHmatrix supports half-space only; full-space simulation terminated.'
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            raise ValueError(message)
        if index_base not in (0, 1):
            raise ValueError("index_base must be 0 or 1.")
        if (not isinstance(mini_leaf, (int, np.integer)) or mini_leaf < 1
                or not isinstance(max_block_elements, (int, np.integer))
                or max_block_elements < mini_leaf):
            raise ValueError("Require integer max_block_elements >= mini_leaf >= 1.")
        if not np.isfinite(eta) or eta <= 0 or not np.isfinite(rtol) or not 0 <= rtol < 1:
            raise ValueError("Require eta > 0 and 0 <= rtol < 1.")
        if (not isinstance(gauss_order, (int, np.integer)) or gauss_order < 1
                or not np.isfinite([tanh_precision, tanh_bound]).all()
                or tanh_precision <= 0 or tanh_bound <= 0):
            raise ValueError("Quadrature parameters must be positive; gauss_order is an integer.")
        self.mu = float(Para['Shear modulus'])
        lam = float(Para['Lame constants'])
        if not np.isfinite([self.mu, lam]).all() or self.mu <= 0 or lam + self.mu == 0:
            raise ValueError("Invalid elastic moduli.")
        self.nu = lam / (2 * (lam + self.mu))
        if not -1 < self.nu < 0.5:
            raise ValueError("Poisson ratio must be in (-1, 0.5).")
        self.receiver_vertices = _vertices(receiver_nodes, receiver_elements,
                                           3 if receiver_type == 'triangle' else 4, index_base)
        self.source_vertices = _vertices(source_nodes, source_elements,
                                         3 if source_type == 'triangle' else 4, index_base)
        self.receiver_centers = self.receiver_vertices.mean(axis=1)
        self.source_centers = self.source_vertices.mean(axis=1)
        self.basis = None
        if receiver_type == 'triangle':
            triangles = self.receiver_vertices
            normal = np.cross(triangles[:, 1] - triangles[:, 0],
                              triangles[:, 2] - triangles[:, 0])
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            if Para.get('Node_order', False):
                normal = -normal
            strike = np.cross(np.array([0., 0., 1.]), normal)
            horizontal = np.linalg.norm(strike, axis=1) < 1e-12
            strike[horizontal] = [1., 0., 0.]
            strike /= np.linalg.norm(strike, axis=1)[:, None]
            self.basis = np.stack((strike, np.cross(normal, strike), normal), axis=1)
        self.shape = (self.receiver_dof * len(self.receiver_centers),
                      self.source_dof * len(self.source_centers))
        self.mini_leaf, self.eta, self.rtol = mini_leaf, eta, rtol
        self.max_block_elements = max_block_elements
        self.quadrature = (gauss_order, tanh_precision, tanh_bound)
        self.cluster_row = self._cluster(self.receiver_vertices, np.arange(len(self.receiver_centers)))
        self.cluster_col = self._cluster(self.source_vertices, np.arange(len(self.source_centers)))
        self.blocks = []
        self.root_block = self._block(self.cluster_row, self.cluster_col)
        self.local_blocks = []
        self.comm = None
        self._built = False

    def _cluster(self, vertices, indices):
        points = vertices[indices]
        node = VolumeCluster(indices, points.min(axis=(0, 1)), points.max(axis=(0, 1)))
        if len(indices) > self.mini_leaf:
            centers = points.mean(axis=1)
            axis = np.argmax(np.ptp(centers, axis=0))
            order = np.argsort(centers[:, axis], kind='stable')
            middle = len(order) // 2
            node.children = tuple(self._cluster(vertices, indices[part])
                                  for part in (order[:middle], order[middle:]))
        return node

    def _block(self, rows, cols):
        # Use complete element extents, so overlapping tetrahedra/faults are
        # never declared far field merely because their centroids differ.
        gap = np.maximum(0, np.maximum(rows.lower - cols.upper, cols.lower - rows.upper))
        distance = np.linalg.norm(gap)
        admissible = (distance > 0 and
                      max(np.linalg.norm(rows.upper - rows.lower),
                          np.linalg.norm(cols.upper - cols.lower)) <= self.eta * distance)
        block = VolumeBlock(rows.indices, cols.indices, admissible)
        bounded = max(len(rows.indices), len(cols.indices)) <= self.max_block_elements
        if bounded and (admissible or (not rows.children and not cols.children)):
            self.blocks.append(block)
        else:
            block.children = [self._block(r, c)
                              for r in (rows.children or (rows,))
                              for c in (cols.children or (cols,))]
        return block

    def _kernel_column(self, rows, source, component):
        observations = self.receiver_centers[rows]
        vertices = self.source_vertices[source]
        if self.source_type == 'volume':
            from volume_stress_lib import computeStressTetrahedronMixedQuad

            eigenstrain = _unpack(np.eye(6)[component], _PUBLIC_COMPONENTS)
            rotated = _ENU_TO_NED @ eigenstrain @ _ENU_TO_NED.T
            kernel_eigenstrain = np.array([rotated[i, j] for i, j in _KERNEL_COMPONENTS])
            stress = np.asarray(computeStressTetrahedronMixedQuad(
                np.ascontiguousarray(observations @ _ENU_TO_NED.T),
                np.ascontiguousarray(vertices @ _ENU_TO_NED.T),
                kernel_eigenstrain, self.mu, self.nu, *self.quadrature), dtype=float)
            tensor_order = _KERNEL_COMPONENTS
        else:
            from greenfunctions_lib import dislocation_stress

            kernel = dislocation_stress.TDstressHS if self.half_space else dislocation_stress.TDstressFS
            stress = np.asarray(kernel(
                *[np.ascontiguousarray(observations[:, k]) for k in range(3)],
                *vertices, *np.eye(3)[component], self.mu,
                2 * self.mu * self.nu / (1 - 2 * self.nu)), dtype=float)
            tensor_order = _PUBLIC_COMPONENTS
        if stress.shape != (len(rows), 6) or not np.isfinite(stress).all():
            raise ValueError("Kernel returned invalid stress; check mesh and quadrature.")
        tensor = _unpack(stress, tensor_order)
        if self.source_type == 'volume':
            tensor = _ENU_TO_NED.T @ tensor @ _ENU_TO_NED
        if self.receiver_type == 'volume':
            return np.stack([tensor[:, i, j] for i, j in _PUBLIC_COMPONENTS], axis=1).ravel()
        basis = self.basis[rows]
        traction = np.einsum('nij,nj->ni', tensor, basis[:, 2])
        return np.einsum('nij,nj->ni', basis, traction).ravel()

    def calc_greenfunc_dense(self, block):
        """Assemble an element-major block (Pa per unit strain or unit slip)."""
        matrix = np.empty((self.receiver_dof * len(block.row_cluster),
                           self.source_dof * len(block.col_cluster)))
        for j, source in enumerate(block.col_cluster):
            for component in range(self.source_dof):
                matrix[:, self.source_dof*j + component] = self._kernel_column(
                    block.row_cluster, source, component)
        return matrix

    def _aca(self, sampler):
        """Return sampled A,B factors, or None to request exact dense fallback."""
        m, n = sampler.nr*sampler.p, sampler.nc*sampler.q
        limit = min(m, n, (m*n - 1) // (m+n))
        if self.aca_max_rank is not None:
            limit = min(limit, self.aca_max_rank)
        if limit < 1:
            return None
        A, B = np.empty((m, 0)), np.empty((0, n))
        used = np.zeros(m, dtype=bool)
        row = 0
        # Probe every output component, including those absent on pivot rows.
        receivers = np.unique(np.linspace(0, sampler.nr-1,
                              min(self.aca_check_rows, sampler.nr), dtype=int))
        probes = (receivers[:, None]*sampler.p + np.arange(sampler.p)).ravel()
        matrix_scale = 0.
        check_convergence = False
        while True:
            if check_convergence:
                exact = np.array([sampler.row(i) for i in probes])
                residual = exact - A[probes] @ B
                reference = np.linalg.norm(exact)
                if reference > 0 and np.linalg.norm(residual) <= self.rtol * reference:
                    return A, B
                scores = np.linalg.norm(residual, axis=1)
                scores[used[probes]] = -1
                row = int(probes[np.argmax(scores)])
                check_convergence = False
            residual = sampler.row(row) - A[row] @ B
            matrix_scale = max(matrix_scale, float(np.max(np.abs(sampler.row(row)))))
            pivot_col = int(np.argmax(np.abs(residual)))
            pivot = residual[pivot_col]
            # Scale-aware pivot guard (no absolute threshold for small kernels).
            if used[row] or abs(pivot) <= 32*np.finfo(float).eps*matrix_scale:
                used[row] = True
                remaining = np.flatnonzero(~used)
                if not len(remaining):
                    return A, B
                row = int(remaining[0])
                continue
            if A.shape[1] >= limit:
                return None
            column = sampler.column(pivot_col) - A @ B[:, pivot_col]
            u, v = column / pivot, residual
            A = np.column_stack((A, u))
            B = np.vstack((B, v))
            used[row] = True
            # ||A B||_F without forming the full matrix.
            norm_squared = np.sum((A.T @ A) * (B @ B.T))
            update_norm = np.linalg.norm(u) * np.linalg.norm(v)
            scores = np.abs(column)
            scores[used] = -1
            row = int(np.argmax(scores))
            next_residual = sampler.row(row) - A[row] @ B
            check_convergence = (
                update_norm <= self.rtol * np.sqrt(max(0., norm_squared))
                or np.max(np.abs(next_residual)) <= 32*np.finfo(float).eps*matrix_scale)

    def _assemble(self, block):
        block.A = block.B = block.dense = None
        sampler = _BlockSampler(self, block)
        if block.admissible and self.rtol > 0 and self.compression == 'aca':
            factors = self._aca(sampler)
            if factors is not None:
                block.A, block.B = factors
                block.compression = 'aca'
                block.kernel_evaluations = sampler.evaluations
                return
        matrix = sampler.dense()
        block.kernel_evaluations = sampler.evaluations
        if block.admissible and self.rtol > 0 and self.compression == 'svd':
            u, s, vt = np.linalg.svd(matrix, full_matrices=False)
            tail = np.concatenate((np.cumsum(s[::-1]**2)[::-1], [0.]))
            rank = int(np.flatnonzero(tail <= self.rtol**2 * tail[0])[0])
            if rank * sum(matrix.shape) < matrix.size:
                block.A = u[:, :rank] * s[:rank]
                block.B = vt[:rank].copy()
                block.compression = 'svd'
                return
        block.dense = matrix
        block.compression = 'dense'

    def build(self, comm=None, *, progress=False, progress_interval=5.0, label=None):
        """Assemble local blocks; optional mpi4py communicator distributes work.

        All ranks must call with the same geometry and options. Python kernel
        failures are reported collectively before returning to the caller.
        progress prints rank-local completion and kernel sampling updates, at
        most once per progress_interval seconds plus start/end. No extra MPI
        collectives are used. Updates occur between native kernel calls; a
        single long native call cannot report until it returns. ETA is a rough
        estimate based on completed blocks, which can have different costs.
        """
        if not np.isfinite(progress_interval) or progress_interval < 0:
            raise ValueError('progress_interval must be finite and nonnegative.')
        self._built = False
        self.comm = comm
        rank = 0 if comm is None else comm.Get_rank()
        size = 1 if comm is None else comm.Get_size()
        for block in self.blocks:
            block.A = block.B = block.dense = None
            block.compression, block.kernel_evaluations = 'unbuilt', 0
        self.local_blocks = self.blocks[rank::size]
        total = len(self.local_blocks)
        completed = evaluations = 0
        started = perf_counter()
        last_report = started
        name = label or type(self).__name__

        def report(new_evaluations=0, force=False):
            nonlocal evaluations, last_report
            evaluations += new_evaluations
            now = perf_counter()
            if not force and now - last_report < progress_interval:
                return
            last_report = now
            elapsed = now - started
            percent = 100.0 * completed / total if total else 100.0
            eta = (f'{elapsed / completed * (total-completed):.1f}s'
                   if completed else ('0.0s' if not total else 'pending'))
            status = (f'working on block {completed+1}/{total}' if completed < total
                      else 'local assembly complete')
            print(f'[{name}][rank {rank}/{size}] {completed}/{total} blocks '
                  f'({percent:.1f}%) | {status} | kernel pairs={evaluations} | '
                  f'elapsed={elapsed:.1f}s | ETA~{eta}', flush=True)

        error = None
        try:
            if progress:
                self._build_progress = report
                report(force=True)
            for block in self.local_blocks:
                self._assemble(block)
                completed += 1
                if progress:
                    report(force=completed == total)
        except Exception as exc:
            if comm is None:
                raise
            error = 'rank %d: %s: %s' % (rank, type(exc).__name__, exc)
        finally:
            # Never retain the closure on an operator that might be serialized.
            self.__dict__.pop('_build_progress', None)
        if comm is not None:
            errors = [msg for msg in comm.allgather(error) if msg is not None]
            if errors:
                raise RuntimeError('Volume H-matrix build failed: ' + '; '.join(errors))
        self._built = True
        return self

    def matvec(self, source_values):
        """Return (Nr, receiver_dof) stress/traction for (Ns, source_dof) input.

        A flat element-major vector is also accepted. MPI calls are collective
        and return the full output array on every rank.
        """
        if not self._built:
            raise RuntimeError('Call build() before matvec().')
        try:
            values = np.asarray(source_values, dtype=float)
            valid = (values.shape in ((len(self.source_centers), self.source_dof), (self.shape[1],))
                     and np.isfinite(values).all())
        except (TypeError, ValueError):
            values, valid = None, False
        if self.comm is not None:
            valid = all(self.comm.allgather(valid))
        if not valid:
            raise ValueError('Source values must be finite with shape (Ns, source_dof) or (Ns*source_dof,).')
        values = values.reshape(-1, self.source_dof)
        result = np.zeros((len(self.receiver_centers), self.receiver_dof))
        for block in self.local_blocks:
            vector = values[block.col_cluster].ravel()
            product = (block.dense @ vector if block.dense is not None else
                       block.A @ (block.B @ vector))
            result[block.row_cluster] += product.reshape(-1, self.receiver_dof)
        if self.comm is not None:
            total = np.empty_like(result)
            self.comm.Allreduce(result, total)
            result = total
        return result


class VolumeToTriangleHmatrix(MeshInteractionHmatrix):
    """Six tetrahedral eigenstrains -> three fault tractions per receiver."""

    def __init__(self, fault_nodes, fault_triangles, volume_nodes, tetrahedra, Para, **options):
        super().__init__(fault_nodes, fault_triangles, volume_nodes, tetrahedra, Para,
                         receiver_type='triangle', source_type='volume', **options)


class TriangleToVolumeHmatrix(MeshInteractionHmatrix):
    """Three triangular slip components -> six volume stresses per receiver."""

    def __init__(self, volume_nodes, tetrahedra, fault_nodes, fault_triangles, Para, **options):
        super().__init__(volume_nodes, tetrahedra, fault_nodes, fault_triangles, Para,
                         receiver_type='volume', source_type='triangle', **options)


class FaultToVolumeHmatrix(TriangleToVolumeHmatrix):
    """Fault slip [strike, dip, opening] in metres -> volume stress in Pa.

    Rows are [xx, yy, zz, xy, xz, yz] at tetrahedron centroids in ENU;
    columns use the native dislocation_stress triangle slip convention.
    TDstressHS/TDstressFS follows Para['Half space']. Inherits MPI block
    distribution and Python ACA (with dense near-field/fallback blocks).
    """

    def build_mpi(self, comm, *, progress=True, progress_interval=5.0):
        """Call on every rank with identical geometry and ACA options."""
        return self.build(comm, progress=progress, progress_interval=progress_interval,
                          label='fault_to_volume')


class VolumeToVolumeHmatrix(MeshInteractionHmatrix):
    """Six eigenstrains -> six stresses; includes each tetrahedron's self term.

    For a single volume mesh, pass the same nodes/elements for both receivers
    and sources. The native kernel supplies the interior eigenstrain term;
    the H-matrix does not omit, soften, or approximate diagonal blocks.
    """

    def __init__(self, receiver_nodes, receiver_tetrahedra, source_nodes,
                 source_tetrahedra, Para, **options):
        super().__init__(receiver_nodes, receiver_tetrahedra, source_nodes,
                         source_tetrahedra, Para, receiver_type='volume',
                         source_type='volume', **options)
