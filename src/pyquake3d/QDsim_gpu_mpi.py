"""GPU H-matrix backend for the shared MPI earthquake-cycle integrator."""

import os
import sys

import numpy as np
from mpi4py import MPI

from pyquake3d.config import comm, rank
from pyquake3d.QDsim import QDsim


def balance_gpu_assignment(process_demands, num_gpus):
    """Distribute the largest matrix allocations to the least loaded devices."""
    if num_gpus < 1:
        raise ValueError('GPU_cores must be positive')
    buckets = [[0, []] for _ in range(num_gpus)]
    assignment = {}
    for process_rank, demand in sorted(process_demands, key=lambda item: -item[1]):
        gpu = min(range(num_gpus), key=lambda i: (buckets[i][0], len(buckets[i][1])))
        buckets[gpu][0] += demand
        buckets[gpu][1].append(process_rank)
        assignment[process_rank] = gpu
    return assignment, buckets


class QDsim_gpumpi(QDsim):
    def _gpu_matrix_bytes(self):
        component_count = 2 if self.fix_Tn else 3
        total = 0
        for block in self.local_blocks:
            if getattr(block, 'judaca', False):
                total += (block.A.size*component_count + block.B.size*2)//3
            else:
                total += 2*component_count*block.Mf_A1s.size
        return total*np.dtype(np.float64).itemsize

    def _assign_device(self, local_comm, visible, limit, demand):
        visibility = os.getenv('CUDA_VISIBLE_DEVICES')
        peers = local_comm.allgather((rank, visibility, visible, limit, demand))
        if any(count and cap < 1 for _, _, count, cap, _ in peers):
            raise ValueError('GPU_cores must be positive')
        if not visible:
            return 'cpu'

        # CUDA ordinals are process local, including when a scheduler masks GPUs.
        group = [(peer, cost) for peer, mask, count, cap, cost in peers
                 if (mask, count, cap) == (visibility, visible, limit)]
        assignment, _ = balance_gpu_assignment(group, min(visible, limit))
        return f'cuda:{assignment[rank]}'

    def _prepare_tensor_operator(self, device):
        from pyquake3d.Hmatvec_gpu import BatchedMatVecPreprocessor

        count = len(self.eleVec)
        sources = [block.col_cluster for block in self.local_blocks]
        self._tensor_sources = np.unique(np.concatenate(sources)) if sources else np.empty(0, dtype=np.intp)
        self._tensor_input = np.empty((len(self._tensor_sources), 2), dtype=np.float64)
        if self.Lt_jud:
            self._tensor_receivers = self.local_index
        else:
            receivers = [block.row_cluster for block in self.local_blocks]
            rows = np.unique(np.concatenate(receivers)) if receivers else np.empty(0, dtype=np.intp)
            self._tensor_receivers = None if len(rows) == count else rows
        operator = BatchedMatVecPreprocessor(device)
        operator.transfer_hmatrix(
            self.local_blocks, count, source_indices=self._tensor_sources,
            receiver_indices=self._tensor_receivers,
            include_normal=not self.fix_Tn, include_tensile=False)
        return operator

    def init_torchtensor(self):
        self.Hmatrix_tensor = None
        self.device = 'cpu'
        torch = None
        visible = 0
        error = None
        try:
            # The solver uses FP64 and the tensor backend is CUDA.
            if self.Para0.get('GPU', True) and sys.platform != 'darwin':
                try:
                    import torch
                except ImportError:
                    pass
                if torch is not None and torch.cuda.is_available():
                    visible = torch.cuda.device_count()
            limit = int(self.Para0.get('GPU_cores', visible))
            demand = self._gpu_matrix_bytes() if visible else 0
        except Exception as exc:
            error = f'rank {rank}: {type(exc).__name__}: {exc}'
        self._check_gpu_setup(error)

        local_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
        try:
            self.device = self._assign_device(local_comm, visible, limit, demand)
            if self.device != 'cpu':
                torch.cuda.set_device(self.device)
                self.Hmatrix_tensor = self._prepare_tensor_operator(self.device)
                try:
                    import cupy
                except ImportError:
                    print(f"rank {rank}: CuPy unavailable, using grouped PyTorch products.", flush=True)
                else:
                    from pyquake3d.hmatrix_cuda import MixedMatvec
                    self._mixed_matvec = MixedMatvec(self.Hmatrix_tensor)
                    op = self._mixed_matvec
                    extra = op.temp.nbytes + op.x.nbytes + sum(t.nbytes for t in op.tables)
                    print(f"rank {rank}: mixed CUDA buffers {extra / 1024**2:.2f} MiB", flush=True)
                allocated = torch.cuda.memory_allocated(self.device)/1024**3
                print(f'rank {rank}: {self.device}, {allocated:.3f} GiB allocated', flush=True)
        except Exception as exc:
            error = f'rank {rank}: {type(exc).__name__}: {exc}'
        finally:
            local_comm.Free()
        self._check_gpu_setup(error)
        if rank == 0 and self.device == 'cpu':
            print('GPU MPI: rank 0 uses the native CPU H-matrix backend.', flush=True)

    @staticmethod
    def _check_gpu_setup(error):
        errors = [message for message in comm.allgather(error) if message is not None]
        if errors:
            raise RuntimeError('GPU MPI initialization failed: ' + '; '.join(errors))

    def _tensor_product(self, u1, u2, *, normal_only=False):
        self._tensor_input[:, 0] = u1[self._tensor_sources]
        self._tensor_input[:, 1] = u2[self._tensor_sources]
        if hasattr(self, "_mixed_matvec"):
            return self._mixed_matvec.apply(self._tensor_input, normal_only)
        result = self.Hmatrix_tensor.hmatrix_matvec_2d(self._tensor_input, normal_only=normal_only)
        ncomponents = 1 if normal_only else self.Hmatrix_tensor.ncomponents
        return result.reshape(-1, ncomponents).cpu().numpy().T

    def _stage_elastic_rates_local(self, u1, u2):
        if getattr(self, 'Hmatrix_tensor', None) is None:
            return super()._stage_elastic_rates_local(u1, u2)
        traction = self._tensor_product(u1, u2)
        if self._tensor_receivers is None and not self.fix_Tn:
            return traction[[2, 0, 1]]
        rates = np.zeros((3, len(u1)))
        rows = slice(None) if self._tensor_receivers is None else self._tensor_receivers
        rates[1:, rows] = traction[:2]
        if not self.fix_Tn:
            rates[0, rows] = traction[2]
        return rates

    def _accepted_normal_product(self, u1, u2):
        if getattr(self, 'Hmatrix_tensor', None) is None:
            return super()._accepted_normal_product(u1, u2)
        normal = self._tensor_product(u1, u2, normal_only=True)[0]
        if self._tensor_receivers is None:
            return normal
        rates = np.zeros(len(u1))
        rates[self._tensor_receivers] = normal
        return rates

    def _ltm_local_product(self, u1, u2, components):
        if getattr(self, 'Hmatrix_tensor', None) is None:
            return super()._ltm_local_product(u1, u2, components)
        normal_only = components == (2,)
        traction = self._tensor_product(u1, u2, normal_only=normal_only)
        if normal_only:
            return traction
        return np.ascontiguousarray(traction[list(components)])

    def simu_forward_mpi_tensor(self, dttry):
        return self.simu_forward_mpi_(dttry)

    def simu_forward_mpi_LTM_tensor(self, dttry):
        return self.simu_forward_mpi_LTM(dttry)

    def start_gpu(self):
        if not hasattr(self, 'Hmatrix_tensor'):
            self.init_torchtensor()
        return self.start()
