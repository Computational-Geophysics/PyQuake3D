"""FP64 mixed-size H-matrix products over resident PyTorch buffers."""
import numpy as np


_KERNEL = r'''
extern "C" __global__ void product(const long long *tasks, const double *x,
                                    double *temp, double *out, int normal) {
    // Each warp evaluates one row. A task covers eight consecutive rows.
    const long long *t = tasks + 10LL * blockIdx.x;
    const double *matrix = reinterpret_cast<const double *>(t[0]);
    const long long *indices = reinterpret_cast<const long long *>(t[1]);
    int rows = t[2], width = t[3], mode = t[4], components = t[5];
    int i = t[6] + threadIdx.x / 32;
    if (i >= t[7]) return;
    int block = i / rows, row = i % rows;
    // 0 = B times slip, 1 = A times intermediate, 2 = dense times slip.
    if (normal && mode && row % components != 2) return;
    int lane = threadIdx.x % 32;
    double value = 0.;
    for (int j = lane; j < width; j += 32) {
        double input;
        if (mode == 1)
            input = reinterpret_cast<const double *>(t[1])[(long long)block * width + j];
        else
            input = x[2 * indices[(long long)block * (width / 2) + j / 2] + j % 2];
        value += matrix[(long long)i * width + j] * input;
    }
    for (int delta = 16; delta; delta /= 2)
        value += __shfl_down_sync(0xffffffff, value, delta);
    if (!lane) {
        if (!mode) temp[t[8] + i] = value;
        else {
            long long receiver = reinterpret_cast<const long long *>(t[9])[i / components];
            atomicAdd(out + (normal ? receiver : receiver * components + row % components), value);
        }
    }
}
'''


class MixedMatvec:
    """Keep the operator alive because task tables borrow its CUDA pointers."""
    def __init__(self, operator):
        import cupy as cp
        import torch
        self.cp = cp
        self.op = operator
        self.device = cp.cuda.Device(operator.device.index)
        torch.cuda.synchronize(operator.device)
        with self.device:
            self.kernel = cp.RawKernel(_KERNEL, 'product')
            self.x = cp.empty((operator.nsources, 2), dtype=cp.float64)
            self.temp = cp.empty(sum(g['B_sd'].shape[0]*g['B_sd'].shape[1]
                                     for g in operator.aca_groups), dtype=cp.float64)
            first, second = [], []

            def pointer(a):
                if not a.is_contiguous() or a.dtype not in (torch.float64, torch.int64):
                    raise ValueError("Expected contiguous 64-bit H-matrix buffers")
                return a.data_ptr()

            def append(tasks, matrix, source, mode, offset, rows):
                batch, height, width = matrix.shape
                count = batch * height
                if not count:
                    return
                if count >= 2**31:
                    raise OverflowError("Too many H-matrix rows per group")
                table = np.empty(((count+7)//8, 10), dtype=np.int64)
                table[:] = (pointer(matrix), source, height, width, mode,
                            operator.ncomponents, 0, count, offset, pointer(rows))
                table[:, 6] = np.arange(0, count, 8)
                tasks.append(table)

            offset = 0
            for g in operator.aca_groups:
                b = g['B_sd']
                append(first, b, pointer(g['cols']), 0, offset, g['rows'])
                append(second, g['A'], self.temp.data.ptr+8*offset, 1, 0, g['rows'])
                offset += b.shape[0]*b.shape[1]
            for g in operator.dense_groups:
                append(second, g['M_sd'], pointer(g['cols']), 2, 0, g['rows'])
            self.tables = [cp.asarray(np.concatenate(t)) for t in (first, second) if t]

    def apply(self, vector, normal_only):
        with self.device:
            self.x.set(vector)
            n = 1 if normal_only else self.op.ncomponents
            out = self.cp.zeros((self.op.nreceivers, n), dtype=self.cp.float64)
            for table in self.tables:
                self.kernel((len(table),), (256,), (table, self.x, self.temp, out,
                                                   np.int32(normal_only)))
            return out.get().T
