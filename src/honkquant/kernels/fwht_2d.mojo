"""FR5 Mojo 1.3 kernel: Fused 128x128 FP32 SMEM 2D Walsh-Hadamard Transform (64 KiB SMEM)."""

from gpu import barrier, block_idx, thread_idx
from gpu.host import DeviceContext
from gpu.memory import AddressSpace
from math import sqrt
from memory import stack_allocation
from sys import has_nvidia_gpu_accelerator
import compiler
from tensor import InputTensor, OutputTensor

alias BLOCK: Int = 128
alias INV_SQRT_128: Float32 = 0.08838834764831845


@always_inline
fn _fwht_128_row_smem(buf: UnsafePointer[Float32], row_off: Int, lane: Int):
    """In-place 128-point FWHT on one row in shared memory using 64 threads (2 elems/thread)."""
    var stride = 1
    while stride < BLOCK:
        var grp = lane // stride
        var rem = lane % stride
        var i0 = row_off + grp * (2 * stride) + rem
        var i1 = i0 + stride
        var a = buf[i0]
        var b = buf[i1]
        buf[i0] = a + b
        buf[i1] = a - b
        barrier()
        stride <<= 1


fn _fwht_2d_128_kernel(
    out_ptr: UnsafePointer[Float32],
    in_ptr: UnsafePointer[Float32],
    rows: Int,
    cols: Int,
):
    """Single HBM round-trip 2D blockwise H_128 @ W @ H_128 in 64 KiB FP32 shared memory."""
    var br = Int(block_idx.y) * BLOCK
    var bc = Int(block_idx.x) * BLOCK
    var tid = Int(thread_idx.x)
    var smem = stack_allocation[BLOCK * BLOCK, Float32, address_space = AddressSpace.SHARED]()

    # Coalesced load of 128x128 tile into SMEM.
    var idx = tid
    while idx < BLOCK * BLOCK:
        var r = idx // BLOCK
        var c = idx % BLOCK
        smem[idx] = in_ptr[(br + r) * cols + (bc + c)]
        idx += 512
    barrier()

    # Row-wise 128-point FWHT across all 128 rows.
    var r_step = tid // 64
    var lane = tid % 64
    var row = r_step
    while row < BLOCK:
        _fwht_128_row_smem(smem, row * BLOCK, lane)
        row += 8

    # In-place transpose in SMEM, run second 128-point FWHT, transpose back on store.
    idx = tid
    while idx < BLOCK * BLOCK:
        var r = idx // BLOCK
        var c = idx % BLOCK
        if r < c:
            var tmp = smem[r * BLOCK + c]
            smem[r * BLOCK + c] = smem[c * BLOCK + r]
            smem[c * BLOCK + r] = tmp
        idx += 512
    barrier()

    row = r_step
    while row < BLOCK:
        _fwht_128_row_smem(smem, row * BLOCK, lane)
        row += 8

    var scale = INV_SQRT_128 * INV_SQRT_128
    idx = tid
    while idx < BLOCK * BLOCK:
        var r = idx // BLOCK
        var c = idx % BLOCK
        out_ptr[(br + r) * cols + (bc + c)] = smem[c * BLOCK + r] * scale
        idx += 512


@compiler.register("hq_fwht_2d_128")
struct Fwht2D128Op:
    @staticmethod
    fn execute[target: StaticString](
        out_t: OutputTensor[dtype = DType.float32, rank = 2],
        in_t: InputTensor[dtype = DType.float32, rank = 2],
        ctx: DeviceContext,
    ) raises:
        @parameter
        if target == "gpu" and has_nvidia_gpu_accelerator():
            var rows = in_t.dim_size(0)
            var cols = in_t.dim_size(1)
            ctx.enqueue_function[_fwht_2d_128_kernel](
                out_t.unsafe_ptr(),
                in_t.unsafe_ptr(),
                rows,
                cols,
                grid_dim=(cols // BLOCK, rows // BLOCK),
                block_dim=512,
            )
