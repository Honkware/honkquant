"""FR5 Mojo 1.3 kernel: Native NVIDIA tiled FP32 symmetric X^T X (replaces broken sm_120 Triton syrk)."""

from gpu import barrier, block_idx, thread_idx
from gpu.host import DeviceContext
from gpu.memory import AddressSpace
from memory import stack_allocation
from sys import has_nvidia_gpu_accelerator
import compiler
from tensor import InputTensor, OutputTensor

alias TILE: Int = 32


fn _syrk_packed_kernel(
    out_h: UnsafePointer[Float32],
    x_ptr: UnsafePointer[Float32],
    n_rows: Int,
    k_cols: Int,
):
    """Upper-triangle tiled SYRK with mirrored lower-triangle write for zero-sync symmetry."""
    var bi = Int(block_idx.y)
    var bj = Int(block_idx.x)
    if bi > bj:
        return

    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var row = bi * TILE + ty
    var col = bj * TILE + tx

    var s_a = stack_allocation[TILE * TILE, Float32, address_space = AddressSpace.SHARED]()
    var s_b = stack_allocation[TILE * TILE, Float32, address_space = AddressSpace.SHARED]()

    var acc: Float32 = 0.0
    var t0 = 0
    while t0 < n_rows:
        var t_a = t0 + tx
        var t_b = t0 + ty
        s_a[ty * TILE + tx] = x_ptr[t_a * k_cols + row] if (t_a < n_rows and row < k_cols) else 0.0
        s_b[ty * TILE + tx] = x_ptr[t_b * k_cols + col] if (t_b < n_rows and col < k_cols) else 0.0
        barrier()
        @parameter
        for u in range(TILE):
            acc += s_a[ty * TILE + u] * s_b[u * TILE + tx]
        barrier()
        t0 += TILE

    if row < k_cols and col < k_cols:
        out_h[row * k_cols + col] = acc
        if row != col:
            out_h[col * k_cols + row] = acc


@compiler.register("hq_syrk_packed")
struct SyrkPackedOp:
    @staticmethod
    fn execute[target: StaticString](
        out_h: OutputTensor[dtype = DType.float32, rank = 2],
        x_in: InputTensor[dtype = DType.float32, rank = 2],
        ctx: DeviceContext,
    ) raises:
        @parameter
        if target == "gpu" and has_nvidia_gpu_accelerator():
            var n_rows = x_in.dim_size(0)
            var k_cols = x_in.dim_size(1)
            var grid = (k_cols + TILE - 1) // TILE
            ctx.enqueue_function[_syrk_packed_kernel](
                out_h.unsafe_ptr(),
                x_in.unsafe_ptr(),
                n_rows,
                k_cols,
                grid_dim=(grid, grid),
                block_dim=(TILE, TILE),
            )
