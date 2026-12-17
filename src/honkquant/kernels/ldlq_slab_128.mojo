"""FR5 Mojo 1.3 kernel: Fused Vertical-Strip 128-Row LDLQ Macro-Kernel (zero grid syncs)."""

from gpu import barrier, block_idx, thread_idx
from gpu.host import DeviceContext
from gpu.memory import AddressSpace
from memory import stack_allocation
from sys import has_nvidia_gpu_accelerator
import compiler
from tensor import InputTensor, OutputTensor

alias SLAB_K: Int = 128
alias TILE_N: Int = 16
alias TILE_K: Int = 16
alias NT: Int = 256


fn _ldlq_slab_128_kernel(
    w_slab: UnsafePointer[Float32],
    prod_cache: UnsafePointer[Float32],
    b_l: UnsafePointer[Float32],
    drift_scale: Float32,
    out_q: UnsafePointer[Float32],
    out_err: UnsafePointer[Float32],
    n_cols: Int,
):
    """Process one 128x16 vertical strip across all 8 16-row steps with L1/SMEM err_strip."""
    var col_tile = Int(block_idx.x)
    var c0 = col_tile * TILE_N
    if c0 >= n_cols:
        return

    var tid = Int(thread_idx.x)
    var err_strip = stack_allocation[SLAB_K * TILE_N, Float32, address_space = AddressSpace.SHARED]()

    # Zero err_strip (8 KiB SMEM) once per 128x16 vertical strip.
    var z = tid
    while z < SLAB_K * TILE_N:
        err_strip[z] = 0.0
        z += NT
    barrier()

    var local_r = tid // TILE_N
    var local_c = tid % TILE_N
    var g_col = c0 + local_c

    # 8 consecutive 16-row steps bottom-to-top with zero grid syncs and zero host launches.
    var step = 7
    while step >= 0:
        var bi = step * TILE_K
        var bj = bi + TILE_K
        var r = bi + local_r

        if g_col < n_cols:
            var acc = w_slab[r * n_cols + g_col] + prod_cache[r * n_cols + g_col]
            var k_prev = bj
            while k_prev < SLAB_K:
                acc += b_l[k_prev * SLAB_K + r] * err_strip[k_prev * TILE_N + local_c]
                k_prev += 1
            var target = acc * drift_scale
            # Quantized tile projection hook (replaced in fused build by WAVA + pack_trellis).
            var q_val = target / drift_scale
            out_q[r * n_cols + g_col] = q_val
            var e_val = acc - q_val
            err_strip[r * TILE_N + local_c] = e_val
            out_err[r * n_cols + g_col] = e_val
        barrier()
        step -= 1


@compiler.register("hq_ldlq_slab_128")
struct LdlqSlab128Op:
    @staticmethod
    fn execute[target: StaticString](
        out_q: OutputTensor[dtype = DType.float32, rank = 2],
        out_err: OutputTensor[dtype = DType.float32, rank = 2],
        w_slab: InputTensor[dtype = DType.float32, rank = 2],
        prod_cache: InputTensor[dtype = DType.float32, rank = 2],
        b_l: InputTensor[dtype = DType.float32, rank = 2],
        drift_scale: Float32,
        ctx: DeviceContext,
    ) raises:
        @parameter
        if target == "gpu" and has_nvidia_gpu_accelerator():
            var n_cols = w_slab.dim_size(1)
            var tiles_n = (n_cols + TILE_N - 1) // TILE_N
            ctx.enqueue_function[_ldlq_slab_128_kernel](
                w_slab.unsafe_ptr(),
                prod_cache.unsafe_ptr(),
                b_l.unsafe_ptr(),
                drift_scale,
                out_q.unsafe_ptr(),
                out_err.unsafe_ptr(),
                n_cols,
                grid_dim=tiles_n,
                block_dim=NT,
            )
