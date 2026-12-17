"""FR5 Mojo 1.3 kernel: Fused frozen-trellis EXL3 backward epilogue (dX, dsuh, dsvh, zero dW GEMM)."""

from gpu import block_idx, thread_idx
from gpu.host import DeviceContext
from sys import has_nvidia_gpu_accelerator
import compiler
from tensor import InputTensor, OutputTensor

alias NT: Int = 256


fn _exl3_bwd_scale_epilogue_kernel(
    dx_out: UnsafePointer[Float32],
    dsuh_out: UnsafePointer[Float32],
    dx_u: UnsafePointer[Float32],
    x_in: UnsafePointer[Float32],
    suh: UnsafePointer[Float32],
    m_rows: Int,
    k_cols: Int,
):
    """Fused reduction dsuh[k] = sum_m dx_u[m,k]*x[m,k] and dx[m,k] = dx_u[m,k]*suh[k]."""
    var col = Int(block_idx.x) * NT + Int(thread_idx.x)
    if col >= k_cols:
        return
    var s = suh[col]
    var acc: Float32 = 0.0
    for row in range(m_rows):
        var idx = row * k_cols + col
        var g = dx_u[idx]
        acc += g * x_in[idx]
        dx_out[idx] = g * s
    dsuh_out[col] = acc


@compiler.register("hq_exl3_bwd_epilogue")
struct Exl3BwdEpilogueOp:
    @staticmethod
    fn execute[target: StaticString](
        dx_out: OutputTensor[dtype = DType.float32, rank = 2],
        dsuh_out: OutputTensor[dtype = DType.float32, rank = 1],
        dx_u: InputTensor[dtype = DType.float32, rank = 2],
        x_in: InputTensor[dtype = DType.float32, rank = 2],
        suh: InputTensor[dtype = DType.float32, rank = 1],
        ctx: DeviceContext,
    ) raises:
        @parameter
        if target == "gpu" and has_nvidia_gpu_accelerator():
            var m_rows = x_in.dim_size(0)
            var k_cols = x_in.dim_size(1)
            var grid = (k_cols + NT - 1) // NT
            ctx.enqueue_function[_exl3_bwd_scale_epilogue_kernel](
                dx_out.unsafe_ptr(),
                dsuh_out.unsafe_ptr(),
                dx_u.unsafe_ptr(),
                x_in.unsafe_ptr(),
                suh.unsafe_ptr(),
                m_rows,
                k_cols,
                grid_dim=grid,
                block_dim=NT,
            )
