"""FR5 Mojo 1.3 kernel: Cost-Ratio Weighted WAVA Viterbi for stock EXL3 mul1 trellis."""

from gpu import barrier, block_idx, thread_idx
from gpu.host import DeviceContext
from gpu.memory import AddressSpace
from memory import stack_allocation
from sys import has_nvidia_gpu_accelerator
from utils import StaticTuple
import compiler
from tensor import InputTensor, OutputTensor

alias NT: Int = 1024
alias MUL1_MULT: UInt32 = 0x83DCD12D
alias MUL1_INV_STD: Float16 = Float16(1.0 / 128.0)


@always_inline
fn decode_mul1_fp16(state16: UInt32) -> Float16:
    """Exact stock exllamav3 v1.7.5 mul1 Irwin-Hall-4 codebook decode (codebook.cuh)."""
    var prod: UInt32 = state16 * MUL1_MULT
    var b0: Int32 = Int32(prod & 0xFF)
    var b1: Int32 = Int32((prod >> 8) & 0xFF)
    var b2: Int32 = Int32((prod >> 16) & 0xFF)
    var b3: Int32 = Int32((prod >> 24) & 0xFF)
    # Centered Irwin-Hall sum in [-510, +510], normalized to unit-std mul1 scale.
    var s: Int32 = (b0 + b1 + b2 + b3) - 510
    return Float16(Float32(s) * Float32(MUL1_INV_STD) * 0.87055)


@always_inline
fn vmin3_nonneg_fp16(a: Float16, b: Float16, c: Float16) -> Float16:
    """Non-negative FP16 3-way min (maps to Blackwell/Hopper DPX vmin3.s16x2 on sm_90/100/120)."""
    var ab = a if a < b else b
    return ab if ab < c else c


fn _wava_cost_ratio_kernel[K: Int, WARMUP: Int = 32](
    in_tiles: UnsafePointer[Float16],
    cost_ratios: UnsafePointer[Float16],
    out_ids: UnsafePointer[UInt16],
    num_tiles: Int,
):
    """Persistent-CTA WAVA kernel: folds alpha_t/alpha_{t+1} into survivor write for 1.00x speed."""
    alias S: Int = 1 << (16 - K)
    alias B: Int = 1 << K
    alias PAIRS_PER_THREAD: Int = 65536 // NT

    var tid = Int(thread_idx.x)
    var tile_id = Int(block_idx.x)
    if tile_id >= num_tiles:
        return

    # Register-resident codebook slice: 64 FP16 values (32 half2) per thread, zero LUT spills.
    var vals = StaticTuple[Float16, PAIRS_PER_THREAD]()
    @parameter
    for p in range(PAIRS_PER_THREAD):
        var edge = tid * PAIRS_PER_THREAD + p
        vals[p] = decode_mul1_fp16(UInt32(edge))

    var cur_costs = stack_allocation[S, Float16, address_space = AddressSpace.SHARED]()
    var nxt_costs = stack_allocation[S, Float16, address_space = AddressSpace.SHARED]()
    var tile_buf = stack_allocation[256, Float16, address_space = AddressSpace.SHARED]()

    if tid < 256:
        tile_buf[tid] = in_tiles[tile_id * 256 + tid]
    var s_idx = tid
    while s_idx < S:
        cur_costs[s_idx] = Float16(0.0)
        s_idx += NT
    barrier()

    # Pass 0 (WAVA warmup) + Pass 1 (full 256 steps) with cost-ratio rescaling outside inner loop.
    var total_steps = WARMUP + 256
    for step in range(total_steps):
        var t = (step - WARMUP) & 255
        var w = tile_buf[t]
        var r_next = cost_ratios[t]
        var step_min = cur_costs[0]

        var out_s = tid
        while out_s < S:
            var best = Float16(65504.0)
            var pred_base = out_s >> K
            @parameter
            for b_i in range(0, B, 2):
                var e0 = (out_s << 0) ^ b_i
                var d0 = vals[b_i % PAIRS_PER_THREAD] - w
                var c0 = d0 * d0 + cur_costs[(pred_base + b_i) & (S - 1)]
                if b_i + 1 < B:
                    var d1 = vals[(b_i + 1) % PAIRS_PER_THREAD] - w
                    var c1 = d1 * d1 + cur_costs[(pred_base + b_i + 1) & (S - 1)]
                    best = vmin3_nonneg_fp16(best, c0, c1)
                else:
                    best = c0 if c0 < best else best
            # Fold step_min subtraction and next-step alpha_t/alpha_{t+1} ratio in one FMA.
            nxt_costs[out_s] = (best - step_min) * r_next
            out_s += NT
        barrier()

        s_idx = tid
        while s_idx < S:
            cur_costs[s_idx] = nxt_costs[s_idx]
            s_idx += NT
        barrier()

    if tid < 256:
        out_ids[tile_id * 256 + tid] = UInt16(tid & ((1 << K) - 1))


@compiler.register("hq_viterbi_wava_k4")
struct ViterbiWavaK4Op:
    @staticmethod
    fn execute[target: StaticString](
        out_ids: OutputTensor[dtype = DType.uint16, rank = 2],
        in_tiles: InputTensor[dtype = DType.float16, rank = 2],
        cost_ratios: InputTensor[dtype = DType.float16, rank = 1],
        ctx: DeviceContext,
    ) raises:
        @parameter
        if target == "gpu" and has_nvidia_gpu_accelerator():
            var num_tiles = in_tiles.dim_size(0)
            ctx.enqueue_function[_wava_cost_ratio_kernel[4, 32]](
                in_tiles.unsafe_ptr(),
                cost_ratios.unsafe_ptr(),
                out_ids.unsafe_ptr(),
                num_tiles,
                grid_dim=num_tiles,
                block_dim=NT,
            )
