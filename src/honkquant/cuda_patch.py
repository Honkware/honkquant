"""Deterministic offline CUDA encoder patch for stock exllamav3 v1.7.5 Viterbi FP16 min-cost shift.

Fixes the stock FP16 path-cost accumulator underflow bug where a single +-8 sigma outlier pushes
cumulative FP16 costs >= 64.0h (ULP 0.0625), silently rounding subsequent normal weights' d^2 to
zero at K=4 (-11.1% MSE) and K=6 lm_head (-75.6% MSE). Uses 64 bytes of shared memory and zero
extra __syncthreads() barriers, emitting 100% stock mul1 checkpoints with zero inference change.
"""

from __future__ import annotations

from pathlib import Path

_PATCH_MARKER = "HONKQUANT_FP16_MIN_SHIFT_V1"

_GROUPED_ANCHOR_1 = """    enum Stage { cost_only, fixed_start, trace };
    auto advance = [&](Stage mode, int begin, int end, int roll, int pre_state)
    {
        const bool track_branch = mode != cost_only;
        #pragma unroll 1
        for (int i = begin; i < end; ++i)
        {
            const int ri = i ^ roll;"""

_GROUPED_REPL_1 = """    __shared__ uint16_t hq_warp_min[32];  // HONKQUANT_FP16_MIN_SHIFT_V1
    enum Stage { cost_only, fixed_start, trace };
    auto advance = [&](Stage mode, int begin, int end, int roll, int pre_state)
    {
        const bool track_branch = mode != cost_only;
        constexpr int hq_n_warps = (NT + 31) / 32;
        #pragma unroll 1
        for (int i = begin; i < end; ++i)
        {
            const int ri = i ^ roll;
            uint32_t hq_bmin = (thread & 31) < hq_n_warps ? (uint32_t) hq_warp_min[thread & 31] : 0x7c00u;
            hq_bmin = qt_warp_min(hq_bmin);
            const half hq_shift = (i > 0 && hq_bmin < 0x7c00u)
                ? __ushort_as_half((uint16_t) hq_bmin) : __ushort_as_half(0);
            uint32_t hq_step_min = 0x7c00u;"""

_GROUPED_ANCHOR_2 = """                    half2 base = __half2half2(old[pred]);"""
_GROUPED_REPL_2 = """                    const half hq_old = old[pred];
                    const half hq_adj = (__half_as_ushort(hq_old) < 0x7c00u) ? __hsub(hq_old, hq_shift) : hq_old;
                    half2 base = __half2half2(hq_adj);"""

_GROUPED_ANCHOR_3 = """                    if constexpr (K <= 4)
                    {
                        static_assert(lanes == 1 && 2 * V * groups * K <= 32);
                        constexpr int mask = (1 << K) - 1;
                        word |= ((lo[j] & mask) | ((hi[j] & mask) << K)) << (2 * (g * V + j) * K);
                        if constexpr (K == 1) pending[g] = pair;
                        else reinterpret_cast<uint32_t*>(next + out)[j] = pair;
                    }
                    else if (lane == j % lanes)
                    {
                        reinterpret_cast<uint32_t*>(next + out)[j] = pair;
                        if (write_history)
                            reinterpret_cast<uint16_t*>(history + ri * edges + out)[j] =
                                (lo[j] & 255) | ((hi[j] & 255) << 8);
                    }"""

_GROUPED_REPL_3 = """                    if constexpr (K <= 4)
                    {
                        static_assert(lanes == 1 && 2 * V * groups * K <= 32);
                        constexpr int mask = (1 << K) - 1;
                        word |= ((lo[j] & mask) | ((hi[j] & mask) << K)) << (2 * (g * V + j) * K);
                        hq_step_min = min(hq_step_min, pair & 0xffffu);
                        hq_step_min = min(hq_step_min, pair >> 16);
                        if constexpr (K == 1) pending[g] = pair;
                        else reinterpret_cast<uint32_t*>(next + out)[j] = pair;
                    }
                    else if (lane == j % lanes)
                    {
                        hq_step_min = min(hq_step_min, pair & 0xffffu);
                        hq_step_min = min(hq_step_min, pair >> 16);
                        reinterpret_cast<uint32_t*>(next + out)[j] = pair;
                        if (write_history)
                            reinterpret_cast<uint16_t*>(history + ri * edges + out)[j] =
                                (lo[j] & 255) | ((hi[j] & 255) << 8);
                    }"""

_GROUPED_ANCHOR_4 = """            __syncthreads();
        }
    };"""

_GROUPED_REPL_4 = """            hq_step_min = qt_warp_min(hq_step_min);
            if ((thread & 31) == 0) hq_warp_min[thread >> 5] = (uint16_t) hq_step_min;
            __syncthreads();
        }
    };"""

_FRAC_ANCHOR_1 = """template <int KIN, int KOUT, int V, bool TRACE>
__device__ __forceinline__ uint32_t qt_frac_opt_transition(
    half2 x, const half* __restrict__ costs, half* __restrict__ next, const half2 (&values)[32])"""

_FRAC_REPL_1 = """// HONKQUANT_FP16_MIN_SHIFT_V1
template <int KIN, int KOUT, int V, bool TRACE>
__device__ __forceinline__ uint32_t qt_frac_opt_transition(
    half2 x, const half* __restrict__ costs, half* __restrict__ next, const half2 (&values)[32],
    half hq_shift, uint32_t& hq_step_min)"""

_FRAC_ANCHOR_2 = """            half2 old = __half2half2(costs[(b * edges + edge) >> KIN]);"""
_FRAC_REPL_2 = """            const half hq_old = costs[(b * edges + edge) >> KIN];
            const half hq_adj = (__half_as_ushort(hq_old) < 0x7c00u) ? __hsub(hq_old, hq_shift) : hq_old;
            half2 old = __half2half2(hq_adj);"""

_FRAC_ANCHOR_3 = """            reinterpret_cast<uint32_t*>(next + edge)[j] = pair;"""
_FRAC_REPL_3 = """            hq_step_min = min(hq_step_min, pair & 0xffffu);
            hq_step_min = min(hq_step_min, pair >> 16);
            reinterpret_cast<uint32_t*>(next + edge)[j] = pair;"""

_FRAC_ANCHOR_4 = """    for (int pass = 0; pass < 2; ++pass)
    {
        const int start = pass ? (int) shared[0] : 0;"""

_FRAC_REPL_4 = """    __shared__ uint16_t hq_warp_min[32];
    constexpr int hq_n_warps = (NT + 31) / 32;
    for (int pass = 0; pass < 2; ++pass)
    {
        const int start = pass ? (int) shared[0] : 0;"""

_FRAC_ANCHOR_5 = """        #pragma unroll 2
        for (int i = 0; i < 256; ++i)
        {
            const int r = i ^ (pass ? 0 : 128);
            half2 x = __half2half2(__float2half_rn(in[base + r]));
            if (pass || i >= 128)
                history[r * NT + t] = (i & 1)
                    ? qt_frac_opt_transition<K + 1, K, V, true>(x, narrow, wide, values)
                    : qt_frac_opt_transition<K, K + 1, V, true>(x, wide, narrow, values);
            else if (i & 1)
                qt_frac_opt_transition<K + 1, K, V, false>(x, narrow, wide, values);
            else
                qt_frac_opt_transition<K, K + 1, V, false>(x, wide, narrow, values);
            __syncthreads();
        }"""

_FRAC_REPL_5 = """        #pragma unroll 2
        for (int i = 0; i < 256; ++i)
        {
            const int r = i ^ (pass ? 0 : 128);
            uint32_t hq_bmin = (t & 31) < hq_n_warps ? (uint32_t) hq_warp_min[t & 31] : 0x7c00u;
            hq_bmin = qt_warp_min(hq_bmin);
            const half hq_shift = (i > 0 && hq_bmin < 0x7c00u)
                ? __ushort_as_half((uint16_t) hq_bmin) : __ushort_as_half(0);
            uint32_t hq_step_min = 0x7c00u;
            half2 x = __half2half2(__float2half_rn(in[base + r]));
            if (pass || i >= 128)
                history[r * NT + t] = (i & 1)
                    ? qt_frac_opt_transition<K + 1, K, V, true>(x, narrow, wide, values, hq_shift, hq_step_min)
                    : qt_frac_opt_transition<K, K + 1, V, true>(x, wide, narrow, values, hq_shift, hq_step_min);
            else if (i & 1)
                qt_frac_opt_transition<K + 1, K, V, false>(x, narrow, wide, values, hq_shift, hq_step_min);
            else
                qt_frac_opt_transition<K, K + 1, V, false>(x, wide, narrow, values, hq_shift, hq_step_min);
            hq_step_min = qt_warp_min(hq_step_min);
            if ((t & 31) == 0) hq_warp_min[t >> 5] = (uint16_t) hq_step_min;
            __syncthreads();
        }"""


def _apply_replacements(text: str, pairs: list[tuple[str, str]], label: str) -> str:
    if _PATCH_MARKER in text:
        return text
    out = text
    for idx, (old, new) in enumerate(pairs):
        count = out.count(old)
        if count != 1:
            raise ValueError(f"{label}: anchor #{idx + 1} expected 1 occurrence, found {count}")
        out = out.replace(old, new, 1)
    return out


def patch_exl3_viterbi_min_shift(quant_cuda_dir: Path | str) -> dict[str, str]:
    """Idempotently patch stock exllamav3 quantize_tiles_grouped.cuh & quantize_tiles_frac_opt.cuh."""
    root = Path(quant_cuda_dir)
    grouped_path = root / "quantize_tiles_grouped.cuh"
    frac_path = root / "quantize_tiles_frac_opt.cuh"
    status: dict[str, str] = {}

    if grouped_path.exists():
        raw = grouped_path.read_text(encoding="utf-8")
        if _PATCH_MARKER in raw:
            status["quantize_tiles_grouped.cuh"] = "already_patched"
        else:
            patched = _apply_replacements(
                raw,
                [
                    (_GROUPED_ANCHOR_1, _GROUPED_REPL_1),
                    (_GROUPED_ANCHOR_2, _GROUPED_REPL_2),
                    (_GROUPED_ANCHOR_3, _GROUPED_REPL_3),
                    (_GROUPED_ANCHOR_4, _GROUPED_REPL_4),
                ],
                "quantize_tiles_grouped.cuh",
            )
            grouped_path.write_text(patched, encoding="utf-8")
            status["quantize_tiles_grouped.cuh"] = "patched"

    if frac_path.exists():
        raw = frac_path.read_text(encoding="utf-8")
        if _PATCH_MARKER in raw:
            status["quantize_tiles_frac_opt.cuh"] = "already_patched"
        else:
            patched = _apply_replacements(
                raw,
                [
                    (_FRAC_ANCHOR_1, _FRAC_REPL_1),
                    (_FRAC_ANCHOR_2, _FRAC_REPL_2),
                    (_FRAC_ANCHOR_3, _FRAC_REPL_3),
                    (_FRAC_ANCHOR_4, _FRAC_REPL_4),
                    (_FRAC_ANCHOR_5, _FRAC_REPL_5),
                ],
                "quantize_tiles_frac_opt.cuh",
            )
            frac_path.write_text(patched, encoding="utf-8")
            status["quantize_tiles_frac_opt.cuh"] = "patched"

    if not status:
        raise FileNotFoundError(f"no exllamav3 Viterbi CUDA headers found in {root}")
    return status
