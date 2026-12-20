"""Deterministic offline CUDA encoder patch for stock exllamav3 v1.7.5 Viterbi kernels.

Applies the PACK_LLAMA_VITERBI_V2 idempotent patches to stock exllamav3 quantizer headers:
1. FP16 min-cost shift overflow guard in integer (quantize_tiles_grouped.cuh) and
   fractional (quantize_tiles_frac_opt.cuh) Viterbi solvers, eliminating cumulative FP16
   path-cost ULP underflow with 64 bytes of shared memory and zero extra __syncthreads().
2. argmin_cost() off-by-1 and upper-bound guard in quantize_tiles_kernel.cuh,
   quantize_tiles_optimized.cuh, and quantize_tiles_frac_kernel.cuh.
3. Optional 2-sided curvature weight hook (d_in[r] * d_out[c]) guarded behind
   PACK_LLAMA_VITERBI_2SIDED so stock 1-sided builds remain bit-exact.

Emits 100% stock mul1 checkpoints with zero inference-path changes.
"""

from __future__ import annotations

from pathlib import Path

PATCH_MARKER = "PACK_LLAMA_VITERBI_V2"
CURVATURE_MARKER = "PACK_LLAMA_VITERBI_2SIDED"

# ---- quantize_tiles_grouped.cuh (integer K FP16 min-cost shift) ----

_GROUPED_ANCHOR_1 = """    enum Stage { cost_only, fixed_start, trace };
    auto advance = [&](Stage mode, int begin, int end, int roll, int pre_state)
    {
        const bool track_branch = mode != cost_only;
        #pragma unroll 1
        for (int i = begin; i < end; ++i)
        {
            const int ri = i ^ roll;"""

_GROUPED_REPL_1 = """    __shared__ uint16_t pl_warp_min[32];  // PACK_LLAMA_VITERBI_V2
    enum Stage { cost_only, fixed_start, trace };
    auto advance = [&](Stage mode, int begin, int end, int roll, int pre_state)
    {
        const bool track_branch = mode != cost_only;
        constexpr int pl_n_warps = (NT + 31) / 32;
        #pragma unroll 1
        for (int i = begin; i < end; ++i)
        {
            const int ri = i ^ roll;
            uint32_t pl_bmin = (thread & 31) < pl_n_warps ? (uint32_t) pl_warp_min[thread & 31] : 0x7c00u;
            pl_bmin = qt_warp_min(pl_bmin);
            const half pl_shift = (i > 0 && pl_bmin < 0x7c00u)
                ? __ushort_as_half((uint16_t) pl_bmin) : __ushort_as_half(0);
            uint32_t pl_step_min = 0x7c00u;"""

_GROUPED_ANCHOR_2 = """                    half2 base = __half2half2(old[pred]);"""
_GROUPED_REPL_2 = """                    const half pl_old = old[pred];
                    const half pl_adj = (__half_as_ushort(pl_old) < 0x7c00u) ? __hsub(pl_old, pl_shift) : pl_old;
                    half2 base = __half2half2(pl_adj);"""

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
                        pl_step_min = min(pl_step_min, pair & 0xffffu);
                        pl_step_min = min(pl_step_min, pair >> 16);
                        if constexpr (K == 1) pending[g] = pair;
                        else reinterpret_cast<uint32_t*>(next + out)[j] = pair;
                    }
                    else if (lane == j % lanes)
                    {
                        pl_step_min = min(pl_step_min, pair & 0xffffu);
                        pl_step_min = min(pl_step_min, pair >> 16);
                        reinterpret_cast<uint32_t*>(next + out)[j] = pair;
                        if (write_history)
                            reinterpret_cast<uint16_t*>(history + ri * edges + out)[j] =
                                (lo[j] & 255) | ((hi[j] & 255) << 8);
                    }"""

_GROUPED_ANCHOR_4 = """            __syncthreads();
        }
    };"""

_GROUPED_REPL_4 = """            pl_step_min = qt_warp_min(pl_step_min);
            if ((thread & 31) == 0) pl_warp_min[thread >> 5] = (uint16_t) pl_step_min;
            __syncthreads();
        }
    };"""

_GROUPED_2SIDED_ANCHOR = """                        half2 d = __hsub2(values[g][c][j], w);"""
_GROUPED_2SIDED_REPL = """                        half2 d = __hsub2(values[g][c][j], w);
#ifdef PACK_LLAMA_VITERBI_2SIDED
                        d = __hmul2(d, __half2half2(pl_curv_weight(ri)));
#endif"""

# ---- quantize_tiles_frac_opt.cuh (fractional K FP16 min-cost shift) ----

_FRAC_ANCHOR_1 = """template <int KIN, int KOUT, int V, bool TRACE>
__device__ __forceinline__ uint32_t qt_frac_opt_transition(
    half2 x, const half* __restrict__ costs, half* __restrict__ next, const half2 (&values)[32])"""

_FRAC_REPL_1 = """// PACK_LLAMA_VITERBI_V2
template <int KIN, int KOUT, int V, bool TRACE>
__device__ __forceinline__ uint32_t qt_frac_opt_transition(
    half2 x, const half* __restrict__ costs, half* __restrict__ next, const half2 (&values)[32],
    half pl_shift, uint32_t& pl_step_min)"""

_FRAC_ANCHOR_2 = """            half2 old = __half2half2(costs[(b * edges + edge) >> KIN]);"""
_FRAC_REPL_2 = """            const half pl_old = costs[(b * edges + edge) >> KIN];
            const half pl_adj = (__half_as_ushort(pl_old) < 0x7c00u) ? __hsub(pl_old, pl_shift) : pl_old;
            half2 old = __half2half2(pl_adj);"""

_FRAC_ANCHOR_3 = """            reinterpret_cast<uint32_t*>(next + edge)[j] = pair;"""
_FRAC_REPL_3 = """            pl_step_min = min(pl_step_min, pair & 0xffffu);
            pl_step_min = min(pl_step_min, pair >> 16);
            reinterpret_cast<uint32_t*>(next + edge)[j] = pair;"""

_FRAC_ANCHOR_4 = """    for (int pass = 0; pass < 2; ++pass)
    {
        const int start = pass ? (int) shared[0] : 0;"""

_FRAC_REPL_4 = """    __shared__ uint16_t pl_warp_min[32];
    constexpr int pl_n_warps = (NT + 31) / 32;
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
            uint32_t pl_bmin = (t & 31) < pl_n_warps ? (uint32_t) pl_warp_min[t & 31] : 0x7c00u;
            pl_bmin = qt_warp_min(pl_bmin);
            const half pl_shift = (i > 0 && pl_bmin < 0x7c00u)
                ? __ushort_as_half((uint16_t) pl_bmin) : __ushort_as_half(0);
            uint32_t pl_step_min = 0x7c00u;
            half2 x = __half2half2(__float2half_rn(in[base + r]));
            if (pass || i >= 128)
                history[r * NT + t] = (i & 1)
                    ? qt_frac_opt_transition<K + 1, K, V, true>(x, narrow, wide, values, pl_shift, pl_step_min)
                    : qt_frac_opt_transition<K, K + 1, V, true>(x, wide, narrow, values, pl_shift, pl_step_min);
            else if (i & 1)
                qt_frac_opt_transition<K + 1, K, V, false>(x, narrow, wide, values, pl_shift, pl_step_min);
            else
                qt_frac_opt_transition<K, K + 1, V, false>(x, wide, narrow, values, pl_shift, pl_step_min);
            pl_step_min = qt_warp_min(pl_step_min);
            if ((t & 31) == 0) pl_warp_min[t >> 5] = (uint16_t) pl_step_min;
            __syncthreads();
        }"""

_FRAC_2SIDED_ANCHOR = """                half2 d = __hsub2(values[(b * groups + g) * V + j], x);"""
_FRAC_2SIDED_REPL = """                half2 d = __hsub2(values[(b * groups + g) * V + j], x);
#ifdef PACK_LLAMA_VITERBI_2SIDED
                d = __hmul2(d, __half2half2(pl_curv_weight_frac()));
#endif"""

# ---- argmin_cost() off-by-1 and bounds guard anchors ----

_KERNEL_ARGMIN_ANCHOR = """        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);"""
_KERNEL_ARGMIN_REPL = """        // PACK_LLAMA_VITERBI_V2: argmin_cost off-by-1 and upper-bound guard
        const int pl_edge = best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
        return pl_edge >= edges ? (edges - 1) : pl_edge;"""

_OPT_ARGMIN_ANCHOR = """        return best >= 0x7c000000u ? 0 : (int)(((rank & 31) << 10) | v);"""
_OPT_ARGMIN_REPL = """        // PACK_LLAMA_VITERBI_V2: argmin_cost off-by-1 and upper-bound guard
        const int pl_edge = best >= 0x7c000000u ? 0 : (int)(((rank & 31) << 10) | v);
        return pl_edge >= edges ? (edges - 1) : pl_edge;"""

_FRAC_KERNEL_ARGMIN_ANCHOR = """        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);"""
_FRAC_KERNEL_ARGMIN_REPL = """        // PACK_LLAMA_VITERBI_V2: argmin_cost off-by-1 and upper-bound guard
        const int pl_edge = best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
        return pl_edge >= edges_last ? (edges_last - 1) : pl_edge;"""


def _apply_replacements(text: str, pairs: list[tuple[str, str]], label: str) -> str:
    if PATCH_MARKER in text:
        return text
    out = text
    for idx, (old, new) in enumerate(pairs):
        count = out.count(old)
        if count != 1:
            raise ValueError(f"{label}: anchor #{idx + 1} expected 1 occurrence, found {count}")
        out = out.replace(old, new, 1)
    return out


def patch_exllamav3_cuda(
    quant_cuda_dir: Path | str,
    *,
    use_2sided_weights: bool = False,
) -> dict[str, str]:
    """Idempotently apply PACK_LLAMA_VITERBI_V2 patches to stock exllamav3 quantizer .cuh headers.

    Args:
        quant_cuda_dir: Directory containing stock exllamav3 CUDA quantizer `.cuh` headers.
        use_2sided_weights: If True, also injects optional `#ifdef PACK_LLAMA_VITERBI_2SIDED`
            curvature-weight scaling hooks into grouped and fractional Viterbi transitions.

    Returns:
        Mapping of filename to status (`"patched"` or `"already_patched"`).
    """
    root = Path(quant_cuda_dir)
    status: dict[str, str] = {}

    grouped_path = root / "quantize_tiles_grouped.cuh"
    if grouped_path.exists():
        raw = grouped_path.read_text(encoding="utf-8")
        if PATCH_MARKER in raw:
            status["quantize_tiles_grouped.cuh"] = "already_patched"
        else:
            pairs = [
                (_GROUPED_ANCHOR_1, _GROUPED_REPL_1),
                (_GROUPED_ANCHOR_2, _GROUPED_REPL_2),
                (_GROUPED_ANCHOR_3, _GROUPED_REPL_3),
                (_GROUPED_ANCHOR_4, _GROUPED_REPL_4),
            ]
            if use_2sided_weights and _GROUPED_2SIDED_ANCHOR in raw:
                pairs.append((_GROUPED_2SIDED_ANCHOR, _GROUPED_2SIDED_REPL))
            patched = _apply_replacements(raw, pairs, "quantize_tiles_grouped.cuh")
            grouped_path.write_text(patched, encoding="utf-8")
            status["quantize_tiles_grouped.cuh"] = "patched"

    frac_path = root / "quantize_tiles_frac_opt.cuh"
    if frac_path.exists():
        raw = frac_path.read_text(encoding="utf-8")
        if PATCH_MARKER in raw:
            status["quantize_tiles_frac_opt.cuh"] = "already_patched"
        else:
            pairs = [
                (_FRAC_ANCHOR_1, _FRAC_REPL_1),
                (_FRAC_ANCHOR_2, _FRAC_REPL_2),
                (_FRAC_ANCHOR_3, _FRAC_REPL_3),
                (_FRAC_ANCHOR_4, _FRAC_REPL_4),
                (_FRAC_ANCHOR_5, _FRAC_REPL_5),
            ]
            if use_2sided_weights and _FRAC_2SIDED_ANCHOR in raw:
                pairs.append((_FRAC_2SIDED_ANCHOR, _FRAC_2SIDED_REPL))
            patched = _apply_replacements(raw, pairs, "quantize_tiles_frac_opt.cuh")
            frac_path.write_text(patched, encoding="utf-8")
            status["quantize_tiles_frac_opt.cuh"] = "patched"

    argmin_specs = [
        ("quantize_tiles_kernel.cuh", _KERNEL_ARGMIN_ANCHOR, _KERNEL_ARGMIN_REPL),
        ("quantize_tiles_optimized.cuh", _OPT_ARGMIN_ANCHOR, _OPT_ARGMIN_REPL),
        ("quantize_tiles_frac_kernel.cuh", _FRAC_KERNEL_ARGMIN_ANCHOR, _FRAC_KERNEL_ARGMIN_REPL),
    ]
    for fname, anchor, repl in argmin_specs:
        fpath = root / fname
        if not fpath.exists():
            continue
        raw = fpath.read_text(encoding="utf-8")
        if PATCH_MARKER in raw:
            status[fname] = "already_patched"
        else:
            patched = _apply_replacements(raw, [(anchor, repl)], fname)
            fpath.write_text(patched, encoding="utf-8")
            status[fname] = "patched"

    if not status:
        raise FileNotFoundError(f"no exllamav3 Viterbi CUDA headers found in {root}")
    return status


def verify_cuda_patch(
    quant_cuda_dir: Path | str,
    *,
    require_2sided_weights: bool = False,
) -> dict[str, bool]:
    """Verify that PACK_LLAMA_VITERBI_V2 patches are cleanly applied in `quant_cuda_dir`.

    Args:
        quant_cuda_dir: Directory containing stock exllamav3 CUDA quantizer `.cuh` headers.
        require_2sided_weights: If True, also require `PACK_LLAMA_VITERBI_2SIDED` hooks in
            grouped and fractional transition headers.

    Returns:
        Mapping of present header filename to verification boolean.
    """
    root = Path(quant_cuda_dir)
    results: dict[str, bool] = {}

    grouped_path = root / "quantize_tiles_grouped.cuh"
    if grouped_path.exists():
        txt = grouped_path.read_text(encoding="utf-8")
        ok = (
            PATCH_MARKER in txt
            and "__hsub(pl_old, pl_shift)" in txt
            and "pl_warp_min[32]" in txt
        )
        if require_2sided_weights:
            ok = ok and (CURVATURE_MARKER in txt)
        results["quantize_tiles_grouped.cuh"] = ok

    frac_path = root / "quantize_tiles_frac_opt.cuh"
    if frac_path.exists():
        txt = frac_path.read_text(encoding="utf-8")
        ok = (
            PATCH_MARKER in txt
            and "__hsub(pl_old, pl_shift)" in txt
            and "pl_warp_min[32]" in txt
        )
        if require_2sided_weights:
            ok = ok and (CURVATURE_MARKER in txt)
        results["quantize_tiles_frac_opt.cuh"] = ok

    for fname, bound_expr in (
        ("quantize_tiles_kernel.cuh", "pl_edge >= edges"),
        ("quantize_tiles_optimized.cuh", "pl_edge >= edges"),
        ("quantize_tiles_frac_kernel.cuh", "pl_edge >= edges_last"),
    ):
        fpath = root / fname
        if fpath.exists():
            txt = fpath.read_text(encoding="utf-8")
            results[fname] = (PATCH_MARKER in txt) and (bound_expr in txt)

    if not results:
        raise FileNotFoundError(f"no exllamav3 Viterbi CUDA headers found in {root}")
    return results


__all__ = [
    "CURVATURE_MARKER",
    "PATCH_MARKER",
    "patch_exllamav3_cuda",
    "verify_cuda_patch",
]
