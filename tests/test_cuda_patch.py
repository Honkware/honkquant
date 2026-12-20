"""Tests for PACK_LLAMA_VITERBI_V2 deterministic CUDA header patcher and verifier."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pack_llama.cuda_patch import (
    CURVATURE_MARKER,
    PATCH_MARKER,
    patch_exllamav3_cuda,
    verify_cuda_patch,
)

_SYNTHETIC_GROUPED = """    enum Stage { cost_only, fixed_start, trace };
    auto advance = [&](Stage mode, int begin, int end, int roll, int pre_state)
    {
        const bool track_branch = mode != cost_only;
        #pragma unroll 1
        for (int i = begin; i < end; ++i)
        {
            const int ri = i ^ roll;
                    half2 base = __half2half2(old[pred]);
                        half2 d = __hsub2(values[g][c][j], w);
                    if constexpr (K <= 4)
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
                    }
            __syncthreads();
        }
    };
"""

_SYNTHETIC_FRAC_OPT = """template <int KIN, int KOUT, int V, bool TRACE>
__device__ __forceinline__ uint32_t qt_frac_opt_transition(
    half2 x, const half* __restrict__ costs, half* __restrict__ next, const half2 (&values)[32])
{
            half2 old = __half2half2(costs[(b * edges + edge) >> KIN]);
                half2 d = __hsub2(values[(b * groups + g) * V + j], x);
            reinterpret_cast<uint32_t*>(next + edge)[j] = pair;
}
    for (int pass = 0; pass < 2; ++pass)
    {
        const int start = pass ? (int) shared[0] : 0;
        #pragma unroll 2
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
        }
    }
"""

_SYNTHETIC_KERNEL = """    auto argmin_cost = [&]()
    {
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
    };
"""

_SYNTHETIC_OPTIMIZED = """    auto argmin_cost = [&]()
    {
        return best >= 0x7c000000u ? 0 : (int)(((rank & 31) << 10) | v);
    };
"""


def _populate_headers(dst: Path) -> None:
    real_files = [
        "quantize_tiles_grouped.cuh",
        "quantize_tiles_frac_opt.cuh",
        "quantize_tiles_kernel.cuh",
        "quantize_tiles_optimized.cuh",
        "quantize_tiles_frac_kernel.cuh",
    ]
    copied = 0
    for fname in real_files:
        src = Path("/tmp") / fname
        if src.exists():
            shutil.copy2(src, dst / fname)
            copied += 1
    if copied == 0:
        (dst / "quantize_tiles_grouped.cuh").write_text(_SYNTHETIC_GROUPED, encoding="utf-8")
        (dst / "quantize_tiles_frac_opt.cuh").write_text(_SYNTHETIC_FRAC_OPT, encoding="utf-8")
        (dst / "quantize_tiles_kernel.cuh").write_text(_SYNTHETIC_KERNEL, encoding="utf-8")
        (dst / "quantize_tiles_optimized.cuh").write_text(_SYNTHETIC_OPTIMIZED, encoding="utf-8")
        (dst / "quantize_tiles_frac_kernel.cuh").write_text(_SYNTHETIC_KERNEL, encoding="utf-8")


def test_patch_exllamav3_cuda_applies_cleanly_and_is_idempotent(tmp_path: Path) -> None:
    _populate_headers(tmp_path)

    before = verify_cuda_patch(tmp_path)
    assert before and not any(before.values())

    res1 = patch_exllamav3_cuda(tmp_path)
    assert res1["quantize_tiles_grouped.cuh"] == "patched"
    assert res1["quantize_tiles_frac_opt.cuh"] == "patched"
    assert res1["quantize_tiles_kernel.cuh"] == "patched"
    assert res1["quantize_tiles_optimized.cuh"] == "patched"
    assert res1["quantize_tiles_frac_kernel.cuh"] == "patched"

    after = verify_cuda_patch(tmp_path)
    assert all(after.values())

    grouped_txt = (tmp_path / "quantize_tiles_grouped.cuh").read_text(encoding="utf-8")
    assert PATCH_MARKER in grouped_txt
    assert "__hsub(pl_old, pl_shift)" in grouped_txt

    kernel_txt = (tmp_path / "quantize_tiles_kernel.cuh").read_text(encoding="utf-8")
    assert "pl_edge >= edges ? (edges - 1) : pl_edge" in kernel_txt

    res2 = patch_exllamav3_cuda(tmp_path)
    assert all(v == "already_patched" for v in res2.values())
    assert (tmp_path / "quantize_tiles_grouped.cuh").read_text(encoding="utf-8") == grouped_txt


def test_patch_exllamav3_cuda_optional_2sided_weights(tmp_path: Path) -> None:
    _populate_headers(tmp_path)

    res = patch_exllamav3_cuda(tmp_path, use_2sided_weights=True)
    assert res["quantize_tiles_grouped.cuh"] == "patched"
    assert res["quantize_tiles_frac_opt.cuh"] == "patched"

    verified = verify_cuda_patch(tmp_path, require_2sided_weights=True)
    assert all(verified.values())

    grouped_txt = (tmp_path / "quantize_tiles_grouped.cuh").read_text(encoding="utf-8")
    assert CURVATURE_MARKER in grouped_txt


def test_patch_and_verify_raise_on_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        patch_exllamav3_cuda(tmp_path)
    with pytest.raises(FileNotFoundError):
        verify_cuda_patch(tmp_path)
