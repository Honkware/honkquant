"""Tests for deterministic stock exllamav3 v1.7.5 CUDA Viterbi FP16 min-cost shift patcher and Rollout@32."""

from __future__ import annotations

import shutil
from pathlib import Path

from honkquant.cuda_patch import patch_exl3_viterbi_min_shift
from honkquant.verify import score_unseen_rollout_agreement


def test_viterbi_cuda_patcher_applies_cleanly_and_is_idempotent(tmp_path: Path) -> None:
    grouped_src = Path("/tmp/quantize_tiles_grouped.cuh")
    frac_src = Path("/tmp/quantize_tiles_frac_opt.cuh")
    if grouped_src.exists() and frac_src.exists():
        shutil.copy2(grouped_src, tmp_path / "quantize_tiles_grouped.cuh")
        shutil.copy2(frac_src, tmp_path / "quantize_tiles_frac_opt.cuh")
    else:
        # Minimal synthetic fixture mirroring stock exllamav3 v1.7.5 anchors when /tmp cache is absent.
        (tmp_path / "quantize_tiles_grouped.cuh").write_text(
            "    enum Stage { cost_only, fixed_start, trace };\n"
            "    auto advance = [&](Stage mode, int begin, int end, int roll, int pre_state)\n"
            "    {\n"
            "        const bool track_branch = mode != cost_only;\n"
            "        #pragma unroll 1\n"
            "        for (int i = begin; i < end; ++i)\n"
            "        {\n"
            "            const int ri = i ^ roll;\n"
            "                    half2 base = __half2half2(old[pred]);\n"
            "                    if constexpr (K <= 4)\n"
            "                    {\n"
            "                        static_assert(lanes == 1 && 2 * V * groups * K <= 32);\n"
            "                        constexpr int mask = (1 << K) - 1;\n"
            "                        word |= ((lo[j] & mask) | ((hi[j] & mask) << K)) << (2 * (g * V + j) * K);\n"
            "                        if constexpr (K == 1) pending[g] = pair;\n"
            "                        else reinterpret_cast<uint32_t*>(next + out)[j] = pair;\n"
            "                    }\n"
            "                    else if (lane == j % lanes)\n"
            "                    {\n"
            "                        reinterpret_cast<uint32_t*>(next + out)[j] = pair;\n"
            "                        if (write_history)\n"
            "                            reinterpret_cast<uint16_t*>(history + ri * edges + out)[j] =\n"
            "                                (lo[j] & 255) | ((hi[j] & 255) << 8);\n"
            "                    }\n"
            "            __syncthreads();\n"
            "        }\n"
            "    };\n",
            encoding="utf-8",
        )

    res1 = patch_exl3_viterbi_min_shift(tmp_path)
    assert res1["quantize_tiles_grouped.cuh"] == "patched"
    patched_txt = (tmp_path / "quantize_tiles_grouped.cuh").read_text(encoding="utf-8")
    assert "HONKQUANT_FP16_MIN_SHIFT_V1" in patched_txt
    assert "__hsub(hq_old, hq_shift)" in patched_txt

    res2 = patch_exl3_viterbi_min_shift(tmp_path)
    assert res2["quantize_tiles_grouped.cuh"] == "already_patched"
    if "quantize_tiles_frac_opt.cuh" in res1:
        assert res1["quantize_tiles_frac_opt.cuh"] == "patched"
        assert res2["quantize_tiles_frac_opt.cuh"] == "already_patched"


def test_score_unseen_rollout_agreement_matches_horizon_and_loops() -> None:
    ref = [list(range(32)), list(range(100, 132))]
    # Prompt 0 matches all 32 tokens; Prompt 1 matches first 16 then diverges into a loop.
    loop_tail = [7, 8, 9, 10, 11, 12, 13, 14] * 3
    quant = [list(range(32)), list(range(100, 116)) + loop_tail]
    res = score_unseen_rollout_agreement(ref, quant, horizon=32)
    assert abs(res["rollout_exact_match"] - 0.5) < 1e-12
    assert abs(res["rollout_mean_prefix"] - 24.0) < 1e-12
    assert abs(res["rollout_token_agree"] - 48.0 / 64.0) < 1e-12
    assert abs(res["rollout_loop_rate"] - 0.5) < 1e-12
