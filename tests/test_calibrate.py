"""Tests for Tier 0 calibrate.py (Synergy X4 Zero-Gen builder, SC-DOpt-Cover, multiscale cal, dual-tau, sign masks)."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from pack_llama.calibrate import (
    DEFAULT_MULTI_DOMAIN_PROMPTS,
    CandidateRow,
    _submodular_score,
    build_default_calibration_tokens,
    pack_dual_tau_teacher,
    pack_sign_masks,
    select_dopt_cover,
    unpack_sign_masks,
    write_multiscale_cal,
)


class _TemplateTokenizer:
    eos_token_id = 2
    chat_template = "dummy"

    def __init__(self) -> None:
        self.template_calls = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        assert not add_generation_prompt
        self.template_calls += 1
        return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [100 + (ord(ch) % 900) for ch in text]


class _PlainTokenizer:
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [50 + (ord(ch) % 200) for ch in text]


def _brute_force_best_score(
    candidates: list[CandidateRow], k: int, lam: float, beta: float, gamma: float
) -> float:
    all_peaks = np.stack([c.outlier_peaks for c in candidates], axis=0)
    w = np.max(all_peaks, axis=0)
    w = w / np.sum(w)
    thresh = np.maximum(np.percentile(all_peaks, 90, axis=0), 1e-8)
    r = candidates[0].cov_sketch.shape[0]
    best = -1e18
    for comb in combinations(range(len(candidates)), k):
        cov = lam * np.eye(r) + sum(candidates[i].cov_sketch for i in comb)
        pk = np.max([candidates[i].outlier_peaks for i in comb], axis=0)
        ex = sum(candidates[i].expert_counts for i in comb)
        sc = _submodular_score(cov, pk, ex, w, thresh, beta, gamma)
        if sc > best:
            best = sc
    return best


def test_default_multi_domain_prompts_coverage() -> None:
    joined = "\n".join(
        msg["content"] for conv in DEFAULT_MULTI_DOMAIN_PROMPTS for msg in conv
    )
    assert "<think>" in joined and "</think>" in joined
    assert "```python" in joined
    assert "```cpp" in joined
    assert "```rust" in joined
    assert "```json" in joined and "tool_calls" in joined
    assert len(DEFAULT_MULTI_DOMAIN_PROMPTS) >= 6


def test_build_default_calibration_tokens_80_20_and_3x_supp() -> None:
    tok = _TemplateTokenizer()
    stock = torch.arange(1, 1 + 10 * 64, dtype=torch.int32).view(10, 64)

    base_ids, supp_ids = build_default_calibration_tokens(tok, stock)
    assert tok.template_calls == len(DEFAULT_MULTI_DOMAIN_PROMPTS)
    assert base_ids.shape == (10, 64)
    assert supp_ids.shape == (30, 64)
    assert base_ids.dtype == torch.int32
    assert supp_ids.dtype == torch.int32

    # First 8 rows (80%) must match stock_wiki_ids exactly; last 2 rows (20%) come from multi-domain.
    assert torch.equal(base_ids[:8], stock[:8])
    assert not torch.equal(base_ids[8:], stock[8:])


def test_build_default_calibration_tokens_plain_tokenizer_fallback() -> None:
    tok: Any = _PlainTokenizer()
    stock = torch.ones((5, 32), dtype=torch.int64)
    base_ids, supp_ids = build_default_calibration_tokens(
        tok,
        stock,
        multi_domain_prompts=["Explain matrix multiplication.", "Write a Rust parser."],
        mix_ratio=0.40,
        supp_pool_mult=2,
    )
    assert base_ids.shape == (5, 32)
    assert supp_ids.shape == (10, 32)
    assert torch.equal(base_ids[:3], stock[:3])
    assert not torch.equal(base_ids[3:], stock[3:])


def test_select_dopt_cover_meets_submodular_guarantee_against_brute_force_oracle() -> None:
    rng = np.random.default_rng(7)
    candidates: list[CandidateRow] = []
    for i in range(12):
        v = rng.normal(size=(4, 4))
        cov = (v.T @ v) / 4.0
        peaks = rng.exponential(scale=1.0, size=(6,)) ** 2
        exp = rng.poisson(lam=1.5, size=(4,)).astype(np.float64)
        candidates.append(
            CandidateRow(
                row_id=i, tokens=(1, 2, 3), cov_sketch=cov, outlier_peaks=peaks, expert_counts=exp
            )
        )

    picked = select_dopt_cover(candidates, k=4, lam=0.05, beta=0.5, gamma=0.25)
    assert len(picked) == 4 and len(set(picked)) == 4

    all_peaks = np.stack([c.outlier_peaks for c in candidates], axis=0)
    w = np.max(all_peaks, axis=0)
    w = w / np.sum(w)
    thresh = np.maximum(np.percentile(all_peaks, 90, axis=0), 1e-8)
    cov_p = 0.05 * np.eye(4) + sum(candidates[i].cov_sketch for i in picked)
    pk_p = np.max([candidates[i].outlier_peaks for i in picked], axis=0)
    ex_p = sum(candidates[i].expert_counts for i in picked)
    greedy_score = _submodular_score(cov_p, pk_p, ex_p, w, thresh, 0.5, 0.25)
    opt_score = _brute_force_best_score(candidates, k=4, lam=0.05, beta=0.5, gamma=0.25)
    base_score = _submodular_score(
        0.05 * np.eye(4), np.zeros(6), np.zeros(4), w, thresh, 0.5, 0.25
    )
    # Nemhauser-Wolsey (1 - 1/e) ~= 0.6321 guarantee on marginal gain over empty set.
    assert (greedy_score - base_score) >= 0.63 * (opt_score - base_score)


def test_multiscale_cal_and_dual_tau_and_sign_mask_roundtrip(tmp_path: Path) -> None:
    cal_path = write_multiscale_cal(tmp_path / "cal.safetensors", [[1, 2, 3], [4, 5, 6, 7, 8]])
    cal = load_file(str(cal_path))
    assert list(cal["input_ids"].shape) == [2, 5]
    assert cal["lengths"].tolist() == [3, 5]

    torch.manual_seed(0)
    logits = torch.randn((4, 8, 256), dtype=torch.float32) * 2.0
    packed = pack_dual_tau_teacher(logits, top_k=32, tau_hi=1.5)
    assert packed["topk_ids"].dtype == torch.int32
    total_mass = torch.exp(packed["topk_logprobs_t1"].float()).sum(dim=-1) + torch.exp(
        packed["tail_logprob_t1"].float()
    )
    assert torch.allclose(total_mass, torch.ones_like(total_mass), atol=2e-3)

    signs = {"layer0.su": torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0])}
    spath = pack_sign_masks(signs, tmp_path / "signs.safetensors")
    restored = unpack_sign_masks(spath)
    assert torch.equal(restored["layer0.su"], signs["layer0.su"])
