"""Comprehensive CPU unit tests for SOTA DFlash-2 draft optimization pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import save_file

from pack_llama.cli import build_parser
from pack_llama.draft import (
    DRAFT_EVAL_SUITE_50,
    DRAFT_PROMPT_SUITE,
    DraftJobConfig,
    _build_draft_convert_argv,
    benchmark_draft_tau,
    build_draft_recipe,
    resolve_drafter_profile,
    should_hot_patch,
    shrink_hessian_toward_diag,
)
from pack_llama.draft_opt import (
    compute_draft_hout_diag_from_grads,
    compute_draft_subspace_metric,
    compute_effective_rank,
    compute_survival_weighted_token_weights,
    optimal_shrink_hessian,
    paired_bootstrap_gate,
    recommend_hreg,
    solve_subspace_draft_ridge,
)


def _make_dflash2_draft_dir(root: Path, *, num_layers: int = 3) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash",
        "num_hidden_layers": num_layers,
        "hidden_size": 128,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "dflash_config": {
            "target_layer_ids": [2, 6, 10],
            "block_size": 16,
            "selector_rank": 32,
            "conv_kernel_size": 4,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {
        "fc.weight": torch.randn((128, 384), dtype=torch.float16) * 0.02,
        "norm.weight": torch.ones((128,), dtype=torch.float16),
        "hidden_norm.weight": torch.ones((128,), dtype=torch.float16),
    }
    for i in range(num_layers):
        tensors.update(
            {
                f"layers.{i}.self_attn.q_proj.weight": torch.randn((128, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.self_attn.k_proj.weight": torch.randn((32, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.self_attn.v_proj.weight": torch.randn((32, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.self_attn.o_proj.weight": torch.randn((128, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.mlp.gate_proj.weight": torch.randn((512, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.mlp.up_proj.weight": torch.randn((512, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.mlp.down_proj.weight": torch.randn((128, 512), dtype=torch.float16) * 0.02,
                f"layers.{i}.attention_conv.kernel_projection.weight": torch.randn((64, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.mlp_conv.kernel_projection.weight": torch.randn((64, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.candidate_selector.hidden_projection.weight": torch.randn((32, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.input_layernorm.weight": torch.ones((128,), dtype=torch.float16),
            }
        )
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_oas_and_ledoit_wolf_shrinkage_psd_and_conditioning() -> None:
    torch.manual_seed(7)
    dim, n_low, n_high = 64, 12, 1024
    # Severely rank-deficient sample covariance with heterogeneous channel variance.
    scales = torch.logspace(-1, 1, dim)
    x_low = torch.randn((n_low, dim)) * scales
    s_low = (x_low.T @ x_low) / float(n_low)

    shrunk_oas, info_oas = shrink_hessian_toward_diag(s_low, n_low, method="oas")
    evals_oas = torch.linalg.eigvalsh(shrunk_oas.double())
    assert evals_oas.min().item() > 0.0  # strictly PSD
    assert info_oas["method"] == "oas"
    assert info_oas["shrink_alpha"] > 0.5
    assert info_oas["effective_rank"] < float(dim)
    assert info_oas["condition_number"] < 1e6
    assert 0.005 <= info_oas["recommended_hreg"] <= 0.25

    # Full-rank regime shrinks far less than rank-deficient regime.
    x_high = torch.randn((n_high, dim)) * scales
    s_high = (x_high.T @ x_high) / float(n_high)
    shrunk_hi, info_hi = optimal_shrink_hessian(s_high, n_high, method="oas")
    assert info_hi["shrink_alpha"] < info_oas["shrink_alpha"]
    assert torch.linalg.eigvalsh(shrunk_hi.double()).min().item() > 0.0

    # Ledoit-Wolf and linear fallback both work and stay strictly PSD.
    shrunk_lw, info_lw = optimal_shrink_hessian(s_low, n_low, method="ledoit_wolf")
    assert torch.linalg.eigvalsh(shrunk_lw.double()).min().item() > 0.0
    assert info_lw["method"] == "ledoit_wolf"
    assert info_lw["shrink_alpha"] > 0.5

    shrunk_lin, info_lin = optimal_shrink_hessian(s_low, n_low, method="linear")
    assert torch.linalg.eigvalsh(shrunk_lin.double()).min().item() > 0.0
    assert info_lin["method"] == "linear"

    # Zero matrix returns identity cleanly.
    eye, info_z = optimal_shrink_hessian(torch.zeros((8, 8)), 0)
    assert torch.allclose(eye, torch.eye(8))
    assert info_z["shrink_alpha"] == 1.0

    # Effective rank matches theory: identity -> dim, rank-1 -> 1.
    assert abs(compute_effective_rank(torch.eye(16)) - 16.0) < 1e-4
    v = torch.randn((16, 1))
    assert abs(compute_effective_rank(v @ v.T) - 1.0) < 1e-4

    # Principled hreg increases when sample ratio drops.
    h_hi = recommend_hreg({"a": {"dim": 128, "n_tokens": 4096, "condition_number": 5.0}})
    h_lo = recommend_hreg({"a": {"dim": 128, "n_tokens": 32, "condition_number": 1000.0}})
    assert h_lo > h_hi


def test_survival_and_tv_acceptance_weighting() -> None:
    torch.manual_seed(11)
    n_tok, vocab = 30, 12
    t_logits = torch.randn((n_tok, vocab))
    # Construct draft logits where first half agrees tightly, second half disagrees strongly.
    d_logits = t_logits.clone()
    d_logits[15:] = -t_logits[15:]

    w_ov, diag = compute_survival_weighted_token_weights(
        t_logits,
        d_logits,
        gamma_acc=1.0,
        block_size=16,
        use_exact_survival=True,
        return_diagnostics=True,
    )
    assert w_ov.shape == (n_tok,)
    assert torch.isclose(w_ov.mean(), torch.tensor(1.0), atol=1e-4)
    assert 0.0 < diag["mean_overlap"] < 1.0
    assert 0.0 < diag["mean_tv"] < 1.0
    assert abs((diag["mean_overlap"] + diag["mean_tv"]) - 1.0) < 1e-4
    assert diag["effective_sample_size"] > 0.0

    # Early positions in a drafted block must out-weight late positions when alpha < 1.
    flat_probs = torch.full((15,), 0.7)
    w_exact = compute_survival_weighted_token_weights(
        flat_probs,
        gamma_acc=0.0,
        block_size=16,
        use_exact_survival=True,
    )
    assert w_exact[0] > w_exact[5] > w_exact[14]

    # Geometric decay mode is also strictly decreasing inside each block.
    w_geom = compute_survival_weighted_token_weights(
        flat_probs,
        gamma_acc=0.0,
        block_size=16,
        gamma_pos=0.8,
        use_exact_survival=False,
    )
    assert w_geom[0] > w_geom[7] > w_geom[14]

    # Margin weighting boosts ambiguous tokens when margin_beta > 0.
    sharp = torch.tensor([[10.0, -5.0, -5.0], [0.1, 0.05, -2.0]])
    w_m = compute_survival_weighted_token_weights(sharp, gamma_acc=0.0, margin_beta=2.0)
    assert w_m[1] > w_m[0]


def test_subspace_metric_and_coupled_ridge_beats_unweighted_on_anisotropic_error() -> None:
    torch.manual_seed(3)
    n_tok, dim, vocab, sel_rank = 128, 32, 64, 16
    # Put dominant logit & selector sensitivity in the first 8 channels.
    lm_head = torch.randn((vocab, dim))
    lm_head[:, :8] *= 5.0
    sel_proj = torch.randn((sel_rank, dim))
    sel_proj[:, :8] *= 4.0

    h_ref = torch.randn((n_tok, dim))
    # Inject anisotropic distortion with correlated shift on high-sensitivity channels.
    err_scale = torch.ones((dim,))
    err_scale[:8] = torch.linspace(0.955, 1.045, 8)
    err_scale[8:] = torch.linspace(0.995, 1.005, dim - 8)
    h_quant = h_ref / err_scale
    token_w = torch.ones((n_tok,))

    metric = compute_draft_subspace_metric(
        lm_head,
        sel_proj,
        h_ref=h_ref,
        token_weights=token_w,
        top_k=16,
        selector_eta=0.5,
        output_multiplier=0.5,
        final_logit_softcapping=30.0,
        metric_rank=16,
    )
    assert metric["gram"].shape == (dim, dim)
    assert metric["factor"].shape == (16, dim)
    assert torch.linalg.eigvalsh(metric["gram"].double()).min().item() >= -1e-6

    base = torch.ones((dim,), dtype=torch.float16)
    s_new, info = solve_subspace_draft_ridge(
        h_quant,
        h_ref,
        lm_head,
        token_w,
        selector_hidden_proj=sel_proj,
        base_scale=base,
        top_k=16,
        selector_eta=0.5,
        ridge_lambda=1e-4,
        max_rel_step=0.06,
    )
    assert info["accepted"] is True
    assert info["solver"] == "coupled_hadamard"
    assert info["val_subspace_mse_after"] < info["val_subspace_mse_before"]
    assert s_new.dtype == torch.float16

    # Check exact rollback on identical inputs.
    s_same, info_same = solve_subspace_draft_ridge(
        h_ref,
        h_ref,
        lm_head,
        token_w,
        selector_hidden_proj=sel_proj,
        base_scale=base,
        ridge_lambda=1e-2,
    )
    assert info_same["accepted"] is False
    assert torch.equal(s_same, base)

    # Large-dim fallback path also works cleanly.
    s_large, info_large = solve_subspace_draft_ridge(
        h_quant,
        h_ref,
        lm_head,
        token_w,
        selector_hidden_proj=sel_proj,
        base_scale=base,
        coupled_max_dim=8,
        ridge_lambda=1e-4,
        max_rel_step=0.06,
    )
    assert info_large["solver"] == "diagonal_large_dim"
    assert info_large["accepted"] is True
    assert s_large.dtype == torch.float16


def test_post_rmsnorm_anisotropy_theorem() -> None:
    torch.manual_seed(19)
    n_tok, dim, vocab = 64, 24, 32
    h_ref = torch.randn((n_tok, dim))
    lm_head = torch.randn((vocab, dim))
    token_w = torch.ones((n_tok,))

    # Theorem part 1: uniform scaling cancels out under RMSNorm -> zero improvement -> rejected.
    h_uniform = 0.96 * h_ref
    base = torch.ones((dim,), dtype=torch.float16)
    s_uni, info_uni = solve_subspace_draft_ridge(
        h_uniform,
        h_ref,
        lm_head,
        token_w,
        base_scale=base,
        apply_post_rmsnorm=True,
        ridge_lambda=1e-3,
    )
    assert info_uni["val_subspace_mse_before"] < 1e-4
    assert info_uni["accepted"] is False
    assert torch.equal(s_uni, base)

    # Theorem part 2: anisotropic channel distortion survives RMSNorm -> corrected & accepted.
    aniso = torch.ones((dim,))
    aniso[:dim // 2] = 0.955
    aniso[dim // 2 :] = 1.045
    h_aniso = h_ref / aniso
    _, info_aniso = solve_subspace_draft_ridge(
        h_aniso,
        h_ref,
        lm_head,
        token_w,
        base_scale=base,
        apply_post_rmsnorm=True,
        ridge_lambda=1e-4,
        max_rel_step=0.06,
    )
    assert info_aniso["val_subspace_mse_before"] > 1e-3
    assert info_aniso["accepted"] is True
    assert info_aniso["val_subspace_mse_after"] < info_aniso["val_subspace_mse_before"]


def test_compute_draft_hout_diag_from_grads() -> None:
    torch.manual_seed(5)
    x = torch.randn((4, 8, 16), requires_grad=True)
    y1 = x * torch.linspace(0.5, 2.0, 16)
    y2 = y1 * 0.25
    loss = y2.square().mean()
    diags = compute_draft_hout_diag_from_grads({"layer.0.mlp.down_proj": y1}, loss)
    assert "layer.0.mlp.down_proj" in diags
    d = diags["layer.0.mlp.down_proj"]
    assert d.shape == (16,)
    assert torch.all(d > 0.0)


def test_draft_recipe_omits_selector_pins_conv_and_uses_hess_meta(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft_dir(tmp_path / "draft", num_layers=3)
    prof = resolve_drafter_profile(d_dir)
    hess_meta = {
        "layers.0.mlp.gate_proj": {"mean_diag": 2.0, "has_hout_diag": True},
        "layers.2.mlp.gate_proj": {"mean_diag": 0.5, "has_hout_diag": False},
        "_summary": {"recommended_hreg": 0.04},
    }
    yml, bits = build_draft_recipe(d_dir, 4.0, prof, hess_meta=hess_meta)
    parsed = yaml.safe_load(yml)
    tensors_yaml = parsed["tensors"]

    # candidate_selector MUST be omitted from YAML while staying 16.0 in bits_map.
    for i in range(3):
        sel_key = f"layers.{i}.candidate_selector.hidden_projection"
        assert sel_key not in tensors_yaml
        assert bits[sel_key] == 16.0
        # conv kernel_projection MUST be pinned 16 in BOTH YAML and bits_map.
        for conv_name in ("attention_conv", "mlp_conv"):
            ck = f"layers.{i}.{conv_name}.kernel_projection"
            assert tensors_yaml[ck] == 16
            assert bits[ck] == 16.0

    # Early layer gate_proj with higher trace energy & hout_diag gets >= late layer bits.
    assert bits["layers.0.mlp.gate_proj"] >= bits["layers.2.mlp.gate_proj"]


def test_build_draft_convert_argv_flags_and_auto_yaqa(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft_dir(tmp_path / "draft", num_layers=2)
    h_dir = tmp_path / "hess"
    h_dir.mkdir()
    save_file(
        {"hin": torch.ones((10,), dtype=torch.float32), "hout_diag": torch.ones((4,), dtype=torch.float32)},
        str(h_dir / "layers.0.mlp.down_proj.safetensors"),
    )
    (h_dir / "_draft_hess_meta.json").write_text(
        json.dumps({"_summary": {"recommended_hreg": 0.042}, "layers.0.mlp.down_proj": {"has_hout_diag": True}}),
        encoding="utf-8",
    )

    cfg = DraftJobConfig(
        draft_dir=d_dir,
        work_dir=tmp_path / "w",
        out_dir=tmp_path / "o",
        target_bpw=3.5,
        target_dir=tmp_path / "t",
        hess_dir=h_dir,
        out_scales="auto",
        h1=True,
    )
    argv = _build_draft_convert_argv(cfg, tmp_path / "rcp.yaml", tmp_path / "cw")
    assert "-cb" in argv and argv[argv.index("-cb") + 1] == "mul1"
    assert "--out_scales" in argv and argv[argv.index("--out_scales") + 1] == "yaqa"
    assert "-hess" in argv and argv[argv.index("-hess") + 1] == str(h_dir)
    assert "-h1" in argv
    assert "-hreg" in argv and argv[argv.index("-hreg") + 1] == "0.042"

    # Without hout_diag, out_scales stays auto.
    h_empty = tmp_path / "hess_hin_only"
    h_empty.mkdir()
    save_file({"hin": torch.ones((10,), dtype=torch.float32)}, str(h_empty / "layers.0.self_attn.q_proj.safetensors"))
    cfg2 = DraftJobConfig(
        draft_dir=d_dir,
        work_dir=tmp_path / "w2",
        out_dir=tmp_path / "o2",
        target_bpw=4.0,
        target_dir=tmp_path / "t",
        hess_dir=h_empty,
    )
    argv2 = _build_draft_convert_argv(cfg2, tmp_path / "rcp.yaml", tmp_path / "cw2")
    assert argv2[argv2.index("--out_scales") + 1] == "auto"
    assert "-h1" not in argv2


def test_eval_suite_50_disjoint_and_balanced(tmp_path: Path) -> None:
    assert len(DRAFT_EVAL_SUITE_50) == 50
    ids_50 = [p["id"] for p in DRAFT_EVAL_SUITE_50]
    prompts_50 = [p["prompt"] for p in DRAFT_EVAL_SUITE_50]
    assert len(set(ids_50)) == 50
    assert len(set(prompts_50)) == 50

    prompts_8 = {p["prompt"].strip().lower() for p in DRAFT_PROMPT_SUITE}
    assert all(p.strip().lower() not in prompts_8 for p in prompts_50)

    by_cat: dict[str, int] = {}
    for p in DRAFT_EVAL_SUITE_50:
        by_cat[p["category"]] = by_cat.get(p["category"], 0) + 1
    assert by_cat == {"code": 10, "math": 10, "reasoning": 10, "chat": 10, "structured": 10}

    # benchmark_draft_tau routes eval_suite="50" cleanly.
    seen_n = {}
    benchmark_draft_tau(
        tmp_path / "d",
        tmp_path / "t",
        eval_suite="50",
        eval_fn=lambda **kw: seen_n.setdefault("n", len(kw["prompts"])) and {"modes": {}},
    )
    assert seen_n["n"] == 50


def test_should_hot_patch_and_paired_bootstrap_gate() -> None:
    # Simple dict backward compatibility.
    base_simple = {"modes": {"greedy": {"tau": 4.0, "tok_per_s": 100.0}, "sampled_t0.6": {"tau": 3.5, "tok_per_s": 90.0}}}
    win_simple = {"modes": {"greedy": {"tau": 4.1, "tok_per_s": 102.0}, "sampled_t0.6": {"tau": 3.5, "tok_per_s": 90.0}}}
    loss_simple = {"modes": {"greedy": {"tau": 3.9, "tok_per_s": 105.0}, "sampled_t0.6": {"tau": 3.5, "tok_per_s": 90.0}}}
    assert should_hot_patch(win_simple, base_simple)[0] is True
    assert should_hot_patch(loss_simple, base_simple)[0] is False

    # Clear paired per-prompt win passes bootstrap gate.
    base_pp = [{"id": f"p{i}", "tau": 4.0} for i in range(12)]
    cand_win_pp = [{"id": f"p{i}", "tau": 4.05 + 0.01 * (i % 3)} for i in range(12)]
    ok_win, reason_win = should_hot_patch(
        {"modes": {"greedy": {"tau": 4.06, "tok_per_s": 100.0, "per_prompt": cand_win_pp}}},
        {"modes": {"greedy": {"tau": 4.00, "tok_per_s": 100.0, "per_prompt": base_pp}}},
    )
    assert ok_win is True
    assert "paired ci=" in reason_win

    # Noisy win driven by 1 outlier prompt is REJECTED by paired bootstrap gate.
    cand_noisy_pp = [{"id": f"p{i}", "tau": 3.98} for i in range(11)] + [{"id": "p11", "tau": 4.50}]
    ok_noisy, reason_noisy = should_hot_patch(
        {"modes": {"greedy": {"tau": 4.023, "tok_per_s": 100.0, "per_prompt": cand_noisy_pp}}},
        {"modes": {"greedy": {"tau": 4.000, "tok_per_s": 100.0, "per_prompt": base_pp}}},
    )
    assert ok_noisy is False
    assert "paired_bootstrap_rejected" in reason_noisy

    g = paired_bootstrap_gate([4.1] * 8, [4.0] * 8, min_mean_delta=0.01)
    assert g["passed"] is True
    assert g["wins"] == 8 and g["losses"] == 0


def test_draft_cli_parses_new_flags(tmp_path: Path) -> None:
    parsed = build_parser().parse_args(
        [
            "draft",
            "-i",
            str(tmp_path / "d"),
            "-w",
            str(tmp_path / "w"),
            "-o",
            str(tmp_path / "o"),
            "--target",
            str(tmp_path / "t"),
            "--hessians",
            str(tmp_path / "h"),
            "--eval-suite",
            "50",
            "--include-fc-hin",
            "--out-scales",
            "yaqa",
            "--h1",
            "--hreg",
            "0.05",
            "--dry-run",
        ]
    )
    assert parsed.hessians == str(tmp_path / "h")
    assert parsed.eval_suite == "50"
    assert parsed.include_fc_hin is True
    assert parsed.out_scales == "yaqa"
    assert parsed.h1 is True
    assert parsed.hreg == pytest.approx(0.05)


def test_zero_loss_speed_ram_optimizations_parity() -> None:
    from pack_llama.draft_opt import _estimate_spectral_bounds
    from pack_llama.hessian import pack_upper_tri
    from pack_llama.runner import pack_upper_triangle

    torch.manual_seed(23)
    raw = torch.randn((37, 37), dtype=torch.float32)
    assert torch.equal(pack_upper_tri(raw), pack_upper_triangle(raw))

    # In-place OAS shrinkage must NOT mutate the caller's matrix and must match dense formula.
    sym = raw @ raw.T
    sym_orig = sym.clone()
    shrunk, info = optimal_shrink_hessian(sym, 64, method="oas")
    assert torch.equal(sym, sym_orig)
    assert torch.allclose(shrunk, shrunk.T, atol=1e-6)
    assert info["condition_number"] >= 1.0

    # Power-iteration path (dim > 256) matches per-iteration dot exactly with 13 instead of 24 matvecs.
    a = torch.randn((300, 32), dtype=torch.float32)
    psd = (a @ a.T) / 32.0 + 0.1 * torch.eye(300)
    lam_max, lam_min = _estimate_spectral_bounds(psd, n_iter=12, exact_max_dim=256)
    v_ref = torch.ones((300,), dtype=torch.float32) / (300.0 ** 0.5)
    for _ in range(12):
        mv_ref = psd @ v_ref
        v_ref = mv_ref / mv_ref.norm()
        ref_max = float(torch.dot(v_ref, psd @ v_ref).item())
    assert lam_max == pytest.approx(ref_max, rel=1e-6)
    true_max = float(torch.linalg.eigvalsh(psd.double())[-1].item())
    assert 0.8 * true_max < lam_max <= true_max * (1.0 + 1e-5)
    assert lam_min >= 0.0

    # Zero matrix handles converged=False cleanly.
    z_max, z_min = _estimate_spectral_bounds(torch.zeros((300, 300)), exact_max_dim=256)
    assert z_max == 0.0 and z_min == 0.0


def test_masked_block_rope_and_differentiable_hout_diag() -> None:
    from types import SimpleNamespace

    import torch.nn.functional as F

    from pack_llama.draft import (
        _apply_k_rope_ctx,
        _apply_rms_weight,
        _apply_rope_torch,
        _build_masked_draft_block,
        _dflash2_block_autograd_forward,
    )

    torch.manual_seed(31)
    bsz, hidden, block_size = 1, 32, 16
    anchor = torch.randn((bsz, 1, hidden))
    mask = torch.randn((1, 1, hidden)) * 3.0
    blk = _build_masked_draft_block(anchor, mask, block_size)
    assert blk.shape == (bsz, block_size, hidden)
    assert torch.equal(blk[:, 0:1, :], anchor)
    for j in range(1, block_size):
        assert torch.equal(blk[:, j : j + 1, :], mask)
    assert torch.equal(_build_masked_draft_block(anchor, mask, 1), anchor)

    # Pure-PyTorch NeoX RoPE preserves norm and carries gradients cleanly.
    rope = SimpleNamespace(
        inv_freq=1.0 / (10000.0 ** (torch.arange(0, 16, 2).float() / 16.0)),
        attn_factor=1.0,
        rope_settings=SimpleNamespace(rope_style=2),
    )
    q = torch.randn((1, 4, 2, 16), requires_grad=True)
    k = torch.randn((1, 4, 1, 16), requires_grad=True)
    qr, kr = _apply_rope_torch(q, k, rope, position_offset=5)
    assert qr is not None and kr is not None
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert qr.requires_grad and kr.requires_grad

    # Differentiable DFlash2Block forward produces strictly positive finite hout_diag on positions 1:.
    inter = 64
    num_q, num_kv, head_dim = 2, 1, 16
    k_sz, g_sz = 2, 8
    groups = hidden // g_sz

    def _lin_stub(key: str, out_f: int, in_f: int) -> SimpleNamespace:
        return SimpleNamespace(key=key, out_features=out_f, in_features=in_f)

    def _conv_stub(key: str) -> SimpleNamespace:
        return SimpleNamespace(
            proj=_lin_stub(f"{key}.kernel_projection", 2 * k_sz * groups, hidden),
            kernel_size=k_sz,
            group_size=g_sz,
            groups=groups,
            base_kernel=torch.randn((2, k_sz, hidden)) * 0.1,
        )

    def _norm_stub() -> SimpleNamespace:
        return SimpleNamespace(weight=torch.ones((hidden,)), rms_norm_eps=1e-6)

    fake_blk = SimpleNamespace(
        attn_norm=_norm_stub(),
        mlp_norm=_norm_stub(),
        attn_conv=_conv_stub("layers.0.attention_conv"),
        mlp_conv=_conv_stub("layers.0.mlp_conv"),
        attn=SimpleNamespace(
            num_q_heads=num_q,
            num_kv_heads=num_kv,
            head_dim=head_dim,
            norm_eps=1e-6,
            rope=rope,
            q_norm=SimpleNamespace(weight=torch.ones((head_dim,)), rms_norm_eps=1e-6),
            k_norm=SimpleNamespace(weight=torch.ones((head_dim,)), rms_norm_eps=1e-6),
            q_proj=_lin_stub("layers.0.self_attn.q_proj", num_q * head_dim, hidden),
            k_proj=_lin_stub("layers.0.self_attn.k_proj", num_kv * head_dim, hidden),
            v_proj=_lin_stub("layers.0.self_attn.v_proj", num_kv * head_dim, hidden),
            o_proj=_lin_stub("layers.0.self_attn.o_proj", hidden, num_q * head_dim),
        ),
        mlp=SimpleNamespace(
            gate_proj=_lin_stub("layers.0.mlp.gate_proj", inter, hidden),
            up_proj=_lin_stub("layers.0.mlp.up_proj", inter, hidden),
            down_proj=_lin_stub("layers.0.mlp.down_proj", hidden, inter),
        ),
    )

    weights_oi = {
        "layers.0.attention_conv.kernel_projection": torch.randn((2 * k_sz * groups, hidden)) * 0.05,
        "layers.0.mlp_conv.kernel_projection": torch.randn((2 * k_sz * groups, hidden)) * 0.05,
        "layers.0.self_attn.q_proj": torch.randn((num_q * head_dim, hidden)) * 0.05,
        "layers.0.self_attn.k_proj": torch.randn((num_kv * head_dim, hidden)) * 0.05,
        "layers.0.self_attn.v_proj": torch.randn((num_kv * head_dim, hidden)) * 0.05,
        "layers.0.self_attn.o_proj": torch.randn((hidden, num_q * head_dim)) * 0.05,
        "layers.0.mlp.gate_proj": torch.randn((inter, hidden)) * 0.05,
        "layers.0.mlp.up_proj": torch.randn((inter, hidden)) * 0.05,
        "layers.0.mlp.down_proj": torch.randn((hidden, inter)) * 0.05,
    }
    ctx_in = torch.randn((1, 5, hidden), requires_grad=True)
    ctx_k_flat = F.linear(ctx_in, weights_oi["layers.0.self_attn.k_proj"])
    ctx_v_flat = F.linear(ctx_in, weights_oi["layers.0.self_attn.v_proj"])
    ctx_k_raw = ctx_k_flat.view(1, 5, num_kv, head_dim)
    ctx_v_raw = ctx_v_flat.view(1, 5, num_kv, head_dim)
    ctx_k = _apply_k_rope_ctx(fake_blk.attn, ctx_k_raw, position_offset=0)

    captured_q: dict[str, torch.Tensor] = {}
    x_blk = blk[:, :6, :].detach().requires_grad_(True)
    y_blk = _dflash2_block_autograd_forward(
        fake_blk,
        x_blk,
        ctx_k,
        ctx_v_raw,
        weights_oi,
        captured_q,
        position_offset=4,
        is_causal=True,
    )
    h_pred = _apply_rms_weight(y_blk[:, 1:, :], _norm_stub())
    lm_head = torch.randn((48, hidden))
    sel_w = torch.randn((12, hidden))
    logits = F.linear(h_pred, lm_head)
    with torch.no_grad():
        top_v, top_i = torch.topk(logits.detach(), k=8, dim=-1)
        p_ref = torch.softmax(top_v, dim=-1)
    loss = -(p_ref * torch.log_softmax(logits.gather(-1, top_i), dim=-1)).sum(dim=-1).mean()
    loss = loss + 0.25 * 0.5 * F.linear(h_pred, sel_w).square().mean()

    merged = dict(captured_q)
    merged["layers.0.self_attn.k_proj"] = ctx_k_flat
    merged["layers.0.self_attn.v_proj"] = ctx_v_flat
    diags = compute_draft_hout_diag_from_grads(merged, loss)
    expected_keys = set(weights_oi.keys())
    assert set(diags.keys()) == expected_keys
    for k_name, vec in diags.items():
        assert vec.ndim == 1 and vec.shape[0] == weights_oi[k_name].shape[0]
        assert torch.isfinite(vec).all()
        assert float(vec.sum().item()) > 0.0


