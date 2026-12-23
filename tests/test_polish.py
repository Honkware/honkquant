"""Reference-oracle tests for Stage 5 polish.py (Synergy X3) and Stage 6 verify.py additions."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from pack_llama.polish import (
    DiagonalFisherTrustRegion,
    EXL3BilateralAutograd,
    EXL3SvhAutograd,
    _fwht_128,
    apply_roco_projection,
    chunked_skewed_fkl,
    evaluate_polish_rollback,
    exl3_bilateral_linear,
    exl3_svh_linear,
    should_run_polish,
    validate_reconstruct_slice_args,
)
from pack_llama.verify import (
    check_super_weight_preservation,
    compute_divergence_64,
    compute_tempquant_table,
    detect_reasoning_loop,
    fit_global_tempquant,
)


def test_should_run_polish_auto_gate_and_hard_disable() -> None:
    assert should_run_polish(1.5) is True
    assert should_run_polish(2.5) is True
    assert should_run_polish(3.0) is True
    assert should_run_polish(3.25) is False
    assert should_run_polish(3.5) is False
    assert should_run_polish(4.0) is False
    assert should_run_polish(6.0) is False

    # 3.0 < bpw < 4.0 with force=True emits a warning and allows opt-in.
    with warnings.catch_warnings(record=True) as w_mid:
        warnings.simplefilter("always")
        assert should_run_polish(3.5, force=True) is True
        assert len(w_mid) == 1

    # bpw >= 4.0 is hard-disabled even with force=True.
    with warnings.catch_warnings(record=True) as w_hi:
        warnings.simplefilter("always")
        assert should_run_polish(4.0, force=True) is False
        assert should_run_polish(5.0, force=True) is False
        assert len(w_hi) == 2


def test_exl3_svh_autograd_matches_explicit_oracle_and_enforces_reconstruct_checks() -> None:
    torch.manual_seed(42)
    k_dim, n_dim = 128, 256
    x = torch.randn((6, k_dim), dtype=torch.float32, requires_grad=True)
    # Exact FP16-representable scales so STE FP16 matches continuous oracle to machine precision.
    suh = (torch.rand((k_dim,)) * 0.5 + 0.75).half().float().requires_grad_(True)
    svh = (torch.rand((n_dim,)) * 0.5 + 0.75).half().float().requires_grad_(True)
    w_rot = torch.randn((k_dim, n_dim), dtype=torch.float32) * 0.2
    bias = torch.zeros((n_dim,), dtype=torch.float32, requires_grad=True)

    # Use slice_cols=128 to exercise multi-slice reconstruction + Python-side svh slicing.
    y = exl3_svh_linear(x, svh, suh, w_rot, bias, slice_cols=128)
    loss = (y.pow(2).sum()) * 0.5
    loss.backward()

    assert suh.grad is None  # suh is strictly frozen in Synergy X3 polish
    dx_got = x.grad.clone()
    dsvh_got = svh.grad.clone()
    dbias_got = bias.grad.clone()

    x_ref = x.detach().clone().requires_grad_(True)
    svh_ref = svh.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    y_ref = _fwht_128(_fwht_128(x_ref * suh.detach()) @ w_rot) * svh_ref + bias_ref
    ((y_ref.pow(2).sum()) * 0.5).backward()

    assert float((y.detach() - y_ref.detach()).abs().max().item()) < 1e-4
    assert float((dx_got - x_ref.grad).abs().max().item()) < 1e-4
    assert float((dsvh_got - svh_ref.grad).abs().max().item()) < 1e-4
    assert float((dbias_got - bias_ref.grad).abs().max().item()) < 1e-4

    # Non-128-aligned slice_cols or dimensions must be rejected.
    with pytest.raises(ValueError):
        EXL3SvhAutograd.apply(x.detach(), svh.detach(), suh.detach(), w_rot, None, 64, 0, None)
    with pytest.raises(ValueError):
        validate_reconstruct_slice_args(
            torch.empty((128, 128), dtype=torch.float32),
            w_rot,
            suh.detach().half(),
            svh.detach()[:128].half(),
            0,
            128,
            k_dim=128,
            n_dim=256,
        )


def test_chunked_skewed_fkl_matches_full_vocab_autograd_exact() -> None:
    torch.manual_seed(43)
    n_tok, d_model, vocab = 10, 32, 137  # non-multiple of chunk_size to test tail chunk
    h_s = torch.randn((n_tok, d_model), dtype=torch.float32, requires_grad=True)
    h_t = torch.randn((n_tok, d_model), dtype=torch.float32)
    w_vd = torch.randn((vocab, d_model), dtype=torch.float32) * 0.3

    for alpha in (0.0, 0.1, 0.25):
        for temp in (1.0, 1.5):
            h_c = h_s.detach().clone().requires_grad_(True)
            loss_c = chunked_skewed_fkl(h_c, h_t, w_vd, alpha=alpha, temperature=temp, chunk_size=19)
            (grad_c,) = torch.autograd.grad(loss_c, h_c)

            h_ref = h_s.detach().clone().requires_grad_(True)
            ls = (h_ref @ w_vd.T) / temp
            lt = (h_t @ w_vd.T) / temp
            p = F.softmax(lt, dim=-1)
            lp = F.log_softmax(lt, dim=-1)
            q = F.softmax(ls, dim=-1)
            lq = F.log_softmax(ls, dim=-1)
            if alpha > 0.0:
                mix = (alpha * p + (1.0 - alpha) * q).clamp(min=1e-12)
                loss_ref = (p * (lp - torch.log(mix))).sum(dim=-1).mean()
            else:
                loss_ref = (p * (lp - lq)).sum(dim=-1).mean()
            (grad_ref,) = torch.autograd.grad(loss_ref, h_ref)

            assert abs(float(loss_c.item()) - float(loss_ref.item())) < 1e-5
            assert float((grad_c - grad_ref).abs().max().item()) < 1e-5

    # Also verify [D, V] orientation auto-detection matches [V, D].
    h_dv = h_s.detach().clone().requires_grad_(True)
    loss_vd = chunked_skewed_fkl(h_s.detach(), h_t, w_vd, alpha=0.1, chunk_size=19)
    loss_dv = chunked_skewed_fkl(h_dv, h_t, w_vd.T.contiguous(), alpha=0.1, chunk_size=19)
    assert abs(float(loss_vd.item()) - float(loss_dv.item())) < 1e-6


def test_diagonal_fisher_tr_roco_projection_and_rollback_gate() -> None:
    torch.manual_seed(44)
    # 1. RoCo projection annihilates router Jacobian component to machine precision.
    j_router = torch.randn((8, 64), dtype=torch.float32)
    g_raw = torch.randn((64,), dtype=torch.float32)
    g_proj = apply_roco_projection(g_raw, j_router)
    assert float((j_router @ g_proj).abs().max().item()) < 1e-5
    assert float(torch.linalg.norm(g_proj).item()) > 0.1

    # 2. DiagonalFisherTrustRegion reduces KL, enforces trust radius, and stores exact FP16 values.
    x = torch.randn((16, 16))
    w = torch.randn((16, 32)) * 0.4
    target_logits = x @ w
    svh = torch.nn.Parameter(torch.full((32,), 0.75))
    opt = DiagonalFisherTrustRegion([svh], damp=5e-3, tr_radius=0.03, ste_fp16_round=True)

    p_t = F.softmax(target_logits, dim=-1)
    lp_t = F.log_softmax(target_logits, dim=-1)
    loss0 = float((p_t * (lp_t - F.log_softmax((x @ w) * svh, dim=-1))).sum(dim=-1).mean().item())
    for _ in range(15):
        opt.zero_grad()
        prev = svh.detach().clone()
        loss = (p_t * (lp_t - F.log_softmax((x @ w) * svh, dim=-1))).sum(dim=-1).mean()
        loss.backward()
        opt.step()
        # Verify exact FP16 representability and trust-region bound.
        assert torch.equal(svh.detach(), svh.detach().half().float())
        step_rel = float(torch.linalg.norm(svh.detach() - prev).item()) / max(float(torch.linalg.norm(prev).item()), 1e-6)
        assert step_rel <= 0.035

    loss1 = float((p_t * (lp_t - F.log_softmax((x @ w) * svh, dim=-1))).sum(dim=-1).mean().item())
    assert loss1 < loss0 * 0.4

    # 3. Held-out Mean + Med + p99 rollback gate.
    before = {"mean": 0.020, "med": 0.008, "p99": 0.100}
    ok, msg = evaluate_polish_rollback(before, {"mean": 0.017, "med": 0.007, "p99": 0.102})
    assert ok is True and "accepted" in msg

    ok_p99, msg_p99 = evaluate_polish_rollback(before, {"mean": 0.017, "med": 0.007, "p99": 0.105}, max_p99_regress=0.03)
    assert ok_p99 is False and "p99" in msg_p99

    ok_med, msg_med = evaluate_polish_rollback(before, {"mean": 0.018, "med": 0.009, "p99": 0.095})
    assert ok_med is False and "median" in msg_med

    ok_nan, _ = evaluate_polish_rollback(before, {"mean": float("nan"), "med": 0.007, "p99": 0.095})
    assert ok_nan is False


def test_verify_super_weight_tempquant_divergence64_and_loop_detector() -> None:
    torch.manual_seed(45)
    # 1. Super-weight preservation gate.
    w_ref = torch.randn((128, 128), dtype=torch.float32)
    w_ref[7, 13] = 25.0  # super-weight outlier
    w_good = w_ref + 0.01 * torch.randn_like(w_ref)
    res_good = check_super_weight_preservation(w_ref, w_good)
    assert res_good["passed"] is True
    assert res_good["r"] >= 0.99
    assert res_good["j50"] >= 0.90
    assert res_good["delta_1"] <= 0.15

    w_clipped = w_good.clone()
    w_clipped[7, 13] = 15.0  # 40% error on #1 super-weight
    res_bad = check_super_weight_preservation(w_ref, w_clipped)
    assert res_bad["passed"] is False
    assert any("delta_1" in v for v in res_bad["violations"])

    # 2. Global TempQuant recovers shifted temperature scale and reduces FKL.
    u_cal = torch.randn((32, 128), dtype=torch.float32) * 2.5
    z_cal = 0.65 * u_cal + 0.05 * torch.randn_like(u_cal)
    tau_opt, rho_opt = fit_global_tempquant(u_cal, z_cal, tau_req=0.6, rho_req=0.95)
    assert abs(tau_opt - 0.6 * 0.65) < 0.08
    assert 0.50 <= rho_opt <= 1.0

    table = compute_tempquant_table(u_cal, z_cal)
    assert set(table.keys()) == {"t0.6_p0.95", "t1.0_p0.95"}
    for entry in table.values():
        assert entry["fkl_after"] < entry["fkl_before"]
        assert entry["fkl_reduction_pct"] > 20.0

    # 3. Divergence-64 and reasoning loop detection.
    t_seq = list(range(100, 164))
    q_exact = list(t_seq)
    q_div40 = list(t_seq)
    q_div40[40] = 999
    div_exact = compute_divergence_64(t_seq, q_exact)
    assert div_exact["first_divergence_idx"] == 64.0
    assert div_exact["exact_match_32"] == 1.0
    assert div_exact["exact_match_64"] == 1.0

    div_40 = compute_divergence_64(t_seq, q_div40)
    assert div_40["first_divergence_idx"] == 40.0
    assert div_40["exact_match_32"] == 1.0
    assert div_40["exact_match_64"] == 0.0

    assert detect_reasoning_loop(list(range(64)), ngram=8, min_repeats=3) is False
    loop_seq = [1, 2, 3, 4, 5, 6, 7, 8] * 4
    assert detect_reasoning_loop(loop_seq, ngram=8, min_repeats=3) is True


def test_load_shard_map_from_index(tmp_path) -> None:
    import json

    from pack_llama.polish import load_shard_map

    idx = {"weight_map": {"model.layers.0.self_attn.q_proj.svh": "model-00001-of-00002.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
    smap = load_shard_map(tmp_path)
    assert smap["model.layers.0.self_attn.q_proj.svh"] == "model-00001-of-00002.safetensors"


def test_chunked_skewed_fkl_softcap_huber_conf_and_ulp_snap() -> None:
    from pack_llama.polish import _chunked_kl_per_token, _extract_logit_scaling, snap_fp16_with_grad

    torch.manual_seed(99)
    n_tok, d_model, vocab = 12, 24, 97
    h_s = torch.randn((n_tok, d_model), dtype=torch.float32, requires_grad=True)
    h_t = torch.randn((n_tok, d_model), dtype=torch.float32)
    w_vd = torch.randn((vocab, d_model), dtype=torch.float32) * 0.4

    out_mult = 0.85
    softcap = 20.0
    huber_delta = 0.05
    conf_gamma = 0.5
    alpha = 0.1

    h_c = h_s.detach().clone().requires_grad_(True)
    loss_c = chunked_skewed_fkl(
        h_c,
        h_t,
        w_vd,
        alpha=alpha,
        chunk_size=17,
        output_multiplier=out_mult,
        final_logit_softcapping=softcap,
        huber_delta=huber_delta,
        conf_gamma=conf_gamma,
    )
    (grad_c,) = torch.autograd.grad(loss_c, h_c)

    h_ref = h_s.detach().clone().requires_grad_(True)
    ls = softcap * torch.tanh(((h_ref @ w_vd.T) * out_mult) / softcap)
    lt = softcap * torch.tanh(((h_t @ w_vd.T) * out_mult) / softcap)
    p = F.softmax(lt, dim=-1)
    lp = F.log_softmax(lt, dim=-1)
    q = F.softmax(ls, dim=-1)
    mix = (alpha * p + (1.0 - alpha) * q).clamp(min=1e-12)
    d_tok = (p * (lp - torch.log(mix))).sum(dim=-1).clamp(min=0.0)
    c_tok = 1.0 + conf_gamma * p.detach().max(dim=-1).values
    loss_ref = (c_tok * huber_delta * torch.log1p(d_tok / huber_delta)).mean()
    (grad_ref,) = torch.autograd.grad(loss_ref, h_ref)

    assert abs(float(loss_c.item()) - float(loss_ref.item())) < 1e-5
    assert float((grad_c - grad_ref).abs().max().item()) < 1e-5

    # Softcap eval parity
    kl_eval = _chunked_kl_per_token(
        h_s.detach(), h_t, w_vd, chunk_size=17, output_multiplier=out_mult, final_logit_softcapping=softcap
    )
    kl_ref = (p * (lp - F.log_softmax(ls.detach(), dim=-1))).sum(dim=-1).clamp(min=0.0)
    assert torch.allclose(kl_eval, kl_ref, atol=1e-5)

    # _extract_logit_scaling supports nested text_config
    class _Sub:
        output_multiplier = 0.75
        final_logit_softcapping = 30.0

    class _Cfg:
        text_config = _Sub()

    assert _extract_logit_scaling(_Cfg()) == (0.75, 30.0)

    # snap_fp16_with_grad flips near-midpoint values toward descent direction
    base_16 = torch.tensor([1.0], dtype=torch.float16)
    next_16 = torch.nextafter(base_16, torch.tensor([2.0], dtype=torch.float16))
    x_mid = torch.tensor([0.5 * (float(base_16) + float(next_16)) - 1e-5], dtype=torch.float32)
    # Positive grad wants smaller value -> stays at base_16
    assert float(snap_fp16_with_grad(x_mid, torch.tensor([1.0]), midpoint_band=0.5)) == float(base_16)
    # Negative grad wants larger value -> snaps up to next_16
    assert float(snap_fp16_with_grad(x_mid, torch.tensor([-1.0]), midpoint_band=0.5)) == float(next_16)


def test_exl3_bilateral_autograd_matches_explicit_oracle() -> None:
    torch.manual_seed(101)
    k_dim, n_dim = 128, 256
    x = torch.randn((2, 4, k_dim), dtype=torch.float32, requires_grad=True)
    # Exact FP16-representable scales so STE matches oracle tightly.
    suh = (torch.rand((k_dim,)) * 0.5 + 0.75).half().float().requires_grad_(True)
    svh = (torch.rand((n_dim,)) * 0.5 + 0.75).half().float().requires_grad_(True)
    w_rot = torch.randn((k_dim, n_dim), dtype=torch.float32) * 0.2
    bias = torch.zeros((n_dim,), dtype=torch.float32, requires_grad=True)

    y = exl3_bilateral_linear(x, suh, svh, w_rot, bias, slice_cols=128)
    loss = (y.pow(2).sum()) * 0.5
    loss.backward()

    dx_got = x.grad.clone()
    dsuh_got = suh.grad.clone()
    dsvh_got = svh.grad.clone()
    dbias_got = bias.grad.clone()

    x_ref = x.detach().clone().requires_grad_(True)
    suh_ref = suh.detach().clone().requires_grad_(True)
    svh_ref = svh.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    y_ref = _fwht_128(_fwht_128(x_ref * suh_ref) @ w_rot) * svh_ref + bias_ref
    ((y_ref.pow(2).sum()) * 0.5).backward()

    assert float((y.detach() - y_ref.detach()).abs().max().item()) < 1e-4
    assert float((dx_got - x_ref.grad).abs().max().item()) < 1e-4
    assert float((dsuh_got - suh_ref.grad).abs().max().item()) < 1e-4
    assert float((dsvh_got - svh_ref.grad).abs().max().item()) < 1e-4
    assert float((dbias_got - bias_ref.grad).abs().max().item()) < 1e-4

    # Non-128-aligned slice_cols must be rejected.
    with pytest.raises(ValueError):
        EXL3BilateralAutograd.apply(x.detach(), suh.detach(), svh.detach(), w_rot, None, 64, 0.0, None)


def test_run_exl3_torch_polish_speedup_defaults() -> None:
    import inspect

    from pack_llama.polish import run_exl3_torch_polish

    sig = inspect.signature(run_exl3_torch_polish)
    assert sig.parameters["chunk_size"].default == 8192
    assert sig.parameters["micro_batch_size"].default == 1
    assert sig.parameters["ulp_snap_use_ema"].default is True
    # Gate still skips >= 4.0 even with new defaults.
    res = run_exl3_torch_polish(
        "/nonexistent",
        "/nonexistent",
        bits=4.0,
        train_batches=[],
        val_batches=[],
        micro_batch_size=2,
        ulp_snap_use_ema=True,
    )
    assert res["applied"] is False


def test_closed_form_block_ridge_fp16_and_rollback() -> None:
    from pack_llama.polish import run_closed_form_block_ridge_polish, solve_diagonal_ridge_fp16

    torch.manual_seed(5)
    y_ref = torch.randn((256, 32), dtype=torch.float32)
    true_drift = torch.linspace(0.97, 1.03, 32, dtype=torch.float32)
    y_q = y_ref / true_drift.unsqueeze(0)
    base_s = torch.ones((32,), dtype=torch.float16)

    y_ref_val = torch.randn((128, 32), dtype=torch.float32)
    y_q_val = y_ref_val / true_drift.unsqueeze(0)

    new_s, meta = solve_diagonal_ridge_fp16(
        y_q, y_ref, base_s, ridge_lambda=1e-4, max_rel_step=0.05, eval_y_quant=y_q_val, eval_y_ref=y_ref_val
    )
    assert meta["accepted"] == 1.0
    assert new_s.dtype == torch.float16
    assert meta["after_mse"] < meta["before_mse"] * 0.05

    # Rollback rejects shift that worsens held-out val set.
    bad_s, bad_meta = solve_diagonal_ridge_fp16(
        y_q, y_ref, base_s, ridge_lambda=1e-4, max_rel_step=0.05, eval_y_quant=y_ref_val * true_drift, eval_y_ref=y_ref_val
    )
    assert bad_meta["accepted"] == 0.0
    assert torch.equal(bad_s, base_s)

    applied: list[torch.Tensor] = []
    summary = run_closed_form_block_ridge_polish(
        [
            {
                "name": "blk0",
                "y_quant_train": y_q,
                "y_ref_train": y_ref,
                "y_quant_val": y_q_val,
                "y_ref_val": y_ref_val,
                "base_scale": base_s,
                "apply_fn": applied.append,
            },
            {
                "name": "blk1_noop",
                "y_quant_train": y_ref,
                "y_ref_train": y_ref,
                "y_quant_val": y_ref_val,
                "y_ref_val": y_ref_val,
                "base_scale": base_s,
            },
        ]
    )
    assert summary["accepted_blocks"] == 1
    assert summary["rejected_blocks"] == 1
    assert len(applied) == 1
    assert summary["mean_mse_after"] < summary["mean_mse_before"]


def test_align_moe_router_ridge_and_recommend_stage5_tuning() -> None:
    from pack_llama.polish import align_moe_router_ridge, recommend_stage5_tuning

    torch.manual_seed(9)
    n_exp, d_in = 16, 32
    w_router = torch.randn((n_exp, d_in), dtype=torch.float32)
    x_ref_tr = torch.randn((512, d_in), dtype=torch.float32)
    x_ref_va = torch.randn((256, d_in), dtype=torch.float32)
    # Linear activation drift simulating cumulative quantization error across layers.
    drift_mat = torch.eye(d_in) + 0.03 * torch.randn((d_in, d_in))
    x_q_tr = x_ref_tr @ drift_mat
    x_q_va = x_ref_va @ drift_mat

    w_aligned, meta = align_moe_router_ridge(
        w_router, x_q_tr, x_ref_tr, x_quant_val=x_q_va, x_ref_val=x_ref_va, top_k=2, ridge_lambda=1e-2, max_rel_frob=0.2
    )
    assert meta["accepted"] == 1.0
    assert meta["topk_agreement_after"] >= meta["topk_agreement_before"]
    assert meta["logit_mse_after"] < meta["logit_mse_before"] * 0.25
    assert w_aligned.shape == w_router.shape

    # Zero-drift case rejects noisy / non-improving update cleanly.
    w_same, meta_same = align_moe_router_ridge(w_router, x_ref_tr, x_ref_tr, x_quant_val=x_ref_va, x_ref_val=x_ref_va)
    assert meta_same["accepted"] == 0.0
    assert torch.equal(w_same, w_router)

    t24 = recommend_stage5_tuning(vram_gib=24.0, model_vram_gib=10.5)
    t32 = recommend_stage5_tuning(vram_gib=32.0, model_vram_gib=10.5)
    t80 = recommend_stage5_tuning(vram_gib=80.0, model_vram_gib=15.0)
    assert t24["slice_cols"] == 2048 and t24["checkpoint_stride"] == 1 and t24["micro_batch_size"] == 2
    assert t32["slice_cols"] == 4096 and t32["checkpoint_stride"] == 2 and t32["micro_batch_size"] == 2
    assert t80["slice_cols"] == 4096 and t80["checkpoint_stride"] == 2
    t_tight = recommend_stage5_tuning(vram_gib=18.0, model_vram_gib=10.5)
    assert t_tight["micro_batch_size"] == 1
    assert t24["stream_layers"] is False
    t_big = recommend_stage5_tuning(vram_gib=24.0, model_vram_gib=40.0)
    assert t_big["stream_layers"] is True


def test_streamed_layer_stage5_step_matches_full_autograd_exact() -> None:
    import types

    from pack_llama.polish import TemporaryDeviceContext, streamed_layer_stage5_step

    class _ToyBlock(torch.nn.Module):
        def __init__(self, dim: int, seed: int) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.register_buffer("w_frozen", torch.randn((dim, dim), generator=g) * 0.25)
            # Non-module .inner.trellis-style frozen tensor matching LinearEXL3 layout.
            self.inner = types.SimpleNamespace(trellis=torch.randn((dim, dim), generator=g) * 0.25)
            self.delta_suh = torch.nn.Parameter(torch.zeros(dim))
            self.delta_svh = torch.nn.Parameter(torch.zeros(dim))
            self.norm_delta = torch.nn.Parameter(torch.zeros(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = ((x * (1.0 + self.delta_suh)) @ self.w_frozen) * (1.0 + self.delta_svh)
            y = torch.tanh(y + (x @ self.inner.trellis) * 0.5)
            return x + y * (1.0 + self.norm_delta)

    dim = 16  # 16 * 16 * 4 = 1024 bytes > min_offload_bytes=256
    blocks_ref = torch.nn.ModuleList([_ToyBlock(dim, 100 + i) for i in range(4)])
    blocks_str = torch.nn.ModuleList([_ToyBlock(dim, 100 + i) for i in range(4)])

    torch.manual_seed(42)
    micro_inputs = [torch.randn((3, dim)) for _ in range(3)]
    targets = [torch.randn((3, dim)) for _ in range(3)]
    head_w = torch.randn((dim, dim)) * 0.3

    # Full-resident reference autograd across all 3 micro-batches.
    ref_loss = 0.0
    for _m, (inp, tgt) in enumerate(zip(micro_inputs, targets, strict=True)):
        h = inp.clone()
        for blk in blocks_ref:
            h = blk(h)
        loss_m = ((h @ head_w) - tgt).square().mean() / float(len(micro_inputs))
        loss_m.backward()
        ref_loss += float(loss_m.detach().item())

    def _loss_fn(h: torch.Tensor, m: int) -> torch.Tensor:
        with TemporaryDeviceContext(head_w, h.device) as hw:
            return ((h @ hw) - targets[m]).square().mean()

    res = streamed_layer_stage5_step(
        blocks_str,
        micro_inputs,
        _loss_fn,
        compute_device="cpu",
        min_offload_bytes=256,
        pin_memory=False,
    )
    assert abs(res["loss"] - ref_loss) < 1e-6
    assert res["max_resident_blocks"] == 1
    assert res["transfer_count"] == 2 * len(blocks_str) - 1
    assert res["offloaded_bytes"] == 4 * 2 * (dim * dim * 4)

    for b_ref, b_str in zip(blocks_ref, blocks_str, strict=True):
        assert b_str.w_frozen.device.type == "cpu"
        assert b_str.inner.trellis.device.type == "cpu"
        for (n_r, p_r), (n_s, p_s) in zip(b_ref.named_parameters(), b_str.named_parameters(), strict=True):
            assert n_r == n_s
            assert p_r.grad is not None and p_s.grad is not None
            assert torch.allclose(p_s.grad, p_r.grad, atol=1e-5, rtol=1e-4)


def test_active_expert_streaming_skips_zero_token_experts_and_matches_exact() -> None:
    from pack_llama.polish import active_expert_ids_for_batch, stream_active_moe_experts

    class _ToyExpert(torch.nn.Module):
        def __init__(self, dim: int, seed: int) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.w = torch.nn.Parameter(torch.randn((dim, dim), generator=g) * 0.3)
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return torch.relu(x @ self.w)

    dim = 8
    n_experts = 8
    exp_ref = torch.nn.ModuleList([_ToyExpert(dim, 200 + i) for i in range(n_experts)])
    exp_str = torch.nn.ModuleList([_ToyExpert(dim, 200 + i) for i in range(n_experts)])

    torch.manual_seed(77)
    x = torch.randn((5, dim))
    # Route tokens strictly to experts {1, 4, 6}; experts {0, 2, 3, 5, 7} get zero tokens.
    topk_idx = torch.tensor([[1, 4], [4, 6], [1, 6], [6, 1], [4, 1]], dtype=torch.long)
    topk_w = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2], [0.9, 0.1]])

    assert active_expert_ids_for_batch(topk_idx, n_experts) == [1, 4, 6]

    # Reference dense evaluation over all experts.
    x_ref = x.clone().requires_grad_(True)
    y_ref = torch.zeros_like(x_ref)
    for t in range(x_ref.shape[0]):
        for s in range(2):
            eid = int(topk_idx[t, s].item())
            y_ref[t] = y_ref[t] + topk_w[t, s] * exp_ref[eid](x_ref[t : t + 1]).squeeze(0)
    y_ref.sum().backward()

    x_str = x.clone().requires_grad_(True)
    y_str, stats = stream_active_moe_experts(
        exp_str, x_str, topk_idx, topk_w, compute_device="cpu", chunk_experts=2
    )
    y_str.sum().backward()

    assert stats == {"active_experts": 3, "skipped_experts": 5}
    for eid in (0, 2, 3, 5, 7):
        assert exp_str[eid].calls == 0
        assert exp_str[eid].w.grad is None
    for eid in (1, 4, 6):
        assert exp_str[eid].calls == 1
        assert exp_str[eid].w.grad is not None and exp_ref[eid].w.grad is not None
        assert torch.allclose(exp_str[eid].w.grad, exp_ref[eid].w.grad, atol=1e-6, rtol=1e-5)
    assert torch.allclose(y_str, y_ref, atol=1e-6, rtol=1e-5)
    assert x_str.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_str.grad, x_ref.grad, atol=1e-6, rtol=1e-5)


def test_solve_diagonal_ridge_fp16_regularized_ulp_and_min_rel_gain() -> None:
    from pack_llama.polish import solve_diagonal_ridge_fp16

    torch.manual_seed(123)
    yq = torch.randn((256, 32), dtype=torch.float32)
    # Tiny perturbation (less than 1e-4 relative MSE improvement).
    yr = yq * 1.00001
    base = torch.ones((32,), dtype=torch.float16)
    _, meta_strict = solve_diagonal_ridge_fp16(yq, yr, base_scale=base, min_rel_gain=1e-4)
    assert meta_strict["accepted"] == 0.0

    # Large uniform scale drift must pass both regularized ULP and min_rel_gain.
    yr_big = yq * 1.04
    new_s, meta_big = solve_diagonal_ridge_fp16(yq, yr_big, base_scale=base, min_rel_gain=1e-4)
    assert meta_big["accepted"] == 1.0
    assert new_s.dtype == torch.float16
    assert float(new_s.float().mean().item()) > 1.02


def test_run_exl3_block_ridge_polish_disables_and_restores_int8_prefill(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    from safetensors.torch import save_file

    from pack_llama.polish import run_exl3_block_ridge_polish

    out_dir = tmp_path / "out"
    ref_dir = tmp_path / "ref"
    out_dir.mkdir()
    ref_dir.mkdir()
    save_file({"model.layers.0.mlp.down_proj.svh": torch.ones((16,), dtype=torch.float16)}, str(out_dir / "model.safetensors"))

    fake_exl3_pkg = ModuleType("exllamav3")
    fake_mods = ModuleType("exllamav3.modules")
    fake_quant = ModuleType("exllamav3.modules.quant")
    fake_exl3_q = ModuleType("exllamav3.modules.quant.exl3")
    fake_exl3_q.int8_prefill_mode = 1
    seen_modes: list[int] = []

    class _FakeLinear:
        pass

    class _FakeModel:
        def __init__(self) -> None:
            self.fwd_modules = []

        def prepare_inputs(self, r, p):
            seen_modes.append(fake_exl3_q.int8_prefill_mode)
            return r

        def unload(self) -> None:
            pass

    fake_cfg_obj = SimpleNamespace(stc=SimpleNamespace(close=lambda: None))
    fake_exl3_pkg.Config = SimpleNamespace(from_directory=lambda _d: fake_cfg_obj)
    fake_exl3_pkg.Model = SimpleNamespace(from_config=lambda _c: _FakeModel())
    fake_mods.Linear = _FakeLinear
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3_pkg)
    monkeypatch.setitem(sys.modules, "exllamav3.modules", fake_mods)
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant", fake_quant)
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3", fake_exl3_q)

    batches = [torch.ones((1, 4), dtype=torch.long), torch.ones((1, 4), dtype=torch.long)]
    res = run_exl3_block_ridge_polish(out_dir, ref_dir, batches=batches, device="cpu")
    assert res["total_blocks"] == 0
    assert seen_modes and all(m == 0 for m in seen_modes)
    assert fake_exl3_q.int8_prefill_mode == 1




