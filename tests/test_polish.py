"""Reference-oracle tests for FR6 polish.py (lumped-tail KL grad, frozen EXL3 bwd, GGN-L-BFGS, PV-EXL3)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from honkquant.calibrate import pack_dual_tau_teacher
from honkquant.kernels.dispatch import fwht_128
from honkquant.polish import (
    GaugeFreeScaleParams,
    ProgressiveGGNLBFGS,
    TVQEXL3LatentLinear,
    dense_moe_router_kl,
    draft_polish_loss,
    estimate_mc_ggn_diag,
    exl3_frozen_linear,
    fake_kv_group32_ste,
    lumped_tail_kl_chunked_grad,
    micro_chunked_moe_forward,
    mtp_polish_loss,
    pv_exl3_newton_target,
    pv_exl3_rank_score,
    qsa_indexer_kl_loss,
    rmsnorm_hidden_loss,
    select_fp16_polish_param_names,
)


def test_lumped_tail_kl_chunked_grad_matches_autograd_oracle_exact() -> None:
    torch.manual_seed(20)
    n_tok, h_dim, vocab = 12, 16, 128
    h = torch.randn((n_tok, h_dim), dtype=torch.float32, requires_grad=True)
    w_head = torch.randn((h_dim, vocab), dtype=torch.float32) * 0.3
    teacher_logits = torch.randn((n_tok, vocab), dtype=torch.float32) * 2.0
    packed = pack_dual_tau_teacher(teacher_logits, top_k=16, tau_hi=1.5)

    for skew in (0.0, 0.1):
        loss_an, grad_an = lumped_tail_kl_chunked_grad(
            h,
            w_head,
            packed["topk_ids"],
            packed["topk_logprobs_t1"],
            packed["tail_logprob_t1"],
            chunk_tokens=4,
            skew_alpha=skew,
        )

        # Brute-force PyTorch autograd oracle on the exact same lumped-tail objective.
        h_ref = h.detach().clone().requires_grad_(True)
        logits = h_ref @ w_head
        lp_q = F.log_softmax(logits, dim=-1)
        idx = packed["topk_ids"].long()
        lp_qk = torch.gather(lp_q, dim=-1, index=idx)
        q_k = torch.exp(lp_qk)
        q_tail = (1.0 - q_k.sum(dim=-1)).clamp(min=1e-12)
        p_k = torch.exp(packed["topk_logprobs_t1"].float())
        p_tail = torch.exp(packed["tail_logprob_t1"].float())
        if skew > 0.0:
            m_k = (skew * p_k + (1.0 - skew) * q_k).clamp(min=1e-12)
            m_t = (skew * p_tail + (1.0 - skew) * q_tail).clamp(min=1e-12)
            loss_ref = (
                (p_k * (packed["topk_logprobs_t1"].float() - torch.log(m_k))).sum(dim=-1)
                + p_tail * (packed["tail_logprob_t1"].float() - torch.log(m_t))
            ).mean()
        else:
            loss_ref = (
                (p_k * (packed["topk_logprobs_t1"].float() - lp_qk)).sum(dim=-1)
                + p_tail * (packed["tail_logprob_t1"].float() - torch.log(q_tail))
            ).mean()
        (grad_ref,) = torch.autograd.grad(loss_ref, h_ref)

        assert abs(loss_an - float(loss_ref.item())) < 1e-6
        assert float((grad_an - grad_ref).abs().max().item()) < 1e-6


def test_exl3_frozen_linear_backward_matches_explicit_autograd() -> None:
    torch.manual_seed(21)
    x = torch.randn((8, 16), dtype=torch.float32, requires_grad=True)
    w_rot = torch.randn((16, 16), dtype=torch.float32)
    suh = torch.ones((16,), dtype=torch.float32, requires_grad=True)
    svh = torch.ones((16,), dtype=torch.float32, requires_grad=True)
    bias = torch.zeros((16,), dtype=torch.float32, requires_grad=True)

    y = exl3_frozen_linear(x, w_rot, suh, svh, bias, block_size=16)
    (y.pow(2).sum()).backward()
    dx_got, dsu_got, dsv_got, db_got = x.grad.clone(), suh.grad.clone(), svh.grad.clone(), bias.grad.clone()

    x2 = x.detach().clone().requires_grad_(True)
    su2 = suh.detach().clone().requires_grad_(True)
    sv2 = svh.detach().clone().requires_grad_(True)
    b2 = bias.detach().clone().requires_grad_(True)
    y_ref = fwht_128(fwht_128(x2 * su2, block_size=16) @ w_rot, block_size=16) * sv2 + b2
    (y_ref.pow(2).sum()).backward()

    assert float((dx_got - x2.grad).abs().max().item()) < 1e-4
    assert float((dsu_got - su2.grad).abs().max().item()) < 1e-4
    assert float((dsv_got - sv2.grad).abs().max().item()) < 1e-4
    assert float((db_got - b2.grad).abs().max().item()) < 1e-4


def test_gauge_free_params_ggn_lbfgs_pv_exl3_and_draft_polish() -> None:
    torch.manual_seed(22)
    gparams = GaugeFreeScaleParams(
        delta_norm=torch.zeros(16),
        delta_su_perp=[torch.randn(16) * 0.1 for _ in range(3)],
        delta_mlp=torch.randn(32) * 0.1,
        delta_vo_plus=torch.zeros(16),
        delta_vo_minus=torch.randn(16) * 0.2,
    )
    gparams.project_in_place()
    assert float(sum(gparams.delta_su_perp).abs().max().item()) < 1e-6
    for du in gparams.delta_su_perp:
        assert abs(float(du.mean().item())) < 1e-6

    # delta_vo_minus changes V and O inversely -> product v_sv * o_su stays exact 1.0.
    mat = gparams.materialize(
        torch.ones(16), [torch.ones(16)] * 3, torch.ones(32), torch.ones(32), torch.ones(16), torch.ones(16)
    )
    assert float((mat["v_sv"] * mat["o_su"] - 1.0).abs().max().item()) < 1e-6

    # ProgressiveGGNLBFGS converges cleanly on a toy quantized scale alignment problem.
    x = torch.randn((16, 16))
    w_true = torch.randn((16, 32))
    target_logits = x @ w_true
    scale = torch.nn.Parameter(torch.full((32,), 0.7))
    ggn = estimate_mc_ggn_diag(lambda: (x @ w_true) * scale, [scale], n_samples=4, seed=1)
    assert float(ggn[0].min().item()) >= 0.0

    opt = ProgressiveGGNLBFGS([scale], ggn, history=6, damping=1e-2, l2_anchor=1e-4)
    p_t = F.softmax(target_logits, dim=-1)
    lp_t = F.log_softmax(target_logits, dim=-1)

    def _closure() -> torch.Tensor:
        lp_s = F.log_softmax((x @ w_true) * scale, dim=-1)
        return (p_t * (lp_t - lp_s)).sum(dim=-1).mean()

    loss0 = float(_closure().item())
    loss_last = loss0
    for _ in range(6):
        loss_last = opt.step(_closure)
    assert loss_last < loss0 * 0.25

    # Auxiliary losses & PV-EXL3 trust-region check.
    assert float(rmsnorm_hidden_loss(x * 1.2, x).item()) > 0.0
    assert float(dense_moe_router_kl(target_logits * 0.9, target_logits).item()) >= 0.0
    kv_q = fake_kv_group32_ste(torch.randn((4, 32), requires_grad=True), bits=4)
    kv_q.sum().backward()

    q0 = torch.randn((16, 16))
    g_rot = torch.randn((16, 16))
    hi = torch.eye(16) * 2.0
    ho = torch.eye(16) * 1.5
    assert pv_exl3_rank_score(g_rot, hi, ho) > 0.0
    w_tgt = pv_exl3_newton_target(q0, g_rot, hi, ho, eta=10.0, trust_rho=0.10)
    assert float(torch.linalg.norm(w_tgt - q0) / torch.linalg.norm(q0)) <= 0.1001

    # DFlash-2 draft polish loss decreases when draft logits match target logits.
    t_blk = torch.randn((2, 4, 64))
    p_blk = pack_dual_tau_teacher(t_blk, top_k=16)
    l_bad = draft_polish_loss(torch.zeros_like(t_blk), p_blk["topk_ids"], p_blk["topk_logprobs_t1"], p_blk["tail_logprob_t1"])
    l_good = draft_polish_loss(t_blk, p_blk["topk_ids"], p_blk["topk_logprobs_t1"], p_blk["tail_logprob_t1"])
    assert float(l_good.item()) < 1e-3 and float(l_good.item()) < float(l_bad.item())


def test_tvq_exl3_ste_micro_chunk_moe_qsa_mtp_and_fp16_selector() -> None:
    torch.manual_seed(23)
    # TVQEXL3LatentLinear reduces nonlinear block MSE via STE + scheduled trellis snap.
    x = torch.randn((16, 128), dtype=torch.float32)
    w_true = torch.randn((128, 128), dtype=torch.float32) * 0.25
    su0 = torch.ones((128,), dtype=torch.float32)
    sv0 = torch.ones((128,), dtype=torch.float32)
    y_target = F.silu(fwht_128(fwht_128(x * su0) @ w_true) * sv0)

    def _snap_2bit(mat: torch.Tensor) -> torch.Tensor:
        step = 0.2
        return torch.round(mat / step).clamp(-2.0, 2.0) * step

    w_init = w_true + 0.25 * torch.randn_like(w_true)
    tvq = TVQEXL3LatentLinear(w_init, su0, sv0, _snap_2bit, update_interval=4, block_size=128)
    loss0 = float(F.mse_loss(F.silu(tvq(x)), y_target).item())
    opt = torch.optim.Adam(tvq.parameters(), lr=5e-2)
    snaps = 0
    for _ in range(16):
        opt.zero_grad()
        loss = F.mse_loss(F.silu(tvq(x)), y_target)
        loss.backward()
        opt.step()
        if tvq.maybe_snap():
            snaps += 1
    assert snaps == 4
    loss1 = float(F.mse_loss(F.silu(tvq(x)), y_target).item())
    assert loss1 < loss0 * 0.50

    # micro_chunked_moe_forward matches brute-force MoE forward to <1e-6 and backprops expert_gains.
    n_exp, d_m = 6, 16
    xm = torch.randn((8, d_m), dtype=torch.float32)
    exp_w = [torch.randn((d_m, d_m), dtype=torch.float32) * 0.3 for _ in range(n_exp)]
    topk_idx = torch.tensor([[0, 3], [1, 5], [2, 3], [0, 4], [1, 2], [4, 5], [0, 1], [3, 5]], dtype=torch.long)
    topk_w = F.softmax(torch.randn((8, 2), dtype=torch.float32), dim=-1)
    gains = torch.nn.Parameter(torch.linspace(0.8, 1.3, n_exp))

    y_chunk = micro_chunked_moe_forward(
        xm,
        topk_idx,
        topk_w,
        lambda eid, xe: xe @ exp_w[eid],
        expert_gains=gains,
        chunk_experts=2,
    )
    y_ref = torch.zeros_like(xm)
    for t in range(8):
        for s in range(2):
            eid = int(topk_idx[t, s].item())
            y_ref[t] = y_ref[t] + topk_w[t, s] * gains[eid] * (xm[t] @ exp_w[eid])
    assert float((y_chunk - y_ref).abs().max().item()) < 1e-6
    y_chunk.pow(2).mean().backward()
    assert gains.grad is not None and float(gains.grad.abs().sum().item()) > 0.0

    # QSA indexer KL, MTP polish loss, and FP16 parameter selector.
    idx_t = torch.randn((4, 32))
    assert float(qsa_indexer_kl_loss(idx_t, idx_t).item()) < 1e-6
    assert float(qsa_indexer_kl_loss(idx_t * 0.5, idx_t).item()) > 1e-3

    t_mtp = torch.randn((4, 3, 64))
    p_mtp = pack_dual_tau_teacher(t_mtp, top_k=16)
    m_good = mtp_polish_loss(t_mtp, p_mtp["topk_ids"], p_mtp["topk_logprobs_t1"], p_mtp["tail_logprob_t1"])
    m_bad = mtp_polish_loss(torch.zeros_like(t_mtp), p_mtp["topk_ids"], p_mtp["topk_logprobs_t1"], p_mtp["tail_logprob_t1"])
    assert float(m_good.item()) < 1e-3 and float(m_good.item()) < float(m_bad.item())

    names = [
        "model.layers.0.attention_connection.weight",
        "model.layers.0.mixer.A_log",
        "model.layers.0.mixer.dt_bias",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.0.w1.trellis",
        "model.layers.0.mlp.experts.0.w1.suh",
    ]
    picked = select_fp16_polish_param_names(names)
    assert picked == names[:4]

    # SignSGD-TVQ sliding window (exact w_lat = w_q warm start + best-snap rollback).
    from honkquant.polish import (
        cald_on_policy_loss,
        dual_temp_fkl_ghost_loss,
        run_sign_sgd_tvq_window,
    )

    x_tvq = torch.randn((16, 128), dtype=torch.float32)
    w_true = torch.randn((128, 128), dtype=torch.float32) * 0.2
    y_true = x_tvq @ w_true

    def _snap(wt: torch.Tensor) -> torch.Tensor:
        return torch.round(wt * 8.0) / 8.0

    tvq_mod = TVQEXL3LatentLinear(
        w_true + 0.15 * torch.randn_like(w_true),
        torch.ones(128),
        torch.ones(128),
        _snap,
        update_interval=8,
    )
    assert torch.allclose(tvq_mod.w_lat.detach(), tvq_mod.w_q)
    l0, l1 = run_sign_sgd_tvq_window(
        [tvq_mod],
        lambda: F.mse_loss(tvq_mod(x_tvq), y_true),
        steps=24,
        lr_w=1e-2,
        lr_scale=3e-3,
        proximal=5e-3,
    )
    assert l1 <= l0

    # DualTemp(1+2) FKL + Ghost-Token Top-128 and DistiLLM-2 CALD on-policy losses.
    lt = torch.randn((8, 256), dtype=torch.float32)
    ls_same = lt.clone().requires_grad_(True)
    assert float(dual_temp_fkl_ghost_loss(ls_same, lt, top_k=64).item()) < 1e-6
    ls_diff = (lt * 0.7 + 0.2 * torch.randn_like(lt)).requires_grad_(True)
    dt_loss = dual_temp_fkl_ghost_loss(ls_diff, lt, top_k=64)
    assert float(dt_loss.item()) > 1e-3
    dt_loss.backward()
    assert ls_diff.grad is not None and bool(torch.isfinite(ls_diff.grad).all())

    assert float(cald_on_policy_loss(lt, lt, lt, lt, skew_alpha=0.1).item()) < 1e-6
    ls_tgo = (lt + 0.3 * torch.randn_like(lt)).requires_grad_(True)
    ls_sgo = (lt - 0.3 * torch.randn_like(lt)).requires_grad_(True)
    c_loss = cald_on_policy_loss(ls_tgo, lt, ls_sgo, lt, skew_alpha=0.1)
    assert float(c_loss.item()) > 1e-3
    c_loss.backward()
    assert ls_tgo.grad is not None and ls_sgo.grad is not None


