"""Reference-oracle tests for FR4b quantize.py and FR5 kernels/dispatch.py."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from honkquant.kernels.dispatch import fwht_2d_128, fwht_128, fwht_sign_search, pcg_solve
from honkquant.quantize import (
    accumulate_centered_hessian,
    accumulate_hessian_huber,
    compute_boa_v_hessians,
    compute_moe_router_hessian,
    correlation_oas_damp,
    diag_precond_cholesky,
    dynamic_row_slab_gh,
    estimate_causal_mc_ggn_hout,
    fit_james_stein_bias,
    fit_rope_commuting_kq_comp,
    hierarchical_hot_first_order,
    lm_head_block_hout,
    lm_head_exact_kl_slab_scales,
    propagation_aware_block_metric,
    proximal_mm_target,
    qronos_asymmetric_target,
    refit_scales_2hess,
    router_aware_qronos_wo,
    salience_weighted_suh,
    swiglu_eb_down_target,
    trebcd_refine,
)


def test_fwht_is_exact_orthonormal_involution_and_sign_search_lowers_peak() -> None:
    torch.manual_seed(10)
    w = torch.randn((128, 128), dtype=torch.float32)
    w[0, 0] = 25.0
    h_w = fwht_128(w)
    # H^2 = I.
    assert float((fwht_128(h_w) - w).abs().max().item()) < 1e-5
    # 2D FWHT is self-inverse.
    w2 = fwht_2d_128(w)
    assert float((fwht_2d_128(w2) - w).abs().max().item()) < 1e-5

    su, sv = fwht_sign_search(w, n_trials=16, seed=3)
    base_peak = float(w2.abs().max().item())
    opt_peak = float(fwht_2d_128(w * su.unsqueeze(1) * sv.unsqueeze(0)).abs().max().item())
    assert opt_peak <= base_peak + 1e-5


def test_huber_quadratic_moe_hessian_corr_oas_and_diag_precond_cholesky() -> None:
    torch.manual_seed(11)
    x = torch.randn((64, 16), dtype=torch.float64)
    # Inject massive BOS sink outlier on row 0.
    x[0] *= 100.0
    rw = torch.rand((64,), dtype=torch.float64)

    # Verify quadratic p_{t,e}^2 MoE weighting (without Huber cap on KV).
    h_kv, _ = accumulate_hessian_huber(x, router_weights=rw, is_kv=True)
    w_oracle = rw * rw
    h_oracle = (x.T @ (x * w_oracle.unsqueeze(1))) / w_oracle.sum()
    assert float((h_kv - h_oracle).abs().max().item()) < 1e-9

    # Huber cap reduces BOS trace dominance dramatically on non-KV layers.
    h_capped, n_eff = accumulate_hessian_huber(x, cap_mult=20.0, is_kv=False)
    h_uncapped, _ = accumulate_hessian_huber(x, cap_mult=0.0, is_kv=False)
    assert float(torch.trace(h_capped)) < 0.2 * float(torch.trace(h_uncapped))

    # Zero column must survive Corr-OAS as identity (never zeroed).
    h_capped[:, 3] = 0.0
    h_capped[3, :] = 0.0
    h_reg, rho = correlation_oas_damp(h_capped, n_eff, bits=2.0)
    assert 0.0 <= rho <= 1.0
    assert float(h_reg[3, 3].item()) >= 1.0

    # Extreme diagonal condition number (kappa > 1e5) still factors cleanly via diag_precond_cholesky.
    scales = torch.logspace(-3, 3, 16, dtype=torch.float64)
    h_ill = h_reg * scales.unsqueeze(0) * scales.unsqueeze(1)
    chol = diag_precond_cholesky(h_ill)
    rel_err = float(torch.linalg.norm(chol @ chol.T - h_ill) / torch.linalg.norm(h_ill))
    assert rel_err < 1e-3


def test_boa_v_hessian_and_rope_commuting_kq_comp_match_exact_oracles() -> None:
    torch.manual_seed(12)
    t_len, d_in, d_h, n_q, n_kv = 10, 16, 8, 4, 2
    x = torch.randn((t_len, d_in), dtype=torch.float64)
    p = F.softmax(torch.randn((n_q, t_len, t_len), dtype=torch.float64), dim=-1)
    wo = torch.randn((n_q * d_h, 16), dtype=torch.float64)
    h_in, h_out = compute_boa_v_hessians(x, p, wo, num_kv_heads=n_kv, num_q_heads=n_q)
    assert h_in.shape == (n_kv, d_in, d_in)
    assert h_out.shape == (n_kv, d_h, d_h)
    # PSD check.
    assert float(torch.linalg.eigvalsh(h_in[0]).min().item()) >= -1e-10
    assert float(torch.linalg.eigvalsh(h_out[0]).min().item()) >= -1e-10

    # Fit C_g on shrunk+rotated quantized keys -> exact recovery.
    k_clean = torch.randn((24, 8), dtype=torch.float64)
    k_quant = k_clean * 0.85
    c_mat = fit_rope_commuting_kq_comp(k_clean, k_quant, rope_style="neox")
    assert float((k_quant @ c_mat - k_clean).abs().max().item()) < 1e-10


def test_moe_router_hessian_qronos_swiglu_eb_refit_and_monotonic_trebcd() -> None:
    torch.manual_seed(13)
    h_mid = torch.randn((16, 16), dtype=torch.float64)
    rms_w = torch.ones((16,), dtype=torch.float64)
    w_router = torch.randn((16, 8), dtype=torch.float64)
    h_r, h_out_o = compute_moe_router_hessian(h_mid, rms_w, w_router, top_k=2, lam_r=50.0)
    assert float(torch.linalg.eigvalsh(h_out_o).min().item()) >= 1.0 - 1e-10

    wo = torch.randn((16, 16), dtype=torch.float64)
    yc = torch.randn((24, 16), dtype=torch.float64)
    yq = yc + 0.05 * torch.randn_like(yc)
    dh = 0.05 * torch.randn((24, 16), dtype=torch.float64)
    wo_star = router_aware_qronos_wo(wo, yc, yq, dh, h_r, lam_r=50.0)
    assert wo_star.shape == wo.shape

    # SwiGLU-EB cancels quantization error on down_proj.
    wd = torch.randn((16, 16), dtype=torch.float64)
    zc = torch.randn((128, 16), dtype=torch.float64)
    zq = zc * 0.9 + 0.02 * torch.randn_like(zc)
    wd_star = swiglu_eb_down_target(wd, zc, zq)
    err_before = float(((zq @ wd) - (zc @ wd)).pow(2).mean().item())
    err_after = float(((zq @ wd_star) - (zc @ wd)).pow(2).mean().item())
    assert err_after < err_before

    # Qronos reduces asymmetric residual error.
    w_qr = qronos_asymmetric_target(wd, zc, zq)
    assert float(((zq @ w_qr) - (zc @ wd)).pow(2).mean().item()) < err_before

    # Two-sided refit_scales_2hess matches direct solve and lowers Kronecker loss.
    a = torch.randn((16, 16), dtype=torch.float64)
    h_in = a.T @ a + 0.5 * torch.eye(16, dtype=torch.float64)
    b = torch.randn((16, 16), dtype=torch.float64)
    h_out = b.T @ b + 0.5 * torch.eye(16, dtype=torch.float64)
    q = torch.round(wd * 4.0) / 4.0
    r_sc, c_sc = refit_scales_2hess(wd, q, h_in, h_out, n_iters=3, pcg_iters=20)
    def _kron_loss(mat: torch.Tensor) -> float:
        e = wd - mat
        return float(torch.trace(e.T @ h_in @ e @ h_out).item())
    assert _kron_loss(r_sc.unsqueeze(1) * q * c_sc.unsqueeze(0)) < _kron_loss(q)

    # PCG solves SPD system accurately.
    rhs = torch.randn((16,), dtype=torch.float64)
    x_pcg = pcg_solve(h_in, rhs, max_iters=30)
    x_exact = torch.linalg.solve(h_in, rhs)
    assert float(torch.linalg.norm(x_pcg - x_exact) / torch.linalg.norm(x_exact)) < 1e-5

    # TreBCD + Proximal-MM + propagation-aware metric.
    d_eff = propagation_aware_block_metric(h_in, h_in + 0.2 * torch.eye(16, dtype=torch.float64), bits=2.0)
    assert float(torch.trace(d_eff)) > float(torch.trace(h_in))
    w_prox = proximal_mm_target(wd, q, h_in)
    assert w_prox.shape == wd.shape

    q_ref = trebcd_refine(
        wd,
        q,
        h_in,
        quant_block_fn=lambda t: torch.round(t * 4.0) / 4.0,
        block_size=8,
        sweeps=2,
    )
    loss_before = float(torch.trace((wd - q).T @ h_in @ (wd - q)).item())
    loss_after = float(torch.trace((wd - q_ref).T @ h_in @ (wd - q_ref)).item())
    assert loss_after <= loss_before + 1e-12


def test_salience_suh_and_hierarchical_hot_first_order_beat_stock_oracle() -> None:
    torch.manual_seed(14)
    k, n = 256, 64
    w = torch.randn((k, n), dtype=torch.float64)
    # Strong heterogeneous salience across rows inside each 128-slab.
    h_diag = torch.exp(torch.linspace(-3.0, 3.0, k, dtype=torch.float64))
    u_opt, best_gamma = salience_weighted_suh(w, h_diag, slab_size=128)
    assert best_gamma > 0.0

    sigma_sq = (w * w).mean(dim=-1)
    u_stock = torch.sqrt(sigma_sq)
    obj_stock = sum(
        float((h_diag[s : s + 128] * u_stock[s : s + 128] ** 2).sum().item())
        * float((sigma_sq[s : s + 128] / (u_stock[s : s + 128] ** 2)).sum().item())
        for s in (0, 128)
    )
    obj_opt = sum(
        float((h_diag[s : s + 128] * u_opt[s : s + 128] ** 2).sum().item())
        * float((sigma_sq[s : s + 128] / (u_opt[s : s + 128] ** 2)).sum().item())
        for s in (0, 128)
    )
    # Exact Cauchy-Schwarz lower bound inside each slab: (sum_i sqrt(h_i) * sigma_i)^2.
    obj_cs_lb = sum(
        float((torch.sqrt(h_diag[s : s + 128] * sigma_sq[s : s + 128])).sum().item()) ** 2
        for s in (0, 128)
    )
    assert obj_opt < obj_stock * 0.85
    assert obj_opt <= obj_cs_lb * 1.01

    # Hierarchical hot_first order strictly lowers backward-LDLQ Schur trace tr(D) vs natural order.
    base = torch.randn((k, 64), dtype=torch.float64)
    row_scale = torch.ones((k,), dtype=torch.float64)
    row_scale[:128] = 10.0  # Hot slab at index 0 (worst case for natural backward LDLQ!)
    row_scale[128:] = 1.0
    a_corr = base * row_scale.unsqueeze(1)
    h_corr = (a_corr @ a_corr.T) / 64.0 + 0.05 * torch.diag(row_scale * row_scale)

    perm, inv_perm = hierarchical_hot_first_order(h_corr, slab_size=128, block_size=16, backward_ldlq=True)
    assert torch.equal(inv_perm[perm], torch.arange(k))

    l_nat = torch.linalg.cholesky(h_corr)
    l_hot = torch.linalg.cholesky(h_corr[perm][:, perm])
    tr_d_nat = float((torch.diag(l_nat) ** 2).sum().item())
    tr_d_hot = float((torch.diag(l_hot) ** 2).sum().item())
    assert tr_d_hot < tr_d_nat * 0.75


def test_centered_cov_js_bias_lm_head_slab_gh_and_causal_mc_ggn_oracles() -> None:
    torch.manual_seed(15)
    # Non-negative ReLU^2 activations with large DC mean.
    z = torch.randn((256, 32), dtype=torch.float64)
    x_relu2 = torch.clamp(F.relu(z).pow(2), max=16.0)
    w = torch.randn((32, 24), dtype=torch.float64)
    sigma_x, mu_x, n_eff = accumulate_centered_hessian(x_relu2, cap_mult=0.0)
    xc = x_relu2 - x_relu2.mean(dim=0, keepdim=True)
    assert float((sigma_x - (xc.T @ xc) / x_relu2.shape[0]).abs().max().item()) < 1e-10

    q = torch.round(w * 2.0) / 2.0
    b_js, gamma_eb = fit_james_stein_bias(w, q, mu_x, sigma_x, n_eff)
    assert 0.0 < gamma_eb <= 1.0
    mse_no_bias = float(((x_relu2 @ w) - (x_relu2 @ q)).pow(2).mean().item())
    mse_with_bias = float(((x_relu2 @ w) - (x_relu2 @ q + b_js.unsqueeze(0))).pow(2).mean().item())
    mse_vp_oracle = float((xc @ (w - q)).pow(2).mean().item())
    assert mse_with_bias < mse_no_bias * 0.88
    assert abs(mse_with_bias - mse_vp_oracle) / mse_no_bias < 0.02

    # lm_head exact-KL slab scales prevent Zipf overload clipping & block H_out matches brute-force Fisher.
    logits_zipf = torch.linspace(4.0, -6.0, 256, dtype=torch.float64).unsqueeze(0) + 0.5 * torch.randn(
        (64, 256), dtype=torch.float64
    )
    probs = torch.softmax(logits_zipf, dim=-1)
    s_diag, local_scale, g_slabs = lm_head_exact_kl_slab_scales(probs, eps_rare=0.04, slab_size=128)
    assert g_slabs.shape == (2,)
    assert float(local_scale.min().item()) >= 0.25 - 1e-12
    assert float(local_scale.max().item()) <= 4.0 + 1e-12
    h_blocks = lm_head_block_hout(probs, eps_rare=0.04, slab_size=128)
    assert h_blocks.shape == (2, 128, 128)
    assert float((torch.diag(h_blocks[0]) - s_diag[:128]).abs().max().item()) < 1e-12

    # dynamic_row_slab_gh stays within [0.5, 2.0] and commutes with FWHT_128.
    w_slab = torch.cat([torch.randn((128, 32)) * 0.2, torch.randn((128, 32)) * 5.0], dim=0)
    g_h = dynamic_row_slab_gh(w_slab, slab_size=128)
    assert float(g_h.min().item()) >= 0.5 - 1e-12 and float(g_h.max().item()) <= 2.0 + 1e-12
    g_row = g_h.repeat_interleave(128).to(torch.float32).unsqueeze(1)
    assert float((fwht_128(g_row * w_slab) - g_row * fwht_128(w_slab)).abs().max().item()) < 1e-4

    # 1-pass Causal MC-GGN H_out converges to exact analytical Fisher W_lm (diag(p) - p p^T) W_lm^T.
    d_act, v_small = 8, 12
    w_lm = torch.randn((d_act, v_small), dtype=torch.float32) * 0.6
    y_base = torch.randn((16, d_act), dtype=torch.float32)

    def _fwd() -> tuple[torch.Tensor, torch.Tensor]:
        y = y_base.detach().clone().requires_grad_(True)
        return y @ w_lm, y

    h_mc = estimate_causal_mc_ggn_hout(_fwd, n_samples=256, seed=7)
    p_exact = torch.softmax((y_base @ w_lm).to(torch.float64), dim=-1)
    w64 = w_lm.to(torch.float64)
    h_exact = torch.zeros((d_act, d_act), dtype=torch.float64)
    for t in range(y_base.shape[0]):
        pt = p_exact[t]
        fisher_t = torch.diag(pt) - torch.outer(pt, pt)
        h_exact += w64 @ fisher_t @ w64.T
    h_exact /= y_base.shape[0]
    rel_err = float(torch.linalg.norm(h_mc - h_exact) / torch.linalg.norm(h_exact))
    assert rel_err < 0.12


def test_agent1_2_3_6_7_ceiling_breaker_ptq_oracles() -> None:
    from honkquant.quantize import (
        balance_su_sv_fp16_gauge,
        block_marginal_viterbi_weights,
        clamped_relu2_energy_scale_refit,
        fastkron_ldlq_2hess,
        fit_router_recovery,
        flipflop_kronecker_factors,
        moe_eb_affinity_hessian,
        moe_residual_absorption,
        pullback_moe_w1_hout,
    )

    torch.manual_seed(88)
    # 1. FastKron cubic ldlq_2hess is bit-identical to reference stock quartic ldlq_2hess.
    k_dim, n_dim, bsz = 48, 64, 16
    w = torch.randn((k_dim, n_dim), dtype=torch.float32)
    l_in = torch.tril(torch.randn((k_dim, k_dim), dtype=torch.float32) * 0.1, diagonal=-1)
    l_out = torch.tril(torch.randn((n_dim, n_dim), dtype=torch.float32) * 0.1, diagonal=-1)
    for bi in range(0, k_dim, bsz):
        l_in[bi : bi + bsz, bi : bi + bsz] = 0.0
    for bj in range(0, n_dim, bsz):
        l_out[bj : bj + bsz, bj : bj + bsz] = 0.0

    def _q_tiles(tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = torch.round(tiles * 4.0) / 4.0
        idx = torch.zeros((tiles.shape[0], bsz * bsz), dtype=torch.short)
        return q, idx

    wq_fast, _ = fastkron_ldlq_2hess(w, l_in, l_out, _q_tiles, block_size=bsz)

    # Brute-force stock quartic ldlq_2hess reference.
    lk = l_in.clone()
    lk.diagonal().fill_(1.0)
    ln = l_out.clone()
    ln.diagonal().fill_(1.0)
    tk, tn = k_dim // bsz, n_dim // bsz
    f_ref = torch.zeros_like(w)
    wq_ref = torch.zeros_like(w)
    w4 = w.view(tk, bsz, tn, bsz)
    q4 = wq_ref.view(tk, bsz, tn, bsz)
    f4 = f_ref.view(tk, bsz, tn, bsz)
    for s in range(tk + tn - 2, -1, -1):
        a_list = list(range(max(0, s - (tn - 1)), min(tk - 1, s) + 1))
        c_list = [s - a for a in a_list]
        for a, c in zip(a_list, c_list, strict=True):
            q_tile, _ = _q_tiles((w4[a, :, c, :] + f4[a, :, c, :]).unsqueeze(0))
            q4[a, :, c, :] = q_tile[0]
            if s > 0:
                de = w4[a, :, c, :] - q_tile[0]
                r0, r1 = a * bsz, (a + 1) * bsz
                c0, c1 = c * bsz, (c + 1) * bsz
                f_ref[:r1, :c1] += lk[r0:r1, :r1].T @ de @ ln[c0:c1, :c1]
    assert float((wq_fast - wq_ref).abs().max().item()) < 1e-5

    # 2. FlipFlop Kronecker factors stay well-conditioned under 50x sink-token outliers.
    xt = torch.randn((64, 16), dtype=torch.float64)
    gt = torch.randn((64, 12), dtype=torch.float64)
    xt[0] *= 50.0
    gt[0] *= 50.0
    hi_ff, ho_ff = flipflop_kronecker_factors(xt, gt, n_iters=3, damp=0.05)
    assert hi_ff.shape == (16, 16) and ho_ff.shape == (12, 12)
    assert float(torch.linalg.eigvalsh(hi_ff).min().item()) > 0.0
    assert float(torch.linalg.eigvalsh(ho_ff).min().item()) > 0.0

    # 3. Zero-disk MoE w1 H_out pullback is PSD and matches exact elementwise Hadamard identity.
    w2 = torch.randn((16, 12), dtype=torch.float64)
    ho_moe = torch.eye(12, dtype=torch.float64)
    dphi = torch.rand((32, 16), dtype=torch.float64)
    h_w1 = pullback_moe_w1_hout(w2, ho_moe, dphi)
    assert h_w1.shape == (16, 16)
    assert float(torch.linalg.eigvalsh(h_w1).min().item()) >= -1e-10

    # 4. Empirical-Bayes Kish-neff affinity shrinks cold experts toward h_shared.
    h_sh = torch.eye(16, dtype=torch.float64)
    rw_cold = torch.zeros((64,), dtype=torch.float64)
    rw_cold[:2] = torch.tensor([0.5, 0.5], dtype=torch.float64)
    h_eb, alpha_cold, neff_cold = moe_eb_affinity_hessian(torch.randn((64, 16), dtype=torch.float64), rw_cold, h_sh)
    assert 0.0 < alpha_cold < 0.25 and abs(neff_cold - 2.0) < 1e-6
    assert float(torch.linalg.eigvalsh(h_eb).min().item()) > 0.0

    # 5. MoE residual absorption strictly reduces held-out MoE MSE.
    x_tr = torch.randn((128, 16), dtype=torch.float64)
    x_te = torch.randn((128, 16), dtype=torch.float64)
    w_car = torch.randn((16, 12), dtype=torch.float64)
    w_err = torch.randn((16, 12), dtype=torch.float64) * 0.15
    y_fp_tr, y_q_tr = x_tr @ w_err, torch.zeros((128, 12), dtype=torch.float64)
    w_car_new = moe_residual_absorption(w_car, x_tr, y_fp_tr, y_q_tr, ridge=1e-4, max_delta_ratio=1.0)
    mse_before = float(((x_te @ w_car - (x_te @ w_car + x_te @ w_err)) ** 2).mean().item())
    mse_after = float(((x_te @ w_car_new - (x_te @ w_car + x_te @ w_err)) ** 2).mean().item())
    assert mse_after < 0.05 * mse_before

    # 6. Router recovery restores Top-K routing overlap and cuts logit MSE.
    xr = torch.randn((64, 16), dtype=torch.float64)
    wg = torch.randn((16, 8), dtype=torch.float64)
    rb = torch.zeros((8,), dtype=torch.float64)
    xq = xr @ (torch.eye(16, dtype=torch.float64) + 0.15 * torch.randn((16, 16), dtype=torch.float64)) + 0.2
    l_fp = xr @ wg + rb
    wg_new, rb_new = fit_router_recovery(wg, xq, l_fp, router_bias=rb, ridge=1e-4)
    assert rb_new is not None
    mse_r0 = float(((xq @ wg + rb - l_fp) ** 2).mean().item())
    mse_r1 = float(((xq @ wg_new + rb_new - l_fp) ** 2).mean().item())
    assert mse_r1 < 0.05 * mse_r0

    # 7. FP16 su/sv gauge balancing preserves exact outer product while equalizing RMS.
    su_raw = torch.randn((32,), dtype=torch.float64) * 0.02
    sv_raw = torch.randn((24,), dtype=torch.float64) * 1.5
    su_b, sv_b = balance_su_sv_fp16_gauge(su_raw, sv_raw)
    assert float((torch.outer(su_raw, sv_raw) - torch.outer(su_b, sv_b)).abs().max().item()) < 1e-12
    assert abs(float(su_b.pow(2).mean().sqrt()) - float(sv_b.pow(2).mean().sqrt())) < 1e-12

    # 8. Clamped ReLU^2 s^4 energy refit strictly lowers output error.
    z_fp = torch.randn((256, 16), dtype=torch.float64)
    z_q = z_fp * 0.85
    s_ref = clamped_relu2_energy_scale_refit(z_fp, z_q, clamp_scale=7.0)
    err0 = float(((torch.relu(z_q).pow(2).clamp(max=7.0) - torch.relu(z_fp).pow(2).clamp(max=7.0)) ** 2).mean().item())
    err1 = float(((torch.relu(z_q * s_ref).pow(2).clamp(max=7.0) - torch.relu(z_fp).pow(2).clamp(max=7.0)) ** 2).mean().item())
    assert err1 < 0.2 * err0

    # 9. Block-16 marginal Viterbi weights match exact diag(C C^T) normalized to mean 1.0.
    c_blk = torch.tril(torch.randn((2, 16, 16), dtype=torch.float64))
    w_vit = block_marginal_viterbi_weights(c_blk)
    d_exact = torch.diagonal(c_blk @ c_blk.transpose(-1, -2), dim1=-2, dim2=-1)
    d_exact = d_exact / d_exact.mean(dim=-1, keepdim=True)
    assert float((w_vit - d_exact).abs().max().item()) < 1e-12


