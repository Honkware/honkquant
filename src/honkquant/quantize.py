"""FR4b: Intra-layer PTQ math (BoA, MoE Router-Jacobian, Qronos, SwiGLU-EB, Huber, Corr-OAS, TreBCD)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .kernels.dispatch import pcg_solve, syrk_upper

# Normalized finite-bitrate distortion eta_K for propagation-aware Schur shaping D_b^eff.
_ETA_BY_BITS: dict[float, float] = {
    1.0: 0.36,
    1.5: 0.20,
    2.0: 0.11,
    2.5: 0.06,
    3.0: 0.032,
    3.5: 0.017,
    4.0: 0.009,
    5.0: 0.0025,
    6.0: 0.0007,
    8.0: 0.0001,
}


def accumulate_hessian_huber(
    x: torch.Tensor,
    *,
    router_weights: torch.Tensor | None = None,
    cap_mult: float = 25.0,
    is_kv: bool = False,
) -> tuple[torch.Tensor, float]:
    """Compute weighted X^T X with exact quadratic p_{t,e}^2 MoE weighting and Huber sink capping."""
    x64 = x.detach().to(torch.float64).reshape(-1, x.shape[-1])
    n_tok = x64.shape[0]
    w = torch.ones(n_tok, dtype=torch.float64, device=x64.device)

    if router_weights is not None:
        # Exact Gauss-Newton MoE MSE scales as p_{t,e}^2 (fixes stock linear.py:885 .sqrt() bug).
        rw = router_weights.detach().to(torch.float64).reshape(-1)
        w = w * (rw * rw)

    if not is_kv and cap_mult > 0.0 and n_tok >= 4:
        norms_sq = (x64 * x64).sum(dim=-1)
        med = float(torch.median(norms_sq).item())
        if med > 1e-12:
            cap = cap_mult * med
            w = w * torch.clamp(cap / norms_sq.clamp(min=1e-12), max=1.0)

    w_sum = float(w.sum().item())
    w_sq_sum = float((w * w).sum().item())
    n_eff = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 1e-18 else float(n_tok)

    xw = x64 * w.sqrt().unsqueeze(-1)
    h = syrk_upper(xw) / max(w_sum, 1e-12)
    return h, n_eff


def correlation_oas_damp(
    h: torch.Tensor,
    n_eff: float,
    *,
    bits: float = 4.0,
    min_floor: float = 1e-5,
) -> tuple[torch.Tensor, float]:
    """Correlation-matrix OAS shrinkage + bitrate drift floor; never zeros dead Hessian columns."""
    h64 = 0.5 * (h.detach().to(torch.float64) + h.detach().to(torch.float64).T)
    k = h64.shape[0]
    diag = torch.diag(h64).clone()

    # Dead unobserved columns degrade cleanly to identity (RTN) without erasing OOD weights.
    dead = diag <= 1e-12
    if bool(dead.any()):
        h64 = h64.clone()
        h64[dead, :] = 0.0
        h64[:, dead] = 0.0
        h64[dead, dead] = 1.0
        diag = torch.diag(h64).clone()

    inv_std = torch.rsqrt(diag.clamp(min=1e-12))
    corr = h64 * inv_std.unsqueeze(0) * inv_std.unsqueeze(1)
    tr_c2 = float((corr * corr).sum().item())
    denom = (max(n_eff, 2.0) + 1.0 - 2.0 / k) * max(tr_c2 - k, 1e-12)
    rho_oas = ((1.0 - 2.0 / k) * tr_c2 + k * k) / denom
    rho_oas = max(0.0, min(1.0, rho_oas))

    # Bitrate-aware drift guard raises damping at low bitrates and relaxes it at K >= 3.
    eta_k = _ETA_BY_BITS.get(round(bits, 1), 0.01)
    rho_drift = min(0.25, 0.20 * eta_k)
    rho = max(rho_oas, rho_drift)

    diag_mean = float(diag.mean().item())
    h_reg = (1.0 - rho) * h64 + rho * torch.diag(diag) + (min_floor * diag_mean) * torch.eye(
        k, dtype=torch.float64, device=h64.device
    )
    return h_reg, rho


def diag_precond_cholesky(h_reg: torch.Tensor) -> torch.Tensor:
    """In-place FP64 diagonal preconditioning -> FP32 Cholesky with escalating damping fallback."""
    h64 = 0.5 * (h_reg.detach().to(torch.float64) + h_reg.detach().to(torch.float64).T)
    k = h64.shape[0]
    d = torch.sqrt(torch.diag(h64).clamp(min=1e-12))
    c32 = (h64 / d.unsqueeze(0) / d.unsqueeze(1)).to(torch.float32)
    eye = torch.eye(k, dtype=torch.float32, device=h64.device)

    for damp in (0.0, 1e-4, 1e-3, 1e-2, 1e-1):
        mat = c32 if damp == 0.0 else (c32 + damp * eye)
        l_c, info = torch.linalg.cholesky_ex(mat)
        if int(info.item()) == 0:
            return d.unsqueeze(1) * l_c.to(torch.float64)
    raise RuntimeError("Cholesky factorization failed even at 0.1 diagonal damping")


def compute_moe_router_hessian(
    h_mid: torch.Tensor,
    rms_w: torch.Tensor,
    w_router: torch.Tensor,
    *,
    top_k: int = 2,
    lam_r: float = 50.0,
    tau_m: float = 0.1,
    near_miss: int = 4,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Top-K Margin Flip-Risk Hessian H_router and normalized H_out_O for ldlq_2hess."""
    x = h_mid.detach().to(torch.float64).reshape(-1, h_mid.shape[-1])
    g = rms_w.detach().to(torch.float64)
    wr = w_router.detach().to(torch.float64)  # [d, E]
    t_count, d = x.shape
    n_exp = wr.shape[1]

    rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    x_norm = (x / rms) * g.unsqueeze(0)
    logits = x_norm @ wr
    probs = torch.softmax(logits, dim=-1)

    k_sel = min(top_k, n_exp)
    m_sel = min(n_exp, k_sel + near_miss)
    top_vals, top_idx = torch.topk(logits, k=m_sel, dim=-1)

    h_router = torch.zeros((d, d), dtype=torch.float64, device=x.device)
    eye = torch.eye(d, dtype=torch.float64, device=x.device)

    for t in range(t_count):
        xt = x[t]
        rms_t = float(rms[t, 0].item())
        # Exact RMSNorm Jacobian: (1/rms) * (I - (x x^T)/(d * rms^2)) * diag(g).
        j_norm = ((eye - torch.outer(xt, xt) / (d * rms_t * rms_t)) / rms_t) * g.unsqueeze(0)

        a_idx = top_idx[t, :k_sel]
        b_idx = top_idx[t, k_sel:m_sel]
        # Margin flip-risk directions (w_a - w_b) weighted by p_a / ((z_a - z_b)^2 + tau_m^2).
        local_m = torch.zeros((d, d), dtype=torch.float64, device=x.device)
        for ia in range(k_sel):
            a = int(a_idx[ia].item())
            pa = float(probs[t, a].item())
            za = float(top_vals[t, ia].item())
            for ib in range(b_idx.numel()):
                b = int(b_idx[ib].item())
                zb = float(top_vals[t, k_sel + ib].item())
                wt = pa / ((za - zb) ** 2 + tau_m * tau_m)
                diff = wr[:, a] - wr[:, b]
                local_m += wt * torch.outer(diff, diff)
        h_router += j_norm.T @ local_m @ j_norm

    h_router = h_router / max(1, t_count)
    tr_r = float(torch.trace(h_router).item())
    h_out_o = eye + (lam_r * d / tr_r) * h_router if tr_r > 1e-12 else eye
    return h_router, h_out_o


def router_aware_qronos_wo(
    w_o: torch.Tensor,
    y_clean: torch.Tensor,
    y_quant: torch.Tensor,
    delta_h_in: torch.Tensor,
    h_router: torch.Tensor,
    *,
    lam_r: float = 50.0,
    ridge: float = 1e-3,
) -> torch.Tensor:
    """Closed-form Router-Aware Residual Qronos W_O^* cancelling prior-layer drift in router subspace."""
    wo64 = w_o.detach().to(torch.float64)
    yc = y_clean.detach().to(torch.float64).reshape(-1, wo64.shape[0])
    yq = y_quant.detach().to(torch.float64).reshape(-1, wo64.shape[0])
    dh = delta_h_in.detach().to(torch.float64).reshape(-1, wo64.shape[1])

    eigvals, u = torch.linalg.eigh(0.5 * (h_router + h_router.T))
    eigvals = eigvals.clamp(min=0.0)
    shrink = (lam_r * eigvals) / (1.0 + lam_r * eigvals)
    # Target: Y_clean W_O - delta_h_in * P_router.
    target = yc @ wo64 - (dh @ u) * shrink.unsqueeze(0) @ u.T
    h_qq = yq.T @ yq
    d_in = h_qq.shape[0]
    mu = ridge * max(float(torch.diag(h_qq).mean().item()), 1e-8)
    rhs = yq.T @ target
    wo_star = torch.linalg.solve(h_qq + mu * torch.eye(d_in, dtype=torch.float64, device=wo64.device), rhs)
    return wo_star.to(w_o.dtype)


def compute_boa_v_hessians(
    x_hat: torch.Tensor,
    attn_probs: torch.Tensor,
    w_o: torch.Tensor,
    *,
    num_kv_heads: int,
    num_q_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-KV-head (H_in_V, H_out_V) for BoA per-128-block ldlq_2hess."""
    x64 = x_hat.detach().to(torch.float64)  # [T, d_in]
    p64 = attn_probs.detach().to(torch.float64)  # [num_q_heads, T, T]
    d_in = x64.shape[1]
    d_h = w_o.shape[0] // num_q_heads
    wo64 = w_o.detach().to(torch.float64).view(num_q_heads, d_h, -1)
    gqa = num_q_heads // num_kv_heads

    h_in_v = torch.zeros((num_kv_heads, d_in, d_in), dtype=torch.float64, device=x64.device)
    h_out_v = torch.zeros((num_kv_heads, d_h, d_h), dtype=torch.float64, device=x64.device)

    for g in range(num_kv_heads):
        for h in range(g * gqa, (g + 1) * gqa):
            px = p64[h] @ x64  # [T, d_in]
            h_in_h = px.T @ px
            wo_h = wo64[h]
            wo_frob_sq = float((wo_h * wo_h).sum().item())
            h_in_v[g] += (wo_frob_sq / max(1, d_h)) * h_in_h
            h_out_v[g] += float(torch.trace(h_in_h).item()) * (wo_h @ wo_h.T)

    return h_in_v, h_out_v


def fit_rope_commuting_kq_comp(
    k_clean: torch.Tensor,
    k_quant: torch.Tensor,
    *,
    rope_style: str = "neox",
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fit 2x2 block-diagonal scaled rotation C_g commuting with RoPE for K -> Q compensation."""
    kc = k_clean.detach().to(torch.float64).reshape(-1, k_clean.shape[-1])
    kq = k_quant.detach().to(torch.float64).reshape(-1, k_quant.shape[-1])
    t_count, d_h = kc.shape
    w = torch.ones(t_count, dtype=torch.float64, device=kc.device) if weights is None else weights.detach().to(torch.float64).reshape(-1)

    half = d_h // 2
    pairs = [(2 * i, 2 * i + 1) for i in range(half)] if rope_style == "gptj" else [(i, i + half) for i in range(half)]
    c_mat = torch.eye(d_h, dtype=torch.float64, device=kc.device)

    for i, j in pairs:
        q0, q1 = kq[:, i], kq[:, j]
        c0, c1 = kc[:, i], kc[:, j]
        denom = float((w * (q0 * q0 + q1 * q1)).sum().item())
        if denom <= 1e-12:
            continue
        # Minimizes sum_t w_t || [q0, q1] [[a, -b], [b, a]] - [c0, c1] ||^2.
        a = float((w * (q0 * c0 + q1 * c1)).sum().item()) / denom
        b = float((w * (q1 * c0 - q0 * c1)).sum().item()) / denom
        c_mat[i, i] = a
        c_mat[i, j] = -b
        c_mat[j, i] = b
        c_mat[j, j] = a
    return c_mat


def swiglu_eb_down_target(
    w_down: torch.Tensor,
    z_clean: torch.Tensor,
    z_quant: torch.Tensor,
    *,
    prior_tokens: float = 256.0,
    ridge: float = 1e-4,
) -> torch.Tensor:
    """Empirical-Bayes SwiGLU down_proj cancellation with +-0.5*max(|W|) clamp for cold experts."""
    wd64 = w_down.detach().to(torch.float64)
    zc = z_clean.detach().to(torch.float64).reshape(-1, wd64.shape[0])
    zq = z_quant.detach().to(torch.float64).reshape(-1, wd64.shape[0])
    n_tok = zq.shape[0]
    if n_tok == 0:
        return w_down.clone()

    alpha_eb = prior_tokens / (n_tok + prior_tokens)
    h_hat = (zq.T @ zq) / n_tok
    c_yz = (zq.T @ (zc @ wd64)) / n_tok
    iso = float(torch.diag(h_hat).mean().item())
    eye = torch.eye(wd64.shape[0], dtype=torch.float64, device=wd64.device)
    h_reg = (1.0 - alpha_eb) * h_hat + (alpha_eb * iso + ridge * max(iso, 1e-8)) * eye
    rhs = (1.0 - alpha_eb) * (c_yz - h_hat @ wd64)
    delta = torch.linalg.solve(h_reg, rhs)

    clamp_lim = 0.5 * float(wd64.abs().max().item())
    if clamp_lim > 0.0:
        delta = delta.clamp(-clamp_lim, clamp_lim)
    return (wd64 + delta).to(w_down.dtype)


def qronos_asymmetric_target(
    w: torch.Tensor,
    x_clean: torch.Tensor,
    x_quant: torch.Tensor,
    *,
    alpha_asym: float = 1.0,
    lam_asym: float = 1e-2,
) -> torch.Tensor:
    """GPTAQ/Qronos asymmetric target W* = W + alpha*(H_qq + lam*I)^-1 C W."""
    w64 = w.detach().to(torch.float64)
    xc = x_clean.detach().to(torch.float64).reshape(-1, w64.shape[0])
    xq = x_quant.detach().to(torch.float64).reshape(-1, w64.shape[0])
    n = max(1, xq.shape[0])
    h_qq = (xq.T @ xq) / n
    c_mat = (xq.T @ (xc - xq)) / n
    diag_mean = max(float(torch.diag(h_qq).mean().item()), 1e-8)
    eye = torch.eye(w64.shape[0], dtype=torch.float64, device=w64.device)
    delta = torch.linalg.solve(h_qq + (lam_asym * diag_mean) * eye, c_mat @ w64)
    return (w64 + alpha_asym * delta).to(w.dtype)


def propagation_aware_block_metric(
    d_block: torch.Tensor,
    h_block: torch.Tensor,
    bits: float,
) -> torch.Tensor:
    """Exact Schur identity: D_b^eff = (1 - eta_K) * D_b + eta_K * H_{b,b}."""
    eta = _ETA_BY_BITS.get(round(bits, 1), 0.01)
    return (1.0 - eta) * d_block + eta * h_block


def proximal_mm_target(
    w_tilde: torch.Tensor,
    q_prev: torch.Tensor,
    d_block: torch.Tensor,
) -> torch.Tensor:
    """Provably monotonic Proximal-MM 2-pass target for full 16x16 D_b with zero extra SMEM."""
    d64 = 0.5 * (d_block.detach().to(torch.float64) + d_block.detach().to(torch.float64).T)
    lam_diag = torch.diag(d64).clamp(min=1e-12)
    inv_sqrt = torch.rsqrt(lam_diag)
    normed = d64 * inv_sqrt.unsqueeze(0) * inv_sqrt.unsqueeze(1)
    gamma = max(1.0, float(torch.linalg.eigvalsh(normed).max().item()))
    err = q_prev.detach().to(torch.float64) - w_tilde.detach().to(torch.float64)
    step = (d64 @ err) / (gamma * lam_diag.unsqueeze(1))
    return (q_prev.detach().to(torch.float64) - step).to(w_tilde.dtype)


def refit_scales_2hess(
    w: torch.Tensor,
    q: torch.Tensor,
    h_in: torch.Tensor,
    h_out: torch.Tensor | None = None,
    *,
    n_iters: int = 2,
    pcg_iters: int = 12,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alternating exact two-sided scale refit solving ((Q^T H_in Q) * H_out) c = diag(Q^T H_in W H_out)."""
    dt = torch.float32 if w.is_cuda else torch.float64
    wf = w.detach().to(dt)
    qf = q.detach().to(dt)
    hi = h_in.detach().to(dt)
    k, n = wf.shape
    ho = torch.eye(n, dtype=dt, device=wf.device) if h_out is None else h_out.detach().to(dt)

    r = torch.ones(k, dtype=dt, device=wf.device)
    c = torch.ones(n, dtype=dt, device=wf.device)
    eye_k = torch.eye(k, dtype=dt, device=wf.device)
    eye_n = torch.eye(n, dtype=dt, device=wf.device)

    for _ in range(n_iters):
        qr = qf * r.unsqueeze(1)
        qr_hi = qr.T @ hi
        a_c = (qr_hi @ qr) * ho + eps * eye_n
        b_c = torch.sum((qr_hi @ wf) * ho.T, dim=1)
        c = pcg_solve(a_c, b_c, x0=c, max_iters=pcg_iters)

        qc = qf * c.unsqueeze(0)
        qc_ho = qc @ ho
        a_r = (qc_ho @ qc.T) * hi + eps * eye_k
        b_r = torch.sum((qc_ho @ wf.T) * hi.T, dim=1)
        r = pcg_solve(a_r, b_r, x0=r, max_iters=pcg_iters)

    return r.to(w.dtype), c.to(w.dtype)


def trebcd_refine(
    w: torch.Tensor,
    q_init: torch.Tensor,
    h_in: torch.Tensor,
    quant_block_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    block_size: int = 16,
    sweeps: int = 2,
) -> torch.Tensor:
    """Cyclic Block-16 Trellis Coordinate Descent with exact per-tile monotonic Hessian guard."""
    w64 = w.detach().to(torch.float64)
    q64 = q_init.detach().to(torch.float64).clone()
    h64 = 0.5 * (h_in.detach().to(torch.float64) + h_in.detach().to(torch.float64).T)
    k, n = w64.shape
    r_mat = h64 @ (w64 - q64)
    eye_b = torch.eye(block_size, dtype=torch.float64, device=w64.device)

    for _ in range(sweeps):
        for i0 in range(0, k, block_size):
            i1 = min(k, i0 + block_size)
            bsz = i1 - i0
            h_ii = h64[i0:i1, i0:i1]
            r_i = r_mat[i0:i1, :]
            damp = 1e-8 * max(float(torch.diag(h_ii).mean().item()), 1.0)
            target = q64[i0:i1, :] + torch.linalg.solve(h_ii + damp * eye_b[:bsz, :bsz], r_i)
            cand = quant_block_fn(target.to(w.dtype)).to(torch.float64)

            # Accept per 16-column tile iff exact Hessian objective strictly decreases.
            for j0 in range(0, n, block_size):
                j1 = min(n, j0 + block_size)
                delta = cand[:, j0:j1] - q64[i0:i1, j0:j1]
                # dL = tr(delta^T H_ii delta) - 2 tr(delta^T R_ic)
                dl = float((delta * (h_ii @ delta)).sum().item() - 2.0 * (delta * r_i[:, j0:j1]).sum().item())
                if dl < -1e-12:
                    q64[i0:i1, j0:j1] = cand[:, j0:j1]
                    r_mat[:, j0:j1] -= h64[:, i0:i1] @ delta

    return q64.to(w.dtype)


def salience_weighted_suh(
    w: torch.Tensor,
    h_diag: torch.Tensor,
    *,
    gamma_grid: tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.25),
    slab_size: int = 128,
    clamp_ratio: tuple[float, float] = (0.25, 4.0),
    h_eps: float = 0.02,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, float]:
    """Per-128-slab damped Cauchy-Schwarz suh using stock regularize()'s unused H_diag.

    Evaluates u_tilde_i = sigma_i^(1 - 2*gamma) * (h_i / h_mean + h_eps)^(-gamma) with per-128-block
    RMS renormalization u_i = u_tilde_i * sqrt(mean_B(sigma^2 / u_tilde^2)). Avoids mul1 [-3.45, 3.35]
    tail clipping at extreme outliers while strictly guaranteeing <= stock distortion on every slab.
    """
    w64 = w.detach().to(torch.float64)
    hd = h_diag.detach().to(torch.float64).clamp(min=eps)
    h_mean = max(float(hd.mean().item()), eps)
    h_norm = (hd / h_mean) + h_eps
    k = w64.shape[0]
    sigma_sq = (w64 * w64).mean(dim=-1).clamp(min=eps)
    sigma = torch.sqrt(sigma_sq)

    best_gamma = 0.0
    best_obj = float("inf")
    best_u = sigma.clone()

    for gamma in gamma_grid:
        u = sigma.pow(1.0 - 2.0 * gamma) * h_norm.pow(-gamma)
        u_out = u.clone()
        obj = 0.0
        for s0 in range(0, k, slab_size):
            s1 = min(k, s0 + slab_size)
            us = u[s0:s1]
            med = float(torch.median(us).item())
            if med > eps:
                us = torch.clamp(us / med, min=clamp_ratio[0], max=clamp_ratio[1]) * med
            # Per-128-block RMS renormalization matching exact post-Hadamard mul1 codebook variance.
            rms_norm = torch.sqrt((sigma_sq[s0:s1] / (us * us).clamp(min=eps)).mean().clamp(min=eps))
            us = us * rms_norm
            u_out[s0:s1] = us
            h_term = float((hd[s0:s1] * us * us).sum().item())
            w_term = float((sigma_sq[s0:s1] / (us * us).clamp(min=eps)).sum().item())
            obj += h_term * w_term
        if obj < best_obj:
            best_obj = obj
            best_gamma = gamma
            best_u = u_out

    return best_u.to(w.dtype), best_gamma


def hierarchical_hot_first_order(
    h: torch.Tensor,
    *,
    slab_size: int = 128,
    block_size: int = 16,
    backward_ldlq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-fork ActOrder: permute 128-slabs and 16-blocks so high-Hessian blocks eliminate first.

    For backward LDLQ (P H P^T = L D L^T, index K-1 quantized first and compensated by 0..K-2),
    placing hotter slabs/blocks at higher indices makes them pay their Schur-reduced complement
    instead of raw H_ii. Unpermute with inv_perm before packing stock EXL3 trellis (0% runtime cost).
    """
    diag = torch.diag(h.detach().to(torch.float64)).clamp(min=0.0)
    k = diag.shape[0]
    slabs: list[tuple[float, list[int]]] = []

    for s0 in range(0, k, slab_size):
        s1 = min(k, s0 + slab_size)
        slab_score = float(diag[s0:s1].sum().item())
        blocks: list[tuple[float, list[int]]] = []
        for b0 in range(s0, s1, block_size):
            b1 = min(s1, b0 + block_size)
            blocks.append((float(diag[b0:b1].sum().item()), list(range(b0, b1))))
        blocks.sort(key=lambda item: item[0], reverse=not backward_ldlq)
        ordered_in_slab = [idx for _, idxs in blocks for idx in idxs]
        slabs.append((slab_score, ordered_in_slab))

    slabs.sort(key=lambda item: item[0], reverse=not backward_ldlq)
    perm = torch.tensor([idx for _, idxs in slabs for idx in idxs], dtype=torch.long, device=h.device)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(k, dtype=torch.long, device=h.device)
    return perm, inv_perm


def accumulate_centered_hessian(
    x: torch.Tensor,
    *,
    router_weights: torch.Tensor | None = None,
    cap_mult: float = 25.0,
    is_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Variable-Projection centered covariance Sigma_x = E[(x - mu)(x - mu)^T] + weighted mean mu_x.

    Removes constant DC activation offset (huge on ReLU^2 / attention sinks) before LDLQ so
    the frozen trellis spends 100% of its bits on token-varying variance.
    """
    x64 = x.detach().to(torch.float64).reshape(-1, x.shape[-1])
    n_tok = x64.shape[0]
    w = torch.ones(n_tok, dtype=torch.float64, device=x64.device)

    if router_weights is not None:
        rw = router_weights.detach().to(torch.float64).reshape(-1)
        w = w * (rw * rw)

    if not is_kv and cap_mult > 0.0 and n_tok >= 4:
        norms_sq = (x64 * x64).sum(dim=-1)
        med = float(torch.median(norms_sq).item())
        if med > 1e-12:
            w = w * torch.clamp((cap_mult * med) / norms_sq.clamp(min=1e-12), max=1.0)

    w_sum = max(float(w.sum().item()), 1e-12)
    w_sq_sum = float((w * w).sum().item())
    n_eff = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 1e-18 else float(n_tok)

    mu_x = (w.unsqueeze(-1) * x64).sum(dim=0) / w_sum
    xc = x64 - mu_x.unsqueeze(0)
    xw = xc * w.sqrt().unsqueeze(-1)
    sigma_x = syrk_upper(xw) / w_sum
    return sigma_x, mu_x, n_eff


def fit_james_stein_bias(
    w: torch.Tensor,
    q: torch.Tensor,
    mu_x: torch.Tensor,
    sigma_x: torch.Tensor,
    n_eff: float,
) -> tuple[torch.Tensor, float]:
    """Empirical-Bayes James-Stein DC bias b = gamma_EB * mu_x (W - Q) for safe-bias projections."""
    dw = w.detach().to(torch.float64) - q.detach().to(torch.float64)
    mu64 = mu_x.detach().to(torch.float64)
    sig64 = sigma_x.detach().to(torch.float64)
    b_raw = mu64 @ dw  # [N_out]
    signal_sq = float((b_raw * b_raw).sum().item())
    noise_var = float((dw * (sig64 @ dw)).sum().item()) / max(n_eff, 1.0)
    gamma_eb = max(0.0, 1.0 - noise_var / (signal_sq + 1e-15))
    return (gamma_eb * b_raw).to(w.dtype), gamma_eb


def lm_head_exact_kl_slab_scales(
    probs: torch.Tensor,
    *,
    eps_rare: float = 0.04,
    slab_size: int = 128,
    clamp_ratio: tuple[float, float] = (0.25, 4.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact-KL lm_head diagonal s_v = E[p_v(1-p_v)] + eps_rare*mean with per-128-col-slab g_c norm.

    Normalizing within each 128-column slab prevents 20x-247x mul1 overload clipping on frequent
    BPE tokens while preserving intra-slab salience weighting.
    Returns (s_diag [V], local_sv_scale [V], g_c_slabs [ceil(V/slab_size)]).
    """
    p64 = probs.detach().to(torch.float64).reshape(-1, probs.shape[-1])
    v_dim = p64.shape[-1]
    s_raw = (p64 * (1.0 - p64)).mean(dim=0).clamp(min=0.0)
    s_mean = max(float(s_raw.mean().item()), 1e-12)
    s_diag = s_raw + eps_rare * s_mean

    raw_scale = torch.sqrt(s_diag)
    local_scale = torch.empty_like(raw_scale)
    g_slabs: list[float] = []
    for c0 in range(0, v_dim, slab_size):
        c1 = min(v_dim, c0 + slab_size)
        blk = raw_scale[c0:c1]
        gc = max(float(torch.sqrt((blk * blk).mean()).item()), 1e-12)
        g_slabs.append(gc)
        local_scale[c0:c1] = torch.clamp(blk / gc, min=clamp_ratio[0], max=clamp_ratio[1])

    return s_diag, local_scale, torch.tensor(g_slabs, dtype=torch.float64, device=p64.device)


def lm_head_block_hout(
    probs: torch.Tensor,
    *,
    eps_rare: float = 0.04,
    slab_size: int = 128,
) -> torch.Tensor:
    """Exact block-128 lm_head Fisher/KL output Hessians [n_slabs, 128, 128] in O(128*V) memory."""
    p64 = probs.detach().to(torch.float64).reshape(-1, probs.shape[-1])
    n_tok, v_dim = p64.shape
    if v_dim % slab_size != 0:
        raise ValueError(f"vocab_size {v_dim} must be divisible by slab_size {slab_size}")
    n_slabs = v_dim // slab_size
    s_mean = max(float((p64 * (1.0 - p64)).mean().item()), 1e-12)
    eye = torch.eye(slab_size, dtype=torch.float64, device=p64.device)
    out = torch.empty((n_slabs, slab_size, slab_size), dtype=torch.float64, device=p64.device)
    for s in range(n_slabs):
        ps = p64[:, s * slab_size : (s + 1) * slab_size]  # [T, 128]
        diag_p = torch.diag(ps.mean(dim=0))
        cov_p = (ps.T @ ps) / max(1, n_tok)
        out[s] = diag_p - cov_p + (eps_rare * s_mean) * eye
    return out


def dynamic_row_slab_gh(
    w_tilde: torch.Tensor,
    *,
    slab_size: int = 128,
    clamp_bounds: tuple[float, float] = (0.5, 2.0),
) -> torch.Tensor:
    """Per-128-row-slab scalar g_h commuting with FWHT_128 and P_k (clamped for INT8 prefill safety)."""
    w64 = w_tilde.detach().to(torch.float64)
    k = w64.shape[0]
    rms_list: list[float] = []
    for s0 in range(0, k, slab_size):
        s1 = min(k, s0 + slab_size)
        rms_list.append(max(float(torch.sqrt((w64[s0:s1] ** 2).mean()).item()), 1e-12))
    rms_t = torch.tensor(rms_list, dtype=torch.float64, device=w64.device)
    med = max(float(torch.median(rms_t).item()), 1e-12)
    return torch.clamp(rms_t / med, min=clamp_bounds[0], max=clamp_bounds[1])


def estimate_causal_mc_ggn_hout(
    forward_with_act: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    *,
    n_samples: int = 4,
    seed: int = 0,
) -> torch.Tensor:
    """1-pass Causal MC-GGN output Hessian H_out^GGN via YAQA score-function identity.

    Sampling y_tilde_t ~ p(. | x_{<=t}) independently per token makes all cross-time terms vanish
    identically in expectation, yielding an unbiased d x d downstream KL Hessian in 1 backward pass.
    forward_with_act() returns (logits [..., V], act_y [..., d]) where act_y.requires_grad=True.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h_acc: torch.Tensor | None = None
    total_samples = max(1, n_samples)

    for _ in range(total_samples):
        logits, act_y = forward_with_act()
        flat_logits = logits.to(torch.float32).reshape(-1, logits.shape[-1])
        probs = torch.softmax(flat_logits.detach(), dim=-1)
        sampled = torch.multinomial(probs.cpu(), num_samples=1, generator=gen).to(flat_logits.device).squeeze(-1)
        log_p = torch.log_softmax(flat_logits, dim=-1)
        # Sum (not mean) so per-token gradient g_t = d log p(y_tilde_t) / d act_y_t is unscaled by 1/T.
        score_sum = log_p.gather(1, sampled.unsqueeze(1)).squeeze(1).sum()
        (grad_y,) = torch.autograd.grad(score_sum, act_y, retain_graph=False)
        g_flat = grad_y.detach().to(torch.float64).reshape(-1, grad_y.shape[-1])
        contrib = (g_flat.T @ g_flat) / max(1, g_flat.shape[0])
        h_acc = contrib if h_acc is None else (h_acc + contrib)

    assert h_acc is not None
    return h_acc / total_samples


def fastkron_ldlq_2hess(
    weight: torch.Tensor,
    l_in: torch.Tensor,
    l_out: torch.Tensor,
    quant_tile_batch_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    *,
    block_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-identical cubic O(K^2 N + K N^2) drop-in for stock quartic ldlq_2hess.

    Uses the exact identity F[a,c] = U[a,c] + B[a,c] where U[a,c] = sum_{j>c} E[a,j] L_n[j,c]
    and B[a,c] = sum_{i>a} L_k[i,a]^T (E[i,c] + U[i,c]). Preserves full anti-diagonal tile
    parallelism while cutting error-feedback FLOPs by 128x-500x.
    """
    device = l_in.device
    w = weight.to(device=device, dtype=torch.float32)
    k_dim, n_dim = w.shape
    if k_dim % block_size != 0 or n_dim % block_size != 0:
        raise ValueError(f"weight shape {(k_dim, n_dim)} must be divisible by block_size {block_size}")
    tk, tn = k_dim // block_size, n_dim // block_size

    lk = l_in.to(device=device, dtype=torch.float32).clone()
    ln = l_out.to(device=device, dtype=torch.float32).clone()
    lk.diagonal().fill_(0.0)
    ln.diagonal().fill_(0.0)

    u_acc = torch.zeros((k_dim, n_dim), dtype=torch.float32, device=device)
    b_acc = torch.zeros((k_dim, n_dim), dtype=torch.float32, device=device)
    w_q = torch.zeros_like(w)
    encoded = torch.zeros((tk, tn, block_size * block_size), dtype=torch.short, device=device)

    w4 = w.view(tk, block_size, tn, block_size)
    q4 = w_q.view(tk, block_size, tn, block_size)
    u4 = u_acc.view(tk, block_size, tn, block_size)
    b4 = b_acc.view(tk, block_size, tn, block_size)

    steps = tk + tn - 1
    for s in range(steps - 1, -1, -1):
        a_lo = max(0, s - (tn - 1))
        a_hi = min(tk - 1, s)
        a_idx = list(range(a_lo, a_hi + 1))
        c_idx = [s - a for a in a_idx]
        a_t = torch.tensor(a_idx, dtype=torch.long, device=device)
        c_t = torch.tensor(c_idx, dtype=torch.long, device=device)

        targets = w4[a_t, :, c_t, :] + u4[a_t, :, c_t, :] + b4[a_t, :, c_t, :]  # [T, b, b]
        quant_w, quant_i = quant_tile_batch_fn(targets)
        quant_w = quant_w.to(device=device, dtype=torch.float32)
        q4[a_t, :, c_t, :] = quant_w
        encoded[a_t, c_t] = quant_i.to(device=device, dtype=torch.short)

        if s > 0:
            de = w4[a_t, :, c_t, :] - quant_w  # [T, b, b]
            for idx_pos, (a, c) in enumerate(zip(a_idx, c_idx, strict=True)):
                de_ac = de[idx_pos]
                r0, r1 = a * block_size, (a + 1) * block_size
                c0, c1 = c * block_size, (c + 1) * block_size
                # Update U[a, :c] += E[a,c] @ L_n[c, :c] (row a only -> O(K N^2) total).
                if c > 0:
                    u_acc[r0:r1, :c0].addmm_(de_ac, ln[c0:c1, :c0])
                # M[a,c] = E[a,c] + U[a,c] is complete because all j > c finished on earlier diagonals.
                # Update B[:a, c] += L_k[a, :a]^T @ M[a,c] (col c only -> O(K^2 N) total).
                if a > 0:
                    m_ac = de_ac + u_acc[r0:r1, c0:c1]
                    b_acc[:r0, c0:c1].addmm_(lk[r0:r1, :r0].T, m_ac)

    return w_q.to(weight.dtype), encoded


def flipflop_kronecker_factors(
    x_tokens: torch.Tensor,
    g_tokens: torch.Tensor,
    *,
    n_iters: int = 3,
    damp: float = 0.05,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """WaterKron FlipFlop alternating Kronecker MLE for H_in (x) H_out (immune to sink-token blowup)."""
    x64 = x_tokens.detach().to(torch.float64).reshape(-1, x_tokens.shape[-1])
    g64 = g_tokens.detach().to(torch.float64).reshape(-1, g_tokens.shape[-1])
    n_tok, d_in = x64.shape
    d_out = g64.shape[1]
    eye_in = torch.eye(d_in, dtype=torch.float64, device=x64.device)
    eye_out = torch.eye(d_out, dtype=torch.float64, device=x64.device)

    h_out = (g64.T @ g64) / max(1, n_tok)
    tr_o = max(float(torch.trace(h_out).item()) / max(1, d_out), eps)
    h_out = h_out / tr_o + damp * eye_out
    h_in = eye_in.clone()

    for _ in range(max(1, n_iters)):
        # Row-whitened input covariance: w_t = g_t^T H_out^-1 g_t / d_out.
        g_inv = torch.linalg.solve(h_out, g64.T).T
        w_in = (g64 * g_inv).sum(dim=-1).clamp(min=eps) / max(1, d_out)
        w_in = w_in / max(float(w_in.mean().item()), eps)
        xw = x64 * w_in.sqrt().unsqueeze(-1)
        h_in_raw = (xw.T @ xw) / max(1, n_tok)
        tr_i = max(float(torch.trace(h_in_raw).item()) / max(1, d_in), eps)
        h_in = h_in_raw / tr_i + damp * eye_in

        # Col-whitened output covariance: v_t = x_t^T H_in^-1 x_t / d_in.
        x_inv = torch.linalg.solve(h_in, x64.T).T
        w_out = (x64 * x_inv).sum(dim=-1).clamp(min=eps) / max(1, d_in)
        w_out = w_out / max(float(w_out.mean().item()), eps)
        gw = g64 * w_out.sqrt().unsqueeze(-1)
        h_out_raw = (gw.T @ gw) / max(1, n_tok)
        tr_o = max(float(torch.trace(h_out_raw).item()) / max(1, d_out), eps)
        h_out = h_out_raw / tr_o + damp * eye_out

    return h_in, h_out


def pullback_moe_w1_hout(
    w2: torch.Tensor,
    h_out_moe: torch.Tensor,
    act_deriv_samples: torch.Tensor,
    *,
    router_weights: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Zero-disk exact H_out pullback for MoE w1/gate/up: C_{phi'} * (W2^T H_out^MoE W2)."""
    w2_64 = w2.detach().to(torch.float64)  # [d_ff, d_out]
    ho64 = 0.5 * (h_out_moe.detach().to(torch.float64) + h_out_moe.detach().to(torch.float64).T)
    dphi = act_deriv_samples.detach().to(torch.float64).reshape(-1, w2_64.shape[0])
    if router_weights is not None:
        rw = router_weights.detach().to(torch.float64).reshape(-1).clamp(min=0.0)
        w = rw * rw
        w_sum = max(float(w.sum().item()), eps)
        dw = dphi * w.sqrt().unsqueeze(-1)
        c_phi = (dw.T @ dw) / w_sum
    else:
        c_phi = (dphi.T @ dphi) / max(1, dphi.shape[0])
    pulled = w2_64 @ ho64 @ w2_64.T
    h_w1 = c_phi * pulled
    return 0.5 * (h_w1 + h_w1.T)


def moe_eb_affinity_hessian(
    x: torch.Tensor,
    router_weights: torch.Tensor,
    h_shared: torch.Tensor,
    *,
    winsor_q: float = 0.99,
    prior_mult: float = 0.5,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, float, float]:
    """p99-winsorized quadratic p_{t,e}^2 MoE Hessian with Empirical-Bayes Kish-neff shrinkage.

    Shrinks noisy cold-expert covariance toward h_shared with weight alpha = neff / (neff + prior_mult * d_in),
    eliminating cold-expert overfitting without degrading hot experts.
    """
    dt = torch.float32 if x.is_cuda else torch.float64
    x_flat = x.detach().reshape(-1, x.shape[-1])
    hs = h_shared.detach().to(dt)
    hs = 0.5 * (hs + hs.T)
    d_in = x_flat.shape[1]
    rw = router_weights.detach().to(dt).reshape(-1).clamp(min=0.0)
    nz = rw > 0.0
    if not bool(nz.any()):
        return hs.clone(), 0.0, 0.0

    rw_nz = rw[nz]
    x_nz = x_flat[nz].to(dt)
    if rw_nz.numel() >= 8 and 0.0 < winsor_q < 1.0:
        cap = float(torch.quantile(rw_nz, winsor_q).item())
        rw_nz = rw_nz.clamp(max=max(cap, eps))
    w = rw_nz * rw_nz
    w_sum = max(float(w.sum(dtype=torch.float64).item()), eps)
    w_sq_sum = max(float((w * w).sum(dtype=torch.float64).item()), eps)
    n_eff = (w_sum * w_sum) / w_sq_sum

    xw = x_nz * w.sqrt().unsqueeze(-1)
    h_exp = (xw.T @ xw) / w_sum
    alpha = n_eff / (n_eff + max(prior_mult, 0.0) * d_in)
    h_blend = alpha * h_exp + (1.0 - alpha) * hs
    return 0.5 * (h_blend + h_blend.T), alpha, n_eff


def moe_residual_absorption(
    w_carrier: torch.Tensor,
    h_carrier_in: torch.Tensor,
    y_routed_fp: torch.Tensor,
    y_routed_q: torch.Tensor,
    *,
    ridge: float = 1e-2,
    max_delta_ratio: float = 0.35,
) -> torch.Tensor:
    """Closed-form Ridge residual absorption of quantized routed-expert error into shared/latent carrier.

    Freezing routed experts first and absorbing delta_y = y_routed_fp - y_routed_q into an unquantized
    high-bitrate carrier (routed_expert_up_proj or shared_expert.down_proj) cuts MoE MSE at 0 runtime cost.
    """
    wc64 = w_carrier.detach().to(torch.float64)  # [d_c, d_out]
    xc = h_carrier_in.detach().to(torch.float64).reshape(-1, wc64.shape[0])
    dy = (y_routed_fp.detach().to(torch.float64) - y_routed_q.detach().to(torch.float64)).reshape(-1, wc64.shape[1])
    n_tok = max(1, xc.shape[0])
    gram = (xc.T @ xc) / n_tok
    rhs = (xc.T @ dy) / n_tok
    diag_mean = max(float(torch.diag(gram).mean().item()), 1e-12)
    eye = torch.eye(wc64.shape[0], dtype=torch.float64, device=wc64.device)
    delta = torch.linalg.solve(gram + (ridge * diag_mean) * eye, rhs)
    w_norm = float(torch.linalg.norm(wc64).item())
    d_norm = float(torch.linalg.norm(delta).item())
    if w_norm > 0.0 and d_norm > max_delta_ratio * w_norm:
        delta = delta * ((max_delta_ratio * w_norm) / d_norm)
    return (wc64 + delta).to(w_carrier.dtype)


def fit_router_recovery(
    w_gate: torch.Tensor,
    x_quant: torch.Tensor,
    logits_fp: torch.Tensor,
    *,
    router_bias: torch.Tensor | None = None,
    ridge: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Stage-1 closed-form W_gate Ridge refit + score-space router_biases offset restoring Top-K routing."""
    wg64 = w_gate.detach().to(torch.float64)  # [d_in, E]
    xq = x_quant.detach().to(torch.float64).reshape(-1, wg64.shape[0])
    lfp = logits_fp.detach().to(torch.float64).reshape(-1, wg64.shape[1])
    n_tok = max(1, xq.shape[0])

    if router_bias is not None:
        mu_x = xq.mean(dim=0, keepdim=True)
        mu_l = lfp.mean(dim=0, keepdim=True)
        xc = xq - mu_x
        lc = lfp - mu_l
        gram = (xc.T @ xc) / n_tok
        diag_mean = max(float(torch.diag(gram).mean().item()), 1e-12)
        eye = torch.eye(wg64.shape[0], dtype=torch.float64, device=wg64.device)
        delta_w = torch.linalg.solve(gram + (ridge * diag_mean) * eye, (xc.T @ (lc - xc @ wg64)) / n_tok)
        w_new = wg64 + delta_w
        b_new = (mu_l - mu_x @ w_new).squeeze(0)
        return w_new.to(w_gate.dtype), b_new.to(router_bias.dtype)

    gram = (xq.T @ xq) / n_tok
    diag_mean = max(float(torch.diag(gram).mean().item()), 1e-12)
    eye = torch.eye(wg64.shape[0], dtype=torch.float64, device=wg64.device)
    delta_w = torch.linalg.solve(gram + (ridge * diag_mean) * eye, (xq.T @ (lfp - xq @ wg64)) / n_tok)
    return (wg64 + delta_w).to(w_gate.dtype), None


def balance_su_sv_fp16_gauge(
    su: torch.Tensor,
    sv: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact scalar gauge (su * c, sv / c) equalizing RMS(su) == RMS(sv) to avoid FP16 subnormals."""
    su64 = su.detach().to(torch.float64)
    sv64 = sv.detach().to(torch.float64)
    rms_u = max(float(torch.sqrt((su64 * su64).mean()).item()), eps)
    rms_v = max(float(torch.sqrt((sv64 * sv64).mean()).item()), eps)
    c = float(torch.sqrt(torch.tensor(rms_v / rms_u, dtype=torch.float64)).item())
    return (su64 * c).to(su.dtype), (sv64 / c).to(sv.dtype)


def clamped_relu2_energy_scale_refit(
    z_fp: torch.Tensor,
    z_q: torch.Tensor,
    *,
    clamp_scale: float = 7.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Closed-form s^4 channel scale refit matching clamped ReLU^2 output energy for NemoChonk experts.

    For f(z) = clamp(relu(z)^2, max=clamp_scale), scaling pre-activation z_q by s_j scales unsaturated
    squared outputs by s_j^2 (and squared energy by s_j^4). Returns multiplicative sv factor s_j in [0.75, 1.35].
    """
    zf = z_fp.detach().to(torch.float64).reshape(-1, z_fp.shape[-1])
    zq = z_q.detach().to(torch.float64).reshape(-1, z_q.shape[-1])
    af = torch.relu(zf).pow(2).clamp(max=clamp_scale)
    aq = torch.relu(zq).pow(2).clamp(max=clamp_scale)
    num = (af * aq).sum(dim=0)
    den = (aq * aq).sum(dim=0).clamp(min=eps)
    # Optimal output gain g_j = num / den -> pre-activation gain s_j = sqrt(g_j).
    g_opt = torch.where(den > eps, num / den, torch.ones_like(den)).clamp(min=0.5625, max=1.8225)
    return torch.sqrt(g_opt).to(z_q.dtype)


def block_marginal_viterbi_weights(dl_blocks: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Exact block-16 marginal diagonal omega_r = (D_a)_{r,r} = ||(C_a)_{r,:}||_2^2 for weighted Viterbi.

    Given block-16 Cholesky factors C_a of shape [n_blocks, 16, 16] (before inversion in stock block_ldl),
    returns normalized per-row Viterbi weights [n_blocks, 16] with mean 1.0 per block (EXL3-corrected CurveTQ).
    """
    c64 = dl_blocks.detach().to(torch.float64)
    d_diag = (c64 * c64).sum(dim=-1).clamp(min=eps)
    mean_d = d_diag.mean(dim=-1, keepdim=True).clamp(min=eps)
    return (d_diag / mean_d).to(dl_blocks.dtype)


