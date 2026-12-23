"""Stage 3: Packed FP32 Hessian capture, EAQuant cold-expert supplement, shrinkage, and CoreQ.

Tier 1 module: imports only `specs` and stdlib/numpy/torch.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from .specs import ArchTrait

_EB_SHARED_ALLOWED_ROLES = frozenset(
    {
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "w1",
        "w3",
        "gate",
        "up",
    }
)

_KV_ROLE_TOKENS = ("k_proj", "v_proj", "kv_a", "kv_b", "k_a", "k_b", "k_norm", "v_norm")
_MASKABLE_ROLE_TOKENS = (
    "q_proj",
    "q_a",
    "q_b",
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up",
    "mlp",
    "fc1",
    "fc2",
    "ffn",
    "w1",
    "w2",
    "w3",
)


def pack_upper_tri(H: torch.Tensor) -> torch.Tensor:
    """Pack a symmetric [N, N] matrix into row-major 1D FP32 upper triangle [N*(N+1)//2]."""
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {tuple(H.shape)}")
    dim = H.shape[0]
    h32 = H.detach().to(torch.float32)
    out = torch.empty((dim * (dim + 1) // 2,), dtype=torch.float32, device=h32.device)
    offset = 0
    for i in range(dim):
        n_rem = dim - i
        row = 0.5 * (h32[i, i:] + h32[i:, i])
        out[offset : offset + n_rem] = row
        offset += n_rem
    return out


def unpack_upper_tri(packed: torch.Tensor, dim: int) -> torch.Tensor:
    """Unpack a row-major 1D FP32 upper triangle [dim*(dim+1)//2] into symmetric [dim, dim]."""
    if dim < 0:
        raise ValueError(f"dim must be non-negative, got {dim}")
    expected = dim * (dim + 1) // 2
    if packed.ndim != 1 or packed.numel() != expected:
        raise ValueError(
            f"Expected 1D tensor of length {expected} for dim={dim}, got shape {tuple(packed.shape)}"
        )
    p32 = packed.detach().to(torch.float32)
    out = torch.empty((dim, dim), dtype=torch.float32, device=p32.device)
    if dim == 0:
        return out
    offset = 0
    for i in range(dim):
        n_rem = dim - i
        row = p32[offset : offset + n_rem]
        out[i, i:] = row
        out[i:, i] = row
        offset += n_rem
    return out


def _adaptive_neff_quadratic_weights(router_w: torch.Tensor, min_neff_frac: float = 0.5) -> torch.Tensor:
    """Compute winsorized p_{t,e}^2 weights preserving Kish n_eff >= min_neff_frac * n_e."""
    n = router_w.numel()
    orig_dev = router_w.device
    if n == 0:
        return torch.empty(0, dtype=torch.float64, device=orig_dev)
    # Run the tiny 1D binary search on CPU to avoid 48 GPU-CPU syncs per expert.
    p = router_w.detach().to(device="cpu", dtype=torch.float64).clamp(min=0.0)
    w = p * p
    w_sum = float(w.sum().item())
    if w_sum <= 1e-18:
        return torch.ones(n, dtype=torch.float64, device=orig_dev)
    w_sq_sum = float((w * w).sum().item())
    neff = (w_sum * w_sum) / max(w_sq_sum, 1e-30)
    target = min_neff_frac * float(n)
    if neff >= target:
        return w.to(device=orig_dev)

    # Binary search winsorization cap c so Kish n_eff(clamp(w, max=c)) >= target.
    lo = float(w.min().item())
    hi = float(w.max().item())
    if hi <= lo + 1e-18:
        return torch.ones(n, dtype=torch.float64, device=orig_dev)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        wc = w.clamp(max=mid)
        s1 = float(wc.sum().item())
        s2 = float((wc * wc).sum().item())
        neff_mid = (s1 * s1) / max(s2, 1e-30)
        if neff_mid >= target:
            lo = mid
        else:
            hi = mid
    return w.clamp(max=lo).to(device=orig_dev)


def _unpack_router_output(
    router_out: Any,
    n_tok: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(router_out, tuple) and len(router_out) == 2:
        topk_ids, router_w = router_out
        topk_ids = topk_ids.detach().to(device=device, dtype=torch.long).reshape(n_tok, -1)
        router_w = router_w.detach().to(device=device, dtype=torch.float64).reshape(n_tok, -1)
        return topk_ids, router_w
    topk_ids = router_out.detach().to(device=device, dtype=torch.long).reshape(n_tok, -1)
    router_w = torch.ones_like(topk_ids, dtype=torch.float64)
    return topk_ids, router_w


def accumulate_moe_hessians_with_cold_supplement(
    router_fn: Callable[[torch.Tensor], Any],
    X_base: torch.Tensor,
    X_supp: torch.Tensor | None,
    num_experts: int,
    tau_min: int = 128,
) -> dict[str, Any]:
    """Synergy X4 EAQuant decoupled cold-expert supplemental Hessian pass.

    Pass 1 accumulates base Hessians using n_eff-gated hybrid routing weights:
    unweighted for n_e < 2 * d_in, and winsorized p_{t,e}^2 (Kish n_eff >= 0.5 * n_e)
    for n_e >= 2 * d_in.

    Pass 2 routes `X_supp` and streams tokens STRICTLY into cold experts with
    `base_counts[e] < tau_min` without modifying any hot expert's Hessian.

    Returns:
        Dict with keys `hessians` (list of [d_in, d_in] FP32 tensors), `h_shared`
        ([d_in, d_in] FP32 pooled layer Hessian), `n_eff` (list of float),
        `base_counts`, `supp_counts`, `total_counts`, and `cold_experts`.
    """
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    xb = X_base.detach().reshape(-1, X_base.shape[-1])
    t_base, d_in = xb.shape
    device = xb.device
    xb64 = xb.to(torch.float64)

    h_sum = [torch.zeros((d_in, d_in), dtype=torch.float64, device=device) for _ in range(num_experts)]
    w_sum = [0.0] * num_experts
    w_sq_sum = [0.0] * num_experts
    base_counts = [0] * num_experts
    supp_counts = [0] * num_experts

    h_shared = (xb64.T @ xb64) / max(1, t_base)

    # Pass 1: primary base calibration pack.
    if t_base > 0:
        topk_ids, router_w = _unpack_router_output(router_fn(xb), t_base, device)
        for e in range(num_experts):
            mask = topk_ids == e
            if not bool(mask.any()):
                continue
            tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
            n_e = int(tok_idx.numel())
            base_counts[e] = n_e
            xe = xb64[tok_idx]
            if n_e >= 2 * d_in:
                we = _adaptive_neff_quadratic_weights(router_w[tok_idx, slot_idx], min_neff_frac=0.5)
            else:
                we = torch.ones(n_e, dtype=torch.float64, device=device)
            xw = xe * torch.sqrt(we).unsqueeze(-1)
            h_sum[e] = h_sum[e] + (xw.T @ xw)
            w_sum[e] += float(we.sum().item())
            w_sq_sum[e] += float((we * we).sum().item())

    cold_experts = [e for e in range(num_experts) if base_counts[e] < tau_min]

    # Pass 2: decoupled supplemental static tokens strictly for cold experts.
    if cold_experts and X_supp is not None and X_supp.numel() > 0:
        xs = X_supp.detach().reshape(-1, d_in).to(device=device)
        t_supp = xs.shape[0]
        xs64 = xs.to(torch.float64)
        supp_ids, _ = _unpack_router_output(router_fn(xs), t_supp, device)
        for e in cold_experts:
            need = tau_min - base_counts[e]
            if need <= 0:
                continue
            mask = supp_ids == e
            if not bool(mask.any()):
                continue
            tok_idx, _ = torch.nonzero(mask, as_tuple=True)
            if tok_idx.numel() > need:
                tok_idx = tok_idx[:need]
            n_add = int(tok_idx.numel())
            supp_counts[e] = n_add
            xe = xs64[tok_idx]
            h_sum[e] = h_sum[e] + (xe.T @ xe)
            w_sum[e] += float(n_add)
            w_sq_sum[e] += float(n_add)

    hessians: list[torch.Tensor] = []
    n_eff: list[float] = []
    total_counts: list[int] = []
    for e in range(num_experts):
        total_counts.append(base_counts[e] + supp_counts[e])
        if w_sum[e] > 1e-18:
            he = h_sum[e] / w_sum[e]
            he = 0.5 * (he + he.T)
            hessians.append(he.to(torch.float32))
            n_eff.append((w_sum[e] * w_sum[e]) / max(w_sq_sum[e], 1e-30))
        else:
            hessians.append(torch.zeros((d_in, d_in), dtype=torch.float32, device=device))
            n_eff.append(0.0)

    h_shared_sym = 0.5 * (h_shared + h_shared.T)
    return {
        "hessians": hessians,
        "h_shared": h_shared_sym.to(torch.float32),
        "n_eff": n_eff,
        "base_counts": base_counts,
        "supp_counts": supp_counts,
        "total_counts": total_counts,
        "cold_experts": cold_experts,
    }


def shrink_eb_shared(
    H_expert: torch.Tensor,
    H_shared: torch.Tensor,
    n_eff: float,
    tau: float = 128.0,
    role: str = "gate_proj",
) -> torch.Tensor:
    """Empirical-Bayes shrinkage of an MoE expert Hessian toward layer-pooled H_shared.

    STRICTLY restricted to MoE gate_proj / up_proj (shared input hidden basis).
    Raises ValueError for down_proj or any non-gate/up role, where expert intermediate
    neuron bases are independent and shrink_lw_qis must be used instead.
    """
    role_norm = role.strip().lower()
    if "down" in role_norm or role_norm == "w2" or role_norm not in _EB_SHARED_ALLOWED_ROLES:
        raise ValueError(
            f"EB_Shared is strictly restricted to MoE gate_proj/up_proj (got role={role!r}); "
            "use shrink_lw_qis for down_proj."
        )
    if H_expert.shape != H_shared.shape or H_expert.ndim != 2 or H_expert.shape[0] != H_expert.shape[1]:
        raise ValueError(
            f"H_expert {tuple(H_expert.shape)} and H_shared {tuple(H_shared.shape)} must be matching square matrices"
        )

    n_val = max(0.0, float(n_eff))
    tau_val = max(1e-12, float(tau))
    lam = n_val / (n_val + tau_val)

    he64 = H_expert.detach().to(torch.float64)
    hs64 = H_shared.detach().to(device=he64.device, dtype=torch.float64)
    he64 = 0.5 * (he64 + he64.T)
    hs64 = 0.5 * (hs64 + hs64.T)

    h_eb = lam * he64 + (1.0 - lam) * hs64
    h_eb = 0.5 * (h_eb + h_eb.T)
    return h_eb.to(H_expert.dtype)


def shrink_lw_qis(
    H: torch.Tensor,
    n_eff: float,
    rank_guard: float = 1e-5,
) -> torch.Tensor:
    """FP64 symmetrized Ledoit-Wolf QIS with 1e-5 * lam_max rank guard + Kish-OAS fallback.

    Uses Ledoit-Wolf Quadratic-Inverse Shrinkage (QIS) for n_eff >= 20 and Kish-OAS
    fallback for n_eff < 20. Guarantees 0% FP32 Cholesky failure via the spectral
    rank_guard * lam_max eigenvalue floor.
    """
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square 2D Hessian, got shape {tuple(H.shape)}")
    p = H.shape[0]
    device = H.device
    out_dtype = H.dtype if H.is_floating_point() else torch.float32
    if p == 0:
        return torch.empty((0, 0), dtype=out_dtype, device=device)

    h64 = H.detach().to(torch.float64)
    h64 = 0.5 * (h64 + h64.T)
    eigvals, eigvecs = torch.linalg.eigh(h64)
    lam = eigvals.clamp(min=0.0)
    lam_max = float(lam[-1].item())
    if lam_max <= 1e-15:
        eye = torch.eye(p, dtype=torch.float64, device=device) * max(float(rank_guard), 1e-12)
        return eye.to(out_dtype)

    n = max(1.0, float(n_eff))
    rg = max(float(rank_guard), 1e-7)

    if n < 20.0:
        # Kish-OAS linear shrinkage fallback for low effective sample size.
        tr = float(lam.sum().item())
        mu = tr / float(p)
        tr_h2 = float((lam * lam).sum().item())
        num = (1.0 - 2.0 / p) * tr_h2 + tr * tr
        den = (n + 1.0 - 2.0 / p) * max(tr_h2 - (tr * tr) / p, 1e-18)
        rho = max(0.0, min(1.0, num / den))
        delta = (1.0 - rho) * lam + rho * mu
    else:
        # Ledoit-Wolf (2022) Quadratic-Inverse Shrinkage (QIS) in FP64.
        c = float(p) / n
        h_bw = (min(c * c, 1.0 / (c * c)) ** 0.35) / (float(p) ** 0.35)
        h_bw = max(1e-3, min(1.0, h_bw))

        def _chunked_qis_theta(inv_l_vec: torch.Tensor, bw: float, chunk: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
            m = inv_l_vec.numel()
            lj = inv_l_vec.unsqueeze(0)
            h2 = (bw * lj) * (bw * lj)
            theta_out = torch.empty((m,), dtype=inv_l_vec.dtype, device=inv_l_vec.device)
            htheta_out = torch.empty((m,), dtype=inv_l_vec.dtype, device=inv_l_vec.device)
            for s in range(0, m, chunk):
                e = min(s + chunk, m)
                li = inv_l_vec[s:e].unsqueeze(1)
                diff = lj - li
                denom = diff * diff + h2
                theta_out[s:e] = (lj * diff / denom).mean(dim=1)
                htheta_out[s:e] = (bw * lj * lj / denom).mean(dim=1)
            return theta_out, htheta_out

        if c < 1.0:
            lam_pos = lam.clamp(min=rg * lam_max)
            inv_l = 1.0 / lam_pos
            theta, htheta = _chunked_qis_theta(inv_l, h_bw)
            a_theta2 = theta * theta + htheta * htheta
            inv_delta = (
                ((1.0 - c) ** 2) * inv_l
                + 2.0 * c * (1.0 - c) * inv_l * theta
                + (c * c) * inv_l * a_theta2
            )
            delta = 1.0 / inv_delta.clamp(min=1e-18)
        else:
            k = min(p, max(1, int(math.floor(n))))
            lam_pos = lam[p - k :].clamp(min=rg * lam_max)
            inv_l = 1.0 / lam_pos
            theta, htheta = _chunked_qis_theta(inv_l, h_bw)
            a_theta2 = theta * theta + htheta * htheta
            delta_pos = 1.0 / (inv_l * a_theta2).clamp(min=1e-18)
            if p > k:
                delta_0_val = 1.0 / max((c - 1.0) * float(inv_l.mean().item()), 1e-18)
                delta_0_val = min(delta_0_val, float(delta_pos[0].item()))
                delta_null = torch.full((p - k,), delta_0_val, dtype=torch.float64, device=device)
                delta = torch.cat([delta_null, delta_pos], dim=0)
            else:
                delta = delta_pos

        # Trace-preserving rescaling (Ledoit-Wolf QIS Eq. 4.8).
        delta_sum = float(delta.sum().item())
        lam_sum = float(lam.sum().item())
        if delta_sum > 1e-18:
            delta = delta * (lam_sum / delta_sum)

    # Critical FP32 Cholesky rank guard: lam_min >= rank_guard * lam_max.
    d_max = float(delta.max().item())
    lam_floor = max(rg * d_max, 1e-12)
    delta = delta.clamp(min=lam_floor)

    h_qis = (eigvecs * delta.unsqueeze(0)) @ eigvecs.T
    h_qis = 0.5 * (h_qis + h_qis.T)
    return h_qis.to(out_dtype)


def apply_gdn_diag_damping(H: torch.Tensor, sigma_reg: float = 0.025) -> torch.Tensor:
    """Apply multiplicative diagonal damping diag(H) *= (1 + sigma_reg) for GDN out_proj."""
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square 2D Hessian, got shape {tuple(H.shape)}")
    out = 0.5 * (H.detach() + H.detach().T)
    out = out.clone()
    out.diagonal().mul_(1.0 + float(sigma_reg))
    return out


def apply_q_mask_k_keep(token_weights: torch.Tensor, role: str) -> torch.Tensor:
    """Mask BOS position 0 ONLY on q_proj / MLP roles, NEVER on k_proj / v_proj."""
    out = token_weights.detach().clone()
    if out.numel() == 0:
        return out
    role_norm = role.strip().lower()
    if role_norm in ("k", "v") or any(tok in role_norm for tok in _KV_ROLE_TOKENS):
        return out
    should_mask = role_norm == "q" or any(tok in role_norm for tok in _MASKABLE_ROLE_TOKENS)
    if not should_mask:
        return out
    if out.ndim == 1:
        out[0] = 0.0
    elif out.ndim == 2:
        out[:, 0] = 0.0
    else:
        out[..., 0] = 0.0
    return out


def compute_kronecker_coreq(
    X_q_cal: torch.Tensor,
    X_n_cal: torch.Tensor,
    W: torch.Tensor,
    H_out: torch.Tensor | None,
    sigma_reg: float = 0.025,
) -> tuple[torch.Tensor, float, torch.Tensor]:
    """Synergy X1 exact asymmetric upstream error cancellation (Kronecker-CoreQ).

    Given quantized upstream activations `X_q_cal`, clean reference activations `X_n_cal`,
    weight `W` ([d_in, d_out]), and output Hessian `H_out`, computes the closed-form
    asymmetric target `W_corr = W + alpha_kl * Delta_W` minimizing H_out-weighted
    downstream distortion, returning `(W_corr, alpha_kl, H_qq)`.
    """
    xq = X_q_cal.detach().to(torch.float64).reshape(-1, X_q_cal.shape[-1])
    xn = X_n_cal.detach().to(torch.float64).reshape(-1, X_n_cal.shape[-1])
    w64 = W.detach().to(torch.float64)
    if xq.shape != xn.shape:
        raise ValueError(f"X_q_cal {tuple(xq.shape)} and X_n_cal {tuple(xn.shape)} must match")
    t_count, d_in = xq.shape
    if w64.ndim != 2 or w64.shape[0] != d_in:
        raise ValueError(f"W shape {tuple(w64.shape)} incompatible with d_in={d_in}")
    d_out = w64.shape[1]

    inv_t = 1.0 / max(1, t_count)
    h_qq = (xq.T @ xq) * inv_t
    h_qq = 0.5 * (h_qq + h_qq.T)
    e_x = xn - xq
    h_qe = (xq.T @ e_x) * inv_t

    diag_mean = float(torch.diagonal(h_qq).mean().item())
    damp = max(float(sigma_reg) * max(diag_mean, 1e-12), 1e-12)
    h_qq_reg = h_qq + damp * torch.eye(d_in, dtype=torch.float64, device=xq.device)

    rhs = h_qe @ w64
    delta_w = torch.linalg.solve(h_qq_reg, rhs)

    # Optimal KL-weighted shrinkage alpha_kl in [0, 1] under H_out metric.
    r0 = e_x @ w64  # [T, d_out]
    d_corr = xq @ delta_w  # [T, d_out]
    if H_out is None:
        num = float((d_corr * r0).sum().item())
        den = float((d_corr * d_corr).sum().item())
    else:
        ho64 = H_out.detach().to(device=xq.device, dtype=torch.float64)
        if ho64.ndim == 1:
            if ho64.shape[0] != d_out:
                raise ValueError(f"1D H_out length {ho64.shape[0]} != d_out {d_out}")
            num = float((d_corr * r0 * ho64.unsqueeze(0)).sum().item())
            den = float((d_corr * d_corr * ho64.unsqueeze(0)).sum().item())
        elif ho64.ndim == 2:
            if ho64.shape != (d_out, d_out):
                raise ValueError(f"2D H_out shape {tuple(ho64.shape)} != ({d_out}, {d_out})")
            ho_sym = 0.5 * (ho64 + ho64.T)
            num = float((d_corr * (r0 @ ho_sym)).sum().item())
            den = float((d_corr * (d_corr @ ho_sym)).sum().item())
        else:
            raise ValueError(f"H_out must be 1D or 2D, got ndim={ho64.ndim}")

    alpha_kl = max(0.0, min(1.0, num / den)) if den > 1e-18 else 0.0
    w_corr = (w64 + alpha_kl * delta_w).to(W.dtype)
    return w_corr, float(alpha_kl), h_qq.to(torch.float32)


def concisequant_stage2_target(
    W: torch.Tensor,
    H: torch.Tensor,
    X_cal: torch.Tensor,
    delta_cal: torch.Tensor,
    v_refl: torch.Tensor,
    damp_frac: float = 0.01,
    traits: ArchTrait = ArchTrait.HAS_THINK_TOKENS,
) -> torch.Tensor:
    """Synergy X2 ConciseQuant Stage 2 (Eqs. 7-10) rank-1 down_proj shift.

    Gated strictly on `ArchTrait.HAS_THINK_TOKENS`: if absent, returns `W.clone()` unchanged.
    Computes the minimum-H-norm rank-1 shift `-u v_refl^T` eliminating systematic
    reflection-direction drift `delta_cal` along unit vector `v_refl`.
    """
    if ArchTrait.HAS_THINK_TOKENS not in traits:
        return W.detach().clone()

    w64 = W.detach().to(torch.float64)
    d_in, d_out = w64.shape
    h64 = H.detach().to(device=w64.device, dtype=torch.float64)
    h64 = 0.5 * (h64 + h64.T)
    x64 = X_cal.detach().to(device=w64.device, dtype=torch.float64).reshape(-1, d_in)
    t_count = x64.shape[0]
    v64 = v_refl.detach().to(device=w64.device, dtype=torch.float64).reshape(-1)
    if v64.shape[0] != d_out:
        raise ValueError(f"v_refl length {v64.shape[0]} != d_out {d_out}")

    v_norm = float(torch.linalg.vector_norm(v64).item())
    if v_norm <= 1e-12 or t_count == 0:
        return W.detach().clone()
    v_unit = v64 / v_norm

    dcal = delta_cal.detach().to(device=w64.device, dtype=torch.float64)
    if dcal.ndim == 2:
        r_t = dcal.reshape(t_count, d_out) @ v_unit
    elif dcal.ndim == 1 and dcal.shape[0] == t_count:
        r_t = dcal
    elif dcal.ndim == 1 and dcal.shape[0] == d_out:
        r_t = torch.full((t_count,), float(torch.dot(dcal, v_unit).item()), dtype=torch.float64, device=w64.device)
    else:
        raise ValueError(f"delta_cal shape {tuple(dcal.shape)} incompatible with T={t_count}, d_out={d_out}")

    diag_mean = float(torch.diagonal(h64).mean().item())
    damp = max(float(damp_frac) * max(diag_mean, 1e-12), 1e-12)
    h_damped = h64 + damp * torch.eye(d_in, dtype=torch.float64, device=w64.device)
    rhs = (x64.T @ r_t) / float(t_count)
    u = torch.linalg.solve(h_damped, rhs)

    w_target = w64 - torch.outer(u, v_unit)
    return w_target.to(W.dtype)


def moe_eb_shared_hessian(
    x_cat: torch.Tensor,
    router_w: torch.Tensor,
    H_shared: torch.Tensor,
    *,
    tau: float = 128.0,
    role: str = "gate_proj",
    winsor_q: float = 0.99,
) -> tuple[torch.Tensor, float]:
    """Compute empirical-Bayes MoE expert Hessian shrunk toward H_shared.

    Uses winsorized quadratic routing weights (with adaptive N_eff protection),
    computes the weighted empirical covariance H_exp, and delegates strictly to
    shrink_eb_shared (gate_proj/up_proj only). Zero-token experts return H_shared.
    """
    n_rows = int(router_w.numel())
    x_2d_raw = x_cat.detach().reshape(-1, x_cat.shape[-1])
    rw_raw = router_w.detach().reshape(-1)
    if x_2d_raw.shape[0] != n_rows:
        raise ValueError(
            f"x_cat rows ({x_2d_raw.shape[0]}) must match router_w length ({n_rows})"
        )
    if x_2d_raw.shape[1] != H_shared.shape[0] or H_shared.ndim != 2 or H_shared.shape[0] != H_shared.shape[1]:
        raise ValueError(
            f"x_cat dim ({x_2d_raw.shape[1]}) incompatible with H_shared shape {tuple(H_shared.shape)}"
        )

    rw_abs = rw_raw.to(torch.float32).abs()
    pos_mask = rw_abs > 1e-12
    if not bool(pos_mask.any()):
        # Validate role constraint even for zero-token cold experts.
        _ = shrink_eb_shared(H_shared, H_shared, n_eff=0.0, tau=tau, role=role)
        return H_shared.detach().clone(), 0.0

    # Filter BEFORE casting to working precision so giant [262k, D] activation matrices stay small.
    work_dt = torch.float32 if x_cat.is_cuda else torch.float64
    x_act = x_2d_raw[pos_mask].to(dtype=work_dt)
    w_pos = rw_abs[pos_mask].to(device=x_act.device, dtype=torch.float64)
    q_val = min(max(float(winsor_q), 0.5), 1.0)
    if q_val < 1.0 and w_pos.numel() > 1:
        cap = torch.quantile(w_pos, q_val)
        rw_clip = torch.clamp(w_pos, max=cap)
    else:
        rw_clip = w_pos

    w2 = _adaptive_neff_quadratic_weights(rw_clip)
    w_sum = float(w2.sum().item())
    if w_sum <= 1e-12:
        _ = shrink_eb_shared(H_shared, H_shared, n_eff=0.0, tau=tau, role=role)
        return H_shared.detach().clone(), 0.0

    w_sq_sum = float(w2.square().sum().item())
    n_eff = (w_sum * w_sum) / max(w_sq_sum, 1e-24)
    weights = (w2 / w_sum).to(device=x_act.device, dtype=work_dt).unsqueeze(1)
    x_w = x_act * weights
    h_exp = x_act.T @ x_w
    h_exp = 0.5 * (h_exp + h_exp.T)
    h_eb = shrink_eb_shared(
        h_exp.to(H_shared.dtype),
        H_shared,
        n_eff=n_eff,
        tau=tau,
        role=role,
    )
    return h_eb, float(n_eff)


__all__ = [
    "accumulate_moe_hessians_with_cold_supplement",
    "apply_gdn_diag_damping",
    "apply_q_mask_k_keep",
    "compute_kronecker_coreq",
    "concisequant_stage2_target",
    "moe_eb_shared_hessian",
    "pack_upper_tri",
    "shrink_eb_shared",
    "shrink_lw_qis",
    "unpack_upper_tri",
]
