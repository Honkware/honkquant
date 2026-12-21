"""Stage 4: Non-conflicting EXL3 pre-gauges, (e/h)^(1/4) scale init, hot-first, KronRefit, and hooks.

Tier 2 module: imports only `specs`, `cuda_patch`, `hessian`, and stdlib/numpy/torch.
100% compatible with unmodified stock exllamav3 (mul1) checkpoints.
"""

from __future__ import annotations

import importlib
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from .cuda_patch import PATCH_MARKER
from .hessian import apply_gdn_diag_damping, compute_kronecker_coreq
from .specs import ArchTrait

FP16_OVERFLOW_LIMIT = 16376.0
_HOOK_LOCK = threading.RLock()
_ACTIVE_HOOKS: dict[int, dict[str, Any]] = {}


def _is_gdn_out_role(role: str) -> bool:
    r = role.strip().lower()
    return r == "gdn_out" or "gdn_out" in r or ("gdn" in r and "out_proj" in r)


def _walsh_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized n x n Walsh-Hadamard orthogonal matrix when n is a power of 2, else identity."""
    if n <= 0 or (n & (n - 1)) != 0:
        return torch.eye(max(n, 0), device=device, dtype=dtype)
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def _resolve_orth_matrix(h_mat: torch.Tensor | None, d_h: int, device: torch.device) -> torch.Tensor:
    if h_mat is None:
        return _walsh_hadamard(d_h, device=device, dtype=torch.float64)
    r64 = h_mat.detach().to(device=device, dtype=torch.float64)
    if r64.shape == (d_h, d_h):
        # Ensure exact orthogonality via polar/QR only if off-unitary; otherwise normalize scale.
        col_norm = torch.linalg.vector_norm(r64[:, 0])
        if abs(float(col_norm.item()) - 1.0) > 1e-3 and float(col_norm.item()) > 1e-12:
            r64 = r64 / col_norm
        gram_err = float((r64.T @ r64 - torch.eye(d_h, dtype=torch.float64, device=device)).abs().max().item())
        if gram_err > 1e-4:
            q, _ = torch.linalg.qr(r64)
            return q
        return r64
    return _walsh_hadamard(d_h, device=device, dtype=torch.float64)


def _compute_head_o_sensitivity(
    w_o: torch.Tensor,
    h_out: torch.Tensor | None,
    head_start: int,
    head_end: int,
    d_h: int,
) -> torch.Tensor:
    """Per-channel output sensitivity sum_{h in group} diag(W_O[h] H_out W_O[h]^T)."""
    device = w_o.device
    sens = torch.zeros(d_h, dtype=torch.float64, device=device)
    ho64 = None if h_out is None else h_out.detach().to(device=device, dtype=torch.float64)
    for h in range(head_start, head_end):
        wo_h = w_o[h * d_h : (h + 1) * d_h, :]
        if ho64 is None:
            sens = sens + (wo_h * wo_h).sum(dim=1)
        elif ho64.ndim == 1:
            sens = sens + ((wo_h * wo_h) * ho64.unsqueeze(0)).sum(dim=1)
        else:
            sens = sens + ((wo_h @ ho64) * wo_h).sum(dim=1)
    return sens


def compute_vo_equivalence_transform(
    W_V: torch.Tensor,
    W_O: torch.Tensor,
    V_cal_heads: torch.Tensor,
    H_out: torch.Tensor | None,
    n_q: int,
    n_kv: int,
    d_h: int,
    H128: torch.Tensor | None,
    traits: ArchTrait,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """3-way V <-> O equivalence transform (Synergy X1 Order A).

    MUST run BEFORE quantizing V and BEFORE Kronecker-CoreQ on O:
      1. HAS_V_NORM -> skip (per-head V RMSNorm breaks linear V <-> O equivalence).
      2. HAS_ATTN_GATE -> per-head diagonal M = diag(d) commuting with elementwise gate.
      3. Default -> Spectral Whitening M = D U lam^{-1/4} R with exact inverse on W_O.

    W_V has shape [d_in, n_kv * d_h], W_O has shape [n_q * d_h, d_out].
    V_cal_heads has shape [T, n_kv, d_h] (or [T, n_kv * d_h]).
    """
    if n_kv <= 0 or n_q <= 0 or n_q % n_kv != 0:
        raise ValueError(f"Invalid GQA head counts: n_q={n_q}, n_kv={n_kv}")
    if W_V.shape[1] != n_kv * d_h:
        raise ValueError(f"W_V out_dim {W_V.shape[1]} != n_kv * d_h ({n_kv * d_h})")
    if W_O.shape[0] != n_q * d_h:
        raise ValueError(f"W_O in_dim {W_O.shape[0]} != n_q * d_h ({n_q * d_h})")

    if ArchTrait.HAS_V_NORM in traits:
        return W_V.detach().clone(), W_O.detach().clone(), {"mode": "skip_v_norm", "transforms": None}

    device = W_V.device
    wv64 = W_V.detach().to(torch.float64).clone()
    wo64 = W_O.detach().to(device=device, dtype=torch.float64).clone()
    v_cal = V_cal_heads.detach().to(device=device, dtype=torch.float64)
    if v_cal.ndim in (2, 3):
        v_cal = v_cal.reshape(-1, n_kv, d_h)
    else:
        raise ValueError(f"V_cal_heads must be 2D or 3D, got shape {tuple(v_cal.shape)}")

    gqa = n_q // n_kv
    eps = 1e-12

    if ArchTrait.HAS_ATTN_GATE in traits:
        scales: list[torch.Tensor] = []
        for g in range(n_kv):
            vg = v_cal[:, g, :]  # [T, d_h]
            v_var = (vg * vg).mean(dim=0).clamp(min=eps)
            o_sens = _compute_head_o_sensitivity(wo64, H_out, g * gqa, (g + 1) * gqa, d_h).clamp(min=eps)
            d_g = (o_sens / v_var).pow(0.25)
            d_g = d_g / torch.exp(torch.log(d_g.clamp(min=eps)).mean())
            d_g = d_g.clamp(min=1.0 / 32.0, max=32.0)

            wv64[:, g * d_h : (g + 1) * d_h] = wv64[:, g * d_h : (g + 1) * d_h] * d_g.unsqueeze(0)
            inv_d = 1.0 / d_g
            for h in range(g * gqa, (g + 1) * gqa):
                wo64[h * d_h : (h + 1) * d_h, :] = wo64[h * d_h : (h + 1) * d_h, :] * inv_d.unsqueeze(1)
            scales.append(d_g.to(torch.float32))
        return (
            wv64.to(W_V.dtype),
            wo64.to(W_O.dtype),
            {"mode": "diagonal_attn_gate", "scales": scales},
        )

    # Default: Spectral Whitening M_g = D_g U_g lam_g^{-1/4} R, M_g^{-1} = R^T lam_g^{1/4} U_g^T D_g^{-1}.
    r_mat = _resolve_orth_matrix(H128, d_h, device)
    transforms: list[torch.Tensor] = []
    t_count = max(1, v_cal.shape[0])
    eye = torch.eye(d_h, dtype=torch.float64, device=device)

    for g in range(n_kv):
        vg = v_cal[:, g, :]  # [T, d_h]
        cov = (vg.T @ vg) / float(t_count)
        cov = 0.5 * (cov + cov.T)
        c_diag = torch.diagonal(cov).clamp(min=eps)
        ridge = max(1e-5 * float(c_diag.mean().item()), eps)
        cov_reg = cov + ridge * eye

        o_sens = _compute_head_o_sensitivity(wo64, H_out, g * gqa, (g + 1) * gqa, d_h).clamp(min=eps)
        d_g = (o_sens / c_diag).pow(0.25)
        d_g = d_g / torch.exp(torch.log(d_g.clamp(min=eps)).mean())
        d_g = d_g.clamp(min=1.0 / 16.0, max=16.0)
        inv_d = 1.0 / d_g

        # Eigendecompose D^{-1} Cov D^{-1} so M = D U lam^{-1/4} R whitens V_g accurately.
        cov_bal = (cov_reg * inv_d.unsqueeze(1)) * inv_d.unsqueeze(0)
        cov_bal = 0.5 * (cov_bal + cov_bal.T)
        eigvals, u_mat = torch.linalg.eigh(cov_bal)
        lam = eigvals.clamp(min=eps)
        lam_geom = torch.exp(torch.log(lam).mean())
        lam_norm = (lam / lam_geom.clamp(min=eps)).clamp(min=1e-4, max=1e4)
        lam_m14 = lam_norm.pow(-0.25)
        lam_p14 = lam_norm.pow(0.25)

        m_g = (d_g.unsqueeze(1) * u_mat) * lam_m14.unsqueeze(0) @ r_mat
        m_g_inv = (r_mat.T * lam_p14.unsqueeze(0)) @ (u_mat.T * inv_d.unsqueeze(0))

        wv64[:, g * d_h : (g + 1) * d_h] = wv64[:, g * d_h : (g + 1) * d_h] @ m_g
        for h in range(g * gqa, (g + 1) * gqa):
            wo64[h * d_h : (h + 1) * d_h, :] = m_g_inv @ wo64[h * d_h : (h + 1) * d_h, :]
        transforms.append(m_g.to(torch.float32))

    return (
        wv64.to(W_V.dtype),
        wo64.to(W_O.dtype),
        {"mode": "spectral_whitening", "transforms": transforms},
    )


def compute_lpt_permutation(
    W: torch.Tensor,
    block_energy_ratio: float,
    *,
    block_size: int = 128,
    threshold: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated LPT log(E_i) neuron permutation ONLY when block_energy_ratio > threshold (2.0).

    Returns `(perm, inv_perm)` of length `W.shape[0]`.
    """
    n = W.shape[0]
    device = W.device
    ident = torch.arange(n, dtype=torch.long, device=device)
    if float(block_energy_ratio) <= float(threshold) or n <= block_size:
        return ident, ident.clone()

    w64 = W.detach().to(torch.float64)
    energy = (w64 * w64).sum(dim=1)
    log_e = torch.log(energy.clamp(min=1e-12))
    scores = (log_e - log_e.min() + 1.0).cpu().tolist()

    num_blocks = (n + block_size - 1) // block_size
    capacities = [block_size] * num_blocks
    rem = n % block_size
    if rem != 0:
        capacities[-1] = rem

    order = sorted(range(n), key=lambda idx: scores[idx], reverse=True)
    bins: list[list[int]] = [[] for _ in range(num_blocks)]
    loads = [0.0] * num_blocks

    for idx in order:
        best_b = -1
        best_load = float("inf")
        for b in range(num_blocks):
            if len(bins[b]) < capacities[b] and loads[b] < best_load:
                best_load = loads[b]
                best_b = b
        bins[best_b].append(idx)
        loads[best_b] += scores[idx]

    perm_list = [idx for grp in bins for idx in grp]
    perm = torch.tensor(perm_list, dtype=torch.long, device=device)
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


def compute_eh14_scales_with_guards(
    W: torch.Tensor,
    H_damped: torch.Tensor,
    H_out: torch.Tensor | None,
    su_sign: torch.Tensor,
    sv_sign: torch.Tensor,
    had_r_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    x_max_abs: torch.Tensor | None = None,
    role: str = "",
    traits: ArchTrait = ArchTrait.NONE,
    block_energy_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute FP16 (su, sv) scales with (e/h)^(1/4), GDN RMS-equalize, ViT SINQ, and guards.

    Branches:
      - GDN out_proj: native FP16 suh RMS-equalize + out_scales="always".
      - ViT Damped SINQ (alpha=0.85, max_scale=32): gated STRICTLY on SPIKY_VIT and
        block_energy_ratio >= 2.0 (never applied to SPARSE_MOE).
      - Default: global Cauchy-Schwarz (e/h)^(1/4).

    Universal guards (all branches):
      - FP16 activation overflow clamp: |suh| * max|x| < 16376.
      - Dead-column/row 0.10 floor, and exact sv=0 on exact zero weight columns.
      - Symmetric RMS gauge balance without hard min-normal clamping.
      - Cast to FP16 before encoding.
    """
    w64 = W.detach().to(torch.float64)
    in_dim, out_dim = w64.shape
    device = w64.device
    eps = 1e-12

    h_in = H_damped.detach().to(device=device, dtype=torch.float64)
    h_diag = torch.diagonal(h_in).clamp(min=0.0) if h_in.ndim == 2 else h_in.reshape(in_dim).clamp(min=0.0)

    if H_out is not None:
        ho = H_out.detach().to(device=device, dtype=torch.float64)
        ho_diag = torch.diagonal(ho).clamp(min=eps) if ho.ndim == 2 else ho.reshape(out_dim).clamp(min=eps)
        ho_diag = ho_diag / ho_diag.mean().clamp(min=eps)
    else:
        ho_diag = torch.ones(out_dim, dtype=torch.float64, device=device)

    e_row = ((w64 * w64) * ho_diag.unsqueeze(0)).mean(dim=1)
    zero_col = w64.abs().amax(dim=0) == 0.0
    dead_row = (h_diag <= eps) | (e_row <= eps)

    is_gdn_out = _is_gdn_out_role(role)
    use_vit_sinq = (
        (ArchTrait.SPIKY_VIT in traits)
        and (ArchTrait.SPARSE_MOE not in traits)
        and (float(block_energy_ratio) >= 2.0)
        and (not is_gdn_out)
    )

    if is_gdn_out:
        branch = "gdn_out_rms_equalize"
        out_scales_mode = "always"
        su_mag = torch.rsqrt(h_diag.clamp(min=eps))
        alive = ~dead_row
        if bool(alive.any()):
            rms_u = torch.sqrt((su_mag[alive] * su_mag[alive]).mean().clamp(min=eps))
            su_mag = su_mag / rms_u
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))
    elif use_vit_sinq:
        branch = "vit_damped_sinq"
        out_scales_mode = "yaqa" if H_out is not None else "auto"
        alpha = 0.85
        max_scale = 32.0
        su_mag = torch.ones(in_dim, dtype=torch.float64, device=device)
        sv_mag = torch.ones(out_dim, dtype=torch.float64, device=device)
        alive_col = ~zero_col
        for _ in range(5):
            w_cur = w64 / (su_mag.unsqueeze(1) * sv_mag.clamp(min=eps).unsqueeze(0))
            r_rms = torch.sqrt((w_cur * w_cur).mean(dim=1).clamp(min=eps))
            r_geom = torch.exp(torch.log(r_rms).mean())
            su_mag = (su_mag * (r_rms / r_geom.clamp(min=eps)).pow(alpha)).clamp(1.0 / max_scale, max_scale)

            w_cur = w64 / (su_mag.unsqueeze(1) * sv_mag.clamp(min=eps).unsqueeze(0))
            c_rms = torch.sqrt((w_cur * w_cur).mean(dim=0).clamp(min=eps))
            if bool(alive_col.any()):
                c_geom = torch.exp(torch.log(c_rms[alive_col]).mean())
                sv_mag = (sv_mag * (c_rms / c_geom.clamp(min=eps)).pow(alpha)).clamp(1.0 / max_scale, max_scale)
        # Scale sv_mag to match residual weight magnitude.
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))
    else:
        branch = "eh14_global"
        out_scales_mode = "yaqa" if H_out is not None else "auto"
        su_mag = (e_row.clamp(min=eps) / h_diag.clamp(min=eps)).pow(0.25)
        alive = ~dead_row
        if bool(alive.any()):
            geom_u = torch.exp(torch.log(su_mag[alive].clamp(min=eps)).mean())
            su_mag = su_mag / geom_u.clamp(min=eps)
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))

    # Universal guard 1: dead-row / dead-col 0.10 relative floor (NO hard min-normal clamp),
    # and exact sv = 0 on exact zero columns.
    alive_row = ~dead_row
    if bool(alive_row.any()):
        u_floor = 0.10 * float(torch.median(su_mag[alive_row]).item())
        su_mag = torch.where(dead_row, torch.full_like(su_mag, max(u_floor, eps)), su_mag.clamp(min=max(u_floor, eps)))
    else:
        su_mag = torch.ones_like(su_mag)

    alive_col = ~zero_col
    if bool(alive_col.any()):
        v_med = float(torch.median(sv_mag[alive_col]).item())
        v_floor = 0.10 * v_med
        sv_mag = torch.where(alive_col, sv_mag.clamp(min=max(v_floor, eps)), torch.zeros_like(sv_mag))
    else:
        sv_mag = torch.zeros_like(sv_mag)

    # Universal guard 2: symmetric RMS gauge balance (without hard min-normal clamp).
    if bool(alive_col.any()):
        rms_u = max(float(torch.sqrt((su_mag * su_mag).mean()).item()), eps)
        rms_v = max(float(torch.sqrt((sv_mag[alive_col] * sv_mag[alive_col]).mean()).item()), eps)
        g = math.sqrt(rms_v / rms_u)
        su_mag = su_mag * g
        sv_mag = torch.where(alive_col, sv_mag / g, torch.zeros_like(sv_mag))

    # Universal guard 3: FP16 activation overflow clamp |suh| * max|x| < 16376.
    overflow_clamped = 0
    if x_max_abs is not None:
        xmax = x_max_abs.detach().to(device=device, dtype=torch.float64).reshape(in_dim).abs()
        # Leave small FP16 rounding margin below 16376.0 so post-cast |suh| * max|x| < 16376.
        max_allowed = (FP16_OVERFLOW_LIMIT * 0.999) / xmax.clamp(min=eps)
        clamped_mask = su_mag > max_allowed
        overflow_clamped = int(clamped_mask.sum().item())
        if overflow_clamped > 0:
            su_mag = torch.minimum(su_mag, max_allowed)

    # Optional Hadamard transform verification hook if caller supplied had_r_fn.
    had_applied = False
    if had_r_fn is not None:
        w_check = (w64 / su_mag.clamp(min=eps).unsqueeze(1)) / torch.where(
            alive_col, sv_mag.clamp(min=eps), torch.ones_like(sv_mag)
        ).unsqueeze(0)
        _ = had_r_fn(w_check.to(torch.float32))
        had_applied = True

    s_u = torch.where(su_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)
    s_v = torch.where(sv_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)

    su_fp16 = (su_mag * s_u).to(torch.float16)
    sv_fp16 = (sv_mag * s_v).to(torch.float16)
    if bool(zero_col.any()):
        sv_fp16[zero_col] = 0.0

    # Re-verify strict FP16 overflow guard after float16 rounding.
    if x_max_abs is not None:
        xmax32 = x_max_abs.detach().to(device=device, dtype=torch.float32).reshape(in_dim).abs()
        prod = su_fp16.abs().to(torch.float32) * xmax32
        over = prod >= FP16_OVERFLOW_LIMIT
        if bool(over.any()):
            safe_mag = torch.floor((FP16_OVERFLOW_LIMIT * 0.995) / xmax32[over].clamp(min=1e-12) * 1024.0) / 1024.0
            su_fp16[over] = (safe_mag * s_u[over].to(torch.float32)).to(torch.float16)

    meta = {
        "branch": branch,
        "out_scales_mode": out_scales_mode,
        "overflow_clamped_count": overflow_clamped,
        "dead_row_count": int(dead_row.sum().item()),
        "zero_col_count": int(zero_col.sum().item()),
        "had_applied": had_applied,
    }
    return su_fp16, sv_fp16, meta


def compute_block16_hot_first_order(
    H_damped: torch.Tensor,
    role: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pre-LDL block-16 hot-first permutation (descending diagonal block-16 energy).

    Synergy X1 saturation rule: returns identity permutation on `gdn_out`.
    Returns `(perm, inv_perm)` of length `n`.
    """
    n = H_damped.shape[0]
    device = H_damped.device
    ident = torch.arange(n, dtype=torch.long, device=device)
    if _is_gdn_out_role(role) or n < 16:
        return ident, ident.clone()

    diag = (
        torch.diagonal(H_damped.detach().to(torch.float64)).abs()
        if H_damped.ndim == 2
        else H_damped.detach().to(torch.float64).reshape(n).abs()
    )
    n_blocks = n // 16
    n_full = n_blocks * 16
    block_e = diag[:n_full].reshape(n_blocks, 16).sum(dim=1)
    block_order = torch.argsort(block_e, descending=True, stable=True)
    offsets = torch.arange(16, dtype=torch.long, device=device)
    perm_full = (block_order.unsqueeze(1) * 16 + offsets.unsqueeze(0)).reshape(-1)
    if n_full < n:
        perm = torch.cat([perm_full, torch.arange(n_full, n, dtype=torch.long, device=device)], dim=0)
    else:
        perm = perm_full
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


def _kronecker_loss(
    w_tgt: torch.Tensor,
    q: torch.Tensor,
    h_in: torch.Tensor,
    h_out: torch.Tensor | None,
    su: torch.Tensor,
    sv: torch.Tensor,
) -> float:
    e = (su.unsqueeze(1) * q) * sv.unsqueeze(0) - w_tgt
    he = h_in @ e
    if h_out is None:
        return float((e * he).sum().item())
    if h_out.ndim == 1:
        return float(((e * he) * h_out.unsqueeze(0)).sum().item())
    return float((he * (e @ h_out)).sum().item())


def refit_scales_kronecker_fp16(
    W_tgt: torch.Tensor,
    Q: torch.Tensor,
    H_in: torch.Tensor,
    H_out: torch.Tensor | None,
    su: torch.Tensor,
    sv: torch.Tensor,
    rounds: int = 2,
    su_max_abs: torch.Tensor | float | None = None,
    zero_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact multi-round H_out-coupled FP16 scale refit (one-way post-LDLQ boundary).

    Minimizes tr((diag(su) Q diag(sv) - W_tgt)^T H_in (diag(su) Q diag(sv) - W_tgt) H_out)
    in FP64, enforces `su_max_abs` and `zero_v`, casts to FP16, and guarantees monotonic
    non-increase of the exact Kronecker objective.
    """
    device = W_tgt.device
    w64 = W_tgt.detach().to(torch.float64)
    q64 = Q.detach().to(device=device, dtype=torch.float64)
    in_dim, out_dim = w64.shape

    hin64 = H_in.detach().to(device=device, dtype=torch.float64)
    if hin64.ndim == 1:
        hin64 = torch.diag(hin64)
    hin64 = 0.5 * (hin64 + hin64.T)

    if H_out is None:
        hout64 = None
    else:
        hout64 = H_out.detach().to(device=device, dtype=torch.float64)
        if hout64.ndim == 2:
            hout64 = 0.5 * (hout64 + hout64.T)

    if su_max_abs is None:
        su_cap = None
    elif isinstance(su_max_abs, (int, float)):
        su_cap = torch.full((in_dim,), float(su_max_abs), dtype=torch.float64, device=device)
    else:
        su_cap = su_max_abs.detach().to(device=device, dtype=torch.float64).reshape(in_dim).abs()

    zv_mask = None if zero_v is None else zero_v.detach().to(device=device, dtype=torch.bool).reshape(out_dim)

    def _project_fp16(u_vec: torch.Tensor, v_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u_c = u_vec.clone()
        v_c = v_vec.clone()
        if su_cap is not None:
            u_c = torch.clamp(u_c, min=-su_cap, max=su_cap)
        if zv_mask is not None:
            v_c = torch.where(zv_mask, torch.zeros_like(v_c), v_c)
        u16 = u_c.to(torch.float16)
        v16 = v_c.to(torch.float16)
        if su_cap is not None:
            over = u16.abs().to(torch.float64) > su_cap
            if bool(over.any()):
                # Round magnitude down toward zero in FP16 so |su_fp16| <= su_cap strictly.
                clipped = torch.sign(u_c[over]) * (su_cap[over] * 0.999)
                u16[over] = clipped.to(torch.float16)
        if zv_mask is not None:
            v16[zv_mask] = 0.0
        return u16, v16

    best_su16, best_sv16 = _project_fp16(
        su.detach().to(device=device, dtype=torch.float64).reshape(in_dim),
        sv.detach().to(device=device, dtype=torch.float64).reshape(out_dim),
    )
    best_loss = _kronecker_loss(w64, q64, hin64, hout64, best_su16.to(torch.float64), best_sv16.to(torch.float64))

    cur_su = best_su16.to(torch.float64)
    cur_sv = best_sv16.to(torch.float64)
    eye_u = torch.eye(in_dim, dtype=torch.float64, device=device)
    eye_v = torch.eye(out_dim, dtype=torch.float64, device=device)

    for _ in range(max(0, int(rounds))):
        # Step A: exact closed-form su update given cur_sv.
        b_mat = q64 * cur_sv.unsqueeze(0)
        if hout64 is None:
            b_ho = b_mat
        elif hout64.ndim == 1:
            b_ho = b_mat * hout64.unsqueeze(0)
        else:
            b_ho = b_mat @ hout64
        g_b = b_ho @ b_mat.T
        m_bw = b_ho @ w64.T
        a_u = hin64 * g_b
        a_u = 0.5 * (a_u + a_u.T)
        rhs_u = (hin64 * m_bw).sum(dim=1)
        ridge_u = max(1e-6 * float(torch.diagonal(a_u).abs().mean().item()), 1e-12)
        try:
            su_next = torch.linalg.solve(a_u + ridge_u * eye_u, rhs_u)
        except RuntimeError:
            su_next = cur_su
        if su_cap is not None:
            su_next = torch.clamp(su_next, min=-su_cap, max=su_cap)
        cur_su = su_next

        # Step B: exact closed-form sv update given cur_su.
        c_mat = cur_su.unsqueeze(1) * q64
        hc = hin64 @ c_mat
        if hout64 is not None and hout64.ndim == 2:
            g_c = c_mat.T @ hc
            m_cw = hc.T @ w64
            a_v = hout64 * g_c
            a_v = 0.5 * (a_v + a_v.T)
            rhs_v = (hout64 * m_cw).sum(dim=1)
            ridge_v = max(1e-6 * float(torch.diagonal(a_v).abs().mean().item()), 1e-12)
            try:
                sv_next = torch.linalg.solve(a_v + ridge_v * eye_v, rhs_v)
            except RuntimeError:
                sv_next = cur_sv
        else:
            # Diagonal H_out (or identity) decouples output columns exactly.
            num_v = (hc * w64).sum(dim=0)
            den_v = (c_mat * hc).sum(dim=0)
            sv_next = torch.where(den_v > 1e-12, num_v / den_v.clamp(min=1e-12), cur_sv)

        if zv_mask is not None:
            sv_next = torch.where(zv_mask, torch.zeros_like(sv_next), sv_next)
        cur_sv = sv_next

        cand_su16, cand_sv16 = _project_fp16(cur_su, cur_sv)
        cand_loss = _kronecker_loss(w64, q64, hin64, hout64, cand_su16.to(torch.float64), cand_sv16.to(torch.float64))
        if cand_loss <= best_loss:
            best_loss = cand_loss
            best_su16 = cand_su16
            best_sv16 = cand_sv16
            cur_su = best_su16.to(torch.float64)
            cur_sv = best_sv16.to(torch.float64)

    return best_su16, best_sv16


@dataclass(frozen=True, slots=True)
class Exl3HookConfig:
    """Configuration for stock exllamav3 runtime encode hooks."""

    enable_eh14: bool = True
    enable_overflow_guard: bool = True
    enable_kron_refit: bool = True
    enable_gdn_out: bool = True
    enforce_gate_up_lockstep: bool = True
    traits: ArchTrait = ArchTrait.NONE
    refit_rounds: int = 2
    overflow_limit: float = FP16_OVERFLOW_LIMIT
    eh14_cond_threshold: float = 1000.0


def _resolve_exl3_convert_module(target_module: Any) -> Any:
    if target_module is not None:
        return target_module
    for mod_name in (
        "exllamav3.modules.quant.exl3_lib.quantize",
        "exllamav3.conversion.convert",
        "exllamav3.conversion.quantize",
    ):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(
        "exllamav3 conversion module not found; pass `target_module` explicitly or install exllamav3."
    )


def _enforce_gate_up_lockstep(bpw_map: dict[str, float]) -> dict[str, float]:
    """Enforce K_gate == K_up hard constraint (exllamav3 Issue #502)."""
    out = dict(bpw_map)
    for key, val in list(out.items()):
        if "gate_proj" in key:
            up_key = key.replace("gate_proj", "up_proj")
            if up_key in out and out[up_key] != val:
                locked = max(float(val), float(out[up_key]))
                out[key] = locked
                out[up_key] = locked
    return out


def install_exl3_hooks(
    config: Exl3HookConfig | None = None,
    *,
    target_module: Any = None,
    role_resolver: Callable[[str], str] | None = None,
) -> dict[str, bool]:
    """Thread-safely install pack-llama v2 runtime hooks onto stock exllamav3 convert module.

    Hooks `regularize`, `refit_scales`, and `quantize_tiles` when present on `target_module`.
    Idempotent: re-installing updates configuration without double-wrapping original functions.
    """
    cfg = config or Exl3HookConfig()
    mod = _resolve_exl3_convert_module(target_module)
    mod_id = id(mod)

    with _HOOK_LOCK:
        entry = _ACTIVE_HOOKS.get(mod_id)
        if entry is None:
            originals: dict[str, Any] = {}
            for name in ("regularize", "refit_scales", "quantize_tiles"):
                if hasattr(mod, name):
                    originals[name] = getattr(mod, name)
            entry = {
                "module": mod,
                "originals": originals,
                "config": cfg,
                "calls": {"regularize_eh14": 0, "regularize_orig": 0, "refit_kron": 0},
            }
            _ACTIVE_HOOKS[mod_id] = entry
        else:
            entry["config"] = cfg
            originals = entry["originals"]

        hooked: dict[str, bool] = {
            "regularize": False,
            "refit_scales": False,
            "quantize_tiles": False,
            "cuda_patch_marker": bool(PATCH_MARKER),
        }

        if "regularize" in originals:
            orig_regularize = originals["regularize"]

            def _wrapped_regularize(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                role = str(kwargs.get("role", ""))
                if not role and role_resolver is not None and "name" in kwargs:
                    role = role_resolver(str(kwargs["name"]))

                # Real stock exllamav3 v1.7.5 positional signature:
                # regularize(weight, su, sv, quant_args, verbose, H_diag, pb, skip_g_scale=False, q_fallback=False)
                if (
                    active_cfg.enable_eh14
                    and len(args) >= 6
                    and isinstance(args[0], torch.Tensor)
                    and isinstance(args[3], dict)
                    and isinstance(args[5], torch.Tensor)
                    and hasattr(mod, "block_rms")
                    and hasattr(mod, "blockwise_preapply_had_r_")
                    and hasattr(mod, "blockwise_preapply_had_l_")
                ):
                    weight = args[0]
                    su_in = args[1]
                    sv_in = args[2]
                    quant_args = args[3]
                    verbose = bool(args[4])
                    H_diag = args[5]
                    pb = args[6] if len(args) >= 7 else kwargs.get("pb")
                    skip_g_scale = bool(args[7]) if len(args) >= 8 else bool(kwargs.get("skip_g_scale", False))
                    q_fallback = bool(args[8]) if len(args) >= 9 else bool(kwargs.get("q_fallback", False))

                    if not q_fallback and H_diag.numel() == weight.shape[0]:
                        h_chk = H_diag.detach().to(torch.float32).clamp(min=1e-12)
                        h_cond = float((h_chk.max() / h_chk.median().clamp(min=1e-12)).item())
                        use_eh14 = _is_gdn_out_role(role) or (h_cond >= active_cfg.eh14_cond_threshold)
                    else:
                        use_eh14 = False

                    if use_eh14:
                        had_k = int(getattr(mod, "had_k", 128))
                        had_n = int(getattr(mod, "had_n", 128))
                        codebook_scale = float(getattr(mod, "codebook_scale", 1.24371088))
                        force_out_scales = quant_args.get("apply_out_scales")
                        quant_args["out_scales_hessian"] = False
                        apply_out_scales = True if force_out_scales is None else bool(force_out_scales)

                        out_channel_scales = mod.block_rms(weight, dim=0, keepdim=True)
                        mean_out = float(out_channel_scales.mean().item())
                        if mean_out > 1e-30:
                            out_channel_scales = out_channel_scales / mean_out
                            quant_args["zeros"] = False
                            out_hessian_diag = quant_args.get("out_hessian_diag")
                            out_sensitivity = quant_args.get("out_sensitivity")
                            if out_hessian_diag is not None and force_out_scales is None and hasattr(mod, "sensitivity_out_scales"):
                                h_scales = mod.sensitivity_out_scales(out_channel_scales, out_hessian_diag)
                                if h_scales is not None:
                                    out_channel_scales = h_scales
                                    quant_args["out_scales_hessian"] = True
                            elif out_sensitivity is not None and force_out_scales is None and hasattr(mod, "out_scales_ratio"):
                                ratio = mod.out_scales_ratio(out_channel_scales, out_sensitivity)
                                max_ratio = float(getattr(mod, "out_scales_max_ratio", 1.05))
                                if ratio is not None:
                                    apply_out_scales = ratio <= max_ratio
                        else:
                            quant_args["zeros"] = True
                            if force_out_scales is not None:
                                apply_out_scales = True

                        zero_out_scales = out_channel_scales.abs() < 1e-30
                        sv = sv_in
                        if apply_out_scales:
                            out_channel_scales = out_channel_scales.clone()
                            out_channel_scales[zero_out_scales] = 0.1
                            sv = (sv * out_channel_scales + 1e-10).to(torch.float16).float()
                            sv = torch.where(zero_out_scales, torch.ones_like(sv), sv)

                        weight /= sv
                        if apply_out_scales:
                            sv = sv.clone()
                            sv[zero_out_scales] = 0.0

                        mod.blockwise_preapply_had_r_(weight, had_n)

                        # Synergy X1 proven (e/h)^(1/4) Cauchy-Schwarz suh + dead-row & FP16 overflow guard
                        rms_ref = mod.block_rms(weight, dim=1, keepdim=True)
                        e_u = weight.float().square().mean(dim=1, keepdim=True)
                        h_d = H_diag.detach().to(device=weight.device, dtype=torch.float32).clamp(min=1e-12)
                        h_norm = (h_d / h_d.mean().clamp(min=1e-12) + 0.02).view(-1, 1)
                        in_channel_scales = (e_u.clamp(min=1e-30) / h_norm).pow(0.25)
                        # Match global mean magnitude to block_rms so g_scale_gss stays centered
                        valid_rows = e_u >= 1e-30
                        if bool(valid_rows.any()):
                            scale_match = rms_ref[valid_rows].mean().clamp(min=1e-12) / in_channel_scales[valid_rows].mean().clamp(min=1e-12)
                            in_channel_scales = in_channel_scales * scale_match
                        in_channel_scales[~valid_rows] = 0.1

                        su = (su_in * in_channel_scales / (-codebook_scale) + 1e-10).float()
                        if active_cfg.enable_overflow_guard:
                            x_max_abs = quant_args.get("x_max_abs")
                            if isinstance(x_max_abs, torch.Tensor):
                                xmax = x_max_abs.detach().to(device=su.device, dtype=torch.float32).abs().view(-1, 1)
                            else:
                                # Conservative 12-sigma upper bound from H_diag when x_max_abs is absent
                                xmax = (h_d.sqrt() * 12.0).view(-1, 1)
                            su_lim = (active_cfg.overflow_limit * 0.995) / xmax.clamp(min=1e-12)
                            su = torch.clamp(su, min=-su_lim, max=su_lim)
                        su = su.to(torch.float16).float()
                        su = torch.where(su.abs() < 1e-12, torch.full_like(su, 1e-4), su)

                        weight /= su
                        mod.blockwise_preapply_had_l_(weight, had_k)

                        if not skip_g_scale and hasattr(mod, "g_scale_gss"):
                            g_scale, mse_scale = mod.g_scale_gss(weight, False, quant_args, pb=pb)
                        else:
                            g_scale = 1.0
                            mse_scale = None
                        weight *= g_scale
                        su = (su / g_scale).to(torch.float16).float()

                        if verbose:
                            print(f"     - [pack-llama (e/h)^1/4] su/sv std: {su.std().item():.6f}   {sv.std().item():.6f}")
                            print(f"     - global scale: {g_scale:.6f}")
                            if mse_scale is not None:
                                print(f"     - sample mse: {mse_scale.item():.6f}")
                            print(f"     - apply_out_scales: {apply_out_scales}")

                        entry["calls"]["regularize_eh14"] += 1
                        return apply_out_scales, weight, g_scale, su, sv

                # GDN out_proj multiplicative diagonal damping hook.
                if active_cfg.enable_gdn_out and _is_gdn_out_role(role) and "H" in kwargs and isinstance(kwargs["H"], torch.Tensor):
                    kwargs["H"] = apply_gdn_diag_damping(kwargs["H"])

                if (
                    active_cfg.enable_eh14
                    and "W" in kwargs
                    and "H" in kwargs
                    and "su_sign" in kwargs
                    and "sv_sign" in kwargs
                ):
                    x_max = kwargs.get("x_max_abs") if active_cfg.enable_overflow_guard else None
                    su, sv, meta = compute_eh14_scales_with_guards(
                        kwargs["W"],
                        kwargs["H"],
                        kwargs.get("H_out"),
                        kwargs["su_sign"],
                        kwargs["sv_sign"],
                        kwargs.get("had_r_fn"),
                        x_max_abs=x_max,
                        role=role,
                        traits=active_cfg.traits,
                        block_energy_ratio=float(kwargs.get("block_energy_ratio", 1.0)),
                    )
                    entry["calls"]["regularize_eh14"] += 1
                    return su, sv, meta

                entry["calls"]["regularize_orig"] += 1
                res = orig_regularize(*args, **kwargs)
                if (
                    active_cfg.enable_overflow_guard
                    and isinstance(res, tuple)
                    and len(res) >= 2
                    and isinstance(res[0], torch.Tensor)
                    and "x_max_abs" in kwargs
                    and kwargs["x_max_abs"] is not None
                ):
                    su_t = res[0]
                    xmax = kwargs["x_max_abs"].detach().to(device=su_t.device, dtype=torch.float32).abs()
                    limit = (active_cfg.overflow_limit * 0.995) / xmax.clamp(min=1e-12)
                    su_clamped = torch.clamp(su_t.to(torch.float32), min=-limit, max=limit).to(su_t.dtype)
                    return (su_clamped, *res[1:])
                return res

            mod.regularize = _wrapped_regularize
            hooked["regularize"] = True

        if "refit_scales" in originals:
            orig_refit = originals["refit_scales"]

            def _wrapped_refit_scales(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                if (
                    active_cfg.enable_kron_refit
                    and all(k in kwargs for k in ("W_tgt", "Q", "H_in", "su", "sv"))
                ):
                    return refit_scales_kronecker_fp16(
                        kwargs["W_tgt"],
                        kwargs["Q"],
                        kwargs["H_in"],
                        kwargs.get("H_out"),
                        kwargs["su"],
                        kwargs["sv"],
                        rounds=int(kwargs.get("rounds", active_cfg.refit_rounds)),
                        su_max_abs=kwargs.get("su_max_abs"),
                        zero_v=kwargs.get("zero_v"),
                    )
                return orig_refit(*args, **kwargs)

            mod.refit_scales = _wrapped_refit_scales
            hooked["refit_scales"] = True

        if "quantize_tiles" in originals:
            orig_qt = originals["quantize_tiles"]

            def _wrapped_quantize_tiles(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                if active_cfg.enforce_gate_up_lockstep and isinstance(kwargs.get("bpw_map"), dict):
                    kwargs["bpw_map"] = _enforce_gate_up_lockstep(kwargs["bpw_map"])
                return orig_qt(*args, **kwargs)

            mod.quantize_tiles = _wrapped_quantize_tiles
            hooked["quantize_tiles"] = True

        return hooked


def remove_exl3_hooks(*, target_module: Any = None) -> bool:
    """Thread-safely restore all original exllamav3 functions hooked by `install_exl3_hooks`."""
    with _HOOK_LOCK:
        if target_module is not None:
            entry = _ACTIVE_HOOKS.pop(id(target_module), None)
            if entry is None:
                return False
            for name, orig_fn in entry["originals"].items():
                setattr(entry["module"], name, orig_fn)
            return True

        if not _ACTIVE_HOOKS:
            return False
        for entry in list(_ACTIVE_HOOKS.values()):
            for name, orig_fn in entry["originals"].items():
                setattr(entry["module"], name, orig_fn)
        _ACTIVE_HOOKS.clear()
        return True


def apply_block_vo_diagonal_transform(
    linears: list[Any],
    capture_H: dict[str, Any] | None,
    *,
    traits: ArchTrait = ArchTrait.NONE,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
) -> bool:
    """Apply exact Diagonal V <-> O balancing on a TransformerBlock before quantizing V and O.

    Safe for both Glimmer-style elementwise gated attention (HAS_ATTN_GATE) and ungated GQA.
    Skipped when HAS_V_NORM is set or when v_proj/o_proj weights or H_o are unavailable.
    Updates W_V, W_O, and capture_H[o_proj.qmap]['H'] in-place with zero functional drift.
    """
    if (traits & ArchTrait.HAS_V_NORM) or not capture_H:
        return False

    v_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".v_proj")), None)
    o_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".o_proj")), None)
    if v_lin is None or o_lin is None:
        return False

    v_inner = getattr(v_lin, "inner", v_lin)
    o_inner = getattr(o_lin, "inner", o_lin)
    w_v = getattr(v_inner, "weight", None)
    w_o = getattr(o_inner, "weight", None)
    o_qmap = getattr(o_lin, "qmap", None)
    if (
        not isinstance(w_v, torch.Tensor)
        or not isinstance(w_o, torch.Tensor)
        or o_qmap not in capture_H
    ):
        return False
    # Skip if v_proj has a bias (would require shifting o_proj bias too)
    if getattr(v_inner, "bias", None) is not None:
        return False

    h_entry = capture_H[o_qmap]
    h_o = h_entry.get("H") if isinstance(h_entry, dict) else None
    if not isinstance(h_o, torch.Tensor) or h_o.ndim != 2:
        return False

    # exllamav3 LinearFP16 stores weight as (in_features, out_features):
    # w_v: (d_model, n_kv_dim), w_o: (n_q_dim, d_model), h_o: (n_q_dim, n_q_dim)
    n_q_dim = int(h_o.shape[0])
    if w_o.shape[0] != n_q_dim:
        return False
    n_kv_dim = int(w_v.shape[1])
    if n_kv_dim <= 0 or n_q_dim % n_kv_dim != 0:
        return False
    g_ratio = n_q_dim // n_kv_dim

    with torch.no_grad():
        h_diag = torch.diagonal(h_o).detach().to(torch.float64).clamp(min=1e-12)
        o_row_e = w_o.detach().to(device=h_diag.device, dtype=torch.float64).square().mean(dim=1).clamp(min=1e-12)
        # Pool across GQA groups for each KV output channel:
        # reshape (n_kv_heads, g_ratio, head_dim) -> average over g_ratio
        # Detect head_dim safely (default 128 if divisible, else 1)
        head_dim = 128 if (n_kv_dim % 128 == 0) else (64 if (n_kv_dim % 64 == 0) else 1)
        n_kv_heads = n_kv_dim // head_dim
        h_grp = h_diag.view(n_kv_heads, g_ratio, head_dim).mean(dim=1).reshape(n_kv_dim)
        o_grp = o_row_e.view(n_kv_heads, g_ratio, head_dim).mean(dim=1).reshape(n_kv_dim)

        d_kv = (o_grp / h_grp).pow(0.25)
        d_kv = d_kv / d_kv.log().mean().exp().clamp(min=1e-12)
        d_kv = d_kv.clamp(clamp_min, clamp_max)

        # Expand to query dimension (n_kv_heads, g_ratio, head_dim) -> (n_q_dim,)
        d_q = d_kv.view(n_kv_heads, 1, head_dim).expand(n_kv_heads, g_ratio, head_dim).reshape(n_q_dim)
        inv_d_q = 1.0 / d_q

        # W_V <- W_V * diag(d_kv); W_O <- diag(1/d_q) * W_O; H_O <- diag(d_q) * H_O * diag(d_q)
        # Note: since y_v_new = y_v * d, input to o_proj scales by d, so H_o_new = E[(x*d)(x*d)^T] = D H_o D!
        w_v.mul_(d_kv.to(device=w_v.device, dtype=w_v.dtype).unsqueeze(0))
        w_o.mul_(inv_d_q.to(device=w_o.device, dtype=w_o.dtype).unsqueeze(1))
        d_h = d_q.to(device=h_o.device, dtype=h_o.dtype)
        h_o.mul_(d_h.unsqueeze(1))
        h_o.mul_(d_h.unsqueeze(0))
    return True


def install_block_vo_hooks(
    convert_mod: Any,
    *,
    traits: ArchTrait = ArchTrait.NONE,
) -> dict[str, Any]:
    """Wrap convert_model.quantize_linears_single/parallel to apply Diagonal V <-> O before V/O quant."""
    originals: dict[str, Any] = {}
    stats = {"vo_applied": 0}
    for fn_name in ("quantize_linears_single", "quantize_linears_parallel"):
        if hasattr(convert_mod, fn_name):
            orig_fn = getattr(convert_mod, fn_name)
            originals[fn_name] = orig_fn

            def _make_wrapper(orig: Any) -> Any:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    # Signature: (args, linears, config, strategy, idx, devices, device_ratios, capture_H, ...)
                    if (
                        len(args) >= 8
                        and isinstance(args[1], list)
                        and isinstance(args[7], dict)
                        and apply_block_vo_diagonal_transform(args[1], args[7], traits=traits)
                    ):
                        stats["vo_applied"] += 1
                    return orig(*args, **kwargs)

                return _wrapped

            setattr(convert_mod, fn_name, _make_wrapper(orig_fn))
    return {"originals": originals, "stats": stats}


def remove_block_vo_hooks(convert_mod: Any, handle: dict[str, Any]) -> None:
    """Restore original quantize_linears_single/parallel functions on convert_mod."""
    for fn_name, orig_fn in handle.get("originals", {}).items():
        setattr(convert_mod, fn_name, orig_fn)


__all__ = [
    "Exl3HookConfig",
    "FP16_OVERFLOW_LIMIT",
    "apply_block_vo_diagonal_transform",
    "compute_block16_hot_first_order",
    "compute_eh14_scales_with_guards",
    "compute_kronecker_coreq",
    "compute_lpt_permutation",
    "compute_vo_equivalence_transform",
    "install_block_vo_hooks",
    "install_exl3_hooks",
    "refit_scales_kronecker_fp16",
    "remove_block_vo_hooks",
    "remove_exl3_hooks",
]
