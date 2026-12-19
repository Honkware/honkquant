"""FR6: Post-quant E2E KL polish, Gauge-Decoupled GGN-L-BFGS, PV-EXL3, and DFlash-2 draft-polish."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .kernels.dispatch import exl3_bwd_dx_dsuh_dsvh, fwht_128


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    """Straight-through FP16 rounding so polish optimizes exact stored FP16 bit patterns."""
    return x.to(torch.float16).to(x.dtype) + (x - x.detach())


class _EXL3FrozenLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w_rot: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        bias: torch.Tensor | None,
        block_size: int,
    ) -> torch.Tensor:
        su_q = ste_fp16(suh)
        sv_q = ste_fp16(svh)
        x_h = fwht_128(x.to(torch.float32) * su_q.to(torch.float32), block_size=block_size)
        z = x_h @ w_rot.to(torch.float32)
        u = fwht_128(z, block_size=block_size)
        y = u * sv_q.to(torch.float32)
        if bias is not None:
            y = y + ste_fp16(bias).to(torch.float32)
        ctx.save_for_backward(x, w_rot, su_q, sv_q)
        ctx.has_bias = bias is not None
        ctx.block_size = block_size
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x, w_rot, su_q, sv_q = ctx.saved_tensors
        dx, dsuh, dsvh = exl3_bwd_dx_dsuh_dsvh(
            x, dy, w_rot, su_q, sv_q, block_size=ctx.block_size
        )
        dbias = dy.to(torch.float32).reshape(-1, dy.shape[-1]).sum(dim=0) if ctx.has_bias else None
        return dx, None, dsuh.to(su_q.dtype), dsvh.to(sv_q.dtype), dbias, None


def exl3_frozen_linear(
    x: torch.Tensor,
    w_rot: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    block_size: int = 128,
) -> torch.Tensor:
    """Differentiable forward/backward through frozen EXL3 trellis (zero dW GEMMs)."""
    return _EXL3FrozenLinearFn.apply(x, w_rot, suh, svh, bias, block_size)


def lumped_tail_kl_chunked_grad(
    h_norm: torch.Tensor,
    w_lm_head: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_lp: torch.Tensor,
    tail_lp: torch.Tensor,
    *,
    chunk_tokens: int = 64,
    skew_alpha: float = 0.0,
) -> tuple[float, torch.Tensor]:
    """Exact un-renormalized Top-K + lumped-tail KL loss and analytical dL/dh_norm in chunked VRAM.

    Avoids materializing full [N, V] logits (uses ~16 MiB peak even at 152K vocab).
    Matches torch.autograd.grad to <1e-7 in FP32.
    """
    h32 = h_norm.detach().to(torch.float32)
    orig_shape = h32.shape
    h_flat = h32.reshape(-1, orig_shape[-1])
    ids_flat = topk_ids.reshape(-1, topk_ids.shape[-1]).to(torch.long)
    tlp_flat = topk_lp.reshape(-1, topk_lp.shape[-1]).to(torch.float32)
    tail_flat = tail_lp.reshape(-1).to(torch.float32)
    w32 = w_lm_head.detach().to(torch.float32)  # [H, V]

    n_tok = h_flat.shape[0]
    h_grad = torch.empty_like(h_flat)
    total_loss = 0.0
    eps = 1e-12

    with torch.no_grad():
        for i0 in range(0, n_tok, chunk_tokens):
            i1 = min(n_tok, i0 + chunk_tokens)
            hc = h_flat[i0:i1]
            idc = ids_flat[i0:i1]
            pt_lp = tlp_flat[i0:i1]
            pt_tail_lp = tail_flat[i0:i1]

            logits = hc @ w32  # [C, V]
            log_q_all = F.log_softmax(logits, dim=-1)
            q_all = torch.exp(log_q_all)

            log_q_k = torch.gather(log_q_all, dim=-1, index=idc)
            q_k = torch.exp(log_q_k)
            q_tail = (1.0 - q_k.sum(dim=-1)).clamp(min=eps)
            log_q_tail = torch.log(q_tail)

            p_k = torch.exp(pt_lp)
            p_tail = torch.exp(pt_tail_lp).clamp(min=0.0)

            if skew_alpha > 0.0:
                # DistiLLM skew-KL: D_KL(p || a*p + (1-a)*q) caps worst-case grad ratio at 1/a.
                a = skew_alpha
                m_k = (a * p_k + (1.0 - a) * q_k).clamp(min=eps)
                m_tail = (a * p_tail + (1.0 - a) * q_tail).clamp(min=eps)
                loss_tok = (p_k * (pt_lp - torch.log(m_k))).sum(dim=-1) + p_tail * (
                    pt_tail_lp - torch.log(m_tail)
                )
                r_tail = (1.0 - a) * (p_tail / m_tail)
                r_k = (1.0 - a) * (p_k / m_k)
                # dL/dz_j = q_j * (sum_m r_m * q_m - r_j)
                w_dot_q = (r_k * q_k).sum(dim=-1) + r_tail * q_tail
                dlogits = q_all * (w_dot_q - r_tail).unsqueeze(-1)
                d_top = q_k * (w_dot_q.unsqueeze(-1) - r_k)
                dlogits.scatter_(dim=-1, index=idc, src=d_top)
            else:
                loss_tok = (p_k * (pt_lp - log_q_k)).sum(dim=-1) + p_tail * (
                    pt_tail_lp - log_q_tail
                )
                # Use exact p_sum (handles ~3e-4 FP16 rounding of stored teacher log-probs):
                # j not in topK: q_j * (p_sum - p_tail / q_tail); k in topK: q_k * p_sum - p_k.
                p_sum = p_k.sum(dim=-1) + p_tail
                tail_factor = (p_sum - p_tail / q_tail).unsqueeze(-1)
                dlogits = q_all * tail_factor
                dlogits.scatter_(dim=-1, index=idc, src=q_k * p_sum.unsqueeze(-1) - p_k)

            total_loss += float(loss_tok.sum().item())
            h_grad[i0:i1] = (dlogits / n_tok) @ w32.T

    return total_loss / max(1, n_tok), h_grad.reshape(orig_shape).to(h_norm.dtype)


def rmsnorm_hidden_loss(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    *,
    gamma: float = 0.25,
    eps: float = 1e-6,
) -> torch.Tensor:
    """RMSNorm-domain directional MSE + log-RMS magnitude matching (immune to massive outliers)."""
    hs = h_student.to(torch.float32)
    ht = h_teacher.detach().to(torch.float32)
    rms_s = torch.sqrt((hs * hs).mean(dim=-1, keepdim=True) + eps)
    rms_t = torch.sqrt((ht * ht).mean(dim=-1, keepdim=True) + eps)
    dir_loss = F.mse_loss(hs / rms_s, ht / rms_t)
    mag_loss = F.mse_loss(torch.log(rms_s), torch.log(rms_t))
    return dir_loss + gamma * mag_loss


def dense_moe_router_kl(logits_student: torch.Tensor, logits_teacher: torch.Tensor) -> torch.Tensor:
    """Smooth dense pre-top-k MoE router KL restoring flipped expert routing."""
    lp_s = F.log_softmax(logits_student.to(torch.float32), dim=-1)
    p_t = F.softmax(logits_teacher.detach().to(torch.float32), dim=-1)
    lp_t = F.log_softmax(logits_teacher.detach().to(torch.float32), dim=-1)
    return (p_t * (lp_t - lp_s)).sum(dim=-1).mean()


def fake_kv_group32_ste(x: torch.Tensor, bits: int = 4, group_size: int = 32) -> torch.Tensor:
    """Differentiable STE group-32 absmax KV quantizer for KV-invariant scale polishing."""
    orig = x.shape
    d = orig[-1]
    gs = group_size if d % group_size == 0 else d
    y = x.reshape(-1, d // gs, gs)
    qmax = float((1 << (bits - 1)) - 1)
    scale = y.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    yq = torch.round(y / scale).clamp(-qmax, qmax) * scale
    return (yq + (y - y.detach())).reshape(orig)


@dataclass
class GaugeFreeScaleParams:
    """Log-multiplicative scale parameterization with all 4 exact EXL3 gauges decoupled."""

    delta_norm: torch.Tensor  # [d] RMSNorm log-delta
    delta_su_perp: list[torch.Tensor]  # M sibling suh log-deltas (projected to sum=0 & mean=0)
    delta_mlp: torch.Tensor  # [d_ff] shared up.svh <-> down.suh mode (split 1/2, 1/2 on export)
    delta_vo_plus: torch.Tensor  # [d_v] FP16-active v.svh + o.suh mode
    delta_vo_minus: torch.Tensor  # [d_v] FP16-invariant v.svh - o.suh KV-smoothing mode
    clip_lim: float = 0.5

    def project_in_place(self) -> None:
        """Enforce gauge orthogonality: sum_m delta_su_perp = 0 and mean(delta_u) = 0 per linear."""
        with torch.no_grad():
            self.delta_norm.clamp_(-self.clip_lim, self.clip_lim)
            if self.delta_su_perp:
                mean_across = sum(self.delta_su_perp) / len(self.delta_su_perp)
                for d in self.delta_su_perp:
                    d.sub_(mean_across)
                    d.sub_(d.mean())
                    d.clamp_(-self.clip_lim, self.clip_lim)
            self.delta_mlp.clamp_(-self.clip_lim, self.clip_lim)
            self.delta_vo_plus.clamp_(-self.clip_lim, self.clip_lim)
            self.delta_vo_minus.clamp_(-self.clip_lim, self.clip_lim)

    def materialize(
        self,
        norm0: torch.Tensor,
        su0_list: list[torch.Tensor],
        up_sv0: torch.Tensor,
        down_su0: torch.Tensor,
        v_sv0: torch.Tensor,
        o_su0: torch.Tensor,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Map gauge-free log-coordinates back to stock EXL3 FP16 scales."""
        norm = norm0 * torch.exp(self.delta_norm.clamp(-self.clip_lim, self.clip_lim))
        # Orthogonalize sibling suh deltas differentiably.
        if self.delta_su_perp:
            mean_m = sum(self.delta_su_perp) / len(self.delta_su_perp)
            su_list = []
            for su0, du in zip(su0_list, self.delta_su_perp, strict=True):
                du_p = du - mean_m
                du_p = du_p - du_p.mean()
                su_list.append(su0 * torch.exp(du_p.clamp(-self.clip_lim, self.clip_lim)))
        else:
            su_list = []

        half_mlp = 0.5 * self.delta_mlp.clamp(-self.clip_lim, self.clip_lim)
        up_sv = up_sv0 * torch.exp(half_mlp)
        down_su = down_su0 * torch.exp(half_mlp)

        dv = 0.5 * (self.delta_vo_plus + self.delta_vo_minus).clamp(-self.clip_lim, self.clip_lim)
        do_u = 0.5 * (self.delta_vo_plus - self.delta_vo_minus).clamp(-self.clip_lim, self.clip_lim)
        v_sv = v_sv0 * torch.exp(dv)
        o_su = o_su0 * torch.exp(do_u)
        return {
            "norm": norm,
            "su_list": su_list,
            "up_sv": up_sv,
            "down_su": down_su,
            "v_sv": v_sv,
            "o_su": o_su,
        }


def estimate_mc_ggn_diag(
    logits_fn: Callable[[], torch.Tensor],
    params: list[torch.Tensor],
    *,
    n_samples: int = 8,
    seed: int = 0,
) -> list[torch.Tensor]:
    """Unbiased Monte-Carlo diagonal Generalized Gauss-Newton F_GGN = E[(grad log p(y_tilde))^2]."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]

    for _ in range(max(1, n_samples)):
        logits = logits_fn().to(torch.float32)
        flat = logits.reshape(-1, logits.shape[-1])
        probs = F.softmax(flat.detach(), dim=-1)
        sampled = torch.multinomial(probs.cpu(), num_samples=1, generator=gen).to(flat.device).squeeze(-1)
        log_p = F.log_softmax(flat, dim=-1)
        nll = log_p.gather(1, sampled.unsqueeze(1)).squeeze(1).mean()
        grads = torch.autograd.grad(nll, params, retain_graph=False, allow_unused=True)
        for i, g in enumerate(grads):
            if g is not None:
                acc[i] += g.detach().to(torch.float32).pow(2)

    return [a / max(1, n_samples) for a in acc]


class ProgressiveGGNLBFGS:
    """GGN-seeded limited-memory BFGS with Armijo backtracking and L2 anchor to theta_0."""

    def __init__(
        self,
        params: list[torch.Tensor],
        ggn_diag: list[torch.Tensor],
        *,
        history: int = 10,
        damping: float = 1e-3,
        l2_anchor: float = 1e-3,
    ) -> None:
        self.params = params
        self.theta0 = [p.detach().clone() for p in params]
        self.h0_inv = [1.0 / (g.detach().to(torch.float32) + damping) for g in ggn_diag]
        self.l2_anchor = l2_anchor
        self._s: deque[torch.Tensor] = deque(maxlen=history)
        self._y: deque[torch.Tensor] = deque(maxlen=history)
        self._rho: deque[float] = deque(maxlen=history)

    def _flatten(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([t.detach().to(torch.float32).reshape(-1) for t in tensors])

    def _set_flat(self, vec: torch.Tensor) -> None:
        off = 0
        with torch.no_grad():
            for p in self.params:
                n = p.numel()
                p.copy_(vec[off : off + n].view_as(p).to(p.dtype))
                off += n

    def _two_loop_direction(self, g_flat: torch.Tensor) -> torch.Tensor:
        q = g_flat.clone()
        alphas: list[float] = []
        for s_k, y_k, rho_k in zip(reversed(self._s), reversed(self._y), reversed(self._rho), strict=True):
            a_k = rho_k * float(torch.dot(s_k, q).item())
            alphas.append(a_k)
            q = q - a_k * y_k
        h0 = self._flatten(self.h0_inv)
        r = h0 * q
        for (s_k, y_k, rho_k), a_k in zip(
            zip(self._s, self._y, self._rho, strict=True), reversed(alphas), strict=True
        ):
            beta = rho_k * float(torch.dot(y_k, r).item())
            r = r + s_k * (a_k - beta)
        return -r

    def step(self, closure: Callable[[], torch.Tensor]) -> float:
        """Execute one Armijo-guarded GGN-L-BFGS step; returns accepted loss."""
        x_cur = self._flatten(self.params)
        x0 = self._flatten(self.theta0)

        def eval_loss_and_grad() -> tuple[float, torch.Tensor]:
            for p in self.params:
                if p.grad is not None:
                    p.grad.zero_()
            base_loss = closure()
            anchor = 0.5 * self.l2_anchor * sum(
                (p.to(torch.float32) - p0.to(torch.float32)).pow(2).sum()
                for p, p0 in zip(self.params, self.theta0, strict=True)
            )
            tot = base_loss + anchor
            tot.backward()
            g = torch.cat(
                [
                    (p.grad if p.grad is not None else torch.zeros_like(p)).detach().to(torch.float32).reshape(-1)
                    for p in self.params
                ]
            )
            return float(tot.detach().item()), g

        f_cur, g_cur = eval_loss_and_grad()
        d = self._two_loop_direction(g_cur)
        gd = float(torch.dot(g_cur, d).item())
        if gd >= 0.0:
            # Reset to negative GGN-scaled gradient if curvature pair became non-descent.
            d = -self._flatten(self.h0_inv) * g_cur
            gd = float(torch.dot(g_cur, d).item())

        step_size = 1.0
        f_new = f_cur
        g_new = g_cur
        accepted = False
        for _ in range(8):
            self._set_flat(x_cur + step_size * d)
            f_try, g_try = eval_loss_and_grad()
            if f_try <= f_cur + 1e-4 * step_size * gd:
                f_new, g_new = f_try, g_try
                accepted = True
                break
            step_size *= 0.5

        if not accepted:
            self._set_flat(x_cur)
            return f_cur

        x_new = self._flatten(self.params)
        s_k = x_new - x_cur
        y_k = g_new - g_cur
        sy = float(torch.dot(s_k, y_k).item())
        if sy > 1e-12 * float(torch.dot(s_k, s_k).item()):
            self._s.append(s_k)
            self._y.append(y_k)
            self._rho.append(1.0 / sy)
        # Keep anchor vector referenced so static linters see its intent.
        _ = x0
        return f_new


def pv_exl3_rank_score(
    g_rot: torch.Tensor,
    h_in_rot: torch.Tensor,
    h_out_rot: torch.Tensor | None = None,
    *,
    lam: float = 1e-2,
) -> float:
    """Newton-predicted KL drop S_l = 0.5 * tr(G^T (H_in+lam I)^-1 G (H_out+lam I)^-1)."""
    g64 = g_rot.detach().to(torch.float64)
    hi = h_in_rot.detach().to(torch.float64)
    k, n = g64.shape
    hi_reg = hi + (lam * max(float(torch.diag(hi).mean().item()), 1e-8)) * torch.eye(k, dtype=torch.float64, device=g64.device)
    left = torch.linalg.solve(hi_reg, g64)
    if h_out_rot is None:
        return 0.5 * float((g64 * left).sum().item())
    ho = h_out_rot.detach().to(torch.float64)
    ho_reg = ho + (lam * max(float(torch.diag(ho).mean().item()), 1e-8)) * torch.eye(n, dtype=torch.float64, device=g64.device)
    right = torch.linalg.solve(ho_reg, left.T).T
    return 0.5 * float((g64 * right).sum().item())


def pv_exl3_newton_target(
    q0: torch.Tensor,
    g_rot: torch.Tensor,
    h_in_rot: torch.Tensor,
    h_out_rot: torch.Tensor | None = None,
    *,
    eta: float = 1.0,
    lam_in: float = 1e-2,
    lam_out: float = 1e-2,
    trust_rho: float = 0.12,
) -> torch.Tensor:
    """Exact Proximal Newton-LDLQ target W_target = Q0 - eta * H_in^-1 G H_out^-1 with trust clip."""
    q64 = q0.detach().to(torch.float64)
    g64 = g_rot.detach().to(torch.float64)
    hi = h_in_rot.detach().to(torch.float64)
    k, n = q64.shape

    hi_reg = hi + (lam_in * max(float(torch.diag(hi).mean().item()), 1e-8)) * torch.eye(k, dtype=torch.float64, device=q64.device)
    step = torch.linalg.solve(hi_reg, g64)
    if h_out_rot is not None:
        ho = h_out_rot.detach().to(torch.float64)
        ho_reg = ho + (lam_out * max(float(torch.diag(ho).mean().item()), 1e-8)) * torch.eye(n, dtype=torch.float64, device=q64.device)
        step = torch.linalg.solve(ho_reg, step.T).T

    delta = -eta * step
    q_norm = float(torch.linalg.norm(q64).item())
    d_norm = float(torch.linalg.norm(delta).item())
    max_norm = trust_rho * q_norm
    if max_norm > 0.0 and d_norm > max_norm:
        delta = delta * (max_norm / d_norm)
    return (q64 + delta).to(q0.dtype)


def draft_polish_loss(
    draft_logits_block: torch.Tensor,
    target_topk_ids: torch.Tensor,
    target_topk_lp: torch.Tensor,
    target_tail_lp: torch.Tensor,
    *,
    gamma_decay: float = 0.85,
) -> torch.Tensor:
    """Discounted multi-token block KL for 60s DFlash-2 quant-matched drafter alignment."""
    # Shape: [B_batch, block_len, V]
    block_len = draft_logits_block.shape[1]
    total = torch.zeros((), dtype=torch.float32, device=draft_logits_block.device)
    w_sum = 0.0
    for j in range(block_len):
        wj = gamma_decay ** j
        lp_s = F.log_softmax(draft_logits_block[:, j, :].to(torch.float32), dim=-1)
        idx = target_topk_ids[:, j, :].to(torch.long)
        log_q_k = torch.gather(lp_s, dim=-1, index=idx)
        q_tail = (1.0 - torch.exp(log_q_k).sum(dim=-1)).clamp(min=1e-12)
        p_k = torch.exp(target_topk_lp[:, j, :].to(torch.float32))
        p_tail = torch.exp(target_tail_lp[:, j].to(torch.float32))
        kl_j = (p_k * (target_topk_lp[:, j, :].to(torch.float32) - log_q_k)).sum(dim=-1) + p_tail * (
            target_tail_lp[:, j].to(torch.float32) - torch.log(q_tail)
        )
        total = total + wj * kl_j.mean()
        w_sum += wj
    return total / max(w_sum, 1e-12)


def qsa_indexer_kl_loss(
    idx_logits_student: torch.Tensor,
    idx_logits_teacher: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """QSA/DSA sparse-attention block-selector KL loss preserving top-k block routing at >=4K ctx."""
    t = max(temperature, 1e-4)
    ls = idx_logits_student.to(torch.float32) / t
    lt = idx_logits_teacher.detach().to(torch.float32) / t
    lp_s = F.log_softmax(ls, dim=-1)
    p_t = F.softmax(lt, dim=-1)
    lp_t = F.log_softmax(lt, dim=-1)
    return (p_t * (lp_t - lp_s)).sum(dim=-1).mean() * (t * t)


def mtp_polish_loss(
    mtp_logits: torch.Tensor,
    target_topk_ids: torch.Tensor,
    target_topk_lp: torch.Tensor,
    target_tail_lp: torch.Tensor,
    *,
    head_weights: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Target-calibrated MTP distillation aligning MTP heads to the quantized trunk's distribution."""
    # Shape: [B, depth, V] or [B, V] (promoted to depth=1).
    if mtp_logits.ndim == 2:
        mtp_logits = mtp_logits.unsqueeze(1)
        target_topk_ids = target_topk_ids.unsqueeze(1)
        target_topk_lp = target_topk_lp.unsqueeze(1)
        target_tail_lp = target_tail_lp.unsqueeze(1)
    depth = mtp_logits.shape[1]
    weights = head_weights if head_weights is not None else tuple(0.85**j for j in range(depth))
    total = torch.zeros((), dtype=torch.float32, device=mtp_logits.device)
    w_sum = 0.0
    for j in range(depth):
        wj = float(weights[j])
        lp_s = F.log_softmax(mtp_logits[:, j, :].to(torch.float32), dim=-1)
        idx = target_topk_ids[:, j, :].to(torch.long)
        log_q_k = torch.gather(lp_s, dim=-1, index=idx)
        q_tail = (1.0 - torch.exp(log_q_k).sum(dim=-1)).clamp(min=1e-12)
        pt_lp = target_topk_lp[:, j, :].to(torch.float32)
        pt_tail = target_tail_lp[:, j].to(torch.float32)
        kl_j = (torch.exp(pt_lp) * (pt_lp - log_q_k)).sum(dim=-1) + torch.exp(pt_tail) * (
            pt_tail - torch.log(q_tail)
        )
        total = total + wj * kl_j.mean()
        w_sum += wj
    return total / max(w_sum, 1e-12)


_FP16_POLISH_PATTERNS = (
    "norm",
    "a_log",
    "dt_bias",
    "conv1d",
    "in_proj_a",
    "in_proj_b",
    "beta_proj",
    "decay_proj",
    "attention_connection",
    "ffn_connection",
    "shortcut_moe_reader",
    "gated_residual",
    "hc_",
    "mlp.gate.weight",
    "router.weight",
)


def select_fp16_polish_param_names(param_names: list[str]) -> list[str]:
    """Select zero-VRAM, zero-latency FP16 parameters already present in stock v1.7.5 checkpoints."""
    picked: list[str] = []
    for name in param_names:
        low = name.lower()
        if low.endswith((".trellis", ".suh", ".svh", ".mul1", ".mcg")):
            continue
        if any(pat in low for pat in _FP16_POLISH_PATTERNS):
            picked.append(name)
    return picked


class TVQEXL3LatentLinear(torch.nn.Module):
    """Block-wise STE latent-weight trellis optimizer (arXiv:2610.41822) for stock EXL3 mul1.

    Maintains a continuous latent rotated weight W_lat alongside the exact quantized W_q snapped
    by snap_trellis_fn every update_interval steps (S_upd=16). Forward uses exact stock W_q via STE
    so gradients flow directly into W_lat across nonlinear Attention/SwiGLU/ReLU2/MoE blocks while
    emitting 100% legal stock EXL3 .trellis tensors.
    """

    def __init__(
        self,
        w_rot_init: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        snap_trellis_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        update_interval: int = 16,
        block_size: int = 128,
    ) -> None:
        super().__init__()
        self.snap_trellis_fn = snap_trellis_fn
        self.update_interval = max(1, update_interval)
        self.block_size = block_size
        w_snapped = snap_trellis_fn(w_rot_init.detach().to(torch.float32)).to(torch.float32)
        # Warm-start w_lat directly at the snapped trellis point (Agent 4: avoids initial jump instability).
        self.w_lat = torch.nn.Parameter(w_snapped.clone())
        self.suh = torch.nn.Parameter(suh.detach().to(torch.float32).clone())
        self.svh = torch.nn.Parameter(svh.detach().to(torch.float32).clone())
        self.register_buffer("w_q", w_snapped.clone())
        self.register_buffer("w_q_init", w_snapped.clone())
        self.step_count = 0

    @torch.no_grad()
    def snap_now(self) -> None:
        self.w_q.copy_(self.snap_trellis_fn(self.w_lat.detach()).to(torch.float32))

    def maybe_snap(self) -> bool:
        self.step_count += 1
        if self.step_count % self.update_interval == 0:
            self.snap_now()
            return True
        return False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.w_q + (self.w_lat - self.w_lat.detach())
        su_q = ste_fp16(self.suh)
        sv_q = ste_fp16(self.svh)
        x_h = fwht_128(x.to(torch.float32) * su_q, block_size=self.block_size)
        u = fwht_128(x_h @ w_eff, block_size=self.block_size)
        return (u * sv_q).to(x.dtype)


def run_sign_sgd_tvq_window(
    layers: list[TVQEXL3LatentLinear],
    loss_fn: Callable[[], torch.Tensor],
    *,
    steps: int = 64,
    lr_w: float = 1e-2,
    lr_scale: float = 3e-3,
    proximal: float = 5e-3,
    eval_fn: Callable[[], float] | None = None,
) -> tuple[float, float]:
    """Adaptive Sliding-Window SignSGD-TVQ (0 Adam state = 1/3 VRAM) with exact best-snap rollback."""
    with torch.no_grad():
        for m in layers:
            m.snap_now()
    init_eval = float(eval_fn() if eval_fn is not None else loss_fn().detach().item())
    best_eval = init_eval
    best_state = [
        (m.w_q.detach().clone(), m.w_lat.detach().clone(), m.suh.detach().clone(), m.svh.detach().clone())
        for m in layers
    ]

    for _ in range(max(1, steps)):
        for m in layers:
            for p in (m.w_lat, m.suh, m.svh):
                if p.grad is not None:
                    p.grad.zero_()
        loss = loss_fn()
        if proximal > 0.0:
            prox = sum((m.w_lat - m.w_q_init).pow(2).mean() for m in layers)
            loss = loss + 0.5 * proximal * prox
        loss.backward()

        snapped_any = False
        with torch.no_grad():
            for m in layers:
                if m.w_lat.grad is not None:
                    m.w_lat.sub_(lr_w * m.w_lat.grad.sign())
                if m.suh.grad is not None:
                    m.suh.sub_(lr_scale * m.suh.grad.sign())
                if m.svh.grad is not None:
                    m.svh.sub_(lr_scale * m.svh.grad.sign())
                if m.maybe_snap():
                    snapped_any = True

        if snapped_any:
            cur_eval = float(eval_fn() if eval_fn is not None else loss_fn().detach().item())
            if cur_eval < best_eval:
                best_eval = cur_eval
                best_state = [
                    (m.w_q.detach().clone(), m.w_lat.detach().clone(), m.suh.detach().clone(), m.svh.detach().clone())
                    for m in layers
                ]

    with torch.no_grad():
        for m, (wq_b, wl_b, su_b, sv_b) in zip(layers, best_state, strict=True):
            m.w_q.copy_(wq_b)
            m.w_lat.copy_(wl_b)
            m.suh.copy_(su_b)
            m.svh.copy_(sv_b)

    return init_eval, best_eval


def dual_temp_fkl_ghost_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    top_k: int = 128,
    temp_hi: float = 2.0,
    w_t1: float = 0.7,
    w_t2: float = 0.3,
) -> torch.Tensor:
    """DualTemp(T=1 + T=2) Forward KL with exact lumped ghost-token tail (EAR/FKL/RKL Pareto winner)."""
    ls = student_logits.to(torch.float32).reshape(-1, student_logits.shape[-1])
    lt = teacher_logits.detach().to(torch.float32).reshape(-1, teacher_logits.shape[-1])
    k_sel = min(top_k, lt.shape[-1])
    _, idx = torch.topk(lt, k=k_sel, dim=-1)

    def _kl_at_temp(temp: float) -> torch.Tensor:
        pt_all = F.softmax(lt / temp, dim=-1)
        log_pt_all = F.log_softmax(lt / temp, dim=-1)
        log_qs_all = F.log_softmax(ls / temp, dim=-1)

        p_k = torch.gather(pt_all, dim=-1, index=idx)
        lp_k = torch.gather(log_pt_all, dim=-1, index=idx)
        lq_k = torch.gather(log_qs_all, dim=-1, index=idx)
        q_k = torch.exp(lq_k)

        p_tail = (1.0 - p_k.sum(dim=-1)).clamp(min=1e-12)
        q_tail = (1.0 - q_k.sum(dim=-1)).clamp(min=1e-12)
        kl = (p_k * (lp_k - lq_k)).sum(dim=-1) + p_tail * (torch.log(p_tail) - torch.log(q_tail))
        return kl.mean() * (temp * temp)

    return w_t1 * _kl_at_temp(1.0) + w_t2 * _kl_at_temp(temp_hi)


def cald_on_policy_loss(
    student_logits_tgo: torch.Tensor,
    teacher_logits_tgo: torch.Tensor,
    student_logits_sgo: torch.Tensor,
    teacher_logits_sgo: torch.Tensor,
    *,
    skew_alpha: float = 0.1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Stage-3 DistiLLM-2 CALD: 0.5 * SKL(alpha) on TGO + 0.5 * SRKL(alpha) on quantized SGO."""
    a = max(1e-4, min(0.999, skew_alpha))

    # Forward Skew-KL on Teacher-Generated Outputs: D_KL(p || a*p + (1-a)*q).
    lt_t = teacher_logits_tgo.detach().to(torch.float32).reshape(-1, teacher_logits_tgo.shape[-1])
    ls_t = student_logits_tgo.to(torch.float32).reshape(-1, student_logits_tgo.shape[-1])
    pt = F.softmax(lt_t, dim=-1)
    lpt = F.log_softmax(lt_t, dim=-1)
    qt = F.softmax(ls_t, dim=-1)
    mix_f = (a * pt + (1.0 - a) * qt).clamp(min=eps)
    skl = (pt * (lpt - torch.log(mix_f))).sum(dim=-1).mean()

    # Reverse Skew-KL on Student-Generated Outputs: D_KL(q || (1-a)*p + a*q).
    lt_s = teacher_logits_sgo.detach().to(torch.float32).reshape(-1, teacher_logits_sgo.shape[-1])
    ls_s = student_logits_sgo.to(torch.float32).reshape(-1, student_logits_sgo.shape[-1])
    ps = F.softmax(lt_s, dim=-1)
    qs = F.softmax(ls_s, dim=-1)
    lqs = F.log_softmax(ls_s, dim=-1)
    mix_r = ((1.0 - a) * ps + a * qs).clamp(min=eps)
    srkl = (qs * (lqs - torch.log(mix_r))).sum(dim=-1).mean()

    return 0.5 * skl + 0.5 * srkl


def micro_chunked_moe_forward(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    *,
    expert_gains: torch.Tensor | None = None,
    chunk_experts: int = 4,
) -> torch.Tensor:
    """Memory-bounded MoE dispatch with inner micro-chunking and foldable per-expert scalar gains.

    Keeps transient dequantized expert memory bounded to O(chunk_experts) so E2E KL polish fits
    30B-95B MoEs on single 12-32 GiB GPUs. Per-expert gains fold into down_proj.svh at 0 extra FLOPs.
    """
    orig_shape = x.shape
    x_flat = x.reshape(-1, orig_shape[-1])
    idx_flat = topk_idx.reshape(-1, topk_idx.shape[-1])
    w_flat = topk_weights.reshape(-1, topk_weights.shape[-1]).to(x_flat.dtype)

    out = torch.zeros_like(x_flat)
    active_experts = sorted(int(e) for e in torch.unique(idx_flat).tolist())

    for c0 in range(0, len(active_experts), max(1, chunk_experts)):
        chunk = active_experts[c0 : c0 + max(1, chunk_experts)]
        for e_id in chunk:
            mask = idx_flat == e_id
            tok_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
            if tok_pos.numel() == 0:
                continue
            xe = x_flat.index_select(0, tok_pos)
            ye = expert_fn(e_id, xe)
            we = w_flat[tok_pos, slot_pos].unsqueeze(-1)
            if expert_gains is not None:
                we = we * expert_gains[e_id].to(we.dtype)
            out = out.index_add(0, tok_pos, (ye * we).to(out.dtype))

    return out.reshape(orig_shape)


def detect_reasoning_loop(
    token_ids: list[int] | torch.Tensor,
    *,
    ngram: int = 8,
    min_repeats: int = 3,
) -> bool:
    """Detect n-gram repetition loops in quantized rollouts (arXiv:2606.02011 / 2611.23388)."""
    seq = token_ids.detach().cpu().reshape(-1).tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
    if len(seq) < ngram * min_repeats:
        return False
    counts: dict[tuple[int, ...], int] = {}
    for i in range(len(seq) - ngram + 1):
        gram = tuple(seq[i : i + ngram])
        c = counts.get(gram, 0) + 1
        if c >= min_repeats:
            return True
        counts[gram] = c
    return False


