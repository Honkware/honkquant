"""Mathematical optimization primitives for stock-compatible DFlash-2 drafter quantization.

Implements:
1. Analytical Oracle Approximating Shrinkage (OAS) and Ledoit-Wolf shrinkage toward a
   variance-preserving structured diagonal target, plus effective-rank adaptive ridge
   and principled exllamav3 ``-hreg`` recommendations.
2. Exact block-speculative acceptance weighting (Leviathan et al. 1 - TV overlap,
   greedy top-1 match margin sensitivity, and exact prefix survival x suffix
   continuation derivatives).
3. Subspace-projected DFlash-2 output Fisher metric combining the shared target
   ``lm_head`` top-K decision-boundary Fisher factor (exact Lagrange/KL equivalence)
   with the frozen BF16 ``candidate_selector.hidden_projection`` pairwise subspace.
4. Closed-form coupled Hadamard normal-equation ridge solver (exact unique global
   optimum for per-channel ``.svh`` scaling) with post-RMSNorm directional gating.
5. Paired per-prompt bootstrap / sign-test gate for zero-regression hot-patching.

Stock EXL3 gauge invariant:
  In ``LinearEXL3``, ``y = (H_out @ Q @ H_in @ (x * suh)) * svh``.
  Patching ``.svh`` rescales output channels linearly without invalidating the packed
  trellis ``Q`` or Hadamard rotation ``H_in``. Patching ``.suh`` alone rotates into
  ``Q`` non-diagonally and is unsafe without re-encoding or solving the coupled system.
  Therefore all post-encode DFlash-2 polish routines in this module patch ``.svh`` ONLY.

Post-RMSNorm anisotropy note:
  In ``DFlash2Model``, the final ``RMSNorm("norm")`` immediately precedes both the
  shared target ``lm_head`` and ``candidate_selector.hidden_projection``. Uniform
  scaling ``x -> c * x`` cancels out under RMSNorm (global L2 shrinkage bias vanishes),
  whereas anisotropic channel distortion ``x -> diag(d) * x`` does NOT cancel and
  distorts both unary top-K logit rankings and the unary-vs-pairwise score balance.
  Evaluating and gating on post-RMSNorm subspace error targets the exact distortion
  that survives into candidate proposal generation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F


def _estimate_spectral_bounds(
    mat: torch.Tensor,
    *,
    n_iter: int = 12,
    exact_max_dim: int = 256,
) -> tuple[float, float]:
    """Return (lambda_max, lambda_min) estimate for a symmetric PSD matrix."""
    dim = int(mat.shape[0])
    if dim == 0:
        return 1.0, 1.0
    if dim == 1:
        val = float(mat[0, 0].item())
        return max(val, 0.0), max(val, 0.0)
    if dim <= exact_max_dim:
        evals = torch.linalg.eigvalsh(mat.to(torch.float64))
        return max(float(evals[-1].item()), 0.0), max(float(evals[0].item()), 0.0)

    # Power iteration for lambda_max without O(p^3) eigendecomposition.
    v = torch.ones((dim,), dtype=torch.float32, device=mat.device) / math.sqrt(float(dim))
    converged = True
    for _ in range(max(1, int(n_iter))):
        mv = mat @ v
        norm = float(mv.norm().item())
        if norm <= 1e-30:
            converged = False
            break
        v = mv / norm
    lam_max = float(torch.dot(v, mat @ v).item()) if converged else 0.0
    # Conservative diagonal lower bound for lambda_min on large PSD matrices.
    diag_min = float(torch.diagonal(mat).min().item())
    return max(lam_max, 0.0), max(min(diag_min, lam_max), 0.0)


def compute_effective_rank(mat: torch.Tensor) -> float:
    """Participation ratio effective rank: tr(S)^2 / tr(S^2) in [1, dim]."""
    m = 0.5 * (mat.detach().to(torch.float64) + mat.detach().to(torch.float64).T)
    tr = float(torch.diagonal(m).clamp(min=0.0).sum().item())
    tr_sq = float(m.square().sum().item())
    if tr <= 1e-30 or tr_sq <= 1e-30:
        return 1.0
    dim = int(m.shape[0])
    return float(max(1.0, min(float(dim), (tr * tr) / tr_sq)))


def recommend_hreg(
    hess_meta: dict[str, Any],
    *,
    base_hreg: float = 0.025,
    min_hreg: float = 0.005,
    max_hreg: float = 0.25,
) -> float:
    """Recommend principled exllamav3 ``-hreg`` from per-tensor Hessian diagnostics.

    Scales ``base_hreg`` smoothly with ``sqrt(dim / n_eff)`` using the median across
    tensors so a single extreme projection does not over-dampen the entire model.
    """
    candidates: list[float] = []
    for key, info in hess_meta.items():
        if key.startswith("_") or not isinstance(info, dict):
            continue
        dim = float(info.get("dim", 0) or 0)
        n_tok = float(info.get("n_tokens", 0) or 0)
        cond = float(info.get("condition_number", 1.0) or 1.0)
        if dim <= 0.0 or n_tok <= 0.0:
            continue
        # Account for finite-sample deficit and residual conditioning.
        ratio = n_tok / dim
        sample_factor = math.sqrt(max(0.04, 4.0 / max(ratio, 0.05)))
        cond_factor = 1.0 + 0.05 * math.log10(max(1.0, cond))
        raw = float(base_hreg) * min(sample_factor, 6.0) * min(cond_factor, 2.0)
        candidates.append(max(float(min_hreg), min(float(max_hreg), raw)))

    if not candidates:
        return float(base_hreg)
    candidates.sort()
    mid = len(candidates) // 2
    med = candidates[mid] if len(candidates) % 2 == 1 else 0.5 * (candidates[mid - 1] + candidates[mid])
    return round(float(max(min_hreg, min(max_hreg, med))), 5)


def optimal_shrink_hessian(
    h_mat: torch.Tensor,
    n_tokens: int,
    *,
    min_full_rank_ratio: float = 4.0,
    base_ridge: float = 1e-4,
    iso_floor: float = 0.05,
    method: str = "oas",
    target_diag_weight: float = 0.5,
    enforce_sample_floor: bool = True,
    max_cond: float = 1e5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Shrink empirical H_in toward a structured diagonal/isotropic target.

    Supports:
    - ``"oas"``: Oracle Approximating Shrinkage (Chen et al. 2010) against structured
      target ``F = beta * diag(S) + (1 - beta) * mean_diag * I`` with optional
      sample-deficit floor and effective-rank adaptive ridge.
    - ``"ledoit_wolf"``: Uncentered Gaussian Ledoit-Wolf shrinkage via Wick's fourth-moment
      identity ``E[||x x^T - S||_F^2] = tr(S^2) + tr(S)^2``.
    - ``"linear"``: Simple inverse sample-ratio shrinkage (legacy fallback).
    """
    if method not in ("oas", "ledoit_wolf", "linear"):
        raise ValueError(f"unsupported shrinkage method {method!r}; expected 'oas', 'ledoit_wolf', or 'linear'")

    m = 0.5 * (h_mat.detach().to(torch.float32) + h_mat.detach().to(torch.float32).T)
    dim = int(m.shape[0])
    diag = torch.diagonal(m).clamp(min=0.0)
    mean_diag = float(diag.mean().item()) if dim > 0 else 1.0
    if dim == 0 or mean_diag <= 1e-30:
        eye = torch.eye(dim, dtype=torch.float32, device=m.device)
        return eye, {
            "shrink_alpha": 1.0,
            "oas_alpha": 1.0,
            "sample_ratio": 0.0,
            "effective_rank": 1.0,
            "condition_number": 1.0,
            "ridge_applied": 1.0,
            "mean_diag": 0.0,
            "recommended_hreg": 0.1,
            "method": method,
        }

    p = float(dim)
    n = float(max(0, n_tokens))
    ratio = n / max(p, 1.0)
    beta = float(max(0.0, min(1.0, target_diag_weight)))
    target_diag = beta * diag + (1.0 - beta) * mean_diag

    # Exact O(p^2) trace statistics in float64 to avoid catastrophic cancellation.
    diag64 = diag.to(torch.float64)
    t_diag64 = target_diag.to(torch.float64)
    tr_s = float(diag64.sum().item())
    # Frobenius norm squared of symmetric matrix S equals tr(S^2).
    # Compute in chunks on CPU/GPU if dim is huge to bound peak temporary memory.
    if dim <= 4096:
        tr_s2 = float(m.to(torch.float64).square().sum().item())
    else:
        tr_s2_acc = 0.0
        for r0 in range(0, dim, 1024):
            r1 = min(r0 + 1024, dim)
            tr_s2_acc += float(m[r0:r1].to(torch.float64).square().sum().item())
        tr_s2 = tr_s2_acc

    inner_sf = float((diag64 * t_diag64).sum().item())
    norm_f2 = float(t_diag64.square().sum().item())
    dist_sf2 = max(0.0, tr_s2 - 2.0 * inner_sf + norm_f2)
    eff_rank = float(max(1.0, min(p, (tr_s * tr_s) / max(tr_s2, 1e-30))))

    # OAS analytical intensity (Chen et al. 2010), adapted to structured target distance.
    # For beta == 0, dist_sf2 == tr(S^2) - tr(S)^2 / p exactly.
    oas_num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    oas_den = (max(n, 1.0) + 1.0 - 2.0 / p) * dist_sf2
    if dist_sf2 <= 1e-30 * max(tr_s2, 1.0) or oas_den <= 1e-30 or n <= 0.0:
        oas_alpha = 1.0
    else:
        oas_alpha = max(float(iso_floor), min(1.0, oas_num / oas_den))

    # Sample-deficit floor protects rank-deficient empirical Hessians from singular spikes.
    if ratio >= float(min_full_rank_ratio):
        sample_floor = float(iso_floor)
    else:
        sample_floor = max(float(iso_floor), min(1.0, 1.0 - (ratio / float(min_full_rank_ratio))))

    if method == "oas":
        alpha = max(oas_alpha, sample_floor) if enforce_sample_floor else oas_alpha
    elif method == "ledoit_wolf":
        if n <= 0.0 or dist_sf2 <= 1e-30 * max(tr_s2, 1.0):
            lw_alpha = 1.0
        else:
            lw_num = (tr_s2 + tr_s * tr_s) / n
            lw_alpha = max(float(iso_floor), min(1.0, lw_num / dist_sf2))
        alpha = max(lw_alpha, sample_floor) if enforce_sample_floor else lw_alpha
    else:
        alpha = sample_floor

    # In-place shrinkage on freshly symmetrized m avoids a dense torch.diag() allocation;
    # diagonal additions preserve exact symmetry so no second symmetrization copy is needed.
    m.mul_(1.0 - alpha)
    m.diagonal().add_(alpha * target_diag)
    shrunk = m

    # Effective-rank adaptive ridge: stronger when empirical rank is much smaller than dim.
    rank_deficit = max(0.0, 1.0 - eff_rank / max(p, 1.0))
    adaptive_ridge = float(base_ridge) * (1.0 + 9.0 * rank_deficit * max(0.0, 1.0 - ratio / max(min_full_rank_ratio, 1e-6)))
    shrunk.diagonal().add_(adaptive_ridge * mean_diag)

    lam_max, lam_min = _estimate_spectral_bounds(shrunk)
    # If condition number still exceeds max_cond, add minimal isotropic shift to guarantee safe Cholesky/LDL.
    extra_ridge = 0.0
    if max_cond > 1.0 and lam_max > 0.0:
        min_allowed = lam_max / float(max_cond)
        if lam_min < min_allowed:
            extra_ridge = min_allowed - lam_min
            shrunk.diagonal().add_(extra_ridge)
            lam_min = min_allowed
    cond = (lam_max / max(lam_min, 1e-30)) if lam_max > 0.0 else 1.0
    total_ridge_rel = adaptive_ridge + (extra_ridge / max(mean_diag, 1e-30))

    rec_hreg = recommend_hreg(
        {
            "t": {
                "dim": dim,
                "n_tokens": max(1, int(n_tokens)),
                "condition_number": cond,
            }
        }
    )

    return shrunk, {
        "shrink_alpha": round(float(alpha), 4),
        "oas_alpha": round(float(oas_alpha), 4),
        "sample_ratio": round(float(ratio), 4),
        "effective_rank": round(float(eff_rank), 2),
        "condition_number": round(float(cond), 2),
        "ridge_applied": round(float(total_ridge_rel), 6),
        "mean_diag": mean_diag,
        "recommended_hreg": rec_hreg,
        "method": method,
    }


def compute_survival_weighted_token_weights(
    target_probs_or_logits: torch.Tensor,
    draft_ref_logits: torch.Tensor | None = None,
    *,
    gamma_acc: float = 0.5,
    margin_beta: float = 0.0,
    block_size: int | None = None,
    gamma_pos: float = 0.85,
    use_exact_survival: bool = True,
    eps: float = 1e-6,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Compute mean-1 speculative-decoding objective token weights.

    Combines:
    1. Expected single-token acceptance probability (Leviathan et al. 2023):
       ``alpha_t = sum_v min(p_t(v), p_d(v)) = 1 - TV(p_t, p_d)`` when ``draft_ref_logits``
       is supplied, else target top-1 probability proxy ``max_v p_t(v)``.
    2. Optional top-1/top-2 greedy margin sensitivity ``1 + margin_beta * (1 - (p_1 - p_2))``
       emphasizing tokens close to the greedy decision boundary.
    3. Optional block-drafting position weighting from exact expected ``tau`` differentiation:
       ``d E[tau] / d alpha_j = S_{j-1} * C_j`` where ``S_{j-1} = prod_{l < j} alpha_l`` is
       prefix survival and ``C_j = 1 + sum_{k > j} prod_{l = j+1}^{k} alpha_l`` is future
       continuation value. Falls back to geometric decay ``gamma_pos ** pos`` when
       ``use_exact_survival=False``.
    """
    t = target_probs_or_logits.detach().to(torch.float64)
    has_full_logits = t.ndim >= 2 and t.shape[-1] > 1 and (
        (draft_ref_logits is not None and t.shape == draft_ref_logits.shape)
        or t.min().item() < 0.0
        or t.max().item() > 1.0 + 1e-3
    )

    mean_tv = 0.0
    mean_margin = 0.0
    if has_full_logits:
        p_t = torch.softmax(t, dim=-1)
        top2 = torch.topk(p_t, k=min(2, p_t.shape[-1]), dim=-1).values
        margin = (top2[..., 0] - top2[..., 1]) if top2.shape[-1] >= 2 else top2[..., 0]
        mean_margin = float(margin.mean().item())
        if draft_ref_logits is not None and t.shape == draft_ref_logits.shape:
            p_d = torch.softmax(
                draft_ref_logits.detach().to(device=t.device, dtype=torch.float64),
                dim=-1,
            )
            # Exact speculative acceptance probability: 1 - TV(p_t, p_d) = sum_v min(p_t, p_d).
            alpha_t = torch.minimum(p_t, p_d).sum(dim=-1).clamp(min=eps, max=1.0)
            mean_tv = float((1.0 - alpha_t).mean().item())
        else:
            alpha_t = top2[..., 0].clamp(min=eps, max=1.0)
    else:
        alpha_t = t.clamp(min=eps, max=1.0)
        margin = alpha_t
        mean_margin = float(margin.mean().item())

    raw = alpha_t.pow(float(gamma_acc))
    if margin_beta != 0.0:
        raw = raw * (1.0 + float(margin_beta) * (1.0 - margin)).clamp(min=eps)

    if block_size is not None and int(block_size) > 1:
        b_draft = int(block_size) - 1
        flat_alpha = alpha_t.reshape(-1)
        n_tok = int(flat_alpha.numel())
        n_full = (n_tok + b_draft - 1) // b_draft
        pad = n_full * b_draft - n_tok

        if use_exact_survival:
            a_blk = (
                F.pad(flat_alpha, (0, pad), value=0.0)
                if pad > 0
                else flat_alpha
            ).reshape(n_full, b_draft)
            # Prefix survival S_{j-1} = prod_{l < j} alpha_l (with S_{-1} = 1).
            ones = torch.ones((n_full, 1), dtype=torch.float64, device=a_blk.device)
            prefix = torch.cumprod(torch.cat([ones, a_blk[:, :-1]], dim=1), dim=1)
            # Suffix continuation value C_j = 1 + alpha_{j+1} * C_{j+1}.
            cont = torch.ones_like(a_blk)
            for j in range(b_draft - 2, -1, -1):
                cont[:, j] = 1.0 + a_blk[:, j + 1] * cont[:, j + 1]
            pos_w = (prefix * cont).reshape(-1)[:n_tok]
        else:
            pos_idx = torch.arange(n_tok, device=flat_alpha.device, dtype=torch.float64) % float(b_draft)
            pos_w = torch.pow(float(gamma_pos), pos_idx)

        raw = raw.reshape(-1) * pos_w.clamp(min=eps)

    flat = raw.reshape(-1)
    mean_w = flat.mean().clamp(min=eps)
    weights = (flat / mean_w).to(torch.float32)

    if not return_diagnostics:
        return weights

    w_sum = float(weights.double().sum().item())
    w_sq = float(weights.double().square().sum().item())
    ess = (w_sum * w_sum / max(w_sq, 1e-30)) if w_sq > 0.0 else 0.0
    diag = {
        "mean_overlap": round(float(alpha_t.mean().item()), 6),
        "mean_tv": round(mean_tv, 6),
        "mean_margin": round(mean_margin, 6),
        "effective_sample_size": round(ess, 2),
        "weight_min": round(float(weights.min().item()), 6),
        "weight_max": round(float(weights.max().item()), 6),
    }
    return weights, diag


def compute_draft_subspace_metric(
    lm_head_weight: torch.Tensor,
    selector_hidden_proj: torch.Tensor | None = None,
    *,
    h_ref: torch.Tensor | None = None,
    token_weights: torch.Tensor | None = None,
    top_k: int = 16,
    selector_eta: float = 0.25,
    selector_pair_energy: torch.Tensor | None = None,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    metric_rank: int | None = None,
) -> dict[str, torch.Tensor]:
    """Build compact DFlash-2 subspace-projected Fisher metric over post-RMSNorm hidden states.

    Combines:
    1. Top-K unary KL / margin Fisher metric via shared target ``lm_head``:
       ``G_lm = E_t[ w_t * W_lm[K_t]^T (diag(p_t) - p_t p_t^T) W_lm[K_t] ]``.
       By Lagrange's identity, ``sum_{i,j} p_i p_j (w_i - w_j)(w_i - w_j)^T = 2 G_lm``,
       so KL Fisher and pairwise decision-boundary margin Fisher coincide exactly.
       When ``final_logit_softcapping > 0``, multiplies rows by the softcap derivative
       ``sech^2(output_multiplier * u_k / softcap)``.
    2. Frozen BF16 ``candidate_selector.hidden_projection`` pairwise subspace metric:
       ``G_sel = W_H^T diag(lambda_sel) W_H``.

    Returns dict with:
    - ``gram``: ``[d, d]`` symmetric PSD combined Fisher matrix (``G_lm + eta * G_sel``).
    - ``diag``: ``[d]`` diagonal sensitivity vector.
    - ``factor``: ``[R, d]`` compact square-root factor such that ``factor.T @ factor ~= gram``.
    - ``lm_gram``: ``[d, d]`` unary top-K Fisher contribution.
    - ``sel_gram``: ``[d, d]`` pairwise selector contribution.
    """
    head_w = lm_head_weight.detach().to(torch.float32)
    vocab, dim = int(head_w.shape[0]), int(head_w.shape[1])
    k = max(1, min(int(top_k), vocab))
    scale = float(output_multiplier)
    cap = float(final_logit_softcapping)

    lm_gram = torch.zeros((dim, dim), dtype=torch.float32, device=head_w.device)
    if h_ref is not None and h_ref.numel() > 0:
        hr = h_ref.detach().to(device=head_w.device, dtype=torch.float32).reshape(-1, dim)
        n_tok = int(hr.shape[0])
        if token_weights is not None:
            wt = token_weights.detach().to(device=head_w.device, dtype=torch.float32).reshape(n_tok)
        else:
            wt = torch.ones((n_tok,), dtype=torch.float32, device=head_w.device)
        wt = wt.clamp(min=0.0)
        w_sum = float(wt.sum().clamp(min=1e-12).item())

        # Accumulate exact centered top-K Fisher Gram in small row chunks.
        for r0 in range(0, n_tok, 64):
            r1 = min(r0 + 64, n_tok)
            logits = F.linear(hr[r0:r1], head_w) * scale
            vals, idx = torch.topk(logits, k=k, dim=-1)
            if cap > 0.0:
                scaled_vals = torch.tanh(vals / cap) * cap
                p_k = torch.softmax(scaled_vals, dim=-1)
                sech2 = 1.0 - torch.tanh(vals / cap).square()
                jac_scale = scale * sech2
            else:
                p_k = torch.softmax(vals, dim=-1)
                jac_scale = torch.full_like(vals, scale)

            w_sub = head_w[idx] * jac_scale.unsqueeze(-1)  # [b, k, d]
            w_bar = torch.einsum("bk,bkd->bd", p_k, w_sub).unsqueeze(1)
            centered = (w_sub - w_bar) * torch.sqrt((p_k * wt[r0:r1].unsqueeze(-1)).clamp(min=0.0)).unsqueeze(-1)
            flat_m = centered.reshape(-1, dim)
            lm_gram.addmm_(flat_m.T, flat_m)
        lm_gram = (0.5 * (lm_gram + lm_gram.T)) / w_sum
    else:
        # Data-free fallback: isotropic second moment of head rows scaled by output_multiplier^2.
        lm_gram.addmm_(head_w.T, head_w)
        lm_gram = (0.5 * (lm_gram + lm_gram.T)) * ((scale * scale) / float(max(1, vocab)))

    sel_gram = torch.zeros((dim, dim), dtype=torch.float32, device=head_w.device)
    if selector_hidden_proj is not None and float(selector_eta) > 0.0:
        w_sel = selector_hidden_proj.detach().to(device=head_w.device, dtype=torch.float32)
        rank = int(w_sel.shape[0])
        if selector_pair_energy is not None:
            lam_sel = selector_pair_energy.detach().to(device=head_w.device, dtype=torch.float32).reshape(rank).clamp(min=0.0)
        else:
            lam_sel = torch.ones((rank,), dtype=torch.float32, device=head_w.device)
        # Match scale relative to unary Fisher trace so selector_eta is dimensionless.
        weighted_sel = w_sel * torch.sqrt(lam_sel).unsqueeze(-1)
        raw_sel = weighted_sel.T @ weighted_sel
        raw_sel = 0.5 * (raw_sel + raw_sel.T)
        lm_tr = float(torch.diagonal(lm_gram).sum().item())
        sel_tr = float(torch.diagonal(raw_sel).sum().item())
        sel_gram = raw_sel * (lm_tr / sel_tr) if lm_tr > 1e-18 and sel_tr > 1e-18 else raw_sel

    gram = lm_gram + float(selector_eta) * sel_gram
    gram = 0.5 * (gram + gram.T)
    diag = torch.diagonal(gram).clamp(min=0.0)

    # Compact low-rank square-root factor F such that F.T @ F ~= gram.
    evals, evecs = torch.linalg.eigh(gram.to(torch.float64))
    evals = evals.clamp(min=0.0)
    keep = int(dim) if metric_rank is None else max(1, min(int(metric_rank), dim))
    top_vals = evals[-keep:].flip(0)
    top_vecs = evecs[:, -keep:].flip(1)
    factor = (top_vecs * torch.sqrt(top_vals).unsqueeze(0)).T.to(torch.float32).contiguous()

    return {
        "gram": gram,
        "diag": diag,
        "factor": factor,
        "lm_gram": lm_gram,
        "sel_gram": sel_gram,
    }


def compute_draft_hout_diag_from_grads(
    module_outputs: dict[str, torch.Tensor],
    loss: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute exact per-channel diagonal output Fisher ``hout_diag`` via autograd.

    For each linear output tensor ``y_m`` in ``module_outputs``, computes
    ``E[(dL / dy_m)^2]`` averaged across batch/token positions, producing a 1D FP32
    vector compatible with ``exllamav3 -hess <dir> -h1 --out_scales yaqa``.
    """
    names = list(module_outputs.keys())
    tensors = [module_outputs[n] for n in names]
    if not tensors:
        return {}
    grads = torch.autograd.grad(loss, tensors, retain_graph=False, allow_unused=True)
    out: dict[str, torch.Tensor] = {}
    for name, g in zip(names, grads, strict=True):
        if g is None:
            continue
        gf = g.detach().to(torch.float32)
        diag = gf.reshape(-1, gf.shape[-1]).square().mean(dim=0) if gf.ndim >= 2 else gf.square()
        out[name] = diag.contiguous().cpu()
    return out


def _apply_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + float(eps))
    y = x * rms
    if weight is not None:
        y = y * weight.to(device=x.device, dtype=x.dtype)
    return y


def _eval_subspace_loss(
    h_q: torch.Tensor,
    h_r: torch.Tensor,
    sqrt_w: torch.Tensor,
    mult: torch.Tensor,
    factor: torch.Tensor,
    *,
    apply_post_rmsnorm: bool = False,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> float:
    qa = h_q * mult.unsqueeze(0)
    rb = h_r
    if apply_post_rmsnorm:
        qa = _apply_rmsnorm(qa, norm_weight, eps=norm_eps)
        rb = _apply_rmsnorm(rb, norm_weight, eps=norm_eps)
    diff = (qa - rb) * sqrt_w
    proj = diff @ factor.T
    return float(proj.square().sum().item()) / float(max(1, h_q.shape[0]))


def solve_subspace_draft_ridge(
    h_quant: torch.Tensor,
    h_ref: torch.Tensor,
    lm_head_weight: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    selector_hidden_proj: torch.Tensor | None = None,
    base_scale: torch.Tensor | None = None,
    top_k: int = 16,
    selector_eta: float = 0.25,
    selector_pair_energy: torch.Tensor | None = None,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-5,
    min_abs_mse: float = 1e-10,
    val_fraction: float = 0.25,
    coupled_max_dim: int = 2048,
    apply_post_rmsnorm: bool = False,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Closed-form subspace-matched ridge polish for stock EXL3 ``.svh`` scales.

    Minimizes the exact weighted quadratic objective:
      ``sum_t w_t * (h_q,t * s - h_r,t)^T G (h_q,t * s - h_r,t) + lambda * ||s - 1||^2``
    where ``G = G_lm + selector_eta * G_sel`` is the combined top-K unary KL/margin
    Fisher and frozen ``candidate_selector.hidden_projection`` pairwise subspace metric.

    By the Schur product theorem, the coupled normal matrix
      ``A = G o (H_q^T W H_q) + lambda * I``
    is guaranteed strictly positive definite, yielding the unique global optimum
      ``s* = A^{-1} (diag((H_q^T W H_r) G) + lambda * 1)``.

    For ``dim > coupled_max_dim``, solves the exact per-channel diagonal/Jacobi normal
    equations to keep memory O(d^2) with zero large Hadamard buffers.

    Gating: casts candidate ``svh`` to FP16 first, then validates on the held-out split
    (optionally through exact ``RMSNorm`` when ``apply_post_rmsnorm=True``). Rejects
    and rolls back to ``base_scale`` whenever validation does not strictly improve.
    """
    hq = h_quant.detach().reshape(-1, h_quant.shape[-1]).to(torch.float32)
    hr = h_ref.detach().to(device=hq.device, dtype=torch.float32).reshape(-1, h_ref.shape[-1])
    if hq.shape != hr.shape:
        raise ValueError(f"h_quant shape {tuple(hq.shape)} must match h_ref shape {tuple(hr.shape)}")

    n_tok, dim = int(hq.shape[0]), int(hq.shape[1])
    w_tok = token_weights.detach().to(device=hq.device, dtype=torch.float32).reshape(n_tok).clamp(min=1e-8)
    sqrt_w = torch.sqrt(w_tok).unsqueeze(-1)

    val_n = max(1, int(round(n_tok * float(val_fraction)))) if n_tok >= 4 else 0
    tr_n = n_tok - val_n if val_n > 0 else n_tok

    hq_tr, hr_tr, sw_tr, w_tr = hq[:tr_n], hr[:tr_n], sqrt_w[:tr_n], w_tok[:tr_n]
    hq_va = hq[tr_n:] if val_n > 0 else hq_tr
    hr_va = hr[tr_n:] if val_n > 0 else hr_tr
    sw_va = sqrt_w[tr_n:] if val_n > 0 else sw_tr

    metric = compute_draft_subspace_metric(
        lm_head_weight.to(hq.device),
        selector_hidden_proj.to(hq.device) if selector_hidden_proj is not None else None,
        h_ref=hr_tr,
        token_weights=w_tr,
        top_k=top_k,
        selector_eta=selector_eta,
        selector_pair_energy=selector_pair_energy,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
    )
    gram = metric["gram"]
    factor = metric["factor"]
    diag_g = metric["diag"]

    # Normalize lambda relative to mean diagonal of curvature matrix for scale invariance.
    hqw = hq_tr * sw_tr
    hrw = hr_tr * sw_tr

    if dim <= int(coupled_max_dim):
        c_qq = hqw.T @ hqw
        c_qr = hqw.T @ hrw
        a_mat = gram * c_qq
        b_vec = (c_qr * gram).sum(dim=1)
        scale_ref = float(torch.diagonal(a_mat).clamp(min=0.0).mean().item())
        lam = float(ridge_lambda) * max(scale_ref, 1e-12)
        a_mat = a_mat.clone()
        a_mat.diagonal().add_(lam)
        rhs = b_vec + lam
        try:
            s_raw = torch.linalg.solve(a_mat.to(torch.float64), rhs.to(torch.float64)).to(torch.float32)
            solver_kind = "coupled_hadamard"
        except RuntimeError:
            num = (hqw * hrw).sum(dim=0) * diag_g + lam
            den = hqw.square().sum(dim=0) * diag_g + lam
            s_raw = num / den.clamp(min=1e-12)
            solver_kind = "diagonal_fallback"
    else:
        a_diag = hqw.square().sum(dim=0) * diag_g
        b_diag = (hqw * hrw).sum(dim=0) * diag_g
        lam = float(ridge_lambda) * max(float(a_diag.mean().item()), 1e-12)
        s_raw = (b_diag + lam) / (a_diag + lam).clamp(min=1e-12)
        solver_kind = "diagonal_large_dim"

    lo = 1.0 - float(max_rel_step)
    hi = 1.0 + float(max_rel_step)
    s_clamped = torch.where(torch.isfinite(s_raw), s_raw, torch.ones_like(s_raw)).clamp(min=lo, max=hi)

    if base_scale is not None:
        base_f = base_scale.detach().to(device=hq.device, dtype=torch.float32)
        cand_fp16 = (base_f * s_clamped).to(torch.float16)
        safe_b = torch.where(base_f.abs() <= 1e-30, torch.ones_like(base_f), base_f)
        eff_mult = torch.where(
            base_f.abs() <= 1e-30,
            torch.ones_like(s_clamped),
            cand_fp16.to(torch.float32) / safe_b,
        )
        out_dtype = base_scale.dtype
    else:
        cand_fp16 = s_clamped.to(torch.float16)
        eff_mult = cand_fp16.to(torch.float32)
        out_dtype = torch.float16

    nw = norm_weight.to(device=hq.device, dtype=torch.float32) if norm_weight is not None else None
    val_before = _eval_subspace_loss(
        hq_va,
        hr_va,
        sw_va,
        torch.ones((dim,), dtype=torch.float32, device=hq.device),
        factor,
        apply_post_rmsnorm=apply_post_rmsnorm,
        norm_weight=nw,
        norm_eps=norm_eps,
    )
    val_after = _eval_subspace_loss(
        hq_va,
        hr_va,
        sw_va,
        eff_mult,
        factor,
        apply_post_rmsnorm=apply_post_rmsnorm,
        norm_weight=nw,
        norm_eps=norm_eps,
    )
    rel_gain = (val_before - val_after) / max(val_before, 1e-18)
    accepted = bool(
        val_before > float(min_abs_mse)
        and val_after < val_before * (1.0 - float(min_rel_gain))
    )

    if accepted:
        out_scale = cand_fp16.to(out_dtype)
    elif base_scale is not None:
        out_scale = base_scale.detach().clone()
    else:
        out_scale = torch.ones((dim,), dtype=out_dtype, device=hq.device)

    return out_scale, {
        "accepted": accepted,
        "solver": solver_kind,
        "val_subspace_mse_before": val_before,
        "val_subspace_mse_after": val_after,
        "rel_gain": rel_gain,
        "apply_post_rmsnorm": bool(apply_post_rmsnorm),
        "mult_min": float(eff_mult.min().item()),
        "mult_max": float(eff_mult.max().item()),
        "selector_eta": float(selector_eta),
    }


def paired_bootstrap_gate(
    cand_values: Sequence[float],
    base_values: Sequence[float],
    *,
    min_mean_delta: float = 0.001,
    n_bootstrap: int = 2000,
    confidence: float = 0.90,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired per-prompt bootstrap + sign-test gate against noisy hot-patch acceptance.

    Returns dict with ``passed``, ``mean_delta``, ``ci_low``, ``ci_high``, ``win_rate``,
    ``n_pairs``, and ``wins`` / ``losses`` / ``ties``.
    """
    n = min(len(cand_values), len(base_values))
    if n == 0:
        return {
            "passed": False,
            "mean_delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "win_rate": 0.0,
            "n_pairs": 0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
        }

    diffs = [float(cand_values[i]) - float(base_values[i]) for i in range(n)]
    t_diffs = torch.tensor(diffs, dtype=torch.float64)
    mean_d = float(t_diffs.mean().item())
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = n - wins - losses
    win_rate = float(wins) / float(max(1, wins + losses)) if (wins + losses) > 0 else 0.0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    idx = torch.randint(0, n, (int(n_bootstrap), n), generator=gen)
    boot_means = t_diffs[idx].mean(dim=1)
    tail = max(0.0, min(0.5, 1.0 - float(confidence)))
    ci_low = float(torch.quantile(boot_means, tail).item())
    ci_high = float(torch.quantile(boot_means, 1.0 - tail).item())

    # Pass if mean gain clears threshold AND lower confidence bound is non-negative.
    passed = bool(mean_d > float(min_mean_delta) and ci_low >= 0.0)
    return {
        "passed": passed,
        "mean_delta": round(mean_d, 5),
        "ci_low": round(ci_low, 5),
        "ci_high": round(ci_high, 5),
        "win_rate": round(win_rate, 4),
        "n_pairs": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }
