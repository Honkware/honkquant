"""Stage 6: Diagnostic scorers, super-weight gate, Global TempQuant, Divergence-64, and self-heal."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from .specs import BenchRecord, DiagReport

_CRITICAL_FALLBACK_SUFFIXES = (".v_proj", ".o_proj", ".down_proj", "lm_head")


class _GroupSensLike(Protocol):
    name: str
    numel: int
    kl_by_bits: dict[float, float]
    allowed_bits: tuple[float, ...]
    is_head: bool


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


def check_super_weight_preservation(
    w_ref: torch.Tensor,
    w_quant: torch.Tensor,
    r_min: float = 0.99,
    j50_min: float = 0.90,
    delta1_max: float = 0.15,
) -> dict[str, Any]:
    """2-second super-weight preservation gate checking Pearson r, top-50 Jaccard J_50, and #1 error delta_1."""
    ref = w_ref.detach().to(torch.float64).reshape(-1)
    qnt = w_quant.detach().to(torch.float64).reshape(-1)
    if ref.shape != qnt.shape or ref.numel() == 0:
        raise ValueError(f"w_ref {tuple(w_ref.shape)} and w_quant {tuple(w_quant.shape)} must be non-empty same shape")

    # Pearson correlation r.
    ref_c = ref - ref.mean()
    qnt_c = qnt - qnt.mean()
    denom = float(torch.linalg.norm(ref_c).item() * torch.linalg.norm(qnt_c).item())
    if denom <= 1e-18:
        r = 1.0 if torch.allclose(ref, qnt) else 0.0
    else:
        r = float(torch.dot(ref_c, qnt_c).item() / denom)

    # Top-50 magnitude Jaccard J_50.
    k = min(50, int(ref.numel()))
    top_ref = set(torch.topk(ref.abs(), k=k).indices.cpu().tolist())
    top_qnt = set(torch.topk(qnt.abs(), k=k).indices.cpu().tolist())
    union_len = len(top_ref | top_qnt)
    j50 = len(top_ref & top_qnt) / max(1, union_len)

    # Relative error on the #1 super-weight.
    idx1 = int(torch.argmax(ref.abs()).item())
    ref1 = float(ref[idx1].item())
    qnt1 = float(qnt[idx1].item())
    delta_1 = abs(qnt1 - ref1) / max(abs(ref1), 1e-12)

    violations: list[str] = []
    if r < r_min:
        violations.append(f"r={r:.5f} < {r_min:.4f}")
    if j50 < j50_min:
        violations.append(f"J_50={j50:.4f} < {j50_min:.4f}")
    if delta_1 > delta1_max:
        violations.append(f"delta_1={delta_1:.4f} > {delta1_max:.4f}")

    return {
        "passed": len(violations) == 0,
        "r": r,
        "j50": j50,
        "delta_1": delta_1,
        "violations": violations,
    }


def _apply_top_p(probs: torch.Tensor, rho: float) -> torch.Tensor:
    """Apply exact nucleus (top-p) truncation and renormalization along the last dimension."""
    if rho >= 1.0 - 1e-9:
        return probs
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cumsum = torch.cumsum(sorted_p, dim=-1)
    keep = (cumsum - sorted_p) < rho
    keep[..., 0] = True
    masked = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
    out = torch.zeros_like(probs)
    out.scatter_(-1, sorted_idx, masked)
    denom = out.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return out / denom


def _tempquant_divergence(
    p_target: torch.Tensor,
    q_cand: torch.Tensor,
    *,
    objective: str = "fkl",
    eta: float = 1e-4,
) -> float:
    vocab = p_target.shape[-1]
    eps = 1e-12
    q_s = (1.0 - eta) * q_cand + eta / vocab
    p_s = (1.0 - eta) * p_target + eta / vocab
    if objective == "fkl":
        val = (p_target * (torch.log(p_target.clamp(min=eps)) - torch.log(q_s.clamp(min=eps)))).sum(dim=-1).mean()
    elif objective == "rkl":
        val = (q_cand * (torch.log(q_cand.clamp(min=eps)) - torch.log(p_s.clamp(min=eps)))).sum(dim=-1).mean()
    elif objective == "js":
        m = 0.5 * (p_s + q_s)
        kl_pm = (p_target * (torch.log(p_target.clamp(min=eps)) - torch.log(m.clamp(min=eps)))).sum(dim=-1).mean()
        kl_qm = (q_cand * (torch.log(q_cand.clamp(min=eps)) - torch.log(m.clamp(min=eps)))).sum(dim=-1).mean()
        val = 0.5 * (kl_pm + kl_qm)
    else:
        raise ValueError(f"unsupported TempQuant objective {objective!r}; expected 'fkl', 'rkl', or 'js'")
    return float(val.item())


def fit_global_tempquant(
    u_cal: torch.Tensor,
    z_cal: torch.Tensor,
    tau_req: float = 0.6,
    rho_req: float = 0.95,
    objective: str = "fkl",
    eta: float = 1e-4,
) -> tuple[float, float]:
    """Fit label-free Global TempQuant (tau_q, rho_q) sampler parameters (arXiv:2611.22128).

    Finds global temperature tau_q and nucleus threshold rho_q for quantized logits z_cal that
    best match the full-precision target distribution TopP(softmax(u_cal / tau_req), rho_req).
    """
    device = torch.device("cuda") if (torch.cuda.is_available() and u_cal.device.type == "cpu") else u_cal.device
    u32 = u_cal.detach().to(device=device, dtype=torch.float32)
    z32 = z_cal.detach().to(device=device, dtype=torch.float32)
    if u32.ndim == 1:
        u32 = u32.unsqueeze(0)
        z32 = z32.unsqueeze(0)
    else:
        u32 = u32.reshape(-1, u32.shape[-1])
        z32 = z32.reshape(-1, z32.shape[-1])
    if u32.shape != z32.shape:
        raise ValueError(f"u_cal shape {tuple(u32.shape)} != z_cal shape {tuple(z32.shape)}")

    tau_req_f = max(float(tau_req), 1e-3)
    rho_req_f = min(1.0, max(0.05, float(rho_req)))
    p_target = _apply_top_p(F.softmax(u32 / tau_req_f, dim=-1), rho_req_f)

    # Coarse grid centered around tau_req plus standard nucleus thresholds.
    tau_lo = max(0.10, tau_req_f * 0.35)
    tau_hi = min(2.50, tau_req_f * 1.85)
    tau_grid = sorted({round(float(x), 4) for x in np.linspace(tau_lo, tau_hi, 25)} | {round(tau_req_f, 4)})
    rho_grid = sorted({0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.0, round(rho_req_f, 4)})

    best_tau = tau_req_f
    best_rho = rho_req_f
    best_loss = float("inf")

    for tau in tau_grid:
        q_base = F.softmax(z32 / tau, dim=-1)
        for rho in rho_grid:
            q_cand = _apply_top_p(q_base, rho)
            loss = _tempquant_divergence(p_target, q_cand, objective=objective, eta=eta)
            if loss < best_loss:
                best_loss = loss
                best_tau = tau
                best_rho = rho

    # Two-stage local refinement around the coarse winner.
    for tau_span, rho_span in ((0.06, 0.04), (0.015, 0.01)):
        t_cands = sorted(
            {
                round(min(2.50, max(0.08, best_tau + d)), 4)
                for d in np.linspace(-tau_span, tau_span, 9)
            }
        )
        r_cands = sorted(
            {
                round(min(1.0, max(0.50, best_rho + d)), 4)
                for d in np.linspace(-rho_span, rho_span, 7)
            }
        )
        for tau in t_cands:
            q_base = F.softmax(z32 / tau, dim=-1)
            for rho in r_cands:
                q_cand = _apply_top_p(q_base, rho)
                loss = _tempquant_divergence(p_target, q_cand, objective=objective, eta=eta)
                if loss < best_loss:
                    best_loss = loss
                    best_tau = tau
                    best_rho = rho

    return float(best_tau), float(best_rho)


def compute_tempquant_table(
    u_cal: torch.Tensor,
    z_cal: torch.Tensor,
    *,
    objective: str = "fkl",
    eta: float = 1e-4,
) -> dict[str, dict[str, float]]:
    """Compute Global TempQuant calibration table for (T=0.6, top_p=0.95) and (T=1.0, top_p=0.95)."""
    u32 = u_cal.detach().to(torch.float32).reshape(-1, u_cal.shape[-1])
    z32 = z_cal.detach().to(torch.float32).reshape(-1, z_cal.shape[-1])
    table: dict[str, dict[str, float]] = {}

    for key, (tau_req, rho_req) in (
        ("t0.6_p0.95", (0.6, 0.95)),
        ("t1.0_p0.95", (1.0, 0.95)),
    ):
        p_target = _apply_top_p(F.softmax(u32 / tau_req, dim=-1), rho_req)
        q_before = _apply_top_p(F.softmax(z32 / tau_req, dim=-1), rho_req)
        fkl_before = _tempquant_divergence(p_target, q_before, objective=objective, eta=eta)

        tau_opt, rho_opt = fit_global_tempquant(
            u32, z32, tau_req=tau_req, rho_req=rho_req, objective=objective, eta=eta
        )
        q_after = _apply_top_p(F.softmax(z32 / tau_opt, dim=-1), rho_opt)
        fkl_after = _tempquant_divergence(p_target, q_after, objective=objective, eta=eta)
        red_pct = 100.0 * (1.0 - fkl_after / fkl_before) if fkl_before > 1e-12 else 0.0

        table[key] = {
            "tau_req": tau_req,
            "rho_req": rho_req,
            "tau_opt": tau_opt,
            "rho_opt": rho_opt,
            "fkl_before": fkl_before,
            "fkl_after": fkl_after,
            "fkl_reduction_pct": red_pct,
        }

    return table


def _normalize_token_batches(
    tokens: Sequence[int] | Sequence[Sequence[int]] | torch.Tensor,
) -> list[list[int]]:
    if isinstance(tokens, torch.Tensor):
        if tokens.ndim == 1:
            return [[int(x) for x in tokens.detach().cpu().tolist()]]
        if tokens.ndim == 2:
            return [[int(x) for x in row] for row in tokens.detach().cpu().tolist()]
        raise ValueError(f"tokens tensor must be 1D or 2D, got ndim={tokens.ndim}")
    seq = list(tokens)
    if not seq:
        return []
    if isinstance(seq[0], (list, tuple, torch.Tensor)):
        return [
            [int(x) for x in (row.detach().cpu().tolist() if isinstance(row, torch.Tensor) else row)]
            for row in seq  # type: ignore[union-attr]
        ]
    return [[int(x) for x in seq]]  # type: ignore[arg-type]


def compute_divergence_64(
    teacher_tokens: Sequence[int] | Sequence[Sequence[int]] | torch.Tensor,
    quant_tokens: Sequence[int] | Sequence[Sequence[int]] | torch.Tensor,
) -> dict[str, Any]:
    """Compute first-token divergence index and @32 / @64 exact-match rates."""
    t_batch = _normalize_token_batches(teacher_tokens)
    q_batch = _normalize_token_batches(quant_tokens)
    if len(t_batch) != len(q_batch) or not t_batch:
        raise ValueError("teacher_tokens and quant_tokens must be non-empty with equal batch size")

    div_indices: list[int] = []
    exact_32_hits = 0
    exact_64_hits = 0
    agree_32_sum = 0.0
    agree_64_sum = 0.0

    for t_seq, q_seq in zip(t_batch, q_batch, strict=True):
        t64 = t_seq[:64]
        q64 = q_seq[:64]
        eff64 = min(len(t64), len(q64))
        first_div = eff64
        for idx in range(eff64):
            if t64[idx] != q64[idx]:
                first_div = idx
                break
        if first_div == eff64 and len(t64) != len(q64):
            first_div = eff64
        div_indices.append(first_div)

        t32 = t_seq[:32]
        q32 = q_seq[:32]
        eff32 = min(len(t32), len(q32))
        if eff32 > 0 and len(t32) == len(q32) and t32 == q32:
            exact_32_hits += 1
        if eff64 > 0 and len(t64) == len(q64) and t64 == q64:
            exact_64_hits += 1

        agree_32_sum += (
            sum(1 for a, b in zip(t32[:eff32], q32[:eff32], strict=True) if a == b) / max(1, eff32)
        )
        agree_64_sum += (
            sum(1 for a, b in zip(t64[:eff64], q64[:eff64], strict=True) if a == b) / max(1, eff64)
        )

    n = len(t_batch)
    return {
        "first_divergence_idx": float(sum(div_indices) / n),
        "per_sample_divergence_idx": div_indices,
        "exact_match_32": exact_32_hits / n,
        "exact_match_64": exact_64_hits / n,
        "token_agree_32": agree_32_sum / n,
        "token_agree_64": agree_64_sum / n,
    }


def score_logit_axis(
    fp16_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    *,
    critical_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Vectorized GPU/CPU scorer for Chat/CoT/Code-JSON and Wiki2 diagnostic axes."""
    z_p = fp16_logits.detach().to(torch.float32).reshape(-1, fp16_logits.shape[-1])
    z_q = quant_logits.detach().to(torch.float32).reshape(-1, quant_logits.shape[-1])

    lp_p = F.log_softmax(z_p, dim=-1)
    lp_q = F.log_softmax(z_q, dim=-1)
    p = torch.exp(lp_p)
    q = torch.exp(lp_q)

    kl = (p * (lp_p - lp_q)).sum(dim=-1).clamp(min=0.0)
    ear = torch.minimum(p, q).sum(dim=-1).clamp(min=0.0, max=1.0)
    h_p = -(p * lp_p).sum(dim=-1)
    h_q = -(q * lp_q).sum(dim=-1)

    p_max, arg_p = p.max(dim=-1)
    arg_q = q.argmax(dim=-1)
    flipped = (arg_p != arg_q).to(torch.float32)

    kl_np = kl.cpu().numpy()
    p90 = float(np.quantile(kl_np, 0.90))
    tail_slice = kl_np[kl_np >= p90]
    cvar90 = float(np.mean(tail_slice)) if tail_slice.size else float(np.mean(kl_np))

    # Entropy-fork critical tokens (H > mu + 1.5*sigma with p_max in [0.25, 0.85]) OR lexical mask.
    h_mean = float(h_p.mean().item())
    h_std = float(h_p.std(unbiased=False).item())
    fork_mask = (h_p > h_mean + 1.5 * h_std) & (p_max >= 0.25) & (p_max < 0.85)
    crit = fork_mask if critical_mask is None else (fork_mask | critical_mask.reshape(-1).to(z_p.device))

    hi_mask = p_max >= 0.85
    mid_mask = (p_max >= 0.25) & (p_max < 0.85)
    low_conf = p_max < 0.25

    def _masked_mean(vals: torch.Tensor, mask: torch.Tensor) -> float:
        if not bool(mask.any()):
            return 0.0
        return float(vals[mask].mean().item())

    delta_h_hi = _masked_mean(h_q - h_p, low_conf)
    k_top = min(64, z_p.shape[-1])
    if bool(low_conf.any()) and k_top >= 2:
        std_p = torch.topk(z_p[low_conf], k=k_top, dim=-1).values.std(dim=-1).mean()
        std_q = torch.topk(z_q[low_conf], k=k_top, dim=-1).values.std(dim=-1).mean()
        t_eff = float((std_p / std_q.clamp(min=1e-8)).item())
    else:
        t_eff = 1.0

    return {
        "kld_median": float(np.median(kl_np)),
        "kld_mean": float(np.mean(kl_np)),
        "kld_p95": float(np.quantile(kl_np, 0.95)),
        "kld_p99": float(np.quantile(kl_np, 0.99)),
        "cvar90_kl": cvar90,
        "ear": float(ear.mean().item()),
        "top1_agree": float(1.0 - flipped.mean().item()),
        "flip_hi": _masked_mean(flipped, hi_mask),
        "flip_mid": _masked_mean(flipped, mid_mask),
        "flip_crit": _masked_mean(flipped, crit),
        "kld_crit": _masked_mean(kl, crit),
        "delta_h_hi": delta_h_hi,
        "t_eff": t_eff,
    }


def kv_amplification_ratio(kld_q_kv: float, kld_q_fp16: float, kld_fp16_kv: float) -> float:
    """Super-additive Weight x KV-Cache amplification ratio; >1.35 flags V-cache absmax inflation."""
    if kld_fp16_kv <= 1e-12:
        return 1.0
    return max(0.0, (kld_q_kv - kld_q_fp16) / kld_fp16_kv)


def detect_layer_spikes(layer_rfns: list[float], *, z_thresh: float = 3.5) -> tuple[int, ...]:
    """Identify layers whose delta_rfn_l exceeds median + z_thresh * MAD."""
    if len(layer_rfns) < 4:
        return ()
    arr = np.asarray(layer_rfns, dtype=np.float64)
    deltas = np.empty_like(arr)
    deltas[0] = arr[0]
    deltas[1:] = arr[1:] - arr[:-1]
    med = float(np.median(deltas))
    mad = float(np.median(np.abs(deltas - med)))
    scale = max(1.4826 * mad, 1e-6)
    spikes = [int(i) for i, d in enumerate(deltas) if (d - med) > z_thresh * scale]
    return tuple(spikes)


def evaluate_red_flags(
    report: DiagReport,
    *,
    stock_wiki2_med: float | None = None,
) -> list[str]:
    """Deterministic triggers deciding whether a rung enters the <90s surgical self-healing loop."""
    flags: list[str] = []
    if report.layer_rfn_spikes:
        flags.append(f"layer_rfn_spikes:{list(report.layer_rfn_spikes)}")
    for t in report.q_fallback_tensors:
        if any(t.endswith(sfx) for sfx in _CRITICAL_FALLBACK_SUFFIXES):
            flags.append(f"q_fallback:{t}")
            break

    med = max(report.chat_med_kl, 1e-9)
    if report.chat_p99_kl / med > 150.0:
        flags.append("chat_p99_spike")
    if report.cvar90_kl / med > 25.0:
        flags.append("cvar90_spike")

    tau_crit = 0.025 if report.bits >= 4.0 else (0.05 if report.bits >= 3.0 else 0.09)
    if report.flip_crit > tau_crit:
        flags.append("flip_crit")

    if report.needle_nll_delta > 0.15 or report.needle_flip > 0.10 or report.max_attn_drift > 0.08:
        flags.append("long_context_needle")

    if report.rho_kv_6_6 > 1.35 or report.rho_kv_4_4 > 1.50:
        flags.append("kv_cache_fragility")

    if stock_wiki2_med is not None and stock_wiki2_med > 1e-9 and report.wiki2_med_kl > 1.15 * stock_wiki2_med:
        flags.append("wiki2_overcal_regression")
    return flags


def plan_exact_bpw_swap(
    offending_names: list[str],
    groups: Sequence[_GroupSensLike],
    current_bits: dict[str, float],
    *,
    delta_k: float = 0.5,
    k_min: float = 1.5,
    k_max: float = 8.0,
) -> tuple[dict[str, float], float]:
    """Promote offending tie-groups by +delta_k and steal from cheapest marginal-KL donors (dBPW ~ 0)."""
    gmap = {g.name: g for g in groups}
    updated = dict(current_bits)
    total_params = max(1, sum(g.numel for g in groups))
    offend_set = set(offending_names)
    needed_bit_params = 0.0

    for name in offending_names:
        g = gmap[name]
        cur = updated[name]
        cands = [b for b in sorted(g.allowed_bits) if cur < b <= min(k_max, cur + delta_k + 0.5)]
        if not cands:
            continue
        nxt = cands[0]
        needed_bit_params += g.numel * (nxt - cur)
        updated[name] = nxt

    # Steal from lowest marginal-KL cost per freed bit-param until bit-budget is balanced.
    while needed_bit_params > 0.001 * total_params:
        best_name: str | None = None
        best_next = 0.0
        best_score = float("inf")
        for g in groups:
            if g.name in offend_set or g.is_head:
                continue
            cur = updated[g.name]
            lowers = [b for b in sorted(g.allowed_bits, reverse=True) if k_min <= b < cur]
            if not lowers:
                continue
            nxt = lowers[0]
            freed = g.numel * (cur - nxt)
            if freed <= 0.0:
                continue
            kl_inc = max(0.0, g.kl_by_bits[nxt] - g.kl_by_bits[cur])
            score = kl_inc / freed
            if score < best_score:
                best_score = score
                best_name = g.name
                best_next = nxt
        if best_name is None:
            break
        g_donor = gmap[best_name]
        needed_bit_params -= g_donor.numel * (updated[best_name] - best_next)
        updated[best_name] = best_next

    old_bpw = sum(g.numel * current_bits[g.name] for g in groups) / total_params
    new_bpw = sum(g.numel * updated[g.name] for g in groups) / total_params
    return updated, new_bpw - old_bpw


def should_accept_repair(
    before: DiagReport,
    after: DiagReport,
    trigger_metric: str,
    bpw_delta: float,
) -> tuple[bool, str]:
    """Disjoint holdout verification gate: >=15% gain on failure axis + <=3% guard on all others."""
    if abs(bpw_delta) > 0.005:
        return False, f"rejected: |dBPW|={abs(bpw_delta):.4f} > 0.005"

    val_before = float(getattr(before, trigger_metric))
    val_after = float(getattr(after, trigger_metric))
    if val_before <= 1e-12 or val_after > 0.85 * val_before:
        return False, f"rejected: {trigger_metric} improved <15% ({val_before:.5g} -> {val_after:.5g})"

    guards = [
        ("chat_med_kl", 1.03),
        ("wiki2_med_kl", 1.03),
        ("chat_p99_kl", 1.05),
        ("kv_q6_6_kl", 1.03),
    ]
    for field, lim in guards:
        if field == trigger_metric:
            continue
        b_val = float(getattr(before, field))
        a_val = float(getattr(after, field))
        if b_val > 1e-12 and a_val > lim * b_val:
            return False, f"rejected: {field} regressed ({b_val:.5g} -> {a_val:.5g})"

    pct = 100.0 * (1.0 - val_after / val_before)
    return True, f"accepted: {trigger_metric} -{pct:.1f}% (dBPW {bpw_delta:+.4f})"


def append_bench_ledger(ledger_path: Path | str, record: BenchRecord) -> None:
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")


def compute_ppl_from_nll(mean_nll: float) -> float:
    return math.exp(min(mean_nll, 80.0))


def score_unseen_rollout_agreement(
    ref_rollouts: list[list[int]],
    quant_rollouts: list[list[int]],
    *,
    horizon: int = 32,
    loop_ngram: int = 8,
    loop_repeats: int = 3,
) -> dict[str, float]:
    """Score multi-token greedy rollout fidelity on strictly unseen prompts (anti-overfitting gate)."""
    if len(ref_rollouts) != len(quant_rollouts) or not ref_rollouts:
        raise ValueError("ref_rollouts and quant_rollouts must be non-empty lists of equal length")

    exact_hits = 0
    prefix_sum = 0.0
    tok_matches = 0
    tok_total = 0
    loop_hits = 0

    for ref_seq, q_seq in zip(ref_rollouts, quant_rollouts, strict=True):
        if detect_reasoning_loop(q_seq, ngram=loop_ngram, min_repeats=loop_repeats):
            loop_hits += 1
        r_h = ref_seq[:horizon]
        q_h = q_seq[:horizon]
        eff_len = min(len(r_h), len(q_h))
        if eff_len == 0:
            continue
        pref = 0
        for a, b in zip(r_h[:eff_len], q_h[:eff_len], strict=True):
            if a == b:
                pref += 1
            else:
                break
        prefix_sum += pref
        if pref == eff_len and len(r_h) == len(q_h):
            exact_hits += 1
        tok_matches += sum(1 for a, b in zip(r_h[:eff_len], q_h[:eff_len], strict=True) if a == b)
        tok_total += eff_len

    n = len(ref_rollouts)
    return {
        "rollout_exact_match": exact_hits / n,
        "rollout_mean_prefix": prefix_sum / n,
        "rollout_token_agree": tok_matches / max(1, tok_total),
        "rollout_loop_rate": loop_hits / n,
    }
