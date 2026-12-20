"""FR7a: HQ-Diag60 5-axis diagnostic scorers, <90s exact-BPW self-heal gate, and A/B bench ledger."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .allocate import TensorGroupSens
from .specs import BenchRecord, DiagReport

_CRITICAL_FALLBACK_SUFFIXES = (".v_proj", ".o_proj", ".down_proj", "lm_head")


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
    groups: list[TensorGroupSens],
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
    """Score multi-token greedy rollout fidelity on strictly unseen prompts (anti-overfitting gate).

    Computes exact horizon-token sequence agreement (Rollout@H), mean matching prefix length,
    positional token agreement, and long-rollout repetition loop rate.
    """
    from .polish import detect_reasoning_loop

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

