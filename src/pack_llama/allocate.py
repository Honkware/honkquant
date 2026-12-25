"""Tier 3: GA-EB sensitivity anchoring, NatScale Jeffreys calibration, 2D SwiGLU coupling, Balas-Zemel HiGHS MILP, AF-QContext adjoint, and EXL3 recipe generation."""

from __future__ import annotations

import gc
import json
import math
import re
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import Bounds, LinearConstraint, brentq, milp
from scipy.sparse import csc_matrix

from .geometry import classify_tensor_role
from .specs import ArchTrait, LayerGeometry, ModelTopology, RungPlan

CODEBOOK_LOCK = "mul1"
VALID_EXL3_BITS: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0)
_STANDARD_EXL3_BITS: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)
_EXPERT_IDX_RE = re.compile(r"\.experts\.\d+\.")
_EMPIRICAL_EXL3_RD: dict[float, float] = {
    1.5: 9.50,
    2.0: 3.10,
    2.5: 1.00,
    3.0: 0.42,
    3.5: 0.21,
    4.0: 0.11,
    5.0: 0.035,
    6.0: 0.011,
    7.0: 0.0033,
    8.0: 0.001,
}


def default_allowed_bits(target_bpw: float) -> tuple[float, ...]:
    """Return balanced EXL3 candidate bitrates bracketing target_bpw up to 8.0."""
    tb = float(target_bpw)
    pool = (1.0, *_STANDARD_EXL3_BITS) if tb <= 1.85 else _STANDARD_EXL3_BITS
    lo = max(pool[0], round((tb - 1.0) * 2.0) / 2.0)
    hi = min(8.0, round((tb + 2.0) * 2.0) / 2.0)
    bits = tuple(b for b in pool if lo <= b <= hi)
    if len(bits) >= 2:
        return bits
    below = [b for b in pool if b <= tb]
    above = [b for b in pool if b >= tb]
    picked = sorted(set(([below[-1]] if below else []) + ([above[0]] if above else [])))
    return tuple(picked) if picked else pool


def _apply_hybrid_full_attn_floor(
    name: str,
    bits: tuple[float, ...],
    target_bpw: float,
    topo: ModelTopology | None,
) -> tuple[float, ...]:
    """Keep global/NoPE full-attention layers from starving under short-context MILP calibration."""
    if not bits or topo is None or not topo.is_hybrid or not topo.nope_layers:
        return bits
    role, lidx = classify_tensor_role(name)
    if lidx not in set(topo.nope_layers):
        return bits
    if role in ("attn_k", "attn_v"):
        want = float(target_bpw) + 1.0
    elif role in ("attn_q", "attn_o", "attn_gate", "attn_qkv"):
        want = float(target_bpw)
    else:
        return bits
    hi = max(bits)
    floor_req = min(hi, want)
    filtered = tuple(b for b in bits if b >= floor_req)
    return filtered if filtered else (hi,)


@dataclass(frozen=True, slots=True)
class TensorGroupSens:
    name: str
    numel: int
    kl_by_bits: dict[float, float]
    long_kl_by_bits: dict[float, float] | None = None
    row_rel_var: float = 0.0
    allowed_bits: tuple[float, ...] = _STANDARD_EXL3_BITS
    polish_discount: float = 0.12
    polish_cost: float = 1.0
    is_head: bool = False
    is_fragile_hybrid: bool = False
    pinned_bits: float | None = None
    coupled_group: str | None = None


@dataclass(frozen=True, slots=True)
class AllocationSolution:
    bits_by_group: dict[str, float]
    polish_groups: tuple[str, ...]
    head_bits: int
    total_bits: float
    predicted_kl: float
    predicted_long_kl: float
    flat_kl: float
    rel_gain: float


@dataclass(frozen=True, slots=True)
class AutoDecision:
    mode: str  # "sc" or "flat"
    snr_sc: float
    lcb95_gain: float
    point_gain: float
    solution: AllocationSolution


def _allow_global_r1(topo: ModelTopology) -> bool:
    return not (
        topo.has_dflash2
        or topo.is_dflash_draft
        or topo.has_ple_or_attn_res
        or topo.has_qsa_indexer
        or topo.has_mhc
    )


def exl3_adjoint_kl_second_order(
    mse_scale: float,
    gamma_refit: float,
    trace_d: float,
    sv_sq: np.ndarray,
    g_out_diag: np.ndarray,
) -> float:
    """Exact 2nd-order E2E KL of stock EXL3 where L^-T, H_k, diag(su) cancel identically."""
    out_term = float(np.dot(sv_sq.astype(np.float64), g_out_diag.astype(np.float64)))
    return 0.5 * float(mse_scale) * float(gamma_refit) * float(trace_d) * max(0.0, out_term)


def antithetic_cv_estimate(
    kl_pos: np.ndarray,
    kl_neg: np.ndarray,
    q_vals: np.ndarray | None = None,
    mu_q: float = 0.0,
) -> tuple[float, float, float]:
    """Return (mean_kl, rel_sem_var, cliff_asymmetry) using antithetic W +- dW + control variate."""
    pos = np.asarray(kl_pos, dtype=np.float64)
    neg = np.asarray(kl_neg, dtype=np.float64)
    av = 0.5 * (pos + neg)
    if q_vals is not None and av.size > 1:
        q = np.asarray(q_vals, dtype=np.float64)
        var_q = float(np.var(q, ddof=1))
        if var_q > 1e-18:
            cov_aq = float(np.cov(av, q, ddof=1)[0, 1])
            beta_star = cov_aq / var_q
            av = av - beta_star * (q - mu_q)

    mean_kl = max(float(np.mean(av)), 1e-15)
    if av.size > 1:
        sem_var = float(np.var(av, ddof=1)) / av.size
        rel_sem_var = sem_var / (mean_kl * mean_kl)
    else:
        rel_sem_var = 0.0
    denom = float(np.sum(np.abs(pos) + np.abs(neg)))
    asymmetry = float(np.sum(np.abs(pos - neg)) / denom) if denom > 1e-18 else 0.0
    return mean_kl, rel_sem_var, asymmetry


def james_stein_shrink(
    sens_density: np.ndarray,
    rel_var: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Empirical-Bayes shrinkage in log-sensitivity space; returns (shrunk_density, snr_sc)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-15)
    y = np.log(np.maximum(np.asarray(sens_density, dtype=np.float64), 1e-15))
    v = np.maximum(np.asarray(rel_var, dtype=np.float64), 0.0)

    y_bar = float(np.sum(w * y))
    obs_var = float(np.sum(w * (y - y_bar) ** 2))
    noise_var = float(np.sum(w * v))
    sig_var = max(0.0, obs_var - noise_var)
    snr = (sig_var / noise_var) if noise_var > 1e-15 else (float("inf") if sig_var > 0 else 0.0)

    if obs_var <= 1e-15:
        return np.full_like(sens_density, math.exp(y_bar), dtype=np.float64), 0.0

    kappa = np.clip(1.0 - v / obs_var, 0.0, 1.0)
    y_shrunk = y_bar + kappa * (y - y_bar)
    return np.exp(y_shrunk), snr


def ga_eb_anchor(
    sc_kl: np.ndarray,
    geom_prior: np.ndarray,
    layer_indices: np.ndarray,
    *,
    interior_min_layer: int = 5,
    huber_delta: float = 0.85,
) -> np.ndarray:
    """Huber-Clipped Geometry-Anchored Empirical Bayes (GA-EB).

    Fits log-scale offset via interior-layer median (layer >= 5) and clips log-residuals
    to [-huber_delta, +huber_delta], killing front-heavy prompt-KL illusions.
    """
    sc = np.maximum(np.asarray(sc_kl, dtype=np.float64), 1e-15)
    gp = np.maximum(np.asarray(geom_prior, dtype=np.float64), 1e-15)
    layers = np.asarray(layer_indices, dtype=np.int64)
    if sc.shape != gp.shape or sc.shape != layers.shape:
        raise ValueError("sc_kl, geom_prior, and layer_indices must have identical shapes")

    log_sc = np.log(sc)
    log_gp = np.log(gp)
    diff = log_sc - log_gp

    interior_mask = layers >= interior_min_layer
    offset = float(np.median(diff[interior_mask])) if np.any(interior_mask) else float(np.median(diff))
    residual = diff - offset
    clipped = np.clip(residual, -abs(huber_delta), abs(huber_delta))
    return np.exp(log_gp + offset + clipped)


def _jeffreys_to_uniform(log_g: np.ndarray, p: float) -> float:
    scaled = p * log_g
    scaled = scaled - float(np.max(scaled))
    w = np.exp(scaled)
    q = w / float(np.sum(w))
    n = q.size
    u = 1.0 / n
    log_q = np.log(np.maximum(q, 1e-300))
    log_u = -math.log(n)
    return float(np.sum((q - u) * (log_q - log_u)))


def natscale_calibrate_weights(
    g: np.ndarray,
    tau: float = 1.0,
    *,
    is_exact_kl: bool = False,
) -> tuple[np.ndarray, float]:
    """Jeffreys contrast calibration (NatScale) for warped analytical proxies; bypassed for exact KL."""
    arr = np.maximum(np.asarray(g, dtype=np.float64), 1e-15)
    if is_exact_kl or arr.size <= 1 or tau <= 0.0:
        return arr.copy(), 1.0

    log_g = np.log(arr)
    log_g_centered = log_g - float(np.mean(log_g))
    if float(np.var(log_g_centered)) < 1e-12:
        return arr.copy(), 1.0

    p_lo, p_hi = 1e-4, 8.0
    j_lo = _jeffreys_to_uniform(log_g_centered, p_lo)
    j_hi = _jeffreys_to_uniform(log_g_centered, p_hi)

    if tau <= j_lo:
        p_star = p_lo
    elif tau >= j_hi:
        p_star = p_hi
    else:
        p_star = float(
            brentq(lambda p: _jeffreys_to_uniform(log_g_centered, p) - tau, p_lo, p_hi, xtol=1e-9)
        )

    # Preserve geometric mean so calibrated weights stay on the same numerical scale as g.
    geo_mean = math.exp(float(np.mean(log_g)))
    calibrated = geo_mean * np.exp(p_star * log_g_centered)
    return calibrated, p_star


def af_qcontext_alpha(
    target_bpw: float,
    *,
    high_bpw: float = 3.0,
    low_bpw: float = 1.5,
    max_alpha: float = 0.35,
) -> float:
    """Bitrate-adaptive AF-QContext adjoint weight: strictly 0.0 for bpw >= 3.0, C1 smoothstep below."""
    if target_bpw >= high_bpw:
        return 0.0
    span = max(high_bpw - low_bpw, 1e-6)
    t = min(max((high_bpw - target_bpw) / span, 0.0), 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return float(max_alpha * smooth)


def apply_af_qcontext_adjoint(
    base_sens: np.ndarray,
    layer_indices: np.ndarray,
    num_layers: int,
    target_bpw: float,
    *,
    max_alpha: float = 0.35,
) -> np.ndarray:
    """Apply reverse-mode AF-QContext depth adjoint (identity for target_bpw >= 3.0)."""
    sens = np.asarray(base_sens, dtype=np.float64)
    alpha = af_qcontext_alpha(target_bpw, max_alpha=max_alpha)
    if alpha == 0.0 or sens.size == 0:
        return sens.copy()

    layers = np.asarray(layer_indices, dtype=np.float64)
    denom = float(max(1, num_layers - 1))
    depth_frac = 1.0 - np.clip(layers / denom, 0.0, 1.0)
    mult = 1.0 + alpha * depth_frac
    mean_mult = float(np.mean(mult))
    if mean_mult > 1e-12:
        mult = mult / mean_mult
    return sens * mult


def _prune_group_dominance(
    costs_i: np.ndarray,
    sizes_i: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove strictly dominated choices (larger or equal size with worse or equal cost)."""
    order = np.lexsort((costs_i, sizes_i))
    kept_orig: list[int] = []
    kept_c: list[float] = []
    kept_s: list[float] = []
    best_cost = float("inf")

    for idx in order:
        s = float(sizes_i[idx])
        c = float(costs_i[idx])
        if kept_s and abs(s - kept_s[-1]) <= 1e-12:
            if c < kept_c[-1]:
                kept_orig[-1] = int(idx)
                kept_c[-1] = c
                best_cost = min(best_cost, c)
            continue
        if c < best_cost - 1e-15:
            kept_orig.append(int(idx))
            kept_c.append(c)
            kept_s.append(s)
            best_cost = c

    return (
        np.asarray(kept_orig, dtype=np.int64),
        np.asarray(kept_c, dtype=np.float64),
        np.asarray(kept_s, dtype=np.float64),
    )


def _lower_convex_hull(
    costs_i: np.ndarray,
    sizes_i: np.ndarray,
) -> list[int]:
    """Indices into already-pruned (increasing size, decreasing cost) arrays forming lower convex hull."""
    hull: list[int] = []
    for j in range(len(sizes_i)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            # Slope (c2 - c1)/(s2 - s1) must be strictly increasing (less negative).
            lhs = (costs_i[i2] - costs_i[i1]) * (sizes_i[j] - sizes_i[i2])
            rhs = (costs_i[j] - costs_i[i2]) * (sizes_i[i2] - sizes_i[i1])
            if lhs >= rhs - 1e-15:
                hull.pop()
            else:
                break
        hull.append(j)
    return hull


def _solve_mckp_milp_core(
    pruned_costs: list[np.ndarray],
    pruned_sizes: list[np.ndarray],
    budget: float,
    free_groups: list[int],
    fixed_choices: np.ndarray,
) -> np.ndarray | None:
    """Solve MCKP over free_groups via HiGHS MILP (presolve=False) with remaining groups fixed."""
    fixed_size = 0.0
    free_set = set(free_groups)
    for gi in range(len(pruned_costs)):
        if gi not in free_set:
            fixed_size += float(pruned_sizes[gi][fixed_choices[gi]])
    rem_budget = budget - fixed_size
    if rem_budget < -1e-9:
        return None

    c_list: list[float] = []
    s_list: list[float] = []
    slices: list[tuple[int, int]] = []
    for gi in free_groups:
        start = len(c_list)
        c_list.extend(pruned_costs[gi].tolist())
        s_list.extend(pruned_sizes[gi].tolist())
        slices.append((start, len(c_list)))

    n_vars = len(c_list)
    n_free = len(free_groups)
    A = np.zeros((n_free + 1, n_vars), dtype=np.float64)
    lb = np.full(n_free + 1, -np.inf, dtype=np.float64)
    ub = np.full(n_free + 1, np.inf, dtype=np.float64)
    for k, (st, en) in enumerate(slices):
        A[k, st:en] = 1.0
        lb[k] = 1.0
        ub[k] = 1.0
    A[n_free, :] = np.asarray(s_list, dtype=np.float64)
    ub[n_free] = rem_budget * (1.0 + 1e-9) + 1e-12

    res = milp(
        c=np.asarray(c_list, dtype=np.float64),
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars)),
        constraints=LinearConstraint(A, lb, ub),
        options={"presolve": False},
    )
    if not res.success or res.x is None:
        return None

    out = fixed_choices.copy()
    for k, gi in enumerate(free_groups):
        st, en = slices[k]
        out[gi] = int(np.argmax(res.x[st:en]))
    return out


def solve_mckp_highs_pruned(
    costs: Sequence[np.ndarray] | np.ndarray,
    sizes: Sequence[np.ndarray] | np.ndarray,
    budget: float,
    *,
    core_radius: int = 12,
) -> np.ndarray:
    """Dominance-pruned Balas-Zemel core-reduced HiGHS MILP for Multiple-Choice Knapsack."""
    n_groups = len(costs)
    if n_groups == 0:
        return np.empty((0,), dtype=np.int64)
    if len(sizes) != n_groups:
        raise ValueError("costs and sizes must have the same number of groups")

    orig_maps: list[np.ndarray] = []
    p_costs: list[np.ndarray] = []
    p_sizes: list[np.ndarray] = []

    min_possible_size = 0.0
    for gi in range(n_groups):
        ci = np.asarray(costs[gi], dtype=np.float64)
        si = np.asarray(sizes[gi], dtype=np.float64)
        if ci.size == 0 or ci.shape != si.shape:
            raise ValueError(f"group {gi} has invalid cost/size arrays")
        omap, pc, ps = _prune_group_dominance(ci, si)
        orig_maps.append(omap)
        p_costs.append(pc)
        p_sizes.append(ps)
        min_possible_size += float(ps[0])

    if min_possible_size > budget * (1.0 + 1e-9) + 1e-12:
        raise ValueError(
            f"MCKP budget {budget} is smaller than minimum feasible size {min_possible_size}"
        )

    # Fractional LP relaxation via lower convex hull incremental slopes (Balas-Zemel).
    lp_choice = np.zeros(n_groups, dtype=np.int64)
    increments: list[tuple[float, int, int, float]] = []
    for gi in range(n_groups):
        hull = _lower_convex_hull(p_costs[gi], p_sizes[gi])
        lp_choice[gi] = hull[0]
        for h_idx in range(len(hull) - 1):
            a, b = hull[h_idx], hull[h_idx + 1]
            ds = float(p_sizes[gi][b] - p_sizes[gi][a])
            dc = float(p_costs[gi][a] - p_costs[gi][b])
            if ds > 1e-15:
                increments.append((dc / ds, gi, b, ds))

    increments.sort(key=lambda item: -item[0])
    used = min_possible_size
    critical_slope = 0.0
    for slope, gi, next_idx, ds in increments:
        if used + ds <= budget * (1.0 + 1e-9):
            lp_choice[gi] = next_idx
            used += ds
            critical_slope = slope
        else:
            critical_slope = slope
            break

    # Compute marginal slope distance to critical_slope for each group to build the core.
    if n_groups <= 2 * core_radius:
        free_groups = list(range(n_groups))
    else:
        group_dist: list[tuple[float, int]] = []
        for gi in range(n_groups):
            cur = int(lp_choice[gi])
            best_d = float("inf")
            if cur > 0:
                ds = float(p_sizes[gi][cur] - p_sizes[gi][cur - 1])
                dc = float(p_costs[gi][cur - 1] - p_costs[gi][cur])
                if ds > 1e-15:
                    best_d = min(best_d, abs(dc / ds - critical_slope))
            if cur + 1 < len(p_sizes[gi]):
                ds = float(p_sizes[gi][cur + 1] - p_sizes[gi][cur])
                dc = float(p_costs[gi][cur] - p_costs[gi][cur + 1])
                if ds > 1e-15:
                    best_d = min(best_d, abs(dc / ds - critical_slope))
            group_dist.append((best_d, gi))
        group_dist.sort(key=lambda item: item[0])
        free_groups = sorted(gi for _, gi in group_dist[: 2 * core_radius])

    sol_pruned = _solve_mckp_milp_core(p_costs, p_sizes, budget, free_groups, lp_choice)
    if sol_pruned is None:
        # Fallback to full non-dominated HiGHS MILP if core reduction was infeasible.
        sol_pruned = _solve_mckp_milp_core(
            p_costs, p_sizes, budget, list(range(n_groups)), lp_choice
        )
    if sol_pruned is None:
        raise RuntimeError("HiGHS MCKP MILP failed to find a feasible solution")

    return np.asarray([orig_maps[gi][sol_pruned[gi]] for gi in range(n_groups)], dtype=np.int64)


def build_swiglu_2d_candidates(
    gate_kl: dict[float, float],
    up_kl: dict[float, float],
    down_kl: dict[float, float],
    numel_gate: int,
    numel_up: int,
    numel_down: int,
    allowed_bits: tuple[float, ...] = _STANDARD_EXL3_BITS,
) -> tuple[list[tuple[float, float]], np.ndarray, np.ndarray]:
    """Construct exact 2D SwiGLU (K_gu, K_down) choices enforcing hard K_gate == K_up (Issue #502)."""
    valid_gu = [b for b in allowed_bits if b in gate_kl and b in up_kl]
    valid_down = [b for b in allowed_bits if b in down_kl]
    if not valid_gu or not valid_down:
        raise ValueError("SwiGLU projections must share at least one valid bitrate")

    pairs: list[tuple[float, float]] = []
    costs: list[float] = []
    sizes: list[float] = []
    for k_gu in valid_gu:
        gu_cost = float(gate_kl[k_gu]) + float(up_kl[k_gu])
        gu_size = float(numel_gate + numel_up) * k_gu
        for k_down in valid_down:
            pairs.append((k_gu, k_down))
            costs.append(gu_cost + float(down_kl[k_down]))
            sizes.append(gu_size + float(numel_down) * k_down)
    return pairs, np.asarray(costs, dtype=np.float64), np.asarray(sizes, dtype=np.float64)


def _nearest_rate(bits: float, allowed: tuple[float, ...]) -> float:
    return min(allowed, key=lambda b: (abs(b - bits), b))


def compute_structural_floors(
    topo: ModelTopology,
    geometries: Sequence[LayerGeometry] | None,
    target_bpw: float,
) -> dict[str, float]:
    """Compute bitrate-calibrated structural floors (lm_head K=8, hybrid NoPE +1.0, SPIKY_VIT 8/6/4.5, force_bf16)."""
    floors: dict[str, float] = {"lm_head": 8.0}
    nope_set = set(topo.nope_layers)
    nope_floor = min(8.0, _nearest_rate(target_bpw + 1.0, _STANDARD_EXL3_BITS))
    is_spiky_vit = bool(topo.traits & ArchTrait.SPIKY_VIT) or topo.has_vision
    n_vis = max(topo.num_vision_layers, 12)
    vis_late_start = max(8, int(round(0.75 * n_vis)))

    if geometries:
        for g in geometries:
            if g.force_bf16:
                floors[g.name] = 16.0
                continue
            if g.role == "lm_head":
                floors[g.name] = 8.0
                continue
            if g.role == "qsa_indexer" and topo.has_qsa_indexer:
                floors[g.name] = 8.0
                continue
            if topo.is_hybrid and g.layer_idx in nope_set and g.role.startswith("attn_"):
                floors[g.name] = max(floors.get(g.name, 0.0), nope_floor)
            if is_spiky_vit and g.role.startswith("vit_"):
                if g.layer_idx <= 3:
                    floors[g.name] = max(floors.get(g.name, 0.0), 8.0)
                elif g.layer_idx < vis_late_start:
                    floors[g.name] = max(floors.get(g.name, 0.0), 6.0)
                else:
                    floors[g.name] = max(floors.get(g.name, 0.0), 4.5)
    else:
        # Topology-only symbolic floors when per-tensor geometries are not yet supplied.
        if topo.is_hybrid:
            for layer_idx in topo.nope_layers:
                floors[f"model.layers.{layer_idx}.self_attn"] = nope_floor
        if topo.has_qsa_indexer:
            floors["index_qk_proj"] = 8.0
        if is_spiky_vit and topo.num_vision_layers > 0:
            for v_idx in range(topo.num_vision_layers):
                if v_idx <= 3:
                    floors[f"v.blk.{v_idx}"] = 8.0
                elif v_idx < vis_late_start:
                    floors[f"v.blk.{v_idx}"] = 6.0
                else:
                    floors[f"v.blk.{v_idx}"] = 4.5

    return floors


def _flat_rate(g: TensorGroupSens, target_bpw: float, default_head_bits: int) -> float:
    if g.pinned_bits is not None:
        return g.pinned_bits
    return _nearest_rate(float(default_head_bits) if g.is_head else target_bpw, g.allowed_bits)


def _flat_baseline_kl(
    groups: list[TensorGroupSens],
    target_bpw: float,
    default_head_bits: int = 8,
) -> tuple[float, float]:
    short_kl = 0.0
    long_kl = 0.0
    for g in groups:
        b = _flat_rate(g, target_bpw, default_head_bits)
        short_kl += g.kl_by_bits[b]
        if g.long_kl_by_bits is not None:
            long_kl += g.long_kl_by_bits[b]
        else:
            long_kl += g.kl_by_bits[b]
    return short_kl, long_kl


def solve_joint_milp(
    groups: list[TensorGroupSens],
    target_bpw: float,
    *,
    default_head_bits: int = 8,
    long_nonreg_eps: float = 0.02,
    lambda_long: float = 0.25,
    polish_budget: float = 0.0,
) -> AllocationSolution:
    """Exact HiGHS MILP over discrete EXL3 rates (incl. K=16, pinned_bits, hard K_gate == K_up coupling)."""
    if not groups:
        raise ValueError("groups must be non-empty")

    body_numel = sum(g.numel for g in groups if not g.is_head and g.pinned_bits is None)
    head_numel = sum(g.numel for g in groups if g.is_head and g.pinned_bits is None)
    pinned_bits_total = sum(g.numel * g.pinned_bits for g in groups if g.pinned_bits is not None)
    total_budget = body_numel * target_bpw + head_numel * float(default_head_bits) + pinned_bits_total
    flat_short, flat_long = _flat_baseline_kl(groups, target_bpw, default_head_bits)
    has_long = any(g.long_kl_by_bits is not None for g in groups)

    # Collapse coupled_group members into exact super-groups whenever members have no independent
    # polish choices (polish_budget <= 0 or no rate <= 3.0), shrinking 28k-expert MoE MILPs >1000x
    # while remaining algebraically identical to the full uncollapsed formulation.
    def _valid_rates(grp: TensorGroupSens) -> list[float]:
        if grp.pinned_bits is not None:
            return [grp.pinned_bits] if grp.pinned_bits in grp.kl_by_bits else []
        return [b for b in grp.allowed_bits if b in grp.kl_by_bits and b in VALID_EXL3_BITS]

    raw_coupled: dict[str, list[int]] = {}
    for gi, g in enumerate(groups):
        if g.coupled_group is not None:
            raw_coupled.setdefault(g.coupled_group, []).append(gi)

    collapsible_cgroups: dict[str, list[float]] = {}
    for cname, idxs in raw_coupled.items():
        if len(idxs) < 2:
            continue
        members = [groups[i] for i in idxs]
        if any(m.is_head for m in members):
            continue
        v_lists = [_valid_rates(m) for m in members]
        if any(not v for v in v_lists):
            bad_m = next(m for m, v in zip(members, v_lists, strict=True) if not v)
            raise ValueError(f"group {bad_m.name!r} has no valid rates in kl_by_bits")
        common_b = sorted(set.intersection(*(set(v) for v in v_lists)))
        if not common_b:
            raise RuntimeError(f"HiGHS MILP failed: coupled_group {cname!r} has empty rate intersection")
        can_collapse = (
            polish_budget <= 0.0
            or all(m.pinned_bits is not None for m in members)
            or all(b > 3.0 for b in common_b)
        )
        if can_collapse:
            collapsible_cgroups[cname] = common_b

    solve_groups: list[TensorGroupSens] = []
    expand_map: list[list[int]] = []
    emitted_cgroups: set[str] = set()
    for gi, g in enumerate(groups):
        cname = g.coupled_group
        if cname is not None and cname in collapsible_cgroups:
            if cname in emitted_cgroups:
                continue
            emitted_cgroups.add(cname)
            idxs = raw_coupled[cname]
            members = [groups[i] for i in idxs]
            common_b = collapsible_cgroups[cname]
            kl_sum = {b: sum(m.kl_by_bits[b] for m in members) for b in common_b}
            long_sum = (
                {
                    b: sum(
                        (m.long_kl_by_bits[b] if m.long_kl_by_bits is not None else m.kl_by_bits[b])
                        for m in members
                    )
                    for b in common_b
                }
                if has_long
                else None
            )
            pinned_val = common_b[0] if (len(common_b) == 1 and any(m.pinned_bits is not None for m in members)) else None
            solve_groups.append(
                TensorGroupSens(
                    name=f"__coupled__:{cname}",
                    numel=sum(m.numel for m in members),
                    kl_by_bits=kl_sum,
                    long_kl_by_bits=long_sum,
                    allowed_bits=tuple(common_b),
                    is_head=False,
                    pinned_bits=pinned_val,
                    coupled_group=None,
                )
            )
            expand_map.append(idxs)
        else:
            solve_groups.append(g)
            expand_map.append([gi])

    vars_meta: list[tuple[int, float, int]] = []
    c_obj: list[float] = []
    bit_cost: list[float] = []
    long_cost: list[float] = []
    pol_cost: list[float] = []
    group_slices: list[tuple[int, int]] = []
    group_rate_vars: list[dict[float, list[int]]] = []

    for gi, g in enumerate(solve_groups):
        start = len(vars_meta)
        rate_map: dict[float, list[int]] = {}
        valid_b = _valid_rates(g)
        if not valid_b:
            raise ValueError(f"group {g.name!r} has no valid rates in kl_by_bits")
        for b in valid_b:
            kl_s = g.kl_by_bits[b]
            kl_l = g.long_kl_by_bits[b] if g.long_kl_by_bits is not None else kl_s
            polish_opts = (
                (0, 1)
                if (polish_budget > 0.0 and not g.is_head and g.pinned_bits is None and b <= 3.0)
                else (0,)
            )
            for p in polish_opts:
                scale = (1.0 - g.polish_discount) if p == 1 else 1.0
                idx = len(vars_meta)
                vars_meta.append((gi, b, p))
                rate_map.setdefault(b, []).append(idx)
                c_obj.append(kl_s * scale + lambda_long * kl_l * scale)
                bit_cost.append(g.numel * b)
                long_cost.append(kl_l * scale)
                pol_cost.append(g.polish_cost * p)
        group_slices.append((start, len(vars_meta)))
        group_rate_vars.append(rate_map)

    coupled_members: dict[str, list[int]] = {}
    for gi, g in enumerate(solve_groups):
        if g.coupled_group is not None:
            coupled_members.setdefault(g.coupled_group, []).append(gi)
    coupling_rows: list[tuple[int, int, float]] = []
    for members in coupled_members.values():
        if len(members) < 2:
            continue
        ref = members[0]
        all_rates = sorted({b for m in members for b in group_rate_vars[m]})
        for other in members[1:]:
            for b in all_rates:
                coupling_rows.append((ref, other, b))

    n_vars = len(vars_meta)
    c = np.asarray(c_obj, dtype=np.float64)
    integrality = np.ones(n_vars, dtype=np.int8)
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    n_rows = len(solve_groups) + 1 + int(has_long) + int(polish_budget > 0.0) + len(coupling_rows)
    a_rows: list[int] = []
    a_cols: list[int] = []
    a_vals: list[float] = []
    lb = np.full(n_rows, -np.inf, dtype=np.float64)
    ub = np.full(n_rows, np.inf, dtype=np.float64)

    for gi, (s, e) in enumerate(group_slices):
        a_rows.extend([gi] * (e - s))
        a_cols.extend(range(s, e))
        a_vals.extend([1.0] * (e - s))
        lb[gi] = 1.0
        ub[gi] = 1.0

    row = len(solve_groups)
    a_rows.extend([row] * n_vars)
    a_cols.extend(range(n_vars))
    a_vals.extend(bit_cost)
    ub[row] = total_budget * (1.0 + 1e-6)
    row += 1

    long_row_idx = -1
    if has_long:
        long_row_idx = row
        a_rows.extend([row] * n_vars)
        a_cols.extend(range(n_vars))
        a_vals.extend(long_cost)
        ub[row] = flat_long * (1.0 + long_nonreg_eps)
        row += 1

    if polish_budget > 0.0:
        a_rows.extend([row] * n_vars)
        a_cols.extend(range(n_vars))
        a_vals.extend(pol_cost)
        ub[row] = polish_budget
        row += 1

    for ref, other, b in coupling_rows:
        for idx in group_rate_vars[ref].get(b, ()):
            a_rows.append(row)
            a_cols.append(idx)
            a_vals.append(1.0)
        for idx in group_rate_vars[other].get(b, ()):
            a_rows.append(row)
            a_cols.append(idx)
            a_vals.append(-1.0)
        lb[row] = 0.0
        ub[row] = 0.0
        row += 1

    A = csc_matrix((np.asarray(a_vals, dtype=np.float64), (np.asarray(a_rows, dtype=np.int32), np.asarray(a_cols, dtype=np.int32))), shape=(n_rows, n_vars))
    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lb, ub))
    if (not res.success or res.x is None) and long_row_idx >= 0:
        keep = np.arange(n_rows) != long_row_idx
        A_relax = A.tocsr()[keep].tocsc()
        lb_relax = lb[keep]
        ub_relax = ub[keep]
        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(A_relax, lb_relax, ub_relax),
        )
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS MILP failed: {res.message}")

    bits_by_group: dict[str, float] = {}
    polish_groups: list[str] = []
    head_bits = default_head_bits
    pred_short = 0.0
    pred_long = 0.0
    used_bits = 0.0

    for si, (s, e) in enumerate(group_slices):
        pick = s + int(np.argmax(res.x[s:e]))
        _, b, p = vars_meta[pick]
        for orig_gi in expand_map[si]:
            g = groups[orig_gi]
            bits_by_group[g.name] = b
            if g.is_head:
                head_bits = int(round(b))
            if p == 1:
                polish_groups.append(g.name)
            scale = (1.0 - g.polish_discount) if p == 1 else 1.0
            pred_short += g.kl_by_bits[b] * scale
            pred_long += (g.long_kl_by_bits[b] if g.long_kl_by_bits is not None else g.kl_by_bits[b]) * scale
            used_bits += g.numel * b

    total_numel = max(1, sum(g.numel for g in groups))
    rel_gain = (1.0 - pred_short / flat_short) if flat_short > 1e-18 else 0.0
    return AllocationSolution(
        bits_by_group=bits_by_group,
        polish_groups=tuple(polish_groups),
        head_bits=head_bits,
        total_bits=used_bits / total_numel,
        predicted_kl=pred_short,
        predicted_long_kl=pred_long,
        flat_kl=flat_short,
        rel_gain=rel_gain,
    )


def select_post_sc_polish_mask(
    groups: list[TensorGroupSens],
    bits_by_group: dict[str, float],
    max_param_fraction: float = 0.25,
) -> tuple[str, ...]:
    """Rank post-SC tensors (K <= 3.0) by polish gain density G_i = KL_i(K_i)*eta(K_i) / N_i."""
    eta_map = {1.0: 0.16, 1.5: 0.14, 2.0: 0.12, 2.5: 0.08, 3.0: 0.05}
    total_params = sum(g.numel for g in groups if not g.is_head)
    budget = total_params * max_param_fraction
    scored: list[tuple[float, TensorGroupSens]] = []
    for g in groups:
        if g.is_head:
            continue
        k = bits_by_group[g.name]
        if k > 3.0:
            continue
        eta = eta_map.get(k, 0.0)
        gain_density = (g.kl_by_bits[k] * eta) / max(1, g.numel)
        scored.append((gain_density, g))
    scored.sort(key=lambda pair: -pair[0])
    chosen: list[str] = []
    used = 0
    for _, g in scored:
        if used + g.numel > budget and chosen:
            continue
        chosen.append(g.name)
        used += g.numel
    return tuple(chosen)


def decide_sc_auto(
    groups: list[TensorGroupSens],
    target_bpw: float,
    topo: ModelTopology,
    *,
    default_head_bits: int = 8,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> tuple[AutoDecision, RungPlan]:
    """James-Stein minimax --sc auto gate with parametric bootstrap LCB95 and SNR guard."""
    body = [g for g in groups if not g.is_head and g.pinned_bits is None]
    densities = np.array(
        [g.kl_by_bits[_flat_rate(g, target_bpw, default_head_bits)] / max(1, g.numel) for g in body],
        dtype=np.float64,
    )
    rel_vars = np.array([g.row_rel_var for g in body], dtype=np.float64)
    weights = np.array([g.numel for g in body], dtype=np.float64)
    shrunk_density, snr_sc = james_stein_shrink(densities, rel_vars, weights)

    shrunk_groups: list[TensorGroupSens] = []
    bi = 0
    for g in groups:
        if g.is_head or g.pinned_bits is not None:
            shrunk_groups.append(g)
            continue
        ratio = float(shrunk_density[bi] / max(densities[bi], 1e-15))
        bi += 1
        shrunk_groups.append(
            TensorGroupSens(
                name=g.name,
                numel=g.numel,
                kl_by_bits={b: v * ratio for b, v in g.kl_by_bits.items()},
                long_kl_by_bits=(
                    {b: v * ratio for b, v in g.long_kl_by_bits.items()}
                    if g.long_kl_by_bits is not None
                    else None
                ),
                row_rel_var=g.row_rel_var,
                allowed_bits=g.allowed_bits,
                polish_discount=g.polish_discount,
                polish_cost=g.polish_cost,
                is_head=False,
                is_fragile_hybrid=g.is_fragile_hybrid,
                pinned_bits=None,
                coupled_group=g.coupled_group,
            )
        )

    sol = solve_joint_milp(shrunk_groups, target_bpw, default_head_bits=default_head_bits)

    rng = np.random.default_rng(seed)
    boot_gains = np.empty(n_bootstrap, dtype=np.float64)
    base_short = np.array(
        [g.kl_by_bits[_flat_rate(g, target_bpw, default_head_bits)] for g in shrunk_groups],
        dtype=np.float64,
    )
    sc_short = np.array(
        [g.kl_by_bits[sol.bits_by_group[g.name]] for g in shrunk_groups],
        dtype=np.float64,
    )
    sigma = np.sqrt(np.maximum(np.array([g.row_rel_var for g in shrunk_groups]), 0.0))
    for i in range(n_bootstrap):
        mult = np.exp(rng.normal(0.0, sigma))
        f_sum = float(np.sum(base_short * mult))
        s_sum = float(np.sum(sc_short * mult))
        boot_gains[i] = (1.0 - s_sum / f_sum) if f_sum > 1e-18 else 0.0
    lcb95 = float(np.percentile(boot_gains, 5))

    tau = 0.05 if target_bpw <= 3.5 else 0.08
    has_fragile = any(g.is_fragile_hybrid for g in groups) and target_bpw <= 3.5
    use_sc = (lcb95 >= tau and snr_sc >= 2.0) or (has_fragile and sol.rel_gain >= 0.03)
    mode = "sc" if use_sc else "flat"

    active_bits = (
        sol.bits_by_group
        if use_sc
        else {g.name: _flat_rate(g, target_bpw, default_head_bits) for g in groups}
    )
    polish_mask = select_post_sc_polish_mask(shrunk_groups, active_bits) if target_bpw <= 3.0 else ()
    use_h_ref = target_bpw >= 4.0
    sigma_floor = 0.025 + 0.06 * (4.0 ** (-(target_bpw - 2.0))) if use_h_ref else 0.025
    polish_mode = "deep" if target_bpw <= 2.5 else ("full" if target_bpw <= 3.0 else "off")

    plan = RungPlan(
        bits=target_bpw,
        alloc_mode=mode,
        head_bits=sol.head_bits if use_sc else default_head_bits,
        codebook=CODEBOOK_LOCK,
        use_h_ref=use_h_ref,
        sigma_reg_floor=sigma_floor,
        use_spinquant_r1=_allow_global_r1(topo),
        polish_mode=polish_mode,
        polish_mask=polish_mask,
        predicted_sc_gain=sol.rel_gain,
        snr_sc=snr_sc if math.isfinite(snr_sc) else 999.0,
    )
    decision = AutoDecision(
        mode=mode,
        snr_sc=snr_sc,
        lcb95_gain=lcb95,
        point_gain=sol.rel_gain,
        solution=sol,
    )
    return decision, plan


def plan_rung(
    topo: ModelTopology,
    target_bpw: float,
    *,
    groups: list[TensorGroupSens] | None = None,
    geometries: Sequence[LayerGeometry] | None = None,
    default_head_bits: int = 8,
    recipe_path: Path | None = None,
) -> RungPlan:
    """Build a complete RungPlan for a target bpw using GA-EB / MILP when groups are given."""
    if groups:
        _, plan = decide_sc_auto(
            groups,
            target_bpw,
            topo,
            default_head_bits=default_head_bits,
        )
        if recipe_path is not None:
            return RungPlan(
                bits=plan.bits,
                alloc_mode=plan.alloc_mode,
                head_bits=plan.head_bits,
                codebook=plan.codebook,
                use_h_ref=plan.use_h_ref,
                sigma_reg_floor=plan.sigma_reg_floor,
                use_spinquant_r1=plan.use_spinquant_r1,
                polish_mode=plan.polish_mode,
                recipe_path=recipe_path,
                polish_mask=plan.polish_mask,
                predicted_sc_gain=plan.predicted_sc_gain,
                snr_sc=plan.snr_sc,
            )
        return plan

    floors = compute_structural_floors(topo, geometries, target_bpw)
    head_bits = int(round(floors.get("lm_head", float(default_head_bits))))
    use_sc = topo.is_moe or topo.is_hybrid or bool(topo.traits & ArchTrait.SPIKY_VIT)
    use_h_ref = target_bpw >= 4.0
    sigma_floor = 0.025 + 0.06 * (4.0 ** (-(target_bpw - 2.0))) if use_h_ref else 0.025
    polish_mode = "deep" if target_bpw <= 2.5 else ("full" if target_bpw <= 3.0 else "off")
    return RungPlan(
        bits=target_bpw,
        alloc_mode="sc" if use_sc else "flat",
        head_bits=head_bits,
        codebook=CODEBOOK_LOCK,
        use_h_ref=use_h_ref,
        sigma_reg_floor=sigma_floor,
        use_spinquant_r1=_allow_global_r1(topo),
        polish_mode=polish_mode,
        recipe_path=recipe_path,
    )


def _yaml_bit_scalar(val: float) -> int | float:
    """Return Python int for whole bitrates (exllamav3 pybind11 rejects float 4.0) and float for half-bits."""
    v = float(val)
    r = round(v)
    return int(r) if abs(v - r) < 1e-6 else v


def generate_recipe(
    bits_by_group: dict[str, float],
    *,
    head_bits: int = 8,
    topo: ModelTopology | None = None,
    geometries: Sequence[LayerGeometry] | None = None,
    target_bpw: float | None = None,
) -> dict[str, Any]:
    """Generate a stock exllamav3 convert.py compatible YAML recipe dict with 'overrides'."""
    overrides: dict[str, float] = {
        k: float(v)
        for k, v in bits_by_group.items()
        if not any(skip in k for skip in ("vision_tower", "visual.", "multi_modal_projector"))
    }

    if topo is not None and target_bpw is not None:
        floors = compute_structural_floors(topo, geometries, target_bpw)
        for key, floor_b in floors.items():
            if any(skip in key for skip in ("vision_tower", "visual.", "multi_modal_projector")):
                continue
            if key in overrides:
                overrides[key] = max(overrides[key], float(floor_b))
            elif key != "lm_head" and (geometries is not None):
                overrides[key] = float(floor_b)

    # Enforce hard K_gate == K_up lockstep (exllamav3 Issue #502) for gate_proj/up_proj and w1/w3.
    for key in list(overrides.keys()):
        if key.endswith(".gate_proj") and ".self_attn." not in key:
            mate = key[:-len("gate_proj")] + "up_proj"
        elif key.endswith(".w1"):
            mate = key[:-3] + ".w3"
        else:
            role, _ = classify_tensor_role(key)
            mate = (
                key.replace("gate_proj", "up_proj")
                if role in ("ffn_gate", "expert_gate", "shared_gate") and key.endswith(".gate_proj")
                else ""
            )
        if mate and mate in overrides and overrides[key] != overrides[mate]:
            locked = max(overrides[key], overrides[mate])
            overrides[key] = locked
            overrides[mate] = locked

    # Enforce GDP3 / GatedDeltaNetSplit lockstep: {q_proj, k_proj, v_proj, o_gate_proj} share identical EXL3 K.
    gdp3_parents = {k.rsplit(".", 1)[0] for k in overrides if k.endswith(".o_gate_proj") and "." in k}
    for parent in sorted(gdp3_parents):
        sibs = [f"{parent}.{leaf}" for leaf in ("q_proj", "k_proj", "v_proj", "o_gate_proj") if f"{parent}.{leaf}" in overrides]
        if len(sibs) > 1:
            locked = max(overrides[s] for s in sibs)
            for s in sibs:
                overrides[s] = locked

    # Enforce uniform expert bitrate per (layer, role) for exl3_moe_coop_dp4a.
    expert_groups: dict[str, list[str]] = {}
    for key in overrides:
        if _EXPERT_IDX_RE.search(key):
            grp = _EXPERT_IDX_RE.sub(".experts.*.", key)
            expert_groups.setdefault(grp, []).append(key)
    for grp_keys in expert_groups.values():
        if len(grp_keys) > 1:
            uniform_b = max(overrides[k] for k in grp_keys)
            for k in grp_keys:
                overrides[k] = uniform_b

    clean_map = {k: _yaml_bit_scalar(overrides[k]) for k in sorted(overrides.keys())}
    recipe: dict[str, Any] = {
        "codebook": CODEBOOK_LOCK,
        "head_bits": int(head_bits),
        "tensors": clean_map,
        "overrides": dict(clean_map),
    }
    if target_bpw is not None:
        recipe["target_bpw"] = _yaml_bit_scalar(target_bpw)
        recipe["bpw"] = _yaml_bit_scalar(target_bpw)
    return recipe


def write_recipe_yaml(recipe: dict[str, Any], out_path: Path | str) -> Path:
    """Write an EXL3 recipe dict to YAML for stock exllamav3 convert.py."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    return path


def _pack_upper_tri_f32(mat: Any) -> Any:
    import torch

    m32 = (0.5 * (mat.detach().to(torch.float32) + mat.detach().to(torch.float32).T)).contiguous()
    n = int(m32.shape[0])
    idx = torch.triu_indices(n, n, device=m32.device)
    return m32[idx[0], idx[1]].contiguous().cpu()


def measure_adjoint_sensitivities(
    model: Any,
    input_batches: Sequence[Any],
    *,
    allowed_bits: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    exclude_substrings: tuple[str, ...] = (
        "lm_head",
        "embed_tokens",
        "vision_tower",
        "visual",
        "multi_modal_projector",
    ),
    hout_dir: Path | str | None = None,
    export_full_hout: bool = True,
    max_full_hout_dim: int = 8192,
    fisher_mode: str = "model_stratified",
    apply_lw_qis: bool = True,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    rank_guard: float = 1e-4,
) -> list[TensorGroupSens]:
    """Compute 2nd-order Fisher E2E KL sensitivity (and optional LW-QIS --hessians hout/hout_diag) in 1 forward pass.

    When fisher_mode == "model_stratified", uses exact top-1 deterministic + 1 conditional-tail draw
    from the model distribution p = softmax(softcap(logits)) with zero label-noise bias.
    """
    import torch
    import torch.nn.functional as F

    if not input_batches:
        raise ValueError("input_batches must be non-empty")
    if fisher_mode not in ("model_stratified", "empirical"):
        raise ValueError(f"Unsupported fisher_mode={fisher_mode!r}; expected 'model_stratified' or 'empirical'")

    x_sq_acc: dict[str, torch.Tensor] = {}
    g_sq_acc: dict[str, torch.Tensor] = {}
    g_cov_acc: dict[str, torch.Tensor] = {}
    tok_acc: dict[str, int] = {}
    fwd_obs: dict[str, int] = {}
    count_toks = [True]
    linears: dict[str, torch.nn.Linear] = {}
    handles: list[Any] = []
    want_hout = hout_dir is not None
    out_mult = float(output_multiplier)
    softcap = float(final_logit_softcapping)
    if out_mult == 1.0 and softcap == 0.0:
        from .polish import _extract_logit_scaling

        out_mult, softcap = _extract_logit_scaling(getattr(model, "config", None))

    def _make_fwd_hook(name: str):
        def _hook(_mod: Any, inputs: tuple[Any, ...], _output: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
            sq = (x * x).mean(dim=0).cpu()
            x_sq_acc[name] = sq if name not in x_sq_acc else (x_sq_acc[name] + sq)
            fwd_obs[name] = fwd_obs.get(name, 0) + 1

        return _hook

    def _make_bwd_hook(name: str, out_dim: int):
        do_full = want_hout and export_full_hout and out_dim <= max_full_hout_dim

        def _hook(_mod: Any, _grad_in: Any, grad_out: tuple[Any, ...]) -> None:
            if not grad_out or not isinstance(grad_out[0], torch.Tensor):
                return
            g = grad_out[0].detach().to(torch.float32).reshape(-1, grad_out[0].shape[-1])
            n_tok = max(int(g.shape[0]), 1)
            if fisher_mode == "model_stratified":
                # Each draw scales per-token NLL by sqrt(w_draw), so summing raw squares/outer
                # products across Draw 1 (top-1) and Draw 2 (tail) yields exact E_p[g g^T] * n_tok.
                sq = (g * g).sum(dim=0).cpu()
                g_sq_acc[name] = sq if name not in g_sq_acc else (g_sq_acc[name] + sq)
                if do_full:
                    cov = (g.T @ g).cpu()
                    g_cov_acc[name] = cov if name not in g_cov_acc else (g_cov_acc[name] + cov)
                if count_toks[0]:
                    tok_acc[name] = tok_acc.get(name, 0) + n_tok
            else:
                sq = (g * g).mean(dim=0).cpu()
                g_sq_acc[name] = sq if name not in g_sq_acc else (g_sq_acc[name] + sq)
                if do_full:
                    cov = ((g.T @ g) / float(n_tok)).cpu()
                    g_cov_acc[name] = cov if name not in g_cov_acc else (g_cov_acc[name] + cov)
                tok_acc[name] = tok_acc.get(name, 0) + 1

        return _hook

    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if any(s in name for s in exclude_substrings):
            continue
        if mod.in_features % 128 != 0 or mod.out_features % 128 != 0:
            continue
        linears[name] = mod
        handles.append(mod.register_forward_hook(_make_fwd_hook(name)))
        handles.append(mod.register_full_backward_hook(_make_bwd_hook(name, int(mod.out_features))))

    was_training = bool(getattr(model, "training", False))
    model.eval()
    prev_grad_flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in prev_grad_flags:
        p.requires_grad_(False)

    # Keep all weight.requires_grad=False (halves BF16 VRAM & skips weight.grad compute);
    # enable grad flow from input embedding outputs so full backward hooks receive grad_out.
    emb_mods: list[torch.nn.Module] = []
    if callable(getattr(model, "get_input_embeddings", None)):
        emb_cand = model.get_input_embeddings()
        if isinstance(emb_cand, torch.nn.Module):
            emb_mods.append(emb_cand)
    if not emb_mods:
        emb_mods = [m for m in model.modules() if isinstance(m, torch.nn.Embedding)]

    def _enable_out_grad(_mod: Any, _inputs: Any, output: Any) -> Any:
        if isinstance(output, torch.Tensor) and output.is_floating_point() and not output.requires_grad:
            output.requires_grad_(True)
        return output

    if emb_mods:
        for emb_m in emb_mods:
            handles.append(emb_m.register_forward_hook(_enable_out_grad))
    else:
        for mod in linears.values():
            mod.weight.requires_grad_(True)

    is_gc = bool(getattr(model, "is_gradient_checkpointing", False))

    try:
        for batch in input_batches:
            ids = batch if isinstance(batch, torch.Tensor) else torch.as_tensor(batch, dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            dev = next(model.parameters()).device
            ids = ids.to(dev)
            model.zero_grad(set_to_none=True)

            def _fwd_log_probs(tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                out_t = model(tok_ids)
                logits_t = out_t.logits if hasattr(out_t, "logits") else out_t
                if logits_t.shape[1] < 2:
                    return logits_t, logits_t
                sh = logits_t[:, :-1, :].contiguous().to(torch.float32) * out_mult
                if softcap > 0.0:
                    sh = softcap * torch.tanh(sh / softcap)
                flat = sh.view(-1, sh.shape[-1])
                return flat, F.log_softmax(flat, dim=-1) if fisher_mode == "model_stratified" else flat

            if fisher_mode == "model_stratified":
                flat_logits, log_p = _fwd_log_probs(ids)
                if flat_logits.shape[1] < 2 and log_p.shape[1] < 2:
                    continue
                with torch.no_grad():
                    p = torch.exp(log_p)
                    w1, c1 = p.max(dim=-1)
                    w2 = (1.0 - w1).clamp(min=0.0)
                    has_tail = bool((w2 > 1e-9).any())
                    if has_tail:
                        p.scatter_(1, c1.unsqueeze(1), 0.0)
                        p.div_(p.sum(dim=-1, keepdim=True).clamp(min=1e-12))
                        c2 = torch.multinomial(p, 1).squeeze(-1)
                    else:
                        c2 = c1
                    del p
                count_toks[0] = True
                nll1 = -log_p.gather(1, c1.unsqueeze(1)).squeeze(1)
                loss1 = (w1.detach().sqrt() * nll1).sum()
                loss1.backward(retain_graph=(has_tail and not is_gc))
                if has_tail:
                    model.zero_grad(set_to_none=True)
                    count_toks[0] = False
                    if is_gc:
                        del log_p, flat_logits, nll1, loss1
                        _flat2, log_p = _fwd_log_probs(ids)
                    nll2 = -log_p.gather(1, c2.unsqueeze(1)).squeeze(1)
                    loss2 = (w2.detach().sqrt() * nll2).sum()
                    loss2.backward()
                    count_toks[0] = True
            else:
                flat_logits, _ = _fwd_log_probs(ids)
                if flat_logits.ndim < 2 or flat_logits.shape[0] == 0:
                    continue
                shift_labels = ids[:, 1:].contiguous()
                loss = F.cross_entropy(flat_logits, shift_labels.view(-1))
                loss.backward()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
        for p, flag in prev_grad_flags:
            p.requires_grad_(flag)
        if was_training:
            model.train()

    groups: list[TensorGroupSens] = []
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS)
    if not valid_bits:
        valid_bits = _STANDARD_EXL3_BITS

    hout_root = Path(hout_dir) if hout_dir is not None else None
    if hout_root is not None:
        from safetensors.torch import save_file

        from .hessian import shrink_lw_qis

        hout_root.mkdir(parents=True, exist_ok=True)

    raw_sens: dict[str, float] = {}
    for name, mod in linears.items():
        n_fwd = max(fwd_obs.get(name, 0), 1)
        n_tok = max(tok_acc.get(name, 0), 1)
        x_sq = x_sq_acc.get(name)
        g_sq = g_sq_acc.get(name)
        w32 = mod.weight.detach().to(torch.float32).cpu()
        if x_sq is not None and g_sq is not None:
            x_mean = (x_sq / float(n_fwd)).clamp(min=1e-12)
            g_mean = (g_sq / float(n_tok)).clamp(min=1e-12)
            # Exact diagonal 2nd-order E2E KL sensitivity: sum_{o,i} g_o^2 * W_{o,i}^2 * x_i^2 / 12
            w_x = (w32 * w32) @ x_mean
            raw_sens[name] = max(float(torch.dot(g_mean, w_x).item()) / 12.0, 1e-18)
            if hout_root is not None:
                payload: dict[str, torch.Tensor] = {"hout_diag": g_mean.contiguous().cpu()}
                if name in g_cov_acc:
                    cov_mean = g_cov_acc[name] / float(n_tok)
                    if apply_lw_qis:
                        n_eff_val = max(float(n_tok), 20.0) if fisher_mode == "model_stratified" else max(float(n_tok * 32), 20.0)
                        cov_mean = shrink_lw_qis(cov_mean, n_eff=n_eff_val, rank_guard=float(rank_guard))
                    payload["hout"] = _pack_upper_tri_f32(cov_mean)
                save_file(payload, str(hout_root / f"{name}.safetensors"))
        else:
            raw_sens[name] = max(float((w32 * w32).sum().item()) / 12.0, 1e-18)

    if hout_root is not None and raw_sens:
        (hout_root / "_fisher_sens.json").write_text(
            json.dumps(raw_sens, indent=2) + "\n", encoding="utf-8"
        )

    # Normalize + square-root damp raw 1-pass Fisher variance so MILP never starves wide MLPs.
    med_sens = float(np.median(list(raw_sens.values()))) if raw_sens else 1.0
    for name, mod in linears.items():
        rel_sens = max(raw_sens[name] / max(med_sens, 1e-18), 1e-6)
        base_sens = float(rel_sens**0.5)
        kl_map = {
            float(b): base_sens * _EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5)))
            for b in valid_bits
        }
        coupled: str | None = None
        norm_name = _EXPERT_IDX_RE.sub(".experts.*.", name)
        if "gate_proj" in norm_name and ".self_attn." not in norm_name:
            coupled = norm_name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in norm_name:
            coupled = norm_name.replace("up_proj", "mlp_swiglu")
        elif norm_name.endswith((".w1", ".w3")):
            coupled = norm_name[:-3] + ".mlp_swiglu"
        elif _EXPERT_IDX_RE.search(name):
            coupled = norm_name

        groups.append(
            TensorGroupSens(
                name=name,
                numel=int(mod.weight.numel()),
                kl_by_bits=kl_map,
                allowed_bits=valid_bits,
                coupled_group=coupled,
            )
        )
    return groups


def build_adjoint_milp_recipe(
    model: Any,
    input_batches: Sequence[Any],
    target_bpw: float,
    *,
    head_bits: int = 8,
    topo: ModelTopology | None = None,
    allowed_bits: tuple[float, ...] | None = None,
    out_path: Path | str | None = None,
    hout_dir: Path | str | None = None,
    export_full_hout: bool = True,
) -> tuple[dict[str, Any], AllocationSolution]:
    """Run 1-pass adjoint Fisher sensitivity + exact HiGHS MILP (+ optional --hessians hout export) and emit -rcp YAML."""
    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)
    groups = measure_adjoint_sensitivities(
        model,
        input_batches,
        allowed_bits=allowed_bits,
        hout_dir=hout_dir,
        export_full_hout=export_full_hout,
    )
    if topo is not None and topo.is_hybrid and topo.nope_layers:
        groups = [
            replace(
                g,
                allowed_bits=_apply_hybrid_full_attn_floor(
                    g.name, g.allowed_bits, float(target_bpw), topo
                ),
            )
            for g in groups
        ]
    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
    )
    recipe = generate_recipe(
        sol.bits_by_group,
        head_bits=int(sol.head_bits),
        topo=topo,
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol


_NON_TEXT_MODULE_SUBSTRINGS: tuple[str, ...] = (
    "vision_tower",
    "visual",
    "multi_modal_projector",
    "audio_tower",
    "vision_model",
    "mm_projector",
)


def _is_non_text_module_name(name: str) -> bool:
    low = name.lower()
    return any(s in low for s in _NON_TEXT_MODULE_SUBSTRINGS)


@contextmanager
def _init_empty_parameters():
    """Instantiate a PyTorch/HF module with all parameters on meta while preserving real CPU buffers."""
    try:
        from accelerate import init_empty_weights  # type: ignore[import-not-found]
    except Exception:
        init_empty_weights = None

    if init_empty_weights is not None:
        with init_empty_weights(include_buffers=False):
            yield
        return

    import torch

    orig_register_parameter = torch.nn.Module.register_parameter

    def _meta_register_parameter(self: torch.nn.Module, name: str, param: Any) -> None:
        if param is not None:
            param = torch.nn.Parameter(
                torch.empty(param.shape, dtype=param.dtype, device="meta"),
                requires_grad=False,
            )
        orig_register_parameter(self, name, param)

    torch.nn.Module.register_parameter = _meta_register_parameter  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = orig_register_parameter  # type: ignore[method-assign]


def _hf_auto_model_classes() -> list[Any]:
    import transformers

    classes: list[Any] = []
    for attr in (
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModel",
    ):
        cls = getattr(transformers, attr, None)
        if cls is not None and cls not in classes:
            classes.append(cls)
    return classes


def _instantiate_hf_model_meta(ref_dir: Path | str, *, trust_remote_code: bool = True) -> Any:
    """Build an HF model skeleton with meta parameters and initialized CPU buffers."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(ref_dir), trust_remote_code=trust_remote_code)
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False

    last_err: Exception | None = None
    for cls in _hf_auto_model_classes():
        from_cfg = getattr(cls, "from_config", None)
        if not callable(from_cfg):
            continue
        try:
            with _init_empty_parameters():
                return from_cfg(cfg, trust_remote_code=trust_remote_code)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"failed to instantiate HF model skeleton for {ref_dir}: {last_err}")


def _load_hf_model_resident(
    ref_dir: Path | str,
    *,
    dtype: Any,
    device_map: Any,
    trust_remote_code: bool = True,
) -> Any:
    """Load an HF model trying AutoModelForCausalLM first, then multimodal AutoModel fallbacks."""
    last_err: Exception | None = None
    for cls in _hf_auto_model_classes():
        from_pt = getattr(cls, "from_pretrained", None)
        if not callable(from_pt):
            continue
        try:
            return from_pt(
                str(ref_dir),
                torch_dtype=dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"failed to load HF model from {ref_dir}: {last_err}")


class _SafetensorsWeightReader:
    """LRU-cached safetensors shard reader supporting tied lm_head fallback."""

    def __init__(self, model_dir: Path | str, *, max_open: int = 8) -> None:
        from .polish import load_shard_map

        self.root = Path(model_dir)
        self.shard_map = load_shard_map(self.root)
        self.max_open = max(1, int(max_open))
        self._handles: OrderedDict[str, Any] = OrderedDict()

    def _open_shard(self, rel: str) -> Any:
        from safetensors import safe_open

        handle = self._handles.pop(rel, None)
        if handle is not None:
            self._handles[rel] = handle
            return handle
        while len(self._handles) >= self.max_open:
            _, old_handle = self._handles.popitem(last=False)
            with suppress(Exception):
                old_handle.__exit__(None, None, None)
        handle = safe_open(str(self.root / rel), framework="pt", device="cpu")
        self._handles[rel] = handle
        return handle

    def resolve_key(self, full_name: str, *, embed_weight_key: str | None = None) -> str | None:
        if full_name in self.shard_map:
            return full_name
        if (
            full_name.endswith("lm_head.weight")
            and embed_weight_key is not None
            and embed_weight_key in self.shard_map
        ):
            return embed_weight_key
        return None

    def get_tensor(
        self,
        full_name: str,
        *,
        device: Any,
        dtype: Any | None = None,
        embed_weight_key: str | None = None,
    ) -> Any | None:
        resolved = self.resolve_key(full_name, embed_weight_key=embed_weight_key)
        if resolved is None:
            return None
        handle = self._open_shard(self.shard_map[resolved])
        tensor = handle.get_tensor(resolved)
        if dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        return tensor.to(device=device)

    def close(self) -> None:
        while self._handles:
            _, handle = self._handles.popitem(last=False)
            with suppress(Exception):
                handle.__exit__(None, None, None)


def _set_nested_attr(root: Any, dotted_name: str, value: Any) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


def _evict_module_weights_to_meta(mod: Any) -> None:
    """Replace all parameters inside `mod` with meta placeholders, keeping buffers intact."""
    import torch

    for pname, param in list(mod.named_parameters(recurse=True)):
        if getattr(param, "is_meta", False):
            continue
        placeholder = torch.nn.Parameter(
            torch.empty(param.shape, dtype=param.dtype, device="meta"),
            requires_grad=False,
        )
        _set_nested_attr(mod, pname, placeholder)


def _materialize_module_weights(
    mod: Any,
    prefix: str,
    reader: _SafetensorsWeightReader,
    *,
    device: Any,
    dtype: Any,
    embed_weight_key: str | None = None,
) -> None:
    """Load parameters (and any serialized buffers) of `mod` from safetensors onto `(device, dtype)`."""
    import torch

    for pname, param in list(mod.named_parameters(recurse=True)):
        full_key = f"{prefix}.{pname}" if prefix else pname
        loaded = reader.get_tensor(
            full_key,
            device=device,
            dtype=dtype,
            embed_weight_key=embed_weight_key,
        )
        if loaded is not None:
            _set_nested_attr(mod, pname, torch.nn.Parameter(loaded, requires_grad=False))
        elif getattr(param, "is_meta", False):
            zeros = torch.zeros(param.shape, dtype=dtype if param.is_floating_point() else param.dtype, device=device)
            _set_nested_attr(mod, pname, torch.nn.Parameter(zeros, requires_grad=False))
        elif param.device != torch.device(device) or (
            param.is_floating_point() and param.dtype != dtype
        ):
            moved = param.detach().to(device=device, dtype=dtype if param.is_floating_point() else param.dtype)
            _set_nested_attr(mod, pname, torch.nn.Parameter(moved, requires_grad=False))

    for bname, buf in list(mod.named_buffers(recurse=True)):
        if buf is None:
            continue
        full_key = f"{prefix}.{bname}" if prefix else bname
        loaded_buf = reader.get_tensor(
            full_key,
            device=device,
            dtype=None,
            embed_weight_key=embed_weight_key,
        )
        if loaded_buf is not None:
            _set_nested_attr(mod, bname, loaded_buf)
        elif not getattr(buf, "is_meta", False) and buf.device != torch.device(device):
            _set_nested_attr(mod, bname, buf.to(device=device))


def _find_decoder_layer_list(model: Any) -> tuple[str, Any] | None:
    """Locate the main text decoder ModuleList and its dotted prefix."""
    import torch

    candidates = (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    )
    for chain in candidates:
        cur: Any = model
        ok = True
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, torch.nn.ModuleList) and len(cur) > 0:
            return ".".join(chain), cur

    best_name: str | None = None
    best_list: Any = None
    best_len = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.ModuleList) or len(mod) == 0:
            continue
        low_name = name.lower()
        if _is_non_text_module_name(name) or "mtp" in low_name or "dfly_layers" in low_name or ".dfly." in low_name:
            continue
        if not any(isinstance(sub, torch.nn.Linear) for sub in mod[0].modules()):
            continue
        if len(mod) > best_len:
            best_len = len(mod)
            best_name = name
            best_list = mod
    if best_name is not None and best_list is not None:
        return best_name, best_list
    return None


def _find_input_embedding(model: Any) -> tuple[str | None, Any | None, str | None]:
    """Return (module_prefix, embedding_module, weight_key) for the text input embedding."""
    import torch

    emb_mod: Any = None
    if callable(getattr(model, "get_input_embeddings", None)):
        try:
            cand = model.get_input_embeddings()
            if isinstance(cand, torch.nn.Module):
                emb_mod = cand
        except Exception:
            emb_mod = None
    if emb_mod is not None:
        for name, mod in model.named_modules():
            if mod is emb_mod:
                wkey = f"{name}.weight" if name else "weight"
                return name, emb_mod, wkey
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Embedding) and not _is_non_text_module_name(name):
            wkey = f"{name}.weight" if name else "weight"
            return name, mod, wkey
    return None, None, None


def _find_output_head(model: Any) -> tuple[str | None, Any | None]:
    """Return (module_prefix, lm_head_module)."""
    import torch

    head_mod: Any = None
    if callable(getattr(model, "get_output_embeddings", None)):
        try:
            cand = model.get_output_embeddings()
            if isinstance(cand, torch.nn.Module):
                head_mod = cand
        except Exception:
            head_mod = None
    if head_mod is None:
        cand = getattr(model, "lm_head", None)
        if isinstance(cand, torch.nn.Module):
            head_mod = cand
    if head_mod is not None:
        for name, mod in model.named_modules():
            if mod is head_mod:
                return name, head_mod
    return None, None


def _find_final_norm(model: Any) -> Any | None:
    """Locate the final decoder norm immediately before lm_head, if present."""
    for chain in (
        ("model", "language_model", "norm"),
        ("language_model", "model", "norm"),
        ("language_model", "norm"),
        ("model", "norm"),
        ("transformer", "ln_f"),
        ("gpt_neox", "final_layer_norm"),
        ("norm",),
    ):
        cur: Any = model
        ok = True
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok:
            return cur
    return None


def _move_tensor_tree(obj: Any, device: Any, *, clone: bool = False) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        t = obj.detach().to(device=device)
        return t.clone() if clone else t
    if isinstance(obj, tuple):
        return tuple(_move_tensor_tree(v, device, clone=clone) for v in obj)
    if isinstance(obj, list):
        return [_move_tensor_tree(v, device, clone=clone) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_tensor_tree(v, device, clone=clone) for k, v in obj.items()}
    return obj


def _make_evict_autograd_fn():
    import torch

    class _EvictLayerOnBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, evict_fn: Any) -> torch.Tensor:
            ctx.evict_fn = evict_fn
            return x

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor):
            ctx.evict_fn()
            return grad_out, None

    return _EvictLayerOnBackward


def _pack_equal_length_batches(
    input_batches: Sequence[Any],
    *,
    max_tokens: int = 2048,
) -> list[Any]:
    """Pack consecutive equal-length 2D token batches up to max_tokens to cut streamed layer reads."""
    import torch

    packed: list[Any] = []
    cur: list[torch.Tensor] = []
    cur_len: int | None = None
    cur_rows = 0

    def _flush() -> None:
        nonlocal cur, cur_len, cur_rows
        if not cur:
            return
        packed.append(cur[0] if len(cur) == 1 else torch.cat(cur, dim=0))
        cur = []
        cur_len = None
        cur_rows = 0

    for batch in input_batches:
        ids = batch if isinstance(batch, torch.Tensor) else torch.as_tensor(batch, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2:
            _flush()
            packed.append(ids)
            continue
        rows, seq_len = int(ids.shape[0]), int(ids.shape[1])
        if cur_len is not None and seq_len == cur_len and (cur_rows + rows) * seq_len <= max_tokens:
            cur.append(ids)
            cur_rows += rows
        else:
            _flush()
            cur = [ids]
            cur_len = seq_len
            cur_rows = rows
    _flush()
    return packed


def measure_adjoint_sensitivities_streamed(
    ref_dir: Path | str,
    input_batches: Sequence[Any],
    *,
    allowed_bits: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    exclude_substrings: tuple[str, ...] = (
        "lm_head",
        "embed_tokens",
        "vision_tower",
        "visual",
        "multi_modal_projector",
    ),
    hout_dir: Path | str | None = None,
    export_full_hout: bool = True,
    max_full_hout_dim: int = 8192,
    fisher_mode: str = "model_stratified",
    apply_lw_qis: bool = True,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    rank_guard: float = 1e-4,
    device: str | Any | None = None,
    dtype: Any | None = None,
    model_factory: Any | None = None,
    _resident_tracker: dict[str, int] | None = None,
) -> list[TensorGroupSens]:
    """Compute exact 2nd-order Fisher sensitivities and hout_diag by streaming 1 BF16 layer at a time."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if not input_batches:
        raise ValueError("input_batches must be non-empty")
    if fisher_mode not in ("model_stratified", "empirical"):
        raise ValueError(f"Unsupported fisher_mode={fisher_mode!r}; expected 'model_stratified' or 'empirical'")

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if dtype is not None:
        load_dt = dtype
    elif dev.type == "cuda":
        load_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        load_dt = torch.float32

    if model_factory is not None:
        with _init_empty_parameters():
            model = model_factory(ref_dir)
    else:
        model = _instantiate_hf_model_meta(ref_dir)

    reader = _SafetensorsWeightReader(ref_dir)
    handles: list[Any] = []
    orig_layer_fwds: list[tuple[Any, Any]] = []
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        found_layers = _find_decoder_layer_list(model)
        if found_layers is None:
            raise RuntimeError("could not locate decoder layer list for layer-streamed hout_diag")
        layers_prefix, layer_list = found_layers

        emb_prefix, emb_mod, emb_weight_key = _find_input_embedding(model)
        layer_prefixes = tuple(f"{layers_prefix}.{i}" for i in range(len(layer_list)))

        # Materialize small non-layer, non-vision, non-embedding text params (norm, lm_head, etc.)
        # and move non-meta buffers (e.g. rotary_emb.inv_freq) onto device.
        for pname, param in list(model.named_parameters(recurse=True)):
            if _is_non_text_module_name(pname):
                continue
            if any(pname.startswith(lp + ".") for lp in layer_prefixes):
                continue
            if emb_weight_key is not None and pname == emb_weight_key:
                continue
            loaded = reader.get_tensor(
                pname,
                device=dev,
                dtype=load_dt,
                embed_weight_key=emb_weight_key,
            )
            if loaded is not None:
                _set_nested_attr(model, pname, torch.nn.Parameter(loaded, requires_grad=False))
            elif getattr(param, "is_meta", False):
                zeros = torch.zeros(
                    param.shape,
                    dtype=load_dt if param.is_floating_point() else param.dtype,
                    device=dev,
                )
                _set_nested_attr(model, pname, torch.nn.Parameter(zeros, requires_grad=False))
            elif param.device != dev or (param.is_floating_point() and param.dtype != load_dt):
                moved = param.detach().to(device=dev, dtype=load_dt if param.is_floating_point() else param.dtype)
                _set_nested_attr(model, pname, torch.nn.Parameter(moved, requires_grad=False))

        for bname, buf in list(model.named_buffers(recurse=True)):
            if buf is None or _is_non_text_module_name(bname):
                continue
            if any(bname.startswith(lp + ".") for lp in layer_prefixes):
                continue
            loaded_buf = reader.get_tensor(
                bname,
                device=dev,
                dtype=None,
                embed_weight_key=emb_weight_key,
            )
            if loaded_buf is not None:
                _set_nested_attr(model, bname, loaded_buf)
            elif not getattr(buf, "is_meta", False) and buf.device != dev:
                _set_nested_attr(model, bname, buf.to(device=dev))

        for layer_mod in layer_list:
            _evict_module_weights_to_meta(layer_mod)
        if emb_mod is not None:
            _evict_module_weights_to_meta(emb_mod)

        out_mult = float(output_multiplier)
        softcap = float(final_logit_softcapping)
        if out_mult == 1.0 and softcap == 0.0:
            from .polish import _extract_logit_scaling

            out_mult, softcap = _extract_logit_scaling(getattr(model, "config", None))

        wx_sq_acc: dict[str, torch.Tensor] = {}
        g_sq_acc: dict[str, torch.Tensor] = {}
        g_cov_acc: dict[str, torch.Tensor] = {}
        tok_acc: dict[str, int] = {}
        fwd_obs: dict[str, int] = {}
        count_toks = [True]
        record_fwd = [True]
        in_recompute = [False]
        want_hout = hout_dir is not None

        linear_shapes: dict[str, tuple[int, int]] = {}
        for name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            if any(s in name for s in exclude_substrings):
                continue
            if mod.in_features % 128 != 0 or mod.out_features % 128 != 0:
                continue
            linear_shapes[name] = (int(mod.in_features), int(mod.out_features))

            def _make_fwd_hook(lname: str):
                def _hook(m: Any, inputs: tuple[Any, ...], _output: Any) -> None:
                    if not record_fwd[0] or not inputs or not isinstance(inputs[0], torch.Tensor):
                        return
                    x = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
                    x_mean = (x * x).mean(dim=0)
                    w32 = m.weight.detach().to(torch.float32)
                    wx = ((w32 * w32) @ x_mean).cpu()
                    wx_sq_acc[lname] = wx if lname not in wx_sq_acc else (wx_sq_acc[lname] + wx)
                    fwd_obs[lname] = fwd_obs.get(lname, 0) + 1

                return _hook

            def _make_bwd_hook(lname: str, out_dim: int):
                do_full = want_hout and export_full_hout and out_dim <= max_full_hout_dim

                def _hook(_m: Any, _grad_in: Any, grad_out: tuple[Any, ...]) -> None:
                    if not grad_out or not isinstance(grad_out[0], torch.Tensor):
                        return
                    g = grad_out[0].detach().to(torch.float32).reshape(-1, grad_out[0].shape[-1])
                    n_tok = max(int(g.shape[0]), 1)
                    if fisher_mode == "model_stratified":
                        sq = (g * g).sum(dim=0).cpu()
                        g_sq_acc[lname] = sq if lname not in g_sq_acc else (g_sq_acc[lname] + sq)
                        if do_full:
                            cov = (g.T @ g).cpu()
                            g_cov_acc[lname] = cov if lname not in g_cov_acc else (g_cov_acc[lname] + cov)
                        if count_toks[0]:
                            tok_acc[lname] = tok_acc.get(lname, 0) + n_tok
                    else:
                        sq = (g * g).mean(dim=0).cpu()
                        g_sq_acc[lname] = sq if lname not in g_sq_acc else (g_sq_acc[lname] + sq)
                        if do_full:
                            cov = ((g.T @ g) / float(n_tok)).cpu()
                            g_cov_acc[lname] = cov if lname not in g_cov_acc else (g_cov_acc[lname] + cov)
                        tok_acc[lname] = tok_acc.get(lname, 0) + 1

                return _hook

            handles.append(mod.register_forward_hook(_make_fwd_hook(name)))
            handles.append(mod.register_full_backward_hook(_make_bwd_hook(name, int(mod.out_features))))

        # Stream input embedding just for the lookup and enable grad at its output so backward
        # never touches embed_tokens.weight.
        if emb_mod is not None and emb_prefix is not None:
            def _emb_pre(_m: Any, _inp: Any) -> None:
                _materialize_module_weights(
                    emb_mod,
                    emb_prefix,
                    reader,
                    device=dev,
                    dtype=load_dt,
                    embed_weight_key=emb_weight_key,
                )

            def _emb_post(_m: Any, _inp: Any, output: Any) -> Any:
                _evict_module_weights_to_meta(emb_mod)
                if isinstance(output, torch.Tensor) and output.is_floating_point() and not output.requires_grad:
                    output.requires_grad_(True)
                return output

            handles.append(emb_mod.register_forward_pre_hook(_emb_pre))
            handles.append(emb_mod.register_forward_hook(_emb_post))
        elif len(layer_list) > 0:
            def _first_layer_grad(_m: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
                if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].is_floating_point() and not inputs[0].requires_grad:
                    return (inputs[0].requires_grad_(True), *inputs[1:])
                return inputs

            handles.append(layer_list[0].register_forward_pre_hook(_first_layer_grad))

        evict_fn_cls = _make_evict_autograd_fn()
        resident_layers: set[int] = set()
        if _resident_tracker is not None:
            _resident_tracker["max_resident"] = 0
            _resident_tracker["current_resident"] = 0

        def _mark_resident(idx: int) -> None:
            resident_layers.add(idx)
            if _resident_tracker is not None:
                _resident_tracker["current_resident"] = len(resident_layers)
                _resident_tracker["max_resident"] = max(
                    _resident_tracker.get("max_resident", 0), len(resident_layers)
                )

        def _mark_evicted(idx: int) -> None:
            resident_layers.discard(idx)
            if _resident_tracker is not None:
                _resident_tracker["current_resident"] = len(resident_layers)

        for l_idx, layer_mod in enumerate(layer_list):
            orig_fwd = layer_mod.forward
            orig_layer_fwds.append((layer_mod, orig_fwd))
            l_prefix = f"{layers_prefix}.{l_idx}"

            def _make_streamed_fwd(idx: int, blk: Any, blk_prefix: str, ofn: Any):
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    use_kw = "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor)
                    if use_kw:
                        h_raw = kwargs["hidden_states"]
                        other_args = args
                        other_kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
                    elif args and isinstance(args[0], torch.Tensor):
                        h_raw = args[0]
                        other_args = args[1:]
                        other_kwargs = dict(kwargs)
                    else:
                        return ofn(*args, **kwargs)

                    def _evict_after_bwd() -> None:
                        _evict_module_weights_to_meta(blk)
                        _mark_evicted(idx)
                        in_recompute[0] = False

                    h_in = evict_fn_cls.apply(h_raw, _evict_after_bwd)
                    calls = [0]

                    def _run_layer(x: torch.Tensor, *pos_rest: Any) -> Any:
                        is_first = calls[0] == 0
                        calls[0] += 1
                        _materialize_module_weights(
                            blk,
                            blk_prefix,
                            reader,
                            device=dev,
                            dtype=load_dt,
                            embed_weight_key=emb_weight_key,
                        )
                        _mark_resident(idx)
                        prev_rec = record_fwd[0]
                        record_fwd[0] = is_first
                        in_recompute[0] = not is_first
                        try:
                            if use_kw:
                                return ofn(*pos_rest, hidden_states=x, **other_kwargs)
                            return ofn(x, *pos_rest, **other_kwargs)
                        finally:
                            record_fwd[0] = prev_rec
                            if is_first:
                                _evict_module_weights_to_meta(blk)
                                _mark_evicted(idx)
                                in_recompute[0] = False

                    return checkpoint(_run_layer, h_in, *other_args, use_reentrant=False)

                return _wrapped

            layer_mod.forward = _make_streamed_fwd(l_idx, layer_mod, l_prefix, orig_fwd)

        run_batches = (
            _pack_equal_length_batches(input_batches, max_tokens=2048)
            if fisher_mode == "model_stratified"
            else list(input_batches)
        )

        def _pack_saved(t: torch.Tensor) -> tuple[Any, torch.Tensor]:
            if not in_recompute[0] and t.is_cuda and t.numel() >= 16384:
                return (t.device, t.detach().to("cpu"))
            return (None, t)

        def _unpack_saved(packed: tuple[Any, torch.Tensor]) -> torch.Tensor:
            orig_dev, t = packed
            if orig_dev is not None:
                return t.to(orig_dev)
            return t

        def _run_one_batch(ids_in: torch.Tensor) -> None:
            ids = ids_in.to(dev)
            model.zero_grad(set_to_none=True)

            def _exec() -> None:
                out_t = model(ids)
                logits_t = out_t.logits if hasattr(out_t, "logits") else out_t
                if logits_t.ndim < 3 or logits_t.shape[1] < 2:
                    return
                sh = logits_t[:, :-1, :].contiguous().to(torch.float32) * out_mult
                if softcap > 0.0:
                    sh = softcap * torch.tanh(sh / softcap)
                flat = sh.view(-1, sh.shape[-1])
                if fisher_mode == "model_stratified":
                    log_p = F.log_softmax(flat, dim=-1)
                    with torch.no_grad():
                        p = torch.exp(log_p)
                        w1, c1 = p.max(dim=-1)
                        w2 = (1.0 - w1).clamp(min=0.0)
                        has_tail = bool((w2 > 1e-9).any())
                        if has_tail:
                            p.scatter_(1, c1.unsqueeze(1), 0.0)
                            p.div_(p.sum(dim=-1, keepdim=True).clamp(min=1e-12))
                            c2 = torch.multinomial(p, 1).squeeze(-1)
                        else:
                            c2 = c1
                        del p
                    count_toks[0] = True
                    nll1 = -log_p.gather(1, c1.unsqueeze(1)).squeeze(1)
                    loss1 = (w1.detach().sqrt() * nll1).sum()
                    loss1.backward(retain_graph=has_tail)
                    if has_tail:
                        model.zero_grad(set_to_none=True)
                        count_toks[0] = False
                        nll2 = -log_p.gather(1, c2.unsqueeze(1)).squeeze(1)
                        loss2 = (w2.detach().sqrt() * nll2).sum()
                        loss2.backward()
                        count_toks[0] = True
                else:
                    shift_labels = ids[:, 1:].contiguous()
                    loss = F.cross_entropy(flat, shift_labels.view(-1))
                    loss.backward()

            if dev.type == "cuda":
                with torch.autograd.graph.saved_tensors_hooks(_pack_saved, _unpack_saved):
                    _exec()
            else:
                _exec()

        for batch in run_batches:
            ids = batch if isinstance(batch, torch.Tensor) else torch.as_tensor(batch, dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            try:
                _run_one_batch(ids)
            except RuntimeError as exc:
                if (
                    dev.type == "cuda"
                    and ids.shape[0] > 1
                    and "out of memory" in str(exc).lower()
                ):
                    torch.cuda.empty_cache()
                    for r in range(ids.shape[0]):
                        _run_one_batch(ids[r : r + 1])
                else:
                    raise
    finally:
        for h in handles:
            h.remove()
        for layer_mod, orig_fwd in orig_layer_fwds:
            layer_mod.forward = orig_fwd
        with suppress(Exception):
            model.zero_grad(set_to_none=True)
        reader.close()

    groups: list[TensorGroupSens] = []
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS)
    if not valid_bits:
        valid_bits = _STANDARD_EXL3_BITS

    hout_root = Path(hout_dir) if hout_dir is not None else None
    if hout_root is not None:
        from safetensors.torch import save_file

        from .hessian import shrink_lw_qis

        hout_root.mkdir(parents=True, exist_ok=True)

    raw_sens: dict[str, float] = {}
    fallback_reader = _SafetensorsWeightReader(ref_dir)
    try:
        for name in linear_shapes:
            n_fwd = max(fwd_obs.get(name, 0), 1)
            n_tok = max(tok_acc.get(name, 0), 1)
            wx_sq = wx_sq_acc.get(name)
            g_sq = g_sq_acc.get(name)
            if wx_sq is not None and g_sq is not None:
                wx_mean = (wx_sq / float(n_fwd)).clamp(min=1e-12)
                g_mean = (g_sq / float(n_tok)).clamp(min=1e-12)
                raw_sens[name] = max(float(torch.dot(g_mean, wx_mean).item()) / 12.0, 1e-18)
                if hout_root is not None:
                    payload: dict[str, torch.Tensor] = {"hout_diag": g_mean.contiguous().cpu()}
                    if name in g_cov_acc:
                        cov_mean = g_cov_acc[name] / float(n_tok)
                        if apply_lw_qis:
                            n_eff_val = (
                                max(float(n_tok), 20.0)
                                if fisher_mode == "model_stratified"
                                else max(float(n_tok * 32), 20.0)
                            )
                            cov_mean = shrink_lw_qis(cov_mean, n_eff=n_eff_val, rank_guard=float(rank_guard))
                        payload["hout"] = _pack_upper_tri_f32(cov_mean)
                    save_file(payload, str(hout_root / f"{name}.safetensors"))
            else:
                raw_sens[name] = -1.0
    finally:
        fallback_reader.close()

    _active_vals = [v for v in raw_sens.values() if v > 0.0]
    _med_active = float(np.median(_active_vals)) if _active_vals else 1e-6
    for name in list(raw_sens):
        if raw_sens[name] <= 0.0:
            raw_sens[name] = _med_active

    if hout_root is not None and raw_sens:
        (hout_root / "_fisher_sens.json").write_text(
            json.dumps(raw_sens, indent=2) + "\n", encoding="utf-8"
        )

    model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    med_sens = float(np.median(list(raw_sens.values()))) if raw_sens else 1.0
    for name, (in_f, out_f) in linear_shapes.items():
        rel_sens = max(raw_sens[name] / max(med_sens, 1e-18), 1e-6)
        base_sens = float(rel_sens**0.5)
        kl_map = {
            float(b): base_sens * _EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5)))
            for b in valid_bits
        }
        coupled: str | None = None
        norm_name = _EXPERT_IDX_RE.sub(".experts.*.", name)
        if "gate_proj" in norm_name and ".self_attn." not in norm_name:
            coupled = norm_name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in norm_name:
            coupled = norm_name.replace("up_proj", "mlp_swiglu")
        elif norm_name.endswith((".w1", ".w3")):
            coupled = norm_name[:-3] + ".mlp_swiglu"
        elif _EXPERT_IDX_RE.search(name):
            coupled = norm_name

        groups.append(
            TensorGroupSens(
                name=name,
                numel=in_f * out_f,
                kl_by_bits=kl_map,
                allowed_bits=valid_bits,
                coupled_group=coupled,
            )
        )
    return groups


def build_adjoint_milp_recipe_streamed(
    ref_dir: Path | str,
    input_batches: Sequence[Any],
    target_bpw: float,
    *,
    head_bits: int = 8,
    topo: ModelTopology | None = None,
    allowed_bits: tuple[float, ...] | None = None,
    out_path: Path | str | None = None,
    hout_dir: Path | str | None = None,
    export_full_hout: bool = True,
    device: str | Any | None = None,
    model_factory: Any | None = None,
) -> tuple[dict[str, Any], AllocationSolution]:
    """Run layer-streamed 1-pass adjoint Fisher sensitivity + exact HiGHS MILP and emit -rcp YAML."""
    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)
    try:
        groups = measure_adjoint_sensitivities_streamed(
            ref_dir,
            input_batches,
            allowed_bits=allowed_bits,
            hout_dir=hout_dir,
            export_full_hout=export_full_hout,
            device=device,
            model_factory=model_factory,
        )
    except Exception as exc:
        if model_factory is not None or not _is_hf_arch_unsupported_error(exc):
            raise
        import sys as _sys

        print(
            f"[pack-llama] transformers unsupported ({exc}); using native exllamav3 hout_diag",
            file=_sys.stderr,
        )
        groups = measure_hout_diag_exl3_native(
            ref_dir,
            input_batches,
            hout_dir=hout_dir,
            allowed_bits=allowed_bits,
            device=device,
        )
    if topo is not None and topo.is_hybrid and topo.nope_layers:
        groups = [
            replace(
                g,
                allowed_bits=_apply_hybrid_full_attn_floor(
                    g.name, g.allowed_bits, float(target_bpw), topo
                ),
            )
            for g in groups
        ]
    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
    )
    recipe = generate_recipe(
        sol.bits_by_group,
        head_bits=int(sol.head_bits),
        topo=topo,
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol


def _block_group_key(linear_name: str) -> str:
    """Group decoder linears into coarse functional blocks (layer.self_attn / layer.mlp / layer.conv / layer.experts)."""
    parts = linear_name.split(".")
    if len(parts) >= 4 and parts[0] == "model" and parts[1] == "layers":
        # e.g. model.layers.0.self_attn.q_proj -> model.layers.0.self_attn
        # e.g. model.layers.2.feed_forward.experts.3.w1 -> model.layers.2.feed_forward.experts
        if len(parts) >= 5 and parts[4] == "experts":
            return ".".join(parts[:5])
        return ".".join(parts[:4])
    if (
        len(parts) >= 5
        and parts[0] == "model"
        and parts[1] == "language_model"
        and parts[2] == "layers"
    ):
        # e.g. model.language_model.layers.0.self_attn.q_proj -> model.language_model.layers.0.self_attn
        # e.g. model.language_model.layers.2.feed_forward.experts.3.w1 -> model.language_model.layers.2.feed_forward.experts
        if len(parts) >= 6 and parts[5] == "experts":
            return ".".join(parts[:6])
        return ".".join(parts[:5])
    if "layers" in parts:
        l_idx = parts.index("layers")
        if l_idx + 3 < len(parts) and parts[l_idx + 1].isdigit():
            if l_idx + 4 < len(parts) and parts[l_idx + 3] == "experts":
                return ".".join(parts[: l_idx + 4])
            return ".".join(parts[: l_idx + 3])
    return linear_name


def disaggregate_block_kl_to_tensors(
    block_kl: dict[str, float],
    tensor_numels: dict[str, int],
    tensor_fisher_sens: dict[str, float],
    *,
    exact_tensor_kl: dict[str, float] | None = None,
    block_key_fn: Any = _block_group_key,
    damp_power: float = 0.5,
) -> dict[str, float]:
    """Disaggregate exact block-level E2E KL across member linears via Fisher distortion weights.

    When all members of a block are present in `exact_tensor_kl`, those exact measurements are used directly.
    """
    members_by_block: dict[str, list[str]] = {}
    for name in tensor_numels:
        members_by_block.setdefault(block_key_fn(name), []).append(name)

    exact = exact_tensor_kl or {}
    dp = float(damp_power)
    out: dict[str, float] = {}
    for bkey, members in members_by_block.items():
        if all(m in exact for m in members):
            for m in members:
                out[m] = max(float(exact[m]), 1e-12)
            continue
        b_val = max(float(block_kl.get(bkey, 1e-9)), 1e-12)
        if dp != 1.0:
            raw_w = {m: max(float(tensor_fisher_sens.get(m, 1e-12)), 1e-12) ** dp for m in members}
        else:
            raw_w = {m: max(float(tensor_fisher_sens.get(m, 1e-12)), 1e-12) for m in members}
        w_sum = sum(raw_w.values())
        for m in members:
            out[m] = max(b_val * (raw_w[m] / max(w_sum, 1e-18)), 1e-12)
    return out


def gate_lm_head_bits(
    kl_k6: float,
    kl_k8: float,
    head_numel: int,
    marginal_kl_per_bit: float,
    *,
    min_rel_margin: float = 0.05,
) -> int:
    """Return 6 if saving 2 bits/param on lm_head beats its KL cost inside the decoder budget, else 8."""
    head_cost = max(0.0, float(kl_k6) - float(kl_k8))
    decoder_gain = 2.0 * float(max(0, head_numel)) * max(0.0, float(marginal_kl_per_bit))
    return 6 if decoder_gain > head_cost * (1.0 + max(0.0, float(min_rel_margin))) else 8


def build_two_level_tensor_milp_recipe(
    block_kl: dict[str, float],
    tensor_numels: dict[str, int],
    tensor_fisher_sens: dict[str, float],
    target_bpw: float,
    *,
    probe_bpw: float = 2.5,
    head_bits: int = 8,
    exact_tensor_kl: dict[str, float] | None = None,
    long_block_kl: dict[str, float] | None = None,
    allowed_bits: tuple[float, ...] | None = None,
    topo: ModelTopology | None = None,
    out_path: Path | str | None = None,
    lambda_long: float = 0.15,
    long_nonreg_eps: float = 0.02,
    damp_power: float = 0.5,
) -> tuple[dict[str, Any], AllocationSolution, dict[str, float]]:
    """Build per-tensor EXL3 recipe via two-level exact-block + Fisher-disaggregated HiGHS MILP."""
    if not tensor_numels:
        raise ValueError("tensor_numels must be non-empty")
    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS) or _STANDARD_EXL3_BITS

    tensor_kl = disaggregate_block_kl_to_tensors(
        block_kl,
        tensor_numels,
        tensor_fisher_sens,
        exact_tensor_kl=exact_tensor_kl,
        damp_power=damp_power,
    )
    long_tensor_kl = (
        disaggregate_block_kl_to_tensors(
            long_block_kl, tensor_numels, tensor_fisher_sens, damp_power=damp_power
        )
        if long_block_kl is not None
        else None
    )

    probe_scale = _EMPIRICAL_EXL3_RD.get(float(probe_bpw), 4.0 ** (-(float(probe_bpw) - 2.5)))
    groups: list[TensorGroupSens] = []
    for name, numel in tensor_numels.items():
        base_kl = tensor_kl[name]
        t_bits = _apply_hybrid_full_attn_floor(name, valid_bits, float(target_bpw), topo)
        kl_map = {
            float(b): base_kl * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
            for b in valid_bits
        }
        long_map = None
        if long_tensor_kl is not None:
            l_base = long_tensor_kl[name]
            long_map = {
                float(b): l_base * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
                for b in valid_bits
            }
        coupled: str | None = None
        norm_name = _EXPERT_IDX_RE.sub(".experts.*.", name)
        if "gate_proj" in norm_name and ".self_attn." not in norm_name:
            coupled = norm_name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in norm_name:
            coupled = norm_name.replace("up_proj", "mlp_swiglu")
        elif norm_name.endswith((".w1", ".w3")):
            coupled = norm_name[:-3] + ".mlp_swiglu"
        elif _EXPERT_IDX_RE.search(name):
            coupled = norm_name
        groups.append(
            TensorGroupSens(
                name=name,
                numel=int(numel),
                kl_by_bits=kl_map,
                long_kl_by_bits=long_map,
                allowed_bits=t_bits,
                coupled_group=coupled,
            )
        )

    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
        lambda_long=float(lambda_long) if long_tensor_kl is not None else 0.0,
        long_nonreg_eps=float(long_nonreg_eps),
    )
    recipe = generate_recipe(
        sol.bits_by_group,
        head_bits=int(sol.head_bits),
        topo=topo,
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol, tensor_kl


def _estimate_ref_bf16_bytes(ref_dir: Path | str) -> int:
    """Estimate total checkpoint bytes from safetensors files on disk without loading weights."""
    root = Path(ref_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            import json

            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shards = sorted({root / str(v) for v in wmap.values()})
        except Exception:
            shards = sorted(root.glob("*.safetensors"))
    else:
        shards = sorted(root.glob("*.safetensors"))
    return sum(p.stat().st_size for p in shards if p.is_file())


def _measure_block_kl_exl3_streamed(
    ref_dir: Path | str,
    probe_exl3_dir: Path | str,
    all_seqs: Sequence[Any],
    n_short: int,
    *,
    dev: Any,
    chunk_size: int,
    max_wave_gb: float,
) -> tuple[dict[str, float], dict[str, float] | None, dict[str, int], dict[str, list[str]]]:
    """Fan-out wave layer-streamed block-KL measurement using exllamav3 Module streaming."""
    import torch
    import torch.nn.functional as F
    from exllamav3 import Config, Model  # type: ignore[import-not-found]
    from exllamav3.modules import Linear  # type: ignore[import-not-found]

    from .polish import _chunked_kl_per_token, load_shard_map

    def _find_exl3_linears(module: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        stack = [module]
        while stack:
            m = stack.pop()
            if isinstance(m, Linear):
                key = str(getattr(m, "key", ""))
                if key:
                    out[key] = m
            stack.extend(getattr(m, "modules", []))
        return out

    def _clear_bc_handles(module: Any) -> list[tuple[Any, Any]]:
        saved_bc: list[tuple[Any, Any]] = []
        stack = [module]
        while stack:
            m = stack.pop()
            if getattr(m, "bc", None) is not None:
                saved_bc.append((m, m.bc))
                m.bc = None
            stack.extend(getattr(m, "modules", []))
        return saved_bc

    def _clone_state(st: Any) -> Any:
        return st.detach().to("cpu").clone() if torch.is_tensor(st) else _move_tensor_tree(st, "cpu", clone=True)

    def _run_module_rows(
        mod: Any,
        inst: Any,
        states: list[Any],
        params_rows: list[dict[str, Any]],
        seqs: Sequence[Any],
    ) -> list[Any]:
        out_states: list[Any] = []
        for r in range(len(states)):
            params = params_rows[r]
            params.setdefault("input_ids", seqs[r])
            params["layer_instance"] = inst
            x_in = mod.prepare_for_device(_clone_state(states[r]), params)
            y_out = mod.forward(x_in, params)
            out_states.append(_clone_state(y_out))
            del x_in
        return out_states

    def _kl_from_logits(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        s = student_logits.to(torch.float32)
        t = teacher_logits.to(torch.float32)
        log_t = F.log_softmax(t, dim=-1)
        log_s = F.log_softmax(s, dim=-1)
        return (torch.exp(log_t) * (log_t - log_s)).sum(dim=-1)

    seqs_cpu = [
        (b if torch.is_tensor(b) else torch.as_tensor(b, dtype=torch.long)).detach().to(dtype=torch.long, device="cpu")
        for b in all_seqs
    ]
    seqs_cpu = [s if s.ndim == 2 else s.unsqueeze(0) for s in seqs_cpu]
    n_long = len(seqs_cpu) - n_short

    probe_shard_map = load_shard_map(probe_exl3_dir)
    ref_cfg = Config.from_directory(str(ref_dir))
    ref_model = Model.from_config(ref_cfg)
    probe_cfg = Config.from_directory(str(probe_exl3_dir))
    probe_model = Model.from_config(probe_cfg)
    try:
        ref_steps = ref_model.fwd_modules
        probe_steps = probe_model.fwd_modules
        logit_idx = int(getattr(ref_model, "logit_layer_idx", len(ref_steps) - 1))
        if logit_idx <= 0 or logit_idx >= len(ref_steps):
            logit_idx = len(ref_steps) - 1

        cur_params: list[dict[str, Any]] = [{} for _ in seqs_cpu]
        cur_states: list[Any] = [
            ref_model.prepare_inputs(s, p) for s, p in zip(seqs_cpu, cur_params, strict=True)
        ]

        # Pass 0: clean reference sweep, caching inputs only at steps that own probe-quantized blocks.
        saved_step_states: dict[int, list[Any]] = {}
        block_specs: list[tuple[int, str, list[str]]] = []
        tensor_numels: dict[str, int] = {}
        block_to_linears: dict[str, list[str]] = {}

        with torch.inference_mode():
            for idx in range(logit_idx):
                ref_mod, ref_inst, _ = ref_steps[idx]
                ref_lins = _find_exl3_linears(ref_mod)
                step_blocks: dict[str, list[str]] = {}
                for k, lin in ref_lins.items():
                    if not k or "lm_head" in k or "embed_tokens" in k or _is_non_text_module_name(k):
                        continue
                    if f"{k}.trellis" in probe_shard_map:
                        bkey = _block_group_key(k)
                        step_blocks.setdefault(bkey, []).append(k)
                        tensor_numels[k] = int(lin.in_features) * int(lin.out_features)
                if step_blocks:
                    saved_step_states[idx] = [_clone_state(s) for s in cur_states]
                    for bkey, keys in step_blocks.items():
                        block_specs.append((idx, bkey, keys))
                        block_to_linears[bkey] = keys

                load_dev = "cpu" if ref_mod.caps.get("prefer_cpu") else dev
                ref_cfg.stc.begin_deferred_load()
                ref_mod.load(load_dev)
                ref_cfg.stc.end_deferred_load()
                try:
                    cur_states = _run_module_rows(ref_mod, ref_inst, cur_states, cur_params, seqs_cpu)
                finally:
                    ref_mod.unload()
                    ref_cfg.stc.close()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            teacher_h = [_clone_state(s) for s in cur_states]

            per_block_bytes = sum(
                int(t.numel() * t.element_size()) for t in teacher_h if torch.is_tensor(t)
            )
            max_wave_bytes = max(1, int(float(max_wave_gb) * (1024**3)))
            wave_size = max(1, max_wave_bytes // max(per_block_bytes, 1))

            block_kl: dict[str, float] = {}
            long_block_kl: dict[str, float] | None = {} if n_long > 0 else None

            for w_start in range(0, len(block_specs), wave_size):
                wave = block_specs[w_start : w_start + wave_size]
                min_step = min(item[0] for item in wave)
                wave_by_step: dict[int, list[tuple[str, list[str]]]] = {}
                for s_idx, bkey, keys in wave:
                    wave_by_step.setdefault(s_idx, []).append((bkey, keys))

                active_states: dict[str, tuple[list[Any], list[dict[str, Any]]]] = {}
                for idx in range(min_step, logit_idx):
                    if not active_states and idx not in wave_by_step:
                        continue
                    ref_mod, ref_inst, _ = ref_steps[idx]
                    load_dev = "cpu" if ref_mod.caps.get("prefer_cpu") else dev
                    ref_cfg.stc.begin_deferred_load()
                    ref_mod.load(load_dev)
                    ref_cfg.stc.end_deferred_load()
                    try:
                        # Advance already-perturbed branches through the clean reference layer.
                        for bkey in list(active_states.keys()):
                            b_states, b_params = active_states[bkey]
                            next_states = _run_module_rows(ref_mod, ref_inst, b_states, b_params, seqs_cpu)
                            active_states[bkey] = (next_states, b_params)

                        # Fork new perturbed branches at this step using probe LinearEXL3 inner weights.
                        targets = wave_by_step.get(idx)
                        if targets:
                            probe_mod, _, _ = probe_steps[idx]
                            probe_cfg.stc.begin_deferred_load()
                            probe_mod.load(load_dev)
                            probe_cfg.stc.end_deferred_load()
                            saved_bc = _clear_bc_handles(ref_mod)
                            try:
                                ref_lins = _find_exl3_linears(ref_mod)
                                probe_lins = _find_exl3_linears(probe_mod)
                                for bkey, keys in targets:
                                    swapped: list[tuple[Any, Any]] = []
                                    for k in keys:
                                        r_lin = ref_lins.get(k)
                                        p_lin = probe_lins.get(k)
                                        if r_lin is not None and p_lin is not None:
                                            swapped.append((r_lin, r_lin.inner))
                                            r_lin.inner = p_lin.inner
                                    try:
                                        b_params = [{} for _ in seqs_cpu]
                                        for s_row, p_row in zip(seqs_cpu, b_params, strict=True):
                                            ref_model.prepare_inputs(s_row, p_row)
                                        b_states = _run_module_rows(
                                            ref_mod,
                                            ref_inst,
                                            saved_step_states[idx],
                                            b_params,
                                            seqs_cpu,
                                        )
                                        active_states[bkey] = (b_states, b_params)
                                    finally:
                                        for r_lin, orig_inner in swapped:
                                            r_lin.inner = orig_inner
                            finally:
                                for m, orig_bc in saved_bc:
                                    m.bc = orig_bc
                                probe_mod.unload()
                                probe_cfg.stc.close()
                    finally:
                        ref_mod.unload()
                        ref_cfg.stc.close()

                # Evaluate exact forward KL once for all perturbed branches in this wave.
                lm_head, lm_inst, _ = ref_steps[logit_idx]
                head_dev = "cpu" if lm_head.caps.get("prefer_cpu") else dev
                ref_cfg.stc.begin_deferred_load()
                lm_head.load(head_dev)
                ref_cfg.stc.end_deferred_load()
                try:
                    head_inner = getattr(lm_head, "inner", None)
                    fast_w = getattr(head_inner, "weight", None)
                    use_fast_chunked = (
                        torch.is_tensor(fast_w)
                        and fast_w.ndim == 2
                        and getattr(head_inner, "bias", None) is None
                        and float(getattr(lm_head, "post_scale", 1.0)) == 1.0
                    )
                    if use_fast_chunked and fast_w is not None:
                        # exllamav3 LinearFP16 stores weight transposed as [in_features, out_features].
                        lm_head_w = fast_w.T.contiguous().to(head_dev)
                        pre_scale = float(getattr(lm_head, "pre_scale", 1.0))
                        softcap = float(getattr(lm_head, "softcap", 0.0))
                        for bkey, (b_states, _) in active_states.items():
                            short_kls: list[float] = []
                            long_kls: list[float] = []
                            for r in range(len(seqs_cpu)):
                                kl_val = (
                                    _chunked_kl_per_token(
                                        b_states[r].to(head_dev),
                                        teacher_h[r].to(head_dev),
                                        lm_head_w,
                                        chunk_size=chunk_size,
                                        output_multiplier=pre_scale,
                                        final_logit_softcapping=softcap,
                                    )
                                    .mean()
                                    .item()
                                )
                                if r < n_short:
                                    short_kls.append(kl_val)
                                else:
                                    long_kls.append(kl_val)
                            block_kl[bkey] = max(float(sum(short_kls) / max(1, len(short_kls))), 1e-9)
                            if long_block_kl is not None and long_kls:
                                long_block_kl[bkey] = max(float(sum(long_kls) / max(1, len(long_kls))), 1e-9)
                        del lm_head_w
                    else:
                        for bkey, (b_states, _b_params) in active_states.items():
                            short_kls = []
                            long_kls = []
                            for r in range(len(seqs_cpu)):
                                hs = b_states[r].to(head_dev)
                                ht = teacher_h[r].to(head_dev)
                                hs_flat = hs.reshape(-1, hs.shape[-1])
                                ht_flat = ht.reshape(-1, ht.shape[-1])
                                n_tok = int(hs_flat.shape[0])
                                step = max(1, int(chunk_size))
                                tok_sum = 0.0
                                for pos in range(0, n_tok, step):
                                    p_s = {"input_ids": seqs_cpu[r], "layer_instance": lm_inst}
                                    p_t = {"input_ids": seqs_cpu[r], "layer_instance": lm_inst}
                                    ls = lm_head.forward(hs_flat[pos : pos + step].unsqueeze(0), p_s).squeeze(0)
                                    lt = lm_head.forward(ht_flat[pos : pos + step].unsqueeze(0), p_t).squeeze(0)
                                    tok_sum += float(_kl_from_logits(ls, lt).sum().item())
                                kl_val = tok_sum / max(1, n_tok)
                                if r < n_short:
                                    short_kls.append(kl_val)
                                else:
                                    long_kls.append(kl_val)
                            block_kl[bkey] = max(float(sum(short_kls) / max(1, len(short_kls))), 1e-9)
                            if long_block_kl is not None and long_kls:
                                long_block_kl[bkey] = max(float(sum(long_kls) / max(1, len(long_kls))), 1e-9)
                finally:
                    lm_head.unload()
                    ref_cfg.stc.close()
                active_states.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return block_kl, long_block_kl, tensor_numels, block_to_linears
    finally:
        for cfg_obj in (ref_cfg, probe_cfg):
            with suppress(Exception):
                cfg_obj.stc.close()
        del ref_model, probe_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _measure_block_kl_hf_streamed(
    ref_dir: Path | str,
    probe_exl3_dir: Path | str,
    all_seqs: Sequence[Any],
    n_short: int,
    *,
    dev: Any,
    load_dt: Any,
    chunk_size: int,
    max_wave_gb: float,
    model_factory: Any | None = None,
) -> tuple[dict[str, float], dict[str, float] | None, dict[str, int], dict[str, list[str]]]:
    """Fan-out wave layer-streamed block-KL measurement using HF meta skeleton + safetensors streaming."""
    import torch
    from safetensors import safe_open

    from .polish import (
        _chunked_kl_per_token,
        _extract_logit_scaling,
        _reconstruct_exl3_unit_weight,
        load_shard_map,
    )

    if model_factory is not None:
        with _init_empty_parameters():
            model = model_factory(ref_dir)
    else:
        model = _instantiate_hf_model_meta(ref_dir)

    reader = _SafetensorsWeightReader(ref_dir)
    probe_root = Path(probe_exl3_dir)
    probe_shard_map = load_shard_map(probe_root)
    probe_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _load_probe_key(key: str) -> torch.Tensor | None:
        rel = probe_shard_map.get(key)
        if rel is None:
            return None
        if rel not in probe_cache:
            with safe_open(str(probe_root / rel), framework="pt", device="cpu") as f:
                probe_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        return probe_cache[rel].get(key)

    handles: list[Any] = []
    orig_layer_fwds: list[tuple[Any, Any]] = []
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        found_layers = _find_decoder_layer_list(model)
        if found_layers is None:
            raise RuntimeError("could not locate decoder layer list for layer-streamed block_kl")
        layers_prefix, layer_list = found_layers
        emb_prefix, emb_mod, emb_weight_key = _find_input_embedding(model)
        _head_prefix, head_mod = _find_output_head(model)
        if head_mod is None or not hasattr(head_mod, "weight"):
            raise RuntimeError("could not locate lm_head for layer-streamed block_kl")
        final_norm = _find_final_norm(model)
        layer_prefixes = tuple(f"{layers_prefix}.{i}" for i in range(len(layer_list)))

        for pname, param in list(model.named_parameters(recurse=True)):
            if _is_non_text_module_name(pname):
                continue
            if any(pname.startswith(lp + ".") for lp in layer_prefixes):
                continue
            if emb_weight_key is not None and pname == emb_weight_key:
                continue
            loaded = reader.get_tensor(
                pname,
                device=dev,
                dtype=load_dt,
                embed_weight_key=emb_weight_key,
            )
            if loaded is not None:
                _set_nested_attr(model, pname, torch.nn.Parameter(loaded, requires_grad=False))
            elif getattr(param, "is_meta", False):
                zeros = torch.zeros(
                    param.shape,
                    dtype=load_dt if param.is_floating_point() else param.dtype,
                    device=dev,
                )
                _set_nested_attr(model, pname, torch.nn.Parameter(zeros, requires_grad=False))
            elif param.device != dev or (param.is_floating_point() and param.dtype != load_dt):
                moved = param.detach().to(device=dev, dtype=load_dt if param.is_floating_point() else param.dtype)
                _set_nested_attr(model, pname, torch.nn.Parameter(moved, requires_grad=False))

        for bname, buf in list(model.named_buffers(recurse=True)):
            if buf is None or _is_non_text_module_name(bname):
                continue
            if any(bname.startswith(lp + ".") for lp in layer_prefixes):
                continue
            loaded_buf = reader.get_tensor(
                bname,
                device=dev,
                dtype=None,
                embed_weight_key=emb_weight_key,
            )
            if loaded_buf is not None:
                _set_nested_attr(model, bname, loaded_buf)
            elif not getattr(buf, "is_meta", False) and buf.device != dev:
                _set_nested_attr(model, bname, buf.to(device=dev))

        for layer_mod in layer_list:
            _evict_module_weights_to_meta(layer_mod)
        if emb_mod is not None:
            _evict_module_weights_to_meta(emb_mod)

        eff_out_mult, eff_softcap = _extract_logit_scaling(getattr(model, "config", None))
        lm_head_w = head_mod.weight.detach().to(device=dev, dtype=load_dt).clone()

        # Discover probe-quantized blocks inside each decoder layer.
        block_specs: list[tuple[int, str, list[tuple[str, torch.nn.Linear]]]] = []
        tensor_numels: dict[str, int] = {}
        block_to_linears: dict[str, list[str]] = {}
        for l_idx, layer_mod in enumerate(layer_list):
            l_prefix = f"{layers_prefix}.{l_idx}"
            l_blocks: dict[str, list[tuple[str, torch.nn.Linear]]] = {}
            for sub_name, sub_mod in layer_mod.named_modules():
                if not isinstance(sub_mod, torch.nn.Linear):
                    continue
                full_name = f"{l_prefix}.{sub_name}" if sub_name else l_prefix
                if "lm_head" in full_name or "embed_tokens" in full_name or _is_non_text_module_name(full_name):
                    continue
                if f"{full_name}.trellis" in probe_shard_map:
                    bkey = _block_group_key(full_name)
                    l_blocks.setdefault(bkey, []).append((full_name, sub_mod))
                    tensor_numels[full_name] = int(sub_mod.weight.numel())
            for bkey, members in l_blocks.items():
                block_specs.append((l_idx, bkey, members))
                block_to_linears[bkey] = [lname for lname, _ in members]

        n_seq = len(all_seqs)
        n_long = n_seq - n_short
        saved_inputs: dict[int, list[tuple[bool, torch.Tensor, tuple[Any, ...], dict[str, Any]]]] = {
            i: [] for i in range(len(layer_list))
        }
        teacher_h: list[torch.Tensor] = []

        if emb_mod is not None and emb_prefix is not None:
            def _emb_pre(_m: Any, _inp: Any) -> None:
                _materialize_module_weights(
                    emb_mod,
                    emb_prefix,
                    reader,
                    device=dev,
                    dtype=load_dt,
                    embed_weight_key=emb_weight_key,
                )

            def _emb_post(_m: Any, _inp: Any, output: Any) -> Any:
                _evict_module_weights_to_meta(emb_mod)
                return output

            handles.append(emb_mod.register_forward_pre_hook(_emb_pre))
            handles.append(emb_mod.register_forward_hook(_emb_post))

        for l_idx, layer_mod in enumerate(layer_list):
            orig_fwd = layer_mod.forward
            orig_layer_fwds.append((layer_mod, orig_fwd))
            l_prefix = f"{layers_prefix}.{l_idx}"

            def _make_capture_fwd(idx: int, blk: Any, blk_prefix: str, ofn: Any):
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    use_kw = "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor)
                    if use_kw:
                        h_raw = kwargs["hidden_states"]
                        other_args = args
                        other_kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
                    elif args and isinstance(args[0], torch.Tensor):
                        h_raw = args[0]
                        other_args = args[1:]
                        other_kwargs = dict(kwargs)
                    else:
                        return ofn(*args, **kwargs)

                    saved_inputs[idx].append(
                        (
                            use_kw,
                            h_raw.detach().to("cpu").clone(),
                            _move_tensor_tree(other_args, "cpu", clone=True),
                            _move_tensor_tree(other_kwargs, "cpu", clone=True),
                        )
                    )
                    _materialize_module_weights(
                        blk,
                        blk_prefix,
                        reader,
                        device=dev,
                        dtype=load_dt,
                        embed_weight_key=emb_weight_key,
                    )
                    try:
                        out = ofn(*args, **kwargs)
                    finally:
                        _evict_module_weights_to_meta(blk)
                    if idx == len(layer_list) - 1:
                        h_last = out[0] if isinstance(out, (tuple, list)) else out
                        if final_norm is not None:
                            h_last = final_norm(h_last)
                        teacher_h.append(h_last.detach().to("cpu").clone())
                    return out

                return _wrapped

            layer_mod.forward = _make_capture_fwd(l_idx, layer_mod, l_prefix, orig_fwd)

        with torch.no_grad():
            for seq in all_seqs:
                ids = (seq if torch.is_tensor(seq) else torch.as_tensor(seq, dtype=torch.long)).to(dev)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
                model(ids)

        # Remove capture wrappers before fan-out wave replay.
        for h in handles:
            h.remove()
        handles.clear()
        for layer_mod, orig_fwd in orig_layer_fwds:
            layer_mod.forward = orig_fwd
        orig_layer_fwds.clear()

        per_block_bytes = sum(int(t.numel() * t.element_size()) for t in teacher_h)
        max_wave_bytes = max(1, int(float(max_wave_gb) * (1024**3)))
        wave_size = max(1, max_wave_bytes // max(per_block_bytes, 1))

        block_kl: dict[str, float] = {}
        long_block_kl: dict[str, float] | None = {} if n_long > 0 else None

        with torch.no_grad():
            for w_start in range(0, len(block_specs), wave_size):
                wave = block_specs[w_start : w_start + wave_size]
                min_layer = min(item[0] for item in wave)
                wave_by_layer: dict[int, list[tuple[str, list[tuple[str, torch.nn.Linear]]]]] = {}
                for l_idx, bkey, members in wave:
                    wave_by_layer.setdefault(l_idx, []).append((bkey, members))

                active_states: dict[str, list[torch.Tensor]] = {}
                for l_idx in range(min_layer, len(layer_list)):
                    if not active_states and l_idx not in wave_by_layer:
                        continue
                    blk = layer_list[l_idx]
                    l_prefix = f"{layers_prefix}.{l_idx}"
                    _materialize_module_weights(
                        blk,
                        l_prefix,
                        reader,
                        device=dev,
                        dtype=load_dt,
                        embed_weight_key=emb_weight_key,
                    )
                    try:
                        # Advance existing perturbed branches through clean layer l_idx.
                        for bkey in list(active_states.keys()):
                            next_h: list[torch.Tensor] = []
                            for r in range(n_seq):
                                use_kw, _h_clean, o_args, o_kwargs = saved_inputs[l_idx][r]
                                h_dev = active_states[bkey][r].to(dev)
                                a_dev = _move_tensor_tree(o_args, dev)
                                kw_dev = _move_tensor_tree(o_kwargs, dev)
                                out = (
                                    blk(*a_dev, hidden_states=h_dev, **kw_dev)
                                    if use_kw
                                    else blk(h_dev, *a_dev, **kw_dev)
                                )
                                h_out = out[0] if isinstance(out, (tuple, list)) else out
                                next_h.append(h_out.detach().to("cpu").clone())
                            active_states[bkey] = next_h

                        # Fork new perturbed branches at layer l_idx using reconstructed probe weights.
                        for bkey, members in wave_by_layer.get(l_idx, ()):
                            saved_w: list[tuple[torch.nn.Linear, torch.Tensor]] = []
                            for lname, lin in members:
                                trellis = _load_probe_key(f"{lname}.trellis")
                                suh = _load_probe_key(f"{lname}.suh")
                                svh = _load_probe_key(f"{lname}.svh")
                                if trellis is None or suh is None or svh is None:
                                    continue
                                k_bits = float(trellis.shape[2]) / 16.0
                                mcg = _load_probe_key(f"{lname}.mcg") is not None
                                mul1 = (_load_probe_key(f"{lname}.mul1") is not None) or (not mcg)
                                w_unit = _reconstruct_exl3_unit_weight(
                                    trellis.to(dev),
                                    suh.to(dev),
                                    k_bits=k_bits,
                                    mcg=mcg,
                                    mul1=mul1,
                                )
                                w_q = (w_unit * svh.to(device=dev, dtype=torch.float16).unsqueeze(1)).to(
                                    lin.weight.dtype
                                )
                                saved_w.append((lin, lin.weight.data.detach().clone()))
                                lin.weight.data.copy_(w_q)
                            try:
                                next_h = []
                                for r in range(n_seq):
                                    use_kw, h_clean, o_args, o_kwargs = saved_inputs[l_idx][r]
                                    h_dev = h_clean.to(dev)
                                    a_dev = _move_tensor_tree(o_args, dev)
                                    kw_dev = _move_tensor_tree(o_kwargs, dev)
                                    out = (
                                        blk(*a_dev, hidden_states=h_dev, **kw_dev)
                                        if use_kw
                                        else blk(h_dev, *a_dev, **kw_dev)
                                    )
                                    h_out = out[0] if isinstance(out, (tuple, list)) else out
                                    next_h.append(h_out.detach().to("cpu").clone())
                                active_states[bkey] = next_h
                            finally:
                                for lin, orig_w in saved_w:
                                    lin.weight.data.copy_(orig_w)
                    finally:
                        _evict_module_weights_to_meta(blk)

                # Compute exact forward KL for every perturbed branch in this wave.
                for bkey, h_list in active_states.items():
                    short_kls: list[float] = []
                    long_kls: list[float] = []
                    for r in range(n_seq):
                        h_s = h_list[r].to(dev)
                        if final_norm is not None:
                            h_s = final_norm(h_s)
                        h_t = teacher_h[r].to(dev)
                        kl_val = (
                            _chunked_kl_per_token(
                                h_s,
                                h_t,
                                lm_head_w,
                                chunk_size=chunk_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                            )
                            .mean()
                            .item()
                        )
                        if r < n_short:
                            short_kls.append(kl_val)
                        else:
                            long_kls.append(kl_val)
                    block_kl[bkey] = max(float(sum(short_kls) / max(1, len(short_kls))), 1e-9)
                    if long_block_kl is not None and long_kls:
                        long_block_kl[bkey] = max(float(sum(long_kls) / max(1, len(long_kls))), 1e-9)
                active_states.clear()

        return block_kl, long_block_kl, tensor_numels, block_to_linears
    finally:
        for h in handles:
            h.remove()
        for layer_mod, orig_fwd in orig_layer_fwds:
            layer_mod.forward = orig_fwd
        probe_cache.clear()
        reader.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def measure_exact_block_kl_recipe(
    ref_dir: Path | str,
    probe_exl3_dir: Path | str,
    eval_batches: Sequence[Any],
    target_bpw: float,
    *,
    probe_bpw: float = 2.5,
    head_bits: int = 8,
    allowed_bits: tuple[float, ...] | None = None,
    out_path: Path | str | None = None,
    chunk_size: int = 4096,
    long_eval_batches: Sequence[Any] | None = None,
    tensor_fisher_sens: dict[str, float] | None = None,
    lambda_long: float = 0.15,
    long_nonreg_eps: float = 0.02,
    device: str | Any | None = None,
    streaming: bool | str = "auto",
    max_wave_gb: float = 6.0,
    model_factory: Any | None = None,
    topo: ModelTopology | None = None,
) -> tuple[dict[str, Any], AllocationSolution, dict[str, float]]:
    """Measure exact single-block E2E KL perturbation from a probe EXL3 checkpoint and solve HiGHS MILP.

    Swaps one functional block (e.g., layer.self_attn, layer.mlp, layer.conv, layer.experts) at a time
    from `probe_exl3_dir` into the BF16 reference model, measures true softcap-aware end-to-end Forward KL,
    and optionally disaggregates to per-tensor linear MILP with dual-horizon `long_eval_batches`.
    When `streaming="auto"` (default) and the BF16 reference does not fit comfortably in free VRAM,
    automatically switches to fan-out wave layer streaming (< 8 GB VRAM).
    """
    import torch
    from safetensors import safe_open

    from .polish import (
        _chunked_kl_per_token,
        _extract_logit_scaling,
        _reconstruct_exl3_unit_weight,
        load_shard_map,
    )

    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if dev.type == "cuda":
        load_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        load_dt = torch.float32 if model_factory is not None else torch.float16

    if isinstance(streaming, bool):
        use_streaming = streaming
    elif streaming == "streaming":
        use_streaming = True
    elif streaming == "resident":
        use_streaming = False
    elif streaming == "auto":
        use_streaming = False
        if dev.type == "cuda" and torch.cuda.is_available():
            ref_bytes = _estimate_ref_bf16_bytes(ref_dir)
            if ref_bytes > 0:
                free_bytes, _total_bytes = torch.cuda.mem_get_info(dev)
                req_bytes = int(1.2 * ref_bytes) + 4 * (1024**3)
                use_streaming = free_bytes < req_bytes
    else:
        raise ValueError(f"Unsupported streaming={streaming!r}; expected bool, 'auto', 'resident', or 'streaming'")

    block_kl: dict[str, float]
    long_block_kl: dict[str, float] | None
    tensor_numels: dict[str, int]
    block_to_linears: dict[str, list[str]]

    if use_streaming:
        all_seqs = list(eval_batches) + (list(long_eval_batches) if long_eval_batches else [])
        n_short = len(eval_batches)
        used_exl3 = False
        if model_factory is None:
            try:
                import exllamav3  # type: ignore[import-not-found]  # noqa: F401

                block_kl, long_block_kl, tensor_numels, block_to_linears = (
                    _measure_block_kl_exl3_streamed(
                        ref_dir,
                        probe_exl3_dir,
                        all_seqs,
                        n_short,
                        dev=dev,
                        chunk_size=chunk_size,
                        max_wave_gb=max_wave_gb,
                    )
                )
                used_exl3 = True
            except ImportError:
                used_exl3 = False
            except Exception:
                used_exl3 = False
        if not used_exl3:
            block_kl, long_block_kl, tensor_numels, block_to_linears = (
                _measure_block_kl_hf_streamed(
                    ref_dir,
                    probe_exl3_dir,
                    all_seqs,
                    n_short,
                    dev=dev,
                    load_dt=load_dt,
                    chunk_size=chunk_size,
                    max_wave_gb=max_wave_gb,
                    model_factory=model_factory,
                )
            )
    else:
        root = Path(probe_exl3_dir)
        shard_map = load_shard_map(root)
        shard_cache: dict[str, dict[str, torch.Tensor]] = {}

        def _load_key(key: str) -> torch.Tensor | None:
            rel = shard_map.get(key)
            if rel is None:
                return None
            if rel not in shard_cache:
                with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                    shard_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
            return shard_cache[rel].get(key)

        if model_factory is not None:
            model = model_factory(ref_dir).to(dev)
            reader = _SafetensorsWeightReader(ref_dir)
            try:
                _emb_p, _emb_m, emb_wkey = _find_input_embedding(model)
                _materialize_module_weights(
                    model,
                    "",
                    reader,
                    device=dev,
                    dtype=load_dt,
                    embed_weight_key=emb_wkey,
                )
            finally:
                reader.close()
        else:
            model = _load_hf_model_resident(
                ref_dir,
                dtype=load_dt,
                device_map={"": dev},
                trust_remote_code=True,
            )
        model.eval()
        eff_out_mult, eff_softcap = _extract_logit_scaling(getattr(model, "config", None))
        _hp, head_mod = _find_output_head(model)
        if head_mod is None or not hasattr(head_mod, "weight"):
            raise RuntimeError("could not locate lm_head for block_kl measurement")
        lm_head_w = head_mod.weight.detach().to(load_dt).to(dev).clone()

        def _get_pre_head(mdl: Any, batch: torch.Tensor) -> torch.Tensor:
            ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
            base = getattr(mdl, "model", getattr(mdl, "transformer", None))
            if base is not None:
                out = base(input_ids=ids, use_cache=False)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            try:
                out = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
                if hasattr(out, "hidden_states") and out.hidden_states is not None:
                    return out.hidden_states[-1]
            except TypeError:
                pass
            found_l = _find_decoder_layer_list(mdl)
            if found_l is None:
                raise RuntimeError("could not extract pre-head hidden state for resident block_kl")
            captured: list[torch.Tensor] = []
            h_pre = head_mod.register_forward_pre_hook(
                lambda _m, inp: captured.append(inp[0]) if inp and torch.is_tensor(inp[0]) else None
            )
            try:
                mdl(ids)
            finally:
                h_pre.remove()
            if not captured:
                raise RuntimeError("lm_head pre-hook did not capture pre-head hidden states")
            return captured[-1]

        with torch.no_grad():
            teacher_h = [_get_pre_head(model, b).detach().to(torch.float16).cpu() for b in eval_batches]
            teacher_h_long = (
                [_get_pre_head(model, b).detach().to(torch.float16).cpu() for b in long_eval_batches]
                if long_eval_batches
                else None
            )

        # Collect quantized linear modules grouped by functional block.
        blocks: dict[str, list[tuple[str, torch.nn.Linear]]] = {}
        tensor_numels = {}
        for name, mod in model.named_modules():
            if not name or "lm_head" in name or "embed_tokens" in name:
                continue
            if isinstance(mod, torch.nn.Linear) and f"{name}.trellis" in shard_map:
                blocks.setdefault(_block_group_key(name), []).append((name, mod))
                tensor_numels[name] = int(mod.weight.numel())
        block_to_linears = {bkey: [lname for lname, _ in members] for bkey, members in blocks.items()}

        block_kl = {}
        long_block_kl = {} if (long_eval_batches and teacher_h_long is not None) else None
        with torch.no_grad():
            for bkey, members in blocks.items():
                saved: list[tuple[torch.nn.Linear, torch.Tensor]] = []
                for lname, lin in members:
                    trellis = _load_key(f"{lname}.trellis")
                    suh = _load_key(f"{lname}.suh")
                    svh = _load_key(f"{lname}.svh")
                    if trellis is None or suh is None or svh is None:
                        continue
                    k_bits = float(trellis.shape[2]) / 16.0
                    mcg = _load_key(f"{lname}.mcg") is not None
                    mul1 = (_load_key(f"{lname}.mul1") is not None) or (not mcg)
                    w_unit = _reconstruct_exl3_unit_weight(
                        trellis.to(dev),
                        suh.to(dev),
                        k_bits=k_bits,
                        mcg=mcg,
                        mul1=mul1,
                    )
                    w_q = (w_unit * svh.to(device=dev, dtype=torch.float16).unsqueeze(1)).to(lin.weight.dtype)
                    saved.append((lin, lin.weight.data.detach().clone()))
                    lin.weight.data.copy_(w_q)

                kls = []
                for idx, b in enumerate(eval_batches):
                    h_s = _get_pre_head(model, b)
                    h_t = teacher_h[idx].to(dev)
                    kls.append(
                        _chunked_kl_per_token(
                            h_s,
                            h_t,
                            lm_head_w,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                        .mean()
                        .item()
                    )
                block_kl[bkey] = max(float(sum(kls) / max(1, len(kls))), 1e-9)

                if long_block_kl is not None and long_eval_batches is not None and teacher_h_long is not None:
                    lkls = []
                    for idx, b in enumerate(long_eval_batches):
                        h_s = _get_pre_head(model, b)
                        h_t = teacher_h_long[idx].to(dev)
                        lkls.append(
                            _chunked_kl_per_token(
                                h_s,
                                h_t,
                                lm_head_w,
                                chunk_size=chunk_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                            )
                            .mean()
                            .item()
                        )
                    long_block_kl[bkey] = max(float(sum(lkls) / max(1, len(lkls))), 1e-9)

                for lin, orig_w in saved:
                    lin.weight.data.copy_(orig_w)

        shard_cache.clear()
        del model, lm_head_w, teacher_h, teacher_h_long
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if tensor_fisher_sens is not None:
        recipe, sol, _ = build_two_level_tensor_milp_recipe(
            block_kl,
            tensor_numels,
            tensor_fisher_sens,
            float(target_bpw),
            probe_bpw=float(probe_bpw),
            head_bits=int(head_bits),
            long_block_kl=long_block_kl,
            allowed_bits=allowed_bits,
            topo=topo,
            out_path=out_path,
            lambda_long=lambda_long,
            long_nonreg_eps=long_nonreg_eps,
        )
        return recipe, sol, block_kl

    probe_scale = _EMPIRICAL_EXL3_RD.get(float(probe_bpw), 4.0 ** (-(float(probe_bpw) - 2.5)))
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS) or _STANDARD_EXL3_BITS

    groups: list[TensorGroupSens] = []
    for bkey, lnames in block_to_linears.items():
        numel = sum(int(tensor_numels[lname]) for lname in lnames)
        base_kl = block_kl[bkey]
        kl_map = {
            float(b): base_kl * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
            for b in valid_bits
        }
        long_map = None
        if long_block_kl is not None:
            l_base = long_block_kl[bkey]
            long_map = {
                float(b): l_base * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
                for b in valid_bits
            }
        groups.append(
            TensorGroupSens(
                name=bkey,
                numel=numel,
                kl_by_bits=kl_map,
                long_kl_by_bits=long_map,
                allowed_bits=valid_bits,
            )
        )

    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
        lambda_long=float(lambda_long) if long_block_kl is not None else 0.0,
        long_nonreg_eps=float(long_nonreg_eps),
    )

    # Expand block bitrates back to individual linear tensor names for stock exllamav3 -rcp YAML.
    linear_bits: dict[str, float] = {}
    for bkey, bval in sol.bits_by_group.items():
        for lname in block_to_linears.get(bkey, ()):
            linear_bits[lname] = float(bval)

    recipe = generate_recipe(
        linear_bits,
        head_bits=int(sol.head_bits),
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol, block_kl


def build_moe_hybrid_recipe(
    tensor_numels: dict[str, int],
    target_bpw: float,
    *,
    head_bits: int = 8,
    attn_bits: float = 5.0,
    conv_bits: float = 4.0,
    dense_mlp_bits: float = 4.0,
    expert_base_bits: float | None = None,
    expert_floor_bits: float | None = None,
    out_path: Path | str | None = None,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Build an exact-budget MoE/hybrid allocation recipe promoting tiny shared layers to 4-5 bpw.

    Works for any sparse MoE or hybrid Conv/Attention + MoE model (e.g., LFM2-MoE, Qwen3-MoE,
    Mixtral, DeepSeek). Keeps early and late MoE expert layers at `expert_base_bits` and trims
    center MoE expert layers down to `expert_floor_bits` only until total bits <= target_bpw budget.
    """
    if not tensor_numels:
        raise ValueError("tensor_numels must be non-empty")

    base_b = float(expert_base_bits if expert_base_bits is not None else round(float(target_bpw) * 2.0) / 2.0)
    default_floor = 1.0 if float(target_bpw) < 1.85 else (1.5 if float(target_bpw) < 2.5 else max(2.0, base_b - 0.5))
    floor_b = float(expert_floor_bits if expert_floor_bits is not None else default_floor)
    total_numel = sum(int(v) for v in tensor_numels.values())
    budget_bits = float(total_numel) * float(target_bpw)

    bits: dict[str, float] = {}
    expert_layers: dict[int, list[str]] = {}
    for name in tensor_numels:
        low = name.lower()
        if ".experts." in low or "block_sparse_moe.experts" in low:
            parts = name.split(".")
            lidx = 0
            for idx, tok in enumerate(parts[:-1]):
                if tok == "layers" and parts[idx + 1].isdigit():
                    lidx = int(parts[idx + 1])
                    break
            expert_layers.setdefault(lidx, []).append(name)
            bits[name] = base_b
        elif ".self_attn." in low or ".attn." in low or ".mixer." in low:
            bits[name] = float(attn_bits)
        elif ".conv." in low or "linear_attn" in low or "mamba" in low:
            bits[name] = float(conv_bits)
        else:
            bits[name] = float(dense_mlp_bits)

    cur_bits = sum(int(tensor_numels[n]) * bits[n] for n in tensor_numels)
    trimmed_layers: list[int] = []
    if expert_layers and cur_bits > budget_bits and floor_b < base_b:
        layer_ids = sorted(expert_layers.keys())
        mid = 0.5 * (layer_ids[0] + layer_ids[-1])
        trim_order = sorted(layer_ids, key=lambda idx: abs(idx - mid))
        for lidx in trim_order:
            if cur_bits <= budget_bits:
                break
            for n in expert_layers[lidx]:
                cur_bits -= int(tensor_numels[n]) * (bits[n] - floor_b)
                bits[n] = floor_b
            trimmed_layers.append(lidx)

    eff_bpw = cur_bits / max(1, total_numel)
    hist: dict[str, int] = {}
    for v in bits.values():
        hist[str(v)] = hist.get(str(v), 0) + 1
    recipe = generate_recipe(bits, head_bits=int(head_bits), target_bpw=float(target_bpw))
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    info = {
        "hist": hist,
        "trimmed_expert_layers": sorted(trimmed_layers),
        "total_tensors": len(bits),
        "effective_bpw": eff_bpw,
    }
    return recipe, eff_bpw, info


def shrink_per_tensor_alpha(
    raw_alpha: float | None,
    median_alpha: float,
    *,
    shrinkage: float = 0.5,
    lo: float = 1.2,
    hi: float = 2.6,
) -> float:
    """Empirical-Bayes / James-Stein shrink a 2-point per-tensor R-D slope toward the global median."""
    base = max(lo, min(hi, float(median_alpha)))
    if raw_alpha is None or not math.isfinite(float(raw_alpha)):
        return base
    w = max(0.0, min(1.0, float(shrinkage)))
    blended = (1.0 - w) * float(raw_alpha) + w * base
    return max(lo, min(hi, blended))


def _estimate_scalar_rfn_anchor(
    weight: Any,
    *,
    su: Any | None = None,
    had_k: int = 128,
    base_rfn: float = 0.25,
    min_mult: float = 0.5,
    max_mult: float = 2.5,
) -> float:
    """Lightweight outlier-aware Hadamard scalar RFN anchor capturing heavy-tailed weights (~5 ms/tensor)."""
    import torch

    w = weight.detach().to(torch.float32)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        return float(base_rfn)
    k, n = w.shape
    # Sample up to 64 columns for fast kurtosis/crest estimation without allocating full copies.
    step = max(1, n // 64)
    ws = w[:, ::step]
    if su is not None and su.numel() == k:
        ws = ws * su.detach().to(device=ws.device, dtype=torch.float32).view(k, 1)
    if k >= had_k and k % had_k == 0:
        blk = ws.view(k // had_k, had_k, -1)
        rms = blk.square().mean(dim=1).clamp(min=1e-12).sqrt()
        peak = blk.abs().amax(dim=1)
        crest = float((peak / rms).mean().item())
    else:
        rms_v = float(ws.square().mean().clamp(min=1e-12).sqrt().item())
        crest = float(ws.abs().amax().item()) / rms_v
    # Typical Gaussian Hadamard-rotated block-128 crest factor is ~2.8; super-weights push it higher.
    ratio = crest / 2.8
    mult = max(float(min_mult), min(float(max_mult), ratio))
    return float(base_rfn) * mult


def _collect_shaped_targets(mod: Any) -> list[tuple[str, list[Any], str]]:
    """Collect kernel-aligned quantization target groups under one exllamav3 module."""
    from exllamav3.modules import Linear  # type: ignore[import-not-found]

    try:
        from exllamav3.modules import Attention, SlidingAttention  # type: ignore[import-not-found]
    except Exception:
        Attention = SlidingAttention = ()  # type: ignore[assignment,misc]
    try:
        from exllamav3.modules import GatedDeltaNet  # type: ignore[import-not-found]
    except Exception:
        GatedDeltaNet = ()  # type: ignore[assignment,misc]
    try:
        from exllamav3.modules import BlockSparseMLP, GatedMLP  # type: ignore[import-not-found]
    except Exception:
        BlockSparseMLP = GatedMLP = ()  # type: ignore[assignment,misc]

    targets: list[tuple[str, list[Any], str]] = []
    grouped_ids: set[int] = set()

    def _add_group(m: Any, name: str, linears: Sequence[Any]) -> None:
        valid = [
            lin
            for lin in linears
            if lin is not None and getattr(lin, "qmap", None) is not None and id(lin) not in grouped_ids
        ]
        if len(valid) > 1:
            qbk = str(getattr(valid[0], "qbits_key", "bits"))
            targets.append((f"{m.key}.{name}", valid, qbk))
            grouped_ids.update(id(lin) for lin in valid)

    def _walk(m: Any) -> None:
        if Attention and isinstance(m, (Attention, SlidingAttention)):
            qkv = [getattr(m, "q_proj", None), getattr(m, "k_proj", None)]
            if not getattr(m, "use_k_as_v", False):
                qkv.append(getattr(m, "v_proj", None))
            if (
                getattr(m, "g_proj", None) is not None
                and getattr(m, "full_gate", False)
                and not getattr(m, "interleaved_gate", False)
            ):
                qkv.append(m.g_proj)
            _add_group(m, "qkv", qkv)
        elif GatedDeltaNet and isinstance(m, GatedDeltaNet):
            _add_group(m, "qkvz", [getattr(m, "qkv_proj", None), getattr(m, "z_proj", None)])
        if BlockSparseMLP and isinstance(m, BlockSparseMLP):
            up_gates = [
                lin
                for lin in (list(getattr(m, "gates", [])) + list(getattr(m, "ups", [])))
                if lin is not None and getattr(lin, "qmap", None) is not None
            ]
            downs = [
                lin
                for lin in list(getattr(m, "downs", []))
                if lin is not None and getattr(lin, "qmap", None) is not None
            ]
            if up_gates:
                qbk = str(getattr(up_gates[0], "qbits_key", "bits"))
                targets.append((f"{m.key}.experts.w1", up_gates, qbk))
                grouped_ids.update(id(lin) for lin in up_gates)
            if downs:
                qbk = str(getattr(downs[0], "qbits_key", "bits"))
                targets.append((f"{m.key}.experts.w2", downs, qbk))
                grouped_ids.update(id(lin) for lin in downs)
        elif GatedMLP and isinstance(m, GatedMLP):
            gates = list(getattr(m, "gates", []))
            ups = list(getattr(m, "ups", []))
            _add_group(m, "gate_up", gates + ups)
        if isinstance(m, Linear) and getattr(m, "qmap", None) is not None and id(m) not in grouped_ids:
            targets.append((str(m.key), [m], str(getattr(m, "qbits_key", "bits"))))
        for ch in getattr(m, "modules", []):
            _walk(ch)

    _walk(mod)
    return targets


def _load_mod_deferred(mod: Any, dev: Any, stc: Any) -> None:
    """Load an exllamav3 module using deferred safetensors reads whenever supported."""
    can_defer = getattr(mod, "can_defer_load", None)
    defer = bool(can_defer()) if callable(can_defer) else False
    if defer and stc is not None and hasattr(stc, "begin_deferred_load"):
        stc.begin_deferred_load()
        try:
            mod.load(dev)
        finally:
            stc.end_deferred_load()
    else:
        mod.load(dev)


def measure_shaped_noise_sensitivities(
    ref_dir: Path | str,
    eval_batches: Sequence[Any],
    *,
    cal_batches: Sequence[Any] | None = None,
    out_path: Path | str | None = None,
    devices: str = "0",
    rfn_hi: float = 0.25,
    rfn_lo: float | None = None,
    had_k: int = 128,
    max_wave_gb: float = 6.0,
) -> dict[str, Any]:
    """Measure probe-free 2-point per-tensor-group LDLQ-shaped noise KL sensitivities.

    Uses exllamav3's layer-streamed forward engine (with VRAM-budgeted tail-priority caching,
    deferred loading, and zero-PCIe-bounce chunked GPU logit KL) with exact L^{-T} shaping and
    lightweight Hadamard scalar RFN anchoring. Outputs sc_measure-compatible JSON consumable
    directly by `runner.compile_recipe_from_sc_measure`.
    """
    from concurrent.futures import ThreadPoolExecutor

    import torch
    import torch.nn.functional as F
    from exllamav3 import Config, Model  # type: ignore[import-not-found]
    from exllamav3.modules.quant.exl3_lib.quantize import (  # type: ignore[import-not-found]
        finalize_capture_H,
        get_hadamard_dt,
    )

    if not eval_batches:
        raise ValueError("eval_batches must be non-empty")

    hi_val = float(rfn_hi)
    lo_val = float(rfn_lo if rfn_lo is not None else 0.5 * hi_val)
    dev_idxs = [int(p.strip()) for p in str(devices).split(",") if p.strip().isdigit()] or [0]
    primary_dev = torch.device(f"cuda:{dev_idxs[0]}" if torch.cuda.is_available() else "cpu")
    vram_reserve_bytes = 12 * 1024**3

    def _norm_seqs(batches: Sequence[Any]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for b in batches:
            t = (b if torch.is_tensor(b) else torch.as_tensor(b, dtype=torch.long)).detach().to(
                dtype=torch.long, device="cpu"
            )
            out.append(t if t.ndim == 2 else t.unsqueeze(0))
        return out

    eval_seqs = _norm_seqs(eval_batches)
    cap_seqs = _norm_seqs(cal_batches) if cal_batches else eval_seqs

    def _to_cpu_state(st: Any) -> Any:
        if torch.is_tensor(st):
            return st.detach().cpu() if st.device.type != "cpu" else st.detach().clone()
        return _move_tensor_tree(st, "cpu", clone=True)

    def _to_store_state(st: Any, *, keep_on_dev: bool) -> Any:
        if keep_on_dev and torch.is_tensor(st):
            return st.detach()
        return _to_cpu_state(st)

    def _gpu_has_headroom(dev: torch.device, reserve_bytes: int = vram_reserve_bytes) -> bool:
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        free_b, _total_b = torch.cuda.mem_get_info(dev)
        return free_b >= reserve_bytes

    unbatchable_steps: set[int] = set()

    def _run_rows(
        mod: Any,
        inst: Any,
        states: list[Any],
        params_rows: list[dict[str, Any]],
        seqs: Sequence[Any],
        *,
        step_idx: int = -1,
        keep_on_dev: bool = False,
    ) -> list[Any]:
        # Safe row batching when all rows share identical tensor shapes and have no custom per-row state.
        if (
            len(states) > 1
            and step_idx not in unbatchable_steps
            and all(torch.is_tensor(s) for s in states)
            and len({tuple(s.shape) for s in states}) == 1
            and len({tuple(s.shape) for s in seqs}) == 1
            and all(set(p.keys()).issubset({"input_ids", "layer_instance", "attn_mode"}) for p in params_rows)
        ):
            try:
                base_p = dict(params_rows[0])
                cat_seqs = torch.cat(list(seqs), dim=0)
                base_p["input_ids"] = cat_seqs
                base_p["layer_instance"] = inst
                cat_in = torch.cat([s.detach() for s in states], dim=0)
                x_b = mod.prepare_for_device(cat_in, base_p)
                y_b = mod.forward(x_b, base_p)
                del x_b
                row_bsz = [int(s.shape[0]) for s in states]
                if (
                    torch.is_tensor(y_b)
                    and y_b.ndim >= 2
                    and int(y_b.shape[0]) == sum(row_bsz)
                    and bool(torch.isfinite(y_b).all().item())
                ):
                    out_b: list[Any] = []
                    pos = 0
                    for rb in row_bsz:
                        sl = y_b[pos : pos + rb]
                        out_b.append(_to_store_state(sl.contiguous(), keep_on_dev=keep_on_dev))
                        pos += rb
                    del y_b
                    return out_b
            except Exception:
                if step_idx >= 0:
                    unbatchable_steps.add(step_idx)

        out_states: list[Any] = []
        for r in range(len(states)):
            params = params_rows[r]
            params.setdefault("input_ids", seqs[r])
            params["layer_instance"] = inst
            st_r = states[r]
            x_arg = st_r.detach() if torch.is_tensor(st_r) else _to_cpu_state(st_r)
            x_in = mod.prepare_for_device(x_arg, params)
            y_out = mod.forward(x_in, params)
            out_states.append(_to_store_state(y_out, keep_on_dev=keep_on_dev))
            del x_in
        return out_states

    had_t_cache: dict[tuple[int, str], Any] = {}

    def _get_had_t(dev_w: torch.device) -> Any:
        key = (had_k, str(dev_w))
        ht = had_t_cache.get(key)
        if ht is None:
            had = get_hadamard_dt(had_k, dev_w, torch.float32, 1.0 / math.sqrt(had_k))
            ht = had.T.contiguous()
            had_t_cache[key] = ht
        return ht

    @torch.no_grad()
    def _build_shaped_noise_crn(lin: Any, seed: int, L: Any, su: Any) -> tuple[Any | None, float, float, float]:
        """Build a single CRN shaped noise tensor (when n <= cols_per_chunk) and exact LDLQ amplification."""
        w = lin.inner.weight
        k, n = w.shape
        Lt = L.mT
        had_t = _get_had_t(w.device)
        su_col = su.view(k, 1).to(w.device, dtype=torch.float32)

        col_sq = torch.zeros(n, dtype=torch.float32, device=w.device)
        rows_per_chunk = max(1, (1 << 24) // max(n, 1))
        for a in range(0, k, rows_per_chunk):
            col_sq += w[a : a + rows_per_chunk].float().square().sum(dim=0)
        w_sq = max(float(col_sq.sum().item()), 1e-20)
        col_scale = col_sq.sqrt()
        col_scale /= col_scale.square().mean().sqrt().clamp(min=1e-20)
        col_scale.clamp_(min=1e-4)

        # Isotropic reference E[||su_col * col_scale * Z||_F^2] when L = I; sqrt(dw_sq / iso_sq) is exact LDLQ amp.
        iso_sq = max(float(su_col.square().sum().item()) * float(col_scale.square().sum().item()), 1e-20)
        cols_per_chunk = max(had_k, (1 << 26) // max(k, 1))

        if n <= cols_per_chunk:
            gen = torch.Generator(device=w.device)
            gen.manual_seed(seed)
            eta = torch.randn((k, n), generator=gen, device=w.device, dtype=torch.float32)
            x = torch.linalg.solve_triangular(Lt, eta, upper=True, unitriangular=True)
            del eta
            x = (had_t @ x.view(k // had_k, had_k, n)).view(k, n)
            x *= su_col
            x *= col_scale.unsqueeze(0)
            dw_sq = max(float(x.square().sum().item()), 1e-20)
            ldlq_amp = min(max(math.sqrt(dw_sq / iso_sq), 0.75), 4.0)
            return x, dw_sq, w_sq, ldlq_amp

        gen = torch.Generator(device=w.device)
        gen.manual_seed(seed)
        dw_sq = 0.0
        for a in range(0, n, cols_per_chunk):
            b = min(a + cols_per_chunk, n)
            eta = torch.randn((k, b - a), generator=gen, device=w.device, dtype=torch.float32)
            xc = torch.linalg.solve_triangular(Lt, eta, upper=True, unitriangular=True)
            del eta
            xc = (had_t @ xc.view(k // had_k, had_k, b - a)).view(k, b - a)
            xc *= su_col
            xc *= col_scale[a:b].unsqueeze(0)
            dw_sq += float(xc.square().sum().item())
            del xc
        dw_sq = max(dw_sq, 1e-20)
        ldlq_amp = min(max(math.sqrt(dw_sq / iso_sq), 0.75), 4.0)
        return None, dw_sq, w_sq, ldlq_amp

    @torch.no_grad()
    def _apply_shaped_noise_crn(
        lin: Any,
        saved: Any,
        rfn: float,
        seed: int,
        L: Any,
        su: Any,
        x_cached: Any | None,
        dw_sq: float,
        w_sq: float,
    ) -> tuple[float, float]:
        w = lin.inner.weight
        k, n = w.shape
        factor = float(rfn) * math.sqrt(w_sq / max(dw_sq, 1e-20))
        rows_per_chunk = max(1, (1 << 24) // max(n, 1))
        if x_cached is not None:
            w.copy_((saved.float() + x_cached * factor).to(w.dtype))
        else:
            Lt = L.mT
            had_t = _get_had_t(w.device)
            su_col = su.view(k, 1).to(w.device, dtype=torch.float32)
            col_sq = torch.zeros(n, dtype=torch.float32, device=w.device)
            for a in range(0, k, rows_per_chunk):
                col_sq += saved[a : a + rows_per_chunk].float().square().sum(dim=0)
            col_scale = col_sq.sqrt()
            col_scale /= col_scale.square().mean().sqrt().clamp(min=1e-20)
            col_scale.clamp_(min=1e-4)
            cols_per_chunk = max(had_k, (1 << 26) // max(k, 1))
            gen = torch.Generator(device=w.device)
            gen.manual_seed(seed)
            for a in range(0, n, cols_per_chunk):
                b = min(a + cols_per_chunk, n)
                eta = torch.randn((k, b - a), generator=gen, device=w.device, dtype=torch.float32)
                xc = torch.linalg.solve_triangular(Lt, eta, upper=True, unitriangular=True)
                del eta
                xc = (had_t @ xc.view(k // had_k, had_k, b - a)).view(k, b - a)
                xc *= su_col
                xc *= col_scale[a:b].unsqueeze(0)
                w[:, a:b] = (saved[:, a:b].float() + xc * factor).to(w.dtype)
                del xc

        err_sq = 0.0
        for a in range(0, k, rows_per_chunk):
            b = min(a + rows_per_chunk, k)
            err_sq += float((w[a:b].float() - saved[a:b].float()).square().sum().item())
        return math.sqrt(err_sq / w_sq), math.sqrt(w_sq)

    def _unpack_step(step: Any) -> tuple[Any, Any]:
        if isinstance(step, tuple):
            return step[0], step[1]
        return step.module, step

    def _head_fast_spec(head_mod: Any) -> tuple[Any, float, float] | None:
        head_inner = getattr(head_mod, "inner", None)
        fast_w = getattr(head_inner, "weight", None)
        if (
            torch.is_tensor(fast_w)
            and fast_w.ndim == 2
            and getattr(head_inner, "bias", None) is None
            and float(getattr(head_mod, "post_scale", 1.0)) == 1.0
        ):
            return (
                fast_w,
                float(getattr(head_mod, "pre_scale", 1.0)),
                float(getattr(head_mod, "softcap", 0.0)),
            )
        return None

    cfg = Config.from_directory(str(ref_dir))
    model = Model.from_config(cfg)
    steps = model.fwd_modules
    logit_idx = int(getattr(model, "logit_layer_idx", len(steps) - 1))
    if logit_idx <= 0 or logit_idx >= len(steps):
        logit_idx = len(steps) - 1

    # VRAM-budgeted tail-priority resident layer cache on primary_dev.
    resident_steps: set[int] = set()
    cfg_stc = getattr(cfg, "stc", None)

    def _ensure_loaded_primary(step_idx: int, mod: Any) -> None:
        if step_idx in resident_steps:
            return
        _load_mod_deferred(mod, primary_dev, cfg_stc)
        if primary_dev.type == "cuda" and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(primary_dev)
            if free_b < vram_reserve_bytes:
                for ev_idx in sorted(resident_steps):
                    if ev_idx >= step_idx:
                        break
                    ev_mod, _ = _unpack_step(steps[ev_idx])
                    ev_mod.unload()
                    resident_steps.discard(ev_idx)
                    free_b, _ = torch.cuda.mem_get_info(primary_dev)
                    if free_b >= vram_reserve_bytes:
                        break
            if free_b >= vram_reserve_bytes:
                resident_steps.add(step_idx)

    def _release_if_transient_primary(step_idx: int, mod: Any) -> None:
        if step_idx not in resident_steps:
            mod.unload()
            if cfg_stc is not None:
                cfg_stc.close()

    def _branch_kl_from_hidden(
        h_list: list[Any],
        w_q_in_out: torch.Tensor,
        w_ref_in_out: torch.Tensor,
        *,
        pre_scale: float = 1.0,
        softcap: float = 0.0,
        dev: torch.device = primary_dev,
    ) -> float:
        tot_kl = 0.0
        tot_tok = 0
        chunk_tok = 128
        w_q_dev = w_q_in_out if w_q_in_out.device == dev else w_q_in_out.to(dev)
        w_r_dev = w_ref_in_out if w_ref_in_out.device == dev else w_ref_in_out.to(dev)
        d_in = int(w_q_dev.shape[0])
        for r in range(len(eval_seqs)):
            hq = h_list[r]
            ht = teacher_h[r]
            if not torch.is_tensor(hq) or not torch.is_tensor(ht):
                continue
            hq_f = hq.detach().reshape(-1, hq.shape[-1])
            ht_f = ht.detach().reshape(-1, ht.shape[-1])
            n_tok = min(int(hq_f.shape[0]), int(ht_f.shape[0]))
            for t0 in range(0, n_tok, chunk_tok):
                t1 = min(t0 + chunk_tok, n_tok)
                xq = hq_f[t0:t1].to(device=dev, dtype=w_q_dev.dtype)
                xr = ht_f[t0:t1].to(device=dev, dtype=w_r_dev.dtype)
                if int(xq.shape[-1]) < d_in:
                    xq = F.pad(xq, (0, d_in - int(xq.shape[-1])))
                if int(xr.shape[-1]) < d_in:
                    xr = F.pad(xr, (0, d_in - int(xr.shape[-1])))
                zq = (xq @ w_q_dev).float()
                zr = (xr @ w_r_dev).float()
                if pre_scale != 1.0:
                    zq = zq * pre_scale
                    zr = zr * pre_scale
                if softcap != 0.0:
                    zq = softcap * torch.tanh(zq / softcap)
                    zr = softcap * torch.tanh(zr / softcap)
                log_p = F.log_softmax(zr, dim=-1)
                log_q = F.log_softmax(zq, dim=-1)
                p = log_p.exp()
                kl_chunk = (p * (log_p - log_q)).sum(dim=-1)
                tot_kl += float(kl_chunk.sum().item())
                tot_tok += int(kl_chunk.numel())
                del xq, xr, zq, zr, log_p, log_q, p, kl_chunk
        return tot_kl / max(tot_tok, 1)

    def _branch_kl_from_logits(logits_list: list[Any], dev: torch.device = primary_dev) -> float:
        tot_kl = 0.0
        tot_tok = 0
        chunk_tok = 128
        for r in range(len(eval_seqs)):
            ls = logits_list[r]
            lt = teacher_logits[r]
            if not torch.is_tensor(ls) or not torch.is_tensor(lt):
                continue
            ls_f = ls.detach().reshape(-1, ls.shape[-1])
            lt_f = lt.detach().reshape(-1, lt.shape[-1])
            n_tok = min(int(ls_f.shape[0]), int(lt_f.shape[0]))
            for t0 in range(0, n_tok, chunk_tok):
                t1 = min(t0 + chunk_tok, n_tok)
                zq = ls_f[t0:t1].to(device=dev, dtype=torch.float32)
                zr = lt_f[t0:t1].to(device=dev, dtype=torch.float32)
                log_p = F.log_softmax(zr, dim=-1)
                log_q = F.log_softmax(zq, dim=-1)
                p = log_p.exp()
                kl_chunk = (p * (log_p - log_q)).sum(dim=-1)
                tot_kl += float(kl_chunk.sum().item())
                tot_tok += int(kl_chunk.numel())
                del zq, zr, log_p, log_q, p, kl_chunk
        return tot_kl / max(tot_tok, 1)

    has_sep_cal = cal_batches is not None
    cap_params = [{} for _ in cap_seqs] if has_sep_cal else []
    eval_params = [{} for _ in eval_seqs]
    cap_cur: list[Any] = [s for s in cap_seqs] if has_sep_cal else []
    eval_cur: list[Any] = [s for s in eval_seqs]
    eval_inputs_by_step: dict[int, list[Any]] = {}
    cap_inputs_by_step: dict[int, list[Any]] = {}
    targets_by_step: dict[int, list[tuple[str, list[Any], str]]] = {}
    teacher_h: list[Any] = []
    teacher_logits: list[Any] = []
    use_fast_head_kl = False

    results: list[dict[str, Any]] = []
    try:
        # Pass 1: clean reference forward (eval states + pre-head teacher_h + optional cap states for H_in).
        with torch.no_grad():
            for step_idx in range(logit_idx + 1):
                mod, inst = _unpack_step(steps[step_idx])
                tlist = _collect_shaped_targets(mod)
                if tlist:
                    eval_inputs_by_step[step_idx] = [_to_cpu_state(x) for x in eval_cur]
                    if has_sep_cal:
                        cap_inputs_by_step[step_idx] = [_to_cpu_state(x) for x in cap_cur]
                    targets_by_step[step_idx] = tlist
                _ensure_loaded_primary(step_idx, mod)
                try:
                    if step_idx == logit_idx:
                        teacher_h = [_to_cpu_state(x) for x in eval_cur]
                        use_fast_head_kl = _head_fast_spec(mod) is not None
                        if not use_fast_head_kl:
                            teacher_logits = _run_rows(
                                mod, inst, eval_cur, eval_params, eval_seqs, step_idx=step_idx, keep_on_dev=False
                            )
                    else:
                        eval_cur = _run_rows(
                            mod, inst, eval_cur, eval_params, eval_seqs, step_idx=step_idx, keep_on_dev=False
                        )
                        if has_sep_cal:
                            cap_cur = _run_rows(
                                mod, inst, cap_cur, cap_params, cap_seqs, step_idx=step_idx, keep_on_dev=False
                            )
                finally:
                    _release_if_transient_primary(step_idx, mod)
        del eval_cur, cap_cur

        # Helper to propagate a wave of perturbed branch states from start_step..logit_idx -> mean KL.
        # Keeps branch states on GPU when VRAM allows and streams chunked KL directly at logit_idx.
        def _eval_wave_kls(start_step: int, branch_states: list[list[Any]], dev: torch.device) -> list[float]:
            cur = branch_states
            b_params = [[{} for _ in eval_seqs] for _ in cur]
            use_primary = dev == primary_dev
            m_cfg = cfg if use_primary else Config.from_directory(str(ref_dir))
            m_local = model if use_primary else Model.from_config(m_cfg)
            m_steps = m_local.fwd_modules
            m_stc = getattr(m_cfg, "stc", None)
            kls: list[float] = [0.0 for _ in cur]
            with torch.no_grad():
                for si in range(start_step, logit_idx + 1):
                    mod, inst = _unpack_step(m_steps[si])
                    if use_primary:
                        _ensure_loaded_primary(si, mod)
                    else:
                        _load_mod_deferred(mod, dev, m_stc)
                    try:
                        if si == logit_idx:
                            fw_spec = _head_fast_spec(mod) if use_fast_head_kl else None
                            if fw_spec is not None:
                                w_head, pre_sc, sc_val = fw_spec
                                for bi in range(len(cur)):
                                    kls[bi] = _branch_kl_from_hidden(
                                        cur[bi], w_head, w_head, pre_scale=pre_sc, softcap=sc_val, dev=dev
                                    )
                                    cur[bi] = []
                            else:
                                for bi in range(len(cur)):
                                    logits_bi = _run_rows(
                                        mod, inst, cur[bi], b_params[bi], eval_seqs, step_idx=si, keep_on_dev=False
                                    )
                                    kls[bi] = _branch_kl_from_logits(logits_bi, dev=dev)
                                    cur[bi] = []
                                    del logits_bi
                        else:
                            keep_gpu = _gpu_has_headroom(dev)
                            for bi in range(len(cur)):
                                cur[bi] = _run_rows(
                                    mod, inst, cur[bi], b_params[bi], eval_seqs, step_idx=si, keep_on_dev=keep_gpu
                                )
                    finally:
                        if use_primary:
                            _release_if_transient_primary(si, mod)
                        else:
                            mod.unload()
                            if m_stc is not None:
                                m_stc.close()
            return kls

        # Pass 2: per-step H_in capture, 2-pt LDLQ-shaped perturbation, and wave-split KL replay.
        idx_counter = 0
        step_keys = sorted(targets_by_step.keys())
        for step_pos, step_idx in enumerate(step_keys, start=1):
            mod, inst = _unpack_step(steps[step_idx])
            tlist = targets_by_step.pop(step_idx)
            in_eval = eval_inputs_by_step.pop(step_idx)
            in_cap = cap_inputs_by_step.pop(step_idx) if has_sep_cal else in_eval
            p_cap_base = cap_params if has_sep_cal else eval_params
            _ensure_loaded_primary(step_idx, mod)
            branch_meta: list[dict[str, Any]] = []
            branch_states: list[list[Any]] = []
            direct_head_kls: list[float] | None = [] if (step_idx == logit_idx and use_fast_head_kl) else None
            try:
                # Capture H_in on cap_seqs
                uniq_linears = []
                seen_ids: set[int] = set()
                for _, lins, _ in tlist:
                    for lin in lins:
                        if id(lin) not in seen_ids:
                            uniq_linears.append(lin)
                            seen_ids.add(id(lin))
                cap_h_store: dict[str, Any] = {}
                with torch.no_grad():
                    for r in range(len(cap_seqs)):
                        p_r = dict(p_cap_base[r])
                        p_r.setdefault("input_ids", cap_seqs[r])
                        p_r["layer_instance"] = inst
                        p_r["capture"] = cap_h_store
                        x_c = mod.prepare_for_device(_to_cpu_state(in_cap[r]), p_r)
                        _ = mod.forward(x_c, p_r)
                        del x_c

                # Factor H_in -> (L, su) per qmap via exllamav3 finalize_capture_H (matching sc_measure.py)
                quant_args = {"sigma_reg": 0.025}
                factors_by_qmap: dict[str, tuple[Any, Any]] = {}
                for qmap in list(cap_h_store):
                    h_data = cap_h_store.pop(qmap)
                    try:
                        q_fallback, _H, L_mat, su_vec, _H_diag = finalize_capture_H(
                            h_data, quant_args, False
                        )
                        if not q_fallback and L_mat is not None and su_vec is not None:
                            factors_by_qmap[str(qmap)] = (L_mat, su_vec)
                        del _H, _H_diag, h_data
                    except Exception:
                        continue
                factors: dict[int, tuple[Any, Any]] = {}
                for lin in uniq_linears:
                    k_dim = int(lin.inner.weight.shape[0])
                    qmap_val = getattr(lin, "qmap", None)
                    if qmap_val is not None and k_dim % had_k == 0 and str(qmap_val) in factors_by_qmap:
                        L_mat, su_vec = factors_by_qmap[str(qmap_val)]
                        factors[id(lin)] = (
                            L_mat.to(lin.inner.weight.device),
                            su_vec.to(lin.inner.weight.device),
                        )
                del cap_h_store, factors_by_qmap

                # Perturb each target at 2 octaves anchored to its scalar crest RFN
                keep_branch_gpu = (
                    step_idx != logit_idx
                    and len(dev_idxs) < 2
                    and _gpu_has_headroom(primary_dev)
                )
                head_spec = _head_fast_spec(mod) if direct_head_kls is not None else None
                with torch.no_grad():
                    for tkey, lins, qbk in tlist:
                        idx_counter += 1
                        numel = sum(int(lin.inner.weight.numel()) for lin in lins)
                        # Precompute CRN noise tensor + analytical LDLQ-conditioned 3-bpw RFN anchor ONCE per member.
                        member_specs: list[dict[str, Any]] = []
                        anchor_w_sq_sum = 0.0
                        anchor_err_sq_sum = 0.0
                        for mi, lin in enumerate(lins):
                            fid = id(lin)
                            seed = (idx_counter * 1009 + mi * 17) & 0x7FFFFFFF
                            sw = lin.inner.weight.detach().clone()
                            base_anchor = _estimate_scalar_rfn_anchor(
                                sw,
                                su=factors[fid][1] if fid in factors else None,
                                had_k=had_k,
                                base_rfn=hi_val,
                            )
                            if fid in factors:
                                L_mat, su_vec = factors[fid]
                                x_crn, dw_sq, w_sq_m, ldlq_amp = _build_shaped_noise_crn(lin, seed, L_mat, su_vec)
                                m_anchor = min(max(base_anchor * ldlq_amp, 0.04), 0.45)
                                member_specs.append(
                                    {
                                        "lin": lin,
                                        "saved": sw,
                                        "seed": seed,
                                        "shaped": True,
                                        "L": L_mat,
                                        "su": su_vec,
                                        "x_crn": x_crn,
                                        "dw_sq": dw_sq,
                                        "w_sq": w_sq_m,
                                        "anchor_rfn": m_anchor,
                                    }
                                )
                            else:
                                w_sq_m = max(float(sw.float().square().sum().item()), 1e-20)
                                gen_u = torch.Generator(device=sw.device)
                                gen_u.manual_seed(seed)
                                x_u = torch.randn(sw.shape, generator=gen_u, device=sw.device, dtype=torch.float32)
                                dw_sq = max(float(x_u.square().sum().item()), 1e-20)
                                m_anchor = min(max(base_anchor, 0.04), 0.45)
                                member_specs.append(
                                    {
                                        "lin": lin,
                                        "saved": sw,
                                        "seed": seed,
                                        "shaped": False,
                                        "L": None,
                                        "su": None,
                                        "x_crn": x_u,
                                        "dw_sq": dw_sq,
                                        "w_sq": w_sq_m,
                                        "anchor_rfn": m_anchor,
                                    }
                                )
                            anchor_w_sq_sum += w_sq_m
                            anchor_err_sq_sum += w_sq_m * (m_anchor**2)

                        group_anchor_rfn = math.sqrt(anchor_err_sq_sum / max(anchor_w_sq_sum, 1e-20))
                        lo_ratio = lo_val / max(hi_val, 1e-12)
                        t_levels: list[dict[str, Any]] = []
                        try:
                            for lvl_scale in (1.0, lo_ratio):
                                err_sq = 0.0
                                w_sq = 0.0
                                shaped_ok = True
                                for spec in member_specs:
                                    lin = spec["lin"]
                                    sw = spec["saved"]
                                    m_rfn = spec["anchor_rfn"] * lvl_scale
                                    if spec["shaped"]:
                                        r_act, wn = _apply_shaped_noise_crn(
                                            lin,
                                            sw,
                                            m_rfn,
                                            spec["seed"],
                                            spec["L"],
                                            spec["su"],
                                            spec["x_crn"],
                                            spec["dw_sq"],
                                            spec["w_sq"],
                                        )
                                    else:
                                        shaped_ok = False
                                        wn = math.sqrt(spec["w_sq"])
                                        sc_u = m_rfn * math.sqrt(spec["w_sq"] / max(spec["dw_sq"], 1e-20))
                                        lin.inner.weight.copy_((sw.float() + spec["x_crn"] * sc_u).to(sw.dtype))
                                        r_act = float(
                                            (lin.inner.weight.float() - sw.float()).norm().item() / max(wn, 1e-20)
                                        )
                                    err_sq += (r_act * wn) ** 2
                                    w_sq += wn**2

                                if direct_head_kls is not None and head_spec is not None and len(member_specs) == 1:
                                    _w_cur, pre_sc, sc_val = head_spec
                                    kl_direct = _branch_kl_from_hidden(
                                        in_eval,
                                        member_specs[0]["lin"].inner.weight,
                                        member_specs[0]["saved"],
                                        pre_scale=pre_sc,
                                        softcap=sc_val,
                                        dev=primary_dev,
                                    )
                                    direct_head_kls.append(kl_direct)
                                else:
                                    p_eval_rows = [{} for _ in eval_seqs]
                                    out_b = _run_rows(
                                        mod,
                                        inst,
                                        in_eval,
                                        p_eval_rows,
                                        eval_seqs,
                                        step_idx=step_idx,
                                        keep_on_dev=keep_branch_gpu,
                                    )
                                    branch_states.append(out_b)
                                t_levels.append(
                                    {
                                        "rfn": float(group_anchor_rfn * lvl_scale),
                                        "rfn_actual": math.sqrt(err_sq / max(w_sq, 1e-20)),
                                        "draw": 0,
                                        "kld": 0.0,
                                        "shaped": shaped_ok,
                                    }
                                )
                        finally:
                            for spec in member_specs:
                                spec["lin"].inner.weight.copy_(spec["saved"])
                                spec["x_crn"] = None
                                spec["saved"] = None
                            del member_specs

                        entry: dict[str, Any] = {
                            "idx": idx_counter,
                            "key": tkey,
                            "qbits_key": qbk,
                            "numel": numel,
                            "anchor_k": 3.0,
                            "anchor_rfn": float(group_anchor_rfn),
                            "crn_levels": True,
                            "shaped": all(lv["shaped"] for lv in t_levels),
                            "levels": t_levels,
                        }
                        if len(lins) > 1:
                            entry["members"] = [str(lin.key) for lin in lins]
                        results.append(entry)
                        branch_meta.append(entry)
                del factors
            finally:
                _release_if_transient_primary(step_idx, mod)
            del in_eval, in_cap

            # Replay perturbed states (split across up to 2 GPUs when available)
            if step_idx == logit_idx:
                if direct_head_kls is not None and len(direct_head_kls) == len(branch_meta) * 2:
                    for bi, kl_val in enumerate(direct_head_kls):
                        ei = bi // 2
                        li = bi % 2
                        branch_meta[ei]["levels"][li]["kld"] = float(kl_val)
                else:
                    for bi, states in enumerate(branch_states):
                        ei = bi // 2
                        li = bi % 2
                        branch_meta[ei]["levels"][li]["kld"] = _branch_kl_from_logits(states, dev=primary_dev)
            else:
                if len(dev_idxs) >= 2 and len(branch_states) >= 2 and torch.cuda.is_available():
                    mid = len(branch_states) // 2
                    d0 = torch.device(f"cuda:{dev_idxs[0]}")
                    d1 = torch.device(f"cuda:{dev_idxs[1]}")
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        f0 = pool.submit(_eval_wave_kls, step_idx + 1, branch_states[:mid], d0)
                        f1 = pool.submit(_eval_wave_kls, step_idx + 1, branch_states[mid:], d1)
                        kls = f0.result() + f1.result()
                else:
                    kls = _eval_wave_kls(step_idx + 1, branch_states, primary_dev)
                for bi, kl_val in enumerate(kls):
                    ei = bi // 2
                    li = bi % 2
                    branch_meta[ei]["levels"][li]["kld"] = float(kl_val)
            del branch_states
            if step_pos == 1 or step_pos % 5 == 0 or step_pos == len(step_keys):
                import sys as _sys

                print(
                    f"[pack-llama] shaped_sens progress: {step_pos}/{len(step_keys)} steps ({idx_counter} groups)",
                    file=_sys.stderr,
                    flush=True,
                )
    finally:
        for si in sorted(resident_steps):
            with suppress(Exception):
                ev_mod, _ = _unpack_step(steps[si])
                ev_mod.unload()
        resident_steps.clear()
        if cfg_stc is not None:
            with suppress(Exception):
                cfg_stc.close()

    payload: dict[str, Any] = {
        "model": str(ref_dir),
        "rows": len(eval_seqs),
        "length": int(eval_seqs[0].shape[1]) if eval_seqs else 0,
        "draws": 1,
        "mode": "shaped",
        "rfn_hi": hi_val,
        "rfn_lo": lo_val,
        "results": results,
    }
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _is_hf_arch_unsupported_error(exc: Exception) -> bool:
    """Return True when an exception indicates HuggingFace transformers cannot load this architecture."""
    if isinstance(exc, (KeyError, ImportError, ModuleNotFoundError)):
        return True
    msg = str(exc).lower()
    markers = (
        "does not recognize",
        "model type",
        "unrecognized configuration",
        "unrecognized model",
        "autoconfig",
        "automodelforcausallm",
        "trust_remote_code",
        "could not locate decoder layer list",
        "not supported",
        "unknown model",
    )
    return any(m in msg for m in markers)


def _is_exl3_linear_like(mod: Any) -> bool:
    """Duck-type check for exllamav3 Linear (and lightweight CPU test mocks)."""
    if mod is None or hasattr(mod, "vocab_size"):
        return False
    return (
        getattr(mod, "key", None) is not None
        and hasattr(mod, "in_features")
        and hasattr(mod, "out_features")
        and (hasattr(mod, "inner") or hasattr(mod, "weight"))
    )


def _get_exl3_linear_weight(lin: Any) -> Any | None:
    """Extract (in_features, out_features) weight tensor from an exllamav3 Linear or mock."""
    import torch

    w = None
    inner = getattr(lin, "inner", None)
    if inner is not None:
        if hasattr(inner, "get_weight_tensor"):
            w = inner.get_weight_tensor()
        elif torch.is_tensor(getattr(inner, "weight", None)):
            w = inner.weight
    if w is None and torch.is_tensor(getattr(lin, "weight", None)):
        w = lin.weight
    if not torch.is_tensor(w) or w.ndim != 2:
        return None
    in_f = int(lin.in_features)
    out_f = int(lin.out_features)
    if w.shape == (in_f, out_f):
        return w
    if w.shape == (out_f, in_f):
        return w.T
    return w


def _match_vector_len(vec: Any, target_len: int) -> Any:
    """Resize a 1D sensitivity vector to target_len by slicing or padding with its positive median."""
    import torch

    v = vec.detach().to(dtype=torch.float32).reshape(-1)
    n = int(v.numel())
    if n == target_len:
        return v
    if n > target_len:
        return v[:target_len]
    finite_pos = v[torch.isfinite(v) & (v > 0.0)]
    fill = float(torch.median(finite_pos).item()) if finite_pos.numel() > 0 else 1.0
    pad = torch.full((target_len - n,), fill, dtype=torch.float32, device=v.device)
    return torch.cat((v, pad), dim=0)


def _pullback_linear_diag(w: Any, g_out: Any, *, chunk_cols: int = 8192) -> Any:
    """Compute exact diagonal pullback g_in[i] = sum_j W[i, j]^2 * g_out[j] in column chunks."""
    import torch

    in_f, out_f = int(w.shape[0]), int(w.shape[1])
    g_use = _match_vector_len(g_out, out_f).to(device=w.device, dtype=torch.float32)
    g_in = torch.zeros((in_f,), dtype=torch.float32, device=w.device)
    for c0 in range(0, out_f, chunk_cols):
        c1 = min(c0 + chunk_cols, out_f)
        wc = w[:, c0:c1].float()
        g_in += (wc * wc) @ g_use[c0:c1]
        del wc
    return g_in


def _sanitize_hout_diag(diag: Any, out_features: int) -> Any:
    """Return strictly positive, finite, bounded FP32 CPU hout_diag of exact length out_features."""
    import torch

    d = _match_vector_len(diag, int(out_features)).detach().to(device="cpu", dtype=torch.float32)
    valid = torch.isfinite(d) & (d > 0.0)
    if bool(valid.any().item()):
        med = float(torch.median(d[valid]).item())
        if not math.isfinite(med) or med <= 0.0:
            med = max(float(d[valid].mean().item()), 1e-12)
        d = torch.where(valid, d, torch.full_like(d, med))
    else:
        med = 1.0
        d = torch.ones((int(out_features),), dtype=torch.float32)
    lo = max(med * 1e-3, 1e-12)
    hi = max(med * 1e3, lo * 10.0)
    return d.clamp(min=lo, max=hi).contiguous()


def _act_and_deriv_sq(u: Any, act_fn: str, act_limit: float | None = None) -> tuple[Any, Any]:
    """Return (phi(u)^2, phi'(u)^2) for common MLP/MoE activation functions."""
    import torch
    import torch.nn.functional as F

    fn = str(act_fn or "silu").lower()
    if fn in ("silu", "swiglu", "swiglu_oai", "swiglu_softcap"):
        sig = torch.sigmoid(u)
        val = u * sig
        deriv = sig * (1.0 + u * (1.0 - sig))
        return val * val, deriv * deriv
    if fn == "gelu":
        val = F.gelu(u)
        cdf = 0.5 * (1.0 + torch.erf(u * (1.0 / math.sqrt(2.0))))
        pdf = torch.exp(-0.5 * u * u) * (1.0 / math.sqrt(2.0 * math.pi))
        deriv = cdf + u * pdf
        return val * val, deriv * deriv
    if fn == "relu2":
        r = F.relu(u)
        val = r * r
        deriv = 2.0 * r
        return val * val, deriv * deriv
    if fn == "clamped_relu2":
        r = F.relu(u)
        r2 = r * r
        lim = float(act_limit) if (act_limit is not None and float(act_limit) > 0.0) else 16.0
        t = torch.tanh(r2 / lim)
        val = lim * t
        deriv = (1.0 - t * t) * (2.0 * r)
        return val * val, deriv * deriv
    r = F.relu(u)
    deriv = (u > 0.0).to(u.dtype)
    return r * r, deriv * deriv


def _collapse_state_2d(states: Sequence[Any] | None, *, max_tokens: int = 2048) -> Any | None:
    """Collapse a list of CPU hidden-state tensors (3D or 4D WideResidual) to 2D [T, D]."""
    import torch

    if not states:
        return None
    parts: list[Any] = []
    tot = 0
    for st in states:
        if not torch.is_tensor(st) or not st.is_floating_point() or st.ndim < 2:
            continue
        t = st.detach()
        if t.ndim == 4:
            # WideResidual stream layout: (bsz, seq, hc_mult, hidden) -> mean over streams
            t = t.float().mean(dim=-2)
        t2 = t.reshape(-1, t.shape[-1])
        rem = max_tokens - tot
        if rem <= 0:
            break
        if int(t2.shape[0]) > rem:
            t2 = t2[:rem]
        parts.append(t2.to(dtype=torch.float32, device="cpu"))
        tot += int(t2.shape[0])
    if not parts:
        return None
    return torch.cat(parts, dim=0)


def _norm_weight_vec(norm_mod: Any, dev: Any) -> Any | None:
    """Extract effective per-channel scale weight from an exllamav3 RMSNorm/LayerNorm."""
    import torch

    if norm_mod is None:
        return None
    w = getattr(norm_mod, "weight", None)
    if not torch.is_tensor(w):
        return None
    wf = w.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    cb = float(getattr(norm_mod, "constant_bias", 0.0) or 0.0)
    if cb != 0.0:
        wf = wf + cb
    return wf


def _apply_norm_2d(norm_mod: Any, x_2d: Any) -> tuple[Any, Any | None]:
    """Apply RMSNorm/LayerNorm to 2D [T, D] activations and return (x_norm, diag_jacobian_sq)."""
    import torch

    if norm_mod is None or x_2d is None:
        return x_2d, None
    xf = x_2d.float()
    eps = float(getattr(norm_mod, "rms_norm_eps", getattr(norm_mod, "eps", 1e-6)) or 1e-6)
    inv_rms_sq = 1.0 / (xf.square().mean(dim=-1, keepdim=True) + eps)
    x_hat = xf * inv_rms_sq.sqrt()
    wf = _norm_weight_vec(norm_mod, xf.device)
    mean_inv_rms_sq = float(inv_rms_sq.mean().item())
    if wf is not None and wf.numel() == xf.shape[-1]:
        return x_hat * wf.unsqueeze(0), (wf * wf) * mean_inv_rms_sq
    return x_hat, torch.full((xf.shape[-1],), mean_inv_rms_sq, dtype=torch.float32, device=xf.device)


def _compute_exact_logit_fisher_diag(
    head_mod: Any,
    in_states: Sequence[Any],
    dev: Any,
    *,
    chunk_tok: int = 64,
    chunk_vocab: int = 8192,
) -> tuple[Any, Any]:
    """Compute exact analytical logit-KL Fisher diagonal wrt final residual h_L and logits z.

    Uses chunked vocab GEMMs so large vocabularies (e.g. 262,144) stay under ~300 MB transient VRAM:
      F_h[j] = E_t[ sum_v p_{t,v} (s'_v W[j, v])^2 - (sum_v p_{t,v} s'_v W[j, v])^2 ]
    """
    import torch
    import torch.nn.functional as F

    w_head = _get_exl3_linear_weight(head_mod)
    if w_head is None:
        raise RuntimeError(f"lm_head module {getattr(head_mod, 'key', '?')} has no readable weight")
    w_head = w_head.to(device=dev)
    d_in, vocab = int(w_head.shape[0]), int(w_head.shape[1])
    pre_scale = float(getattr(head_mod, "pre_scale", 1.0) or 1.0)
    post_scale = float(getattr(head_mod, "post_scale", 1.0) or 1.0)
    softcap = float(getattr(head_mod, "softcap", 0.0) or 0.0)
    bias = getattr(getattr(head_mod, "inner", None), "bias", getattr(head_mod, "bias", None))
    bias_f = bias.detach().to(device=dev, dtype=torch.float32).reshape(1, -1) if torch.is_tensor(bias) else None

    g_h = torch.zeros((d_in,), dtype=torch.float32, device=dev)
    g_z = torch.zeros((vocab,), dtype=torch.float32, device=dev)
    tot_tok = 0

    for st in in_states:
        if not torch.is_tensor(st) or st.ndim < 2:
            continue
        h2 = st.detach()
        if h2.ndim == 4:
            h2 = h2.float().mean(dim=-2)
        h2 = h2.reshape(-1, h2.shape[-1])
        n_tok = int(h2.shape[0])
        for t0 in range(0, n_tok, chunk_tok):
            t1 = min(t0 + chunk_tok, n_tok)
            hc = h2[t0:t1].to(device=dev, dtype=w_head.dtype)
            if int(hc.shape[-1]) < d_in:
                hc = F.pad(hc, (0, d_in - int(hc.shape[-1])))
            elif int(hc.shape[-1]) > d_in:
                hc = hc[:, :d_in]
            zc = (hc @ w_head).float()
            if bias_f is not None and bias_f.shape[-1] == vocab:
                zc = zc + bias_f
            if pre_scale != 1.0:
                zc = zc * pre_scale
            if softcap != 0.0:
                t_sc = torch.tanh(zc / softcap)
                zc = softcap * t_sc
                s_prime = (pre_scale * post_scale) * (1.0 - t_sc * t_sc)
                del t_sc
            else:
                s_prime = None
            if post_scale != 1.0:
                zc = zc * post_scale

            pc = F.softmax(zc, dim=-1)
            g_z += (pc * (1.0 - pc)).sum(dim=0)

            tc = int(pc.shape[0])
            mu_c = torch.zeros((tc, d_in), dtype=torch.float32, device=dev)
            m2_c = torch.zeros((tc, d_in), dtype=torch.float32, device=dev)
            scale_eff = pre_scale * post_scale

            for v0 in range(0, vocab, chunk_vocab):
                v1 = min(v0 + chunk_vocab, vocab)
                wv = w_head[:, v0:v1].float()
                pv = pc[:, v0:v1]
                if s_prime is not None:
                    sp = s_prime[:, v0:v1]
                    w1 = pv * sp
                    w2 = w1 * sp
                else:
                    w1 = pv * scale_eff
                    w2 = pv * (scale_eff * scale_eff)
                mu_c += w1 @ wv.T
                m2_c += w2 @ (wv * wv).T
                del wv, pv, w1, w2

            fh_c = (m2_c - mu_c * mu_c).clamp(min=0.0)
            g_h += fh_c.sum(dim=0)
            tot_tok += tc
            del hc, zc, pc, mu_c, m2_c, fh_c, s_prime

    denom = float(max(tot_tok, 1))
    return (g_h / denom).detach(), (g_z / denom).detach()


def measure_hout_diag_exl3_native(
    ref_dir: Path | str,
    input_batches: Sequence[Any],
    *,
    hout_dir: Path | str | None = None,
    allowed_bits: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    exclude_substrings: tuple[str, ...] = (
        "lm_head",
        "embed_tokens",
        "vision_tower",
        "visual",
        "multi_modal_projector",
    ),
    device: str | Any | None = None,
    model_factory: Any | None = None,
) -> list[TensorGroupSens]:
    """Compute per-output-channel hout_diag using only exllamav3 + PyTorch (zero transformers dependency).

    Streams 1 module at a time (<12 GB VRAM), computes the exact analytical logit-KL Fisher
    diagonal wrt the final residual in vocab chunks, and pulls per-channel Fisher sensitivities
    backward through every Attention, GatedDeltaNet, Mamba2, dense MLP, and MoE BlockSparseMLP
    (including MXFP4 packed weights and cold-expert median imputation). Writes `<key>.safetensors`
    containing `"hout_diag"` into `hout_dir` for `exllamav3 --out_scales yaqa`.
    """
    import torch
    from safetensors.torch import save_file

    if not input_batches:
        raise ValueError("input_batches must be non-empty")

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    eval_seqs: list[Any] = []
    for b in input_batches:
        t = (b if torch.is_tensor(b) else torch.as_tensor(b, dtype=torch.long)).detach().to(
            dtype=torch.long, device="cpu"
        )
        eval_seqs.append(t if t.ndim == 2 else t.unsqueeze(0))

    if model_factory is not None:
        built = model_factory(ref_dir)
        if isinstance(built, tuple) and len(built) == 2:
            cfg, model = built
        else:
            cfg, model = None, built
    else:
        from exllamav3 import Config, Model  # type: ignore[import-not-found]

        cfg = Config.from_directory(str(ref_dir))
        model = Model.from_config(cfg)

    steps = list(getattr(model, "fwd_modules", None) or getattr(model, "modules", []))
    if not steps:
        raise RuntimeError("exllamav3 model has no forward modules")
    logit_idx = int(getattr(model, "logit_layer_idx", len(steps) - 1))
    if logit_idx < 0 or logit_idx >= len(steps):
        logit_idx = len(steps) - 1

    def _unpack_step(step: Any) -> tuple[Any, Any]:
        if isinstance(step, tuple):
            return step[0], step[1]
        return getattr(step, "module", step), step

    def _close_stc() -> None:
        if cfg is not None and hasattr(cfg, "stc") and cfg.stc is not None:
            cfg.stc.close()

    def _clone_state(st: Any) -> Any:
        return st.detach().to("cpu").clone() if torch.is_tensor(st) else _move_tensor_tree(st, "cpu", clone=True)

    def _is_excluded(key: str) -> bool:
        return any(sub in key for sub in exclude_substrings)

    def _walk_linears(root: Any) -> list[Any]:
        out: list[Any] = []
        seen: set[int] = set()

        def _rec(m: Any) -> None:
            if m is None or id(m) in seen:
                return
            seen.add(id(m))
            if _is_exl3_linear_like(m):
                out.append(m)
            for ch in getattr(m, "modules", ()) or ():
                _rec(ch)
            for attr in (
                "attn",
                "mlp",
                "shared_experts",
                "qsa_indexer",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "g_proj",
                "z_proj",
                "f_proj",
                "qkv_proj",
                "qkvz_proj",
                "in_proj",
                "latent_in",
                "latent_out",
            ):
                sub = getattr(m, attr, None)
                if sub is not None and id(sub) not in seen:
                    _rec(sub)
            for list_attr in ("gates", "ups", "downs"):
                lst = getattr(m, list_attr, None)
                if isinstance(lst, (list, tuple)):
                    for item in lst:
                        if item is not None and id(item) not in seen:
                            _rec(item)

        _rec(root)
        return out

    # Pass 1: clean layer-streamed forward saving lightweight CPU inputs per step and exact logit Fisher at logit_idx.
    eval_params = [{} for _ in eval_seqs]
    cur: list[Any] = [s for s in eval_seqs]
    inputs_by_step: dict[int, list[Any]] = {}
    g_h_norm: Any | None = None
    g_lm_head: Any | None = None

    cfg_stc = getattr(cfg, "stc", None)
    with torch.no_grad():
        for step_idx in range(logit_idx + 1):
            mod, inst = _unpack_step(steps[step_idx])
            if step_idx > 0:
                inputs_by_step[step_idx] = [_clone_state(x) for x in cur]
            _load_mod_deferred(mod, dev, cfg_stc)
            try:
                if step_idx == logit_idx:
                    g_h_norm, g_lm_head = _compute_exact_logit_fisher_diag(mod, cur, dev)
                else:
                    nxt: list[Any] = []
                    for r in range(len(cur)):
                        p_r = eval_params[r]
                        p_r.setdefault("input_ids", eval_seqs[r])
                        p_r["layer_instance"] = inst
                        if dev.type == "cuda":
                            p_r.setdefault("attn_mode", "flash_attn_nc")
                        x_in = mod.prepare_for_device(_clone_state(cur[r]), p_r) if hasattr(mod, "prepare_for_device") else _clone_state(cur[r]).to(dev)
                        y_out = mod.forward(x_in, p_r)
                        nxt.append(_clone_state(y_out))
                        del x_in
                    cur = nxt
            finally:
                mod.unload()
                _close_stc()
    del cur

    if g_h_norm is None:
        raise RuntimeError("failed to compute analytical logit Fisher diagonal")

    hout_root = Path(hout_dir) if hout_dir is not None else None
    if hout_root is not None:
        hout_root.mkdir(parents=True, exist_ok=True)

    raw_sens: dict[str, float] = {}
    linear_shapes: dict[str, tuple[int, int]] = {}
    recorded_keys: set[str] = set()

    def _record_linear(
        lin: Any,
        diag: Any,
        *,
        x_energy: float = 1.0,
        shared_src_path: Path | None = None,
        clean_override: Any | None = None,
    ) -> Path | None:
        import os

        key = str(getattr(lin, "key", ""))
        if not key or key in recorded_keys or _is_excluded(key):
            return None
        if getattr(lin, "qmap", None) is None and not key.endswith("lm_head"):
            return None
        out_f = int(lin.out_features)
        in_f = int(lin.in_features)
        clean = clean_override if clean_override is not None else _sanitize_hout_diag(diag, out_f)
        dst_path: Path | None = None
        if hout_root is not None:
            dst_path = hout_root / f"{key}.safetensors"
            if shared_src_path is not None and shared_src_path.is_file():
                if dst_path.exists() or dst_path.is_symlink():
                    dst_path.unlink()
                try:
                    os.link(shared_src_path, dst_path)
                except OSError:
                    save_file({"hout_diag": clean}, str(dst_path))
            else:
                save_file({"hout_diag": clean}, str(dst_path))
        raw_sens[key] = max(float(clean.sum().item()) * max(float(x_energy), 1e-12), 1e-18)
        linear_shapes[key] = (in_f, out_f)
        recorded_keys.add(key)
        return dst_path

    # Optionally record lm_head if caller did not exclude it.
    head_mod, _ = _unpack_step(steps[logit_idx])
    if g_lm_head is not None and _is_exl3_linear_like(head_mod):
        _record_linear(head_mod, g_lm_head)

    def _process_dense_mlp(mlp: Any, g_out_res: Any, x_mlp_2d: Any | None) -> Any:
        gates = list(getattr(mlp, "gates", None) or ())
        ups = list(getattr(mlp, "ups", None) or ())
        downs = list(getattr(mlp, "downs", None) or ())
        act_fn = str(getattr(mlp, "activation_fn", "silu"))
        act_limit = getattr(mlp, "act_limit", None)
        g_in_total = torch.zeros_like(g_out_res)
        x_e = float(x_mlp_2d.square().mean().item()) if x_mlp_2d is not None and x_mlp_2d.numel() > 0 else 1.0

        n_slices = max(len(downs), len(ups), len(gates))
        for si in range(n_slices):
            down = downs[si] if si < len(downs) else None
            up = ups[si] if si < len(ups) else None
            gate = gates[si] if si < len(gates) else None

            g_act = None
            if down is not None:
                _record_linear(down, g_out_res, x_energy=x_e)
                w_d = _get_exl3_linear_weight(down)
                if w_d is not None:
                    g_act = _pullback_linear_diag(w_d.to(dev), g_out_res)
                    del w_d
            if g_act is None:
                dim_act = int(up.out_features) if up is not None else (int(gate.out_features) if gate is not None else int(g_out_res.numel()))
                g_act = torch.full((dim_act,), float(g_out_res.mean().item()), dtype=torch.float32, device=dev)

            mult_up = None
            mult_gate = None
            if x_mlp_2d is not None and x_mlp_2d.numel() > 0 and up is not None:
                w_u = _get_exl3_linear_weight(up)
                if w_u is not None and int(w_u.shape[0]) == int(x_mlp_2d.shape[-1]):
                    u_up = x_mlp_2d @ w_u.to(dev).float()
                    if gate is not None:
                        w_g = _get_exl3_linear_weight(gate)
                        if w_g is not None and int(w_g.shape[0]) == int(x_mlp_2d.shape[-1]):
                            u_gate = x_mlp_2d @ w_g.to(dev).float()
                            val_sq, deriv_sq = _act_and_deriv_sq(u_gate, act_fn, act_limit)
                            mult_up = val_sq.mean(dim=0)
                            mult_gate = (deriv_sq * u_up.square()).mean(dim=0)
                            del u_gate, val_sq, deriv_sq, w_g
                    else:
                        _, deriv_sq = _act_and_deriv_sq(u_up, act_fn, act_limit)
                        mult_up = deriv_sq.mean(dim=0)
                        del deriv_sq
                    del u_up, w_u

            def _floor_mult(m: Any | None, target_n: int) -> Any:
                if m is None:
                    return torch.ones((target_n,), dtype=torch.float32, device=dev)
                mf = _match_vector_len(m, target_n).to(dev)
                pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                return mf.clamp(min=max(med * 0.05, 1e-6))

            if up is not None:
                g_up = _match_vector_len(g_act, int(up.out_features)).to(dev) * _floor_mult(mult_up, int(up.out_features))
                _record_linear(up, g_up, x_energy=x_e)
                w_u = _get_exl3_linear_weight(up)
                if w_u is not None and int(w_u.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_u.to(dev), g_up)
                    del w_u
            if gate is not None:
                g_gate = _match_vector_len(g_act, int(gate.out_features)).to(dev) * _floor_mult(mult_gate, int(gate.out_features))
                _record_linear(gate, g_gate, x_energy=x_e)
                w_g = _get_exl3_linear_weight(gate)
                if w_g is not None and int(w_g.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_g.to(dev), g_gate)
                    del w_g

        return g_in_total

    def _process_moe_mlp(mlp: Any, g_out_res: Any, x_mlp_2d: Any | None, x_alt_2d: Any | None) -> Any:
        g_in_total = torch.zeros_like(g_out_res)

        # Shared experts (if present) output directly to residual.
        shared = getattr(mlp, "shared_experts", None)
        if shared is not None:
            g_in_total += _process_dense_mlp(shared, g_out_res, x_mlp_2d)

        x_moe = x_alt_2d if x_alt_2d is not None else x_mlp_2d
        x_e = float(x_moe.square().mean().item()) if x_moe is not None and x_moe.numel() > 0 else 1.0

        # Latent output projection (e.g. NemoChonk routed_expert_up_proj: [latent, hidden]).
        latent_out = getattr(mlp, "latent_out", None)
        if latent_out is not None and _is_exl3_linear_like(latent_out):
            _record_linear(latent_out, g_out_res, x_energy=x_e)
            w_lo = _get_exl3_linear_weight(latent_out)
            g_exp_out = _pullback_linear_diag(w_lo.to(dev), g_out_res) if w_lo is not None else g_out_res
            del w_lo
        else:
            g_exp_out = g_out_res

        # Optional latent input projection + norm for expert activation statistics.
        latent_in = getattr(mlp, "latent_in", None)
        lat_norm = getattr(mlp, "routed_latent_norm", None)
        x_exp_in = x_moe
        if x_moe is not None and latent_in is not None and _is_exl3_linear_like(latent_in):
            w_li = _get_exl3_linear_weight(latent_in)
            if w_li is not None and int(w_li.shape[0]) == int(x_moe.shape[-1]):
                x_exp_in = x_moe @ w_li.to(dev).float()
                x_exp_in, _ = _apply_norm_2d(lat_norm, x_exp_in)
                del w_li

        gates = list(getattr(mlp, "gates", None) or ())
        ups = list(getattr(mlp, "ups", None) or ())
        downs = list(getattr(mlp, "downs", None) or ())
        num_exp = max(len(downs), len(ups), len(gates))
        if num_exp == 0:
            return g_in_total

        act_fn = str(getattr(mlp, "activation_fn", "silu"))
        act_limit = getattr(mlp, "act_limit", None)
        has_gates = len(gates) == num_exp and all(g is not None for g in gates)

        # Route calibration tokens to identify active experts (cold experts get active median imputation).
        tokens_by_exp: dict[int, Any] = {}
        router = getattr(mlp, "gate", None)
        if x_moe is not None and x_moe.numel() > 0 and router is not None:
            w_r = _get_exl3_linear_weight(router)
            if w_r is not None and int(w_r.shape[0]) == int(x_moe.shape[-1]) and int(w_r.shape[1]) >= num_exp:
                r_logits = x_moe @ w_r[:, :num_exp].to(dev).float()
                k_top = max(1, min(int(getattr(mlp, "num_experts_per_tok", 1) or 1), num_exp))
                topk_idx = torch.topk(r_logits, k=k_top, dim=-1).indices
                for e_id in range(num_exp):
                    tok_mask = (topk_idx == e_id).any(dim=-1)
                    if bool(tok_mask.any().item()):
                        tokens_by_exp[e_id] = torch.nonzero(tok_mask, as_tuple=False).squeeze(-1)
                del r_logits, topk_idx, w_r

        active_mult_up: dict[int, Any] = {}
        active_mult_gate: dict[int, Any] = {}
        if x_exp_in is not None and x_exp_in.numel() > 0 and tokens_by_exp:
            for e_id, t_idxs in tokens_by_exp.items():
                up_e = ups[e_id] if e_id < len(ups) else None
                if up_e is None:
                    continue
                w_ue = _get_exl3_linear_weight(up_e)
                if w_ue is None or int(w_ue.shape[0]) != int(x_exp_in.shape[-1]):
                    continue
                xe = x_exp_in.index_select(0, t_idxs)
                u_up = xe @ w_ue.to(dev).float()
                del w_ue
                if has_gates:
                    w_ge = _get_exl3_linear_weight(gates[e_id])
                    if w_ge is not None and int(w_ge.shape[0]) == int(xe.shape[-1]):
                        u_gate = xe @ w_ge.to(dev).float()
                        val_sq, deriv_sq = _act_and_deriv_sq(u_gate, act_fn, act_limit)
                        active_mult_up[e_id] = val_sq.mean(dim=0).detach().cpu()
                        active_mult_gate[e_id] = (deriv_sq * u_up.square()).mean(dim=0).detach().cpu()
                        del u_gate, val_sq, deriv_sq, w_ge
                else:
                    _, deriv_sq = _act_and_deriv_sq(u_up, act_fn, act_limit)
                    active_mult_up[e_id] = deriv_sq.mean(dim=0).detach().cpu()
                    del deriv_sq
                del u_up, xe

        med_mult_up = (
            torch.stack(list(active_mult_up.values()), dim=0).median(dim=0).values.to(dev)
            if active_mult_up
            else None
        )
        med_mult_gate = (
            torch.stack(list(active_mult_gate.values()), dim=0).median(dim=0).values.to(dev)
            if active_mult_gate
            else None
        )

        exp_in_dim = int(ups[0].in_features) if ups and ups[0] is not None else int(g_out_res.numel())
        g_exp_in_acc = torch.zeros((exp_in_dim,), dtype=torch.float32, device=dev)
        shared_down_cache: dict[int, tuple[Any, Path | None]] = {}

        for e_id in range(num_exp):
            down_e = downs[e_id] if e_id < len(downs) else None
            up_e = ups[e_id] if e_id < len(ups) else None
            gate_e = gates[e_id] if has_gates else None

            g_interm = None
            if down_e is not None:
                d_out = int(down_e.out_features)
                cached_down = shared_down_cache.get(d_out)
                if cached_down is None:
                    clean_down = _sanitize_hout_diag(g_exp_out, d_out)
                    master_path = _record_linear(
                        down_e, g_exp_out, x_energy=x_e, clean_override=clean_down
                    )
                    shared_down_cache[d_out] = (clean_down, master_path)
                else:
                    clean_down, master_path = cached_down
                    _record_linear(
                        down_e,
                        g_exp_out,
                        x_energy=x_e,
                        shared_src_path=master_path,
                        clean_override=clean_down,
                    )
                w_de = _get_exl3_linear_weight(down_e)
                if w_de is not None:
                    g_interm = _pullback_linear_diag(w_de.to(dev), g_exp_out)
                    del w_de
            if g_interm is None and up_e is not None:
                g_interm = torch.full(
                    (int(up_e.out_features),),
                    float(g_exp_out.mean().item()),
                    dtype=torch.float32,
                    device=dev,
                )

            if up_e is not None and g_interm is not None:
                m_u = active_mult_up[e_id].to(dev) if e_id in active_mult_up else med_mult_up
                if m_u is not None:
                    mf = _match_vector_len(m_u, int(up_e.out_features)).to(dev)
                    pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                    g_up_e = _match_vector_len(g_interm, int(up_e.out_features)).to(dev) * mf.clamp(min=max(med * 0.05, 1e-6))
                else:
                    g_up_e = _match_vector_len(g_interm, int(up_e.out_features)).to(dev)
                _record_linear(up_e, g_up_e, x_energy=x_e)
                w_ue = _get_exl3_linear_weight(up_e)
                if w_ue is not None and int(w_ue.shape[0]) == exp_in_dim:
                    g_exp_in_acc += _pullback_linear_diag(w_ue.to(dev), g_up_e)
                    del w_ue

            if gate_e is not None and g_interm is not None:
                m_g = active_mult_gate[e_id].to(dev) if e_id in active_mult_gate else med_mult_gate
                if m_g is not None:
                    mf = _match_vector_len(m_g, int(gate_e.out_features)).to(dev)
                    pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                    g_gate_e = _match_vector_len(g_interm, int(gate_e.out_features)).to(dev) * mf.clamp(min=max(med * 0.05, 1e-6))
                else:
                    g_gate_e = _match_vector_len(g_interm, int(gate_e.out_features)).to(dev)
                _record_linear(gate_e, g_gate_e, x_energy=x_e)
                w_ge = _get_exl3_linear_weight(gate_e)
                if w_ge is not None and int(w_ge.shape[0]) == exp_in_dim:
                    g_exp_in_acc += _pullback_linear_diag(w_ge.to(dev), g_gate_e)
                    del w_ge

        g_exp_in_mean = g_exp_in_acc / float(max(num_exp, 1))
        if latent_in is not None and _is_exl3_linear_like(latent_in):
            w_ln = _norm_weight_vec(lat_norm, dev)
            g_lat_in = g_exp_in_mean * (w_ln * w_ln) if (w_ln is not None and w_ln.numel() == g_exp_in_mean.numel()) else g_exp_in_mean
            _record_linear(latent_in, g_lat_in, x_energy=x_e)
            w_li = _get_exl3_linear_weight(latent_in)
            if w_li is not None and int(w_li.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_li.to(dev), g_lat_in)
                del w_li
        elif exp_in_dim == int(g_in_total.numel()):
            g_in_total += g_exp_in_mean

        return g_in_total

    def _process_attn_or_mixer(attn: Any, g_out_res: Any, x_attn_2d: Any | None) -> Any:
        g_in_total = torch.zeros_like(g_out_res)
        x_e = float(x_attn_2d.square().mean().item()) if x_attn_2d is not None and x_attn_2d.numel() > 0 else 1.0

        o_proj = getattr(attn, "o_proj", None)
        g_inner = None
        if o_proj is not None and _is_exl3_linear_like(o_proj):
            _record_linear(o_proj, g_out_res, x_energy=x_e)
            w_o = _get_exl3_linear_weight(o_proj)
            if w_o is not None:
                g_inner = _pullback_linear_diag(w_o.to(dev), g_out_res)
                del w_o

        # Mamba2-style in_proj + o_proj mixer
        in_proj = getattr(attn, "in_proj", None)
        if in_proj is not None and _is_exl3_linear_like(in_proj) and g_inner is not None:
            out_f = int(in_proj.out_features)
            d_in_m = int(g_inner.numel())
            if out_f >= 2 * d_in_m:
                mean_g = float(g_inner.mean().item())
                tail = torch.full((out_f - 2 * d_in_m,), mean_g, dtype=torch.float32, device=dev)
                g_inproj = torch.cat((g_inner, g_inner, tail), dim=0)
            else:
                g_inproj = _match_vector_len(g_inner, out_f).to(dev)
            _record_linear(in_proj, g_inproj, x_energy=x_e)
            w_ip = _get_exl3_linear_weight(in_proj)
            if w_ip is not None and int(w_ip.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_ip.to(dev), g_inproj)
                del w_ip
            return g_in_total

        q_proj = getattr(attn, "q_proj", None)
        k_proj = getattr(attn, "k_proj", None)
        v_proj = getattr(attn, "v_proj", None)
        z_proj = getattr(attn, "z_proj", None)
        g_proj = getattr(attn, "g_proj", None)
        qkv_proj = getattr(attn, "qkv_proj", None)
        qkvz_proj = getattr(attn, "qkvz_proj", None)

        if g_inner is None:
            g_inner = g_out_res

        # Output gate (z_proj in GatedDeltaNet or g_proj in Attention/GDN).
        for gate_lin in (z_proj, g_proj):
            if gate_lin is not None and _is_exl3_linear_like(gate_lin):
                g_z_lin = _match_vector_len(g_inner, int(gate_lin.out_features)).to(dev)
                _record_linear(gate_lin, g_z_lin, x_energy=x_e)
                w_z = _get_exl3_linear_weight(gate_lin)
                if w_z is not None and int(w_z.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_z.to(dev), g_z_lin)
                    del w_z

        # Determine head geometry for V / Q / K projection pullbacks.
        num_q_heads = int(getattr(attn, "num_q_heads", getattr(attn, "num_v_heads", 0)) or 0)
        num_kv_heads = int(getattr(attn, "num_kv_heads", getattr(attn, "num_k_heads", num_q_heads)) or 0)
        head_dim = int(getattr(attn, "head_dim", getattr(attn, "v_head_dim", 0)) or 0)
        k_head_dim = int(getattr(attn, "k_head_dim", head_dim) or head_dim)
        if num_q_heads <= 0 or head_dim <= 0 or num_q_heads * head_dim != int(g_inner.numel()):
            num_q_heads = 1
            head_dim = int(g_inner.numel())
            num_kv_heads = 1
            k_head_dim = head_dim

        # V projection: exact GQA-grouped sum (or tiled for GDP num_householder > 1).
        g_v_vec = None
        if v_proj is not None and _is_exl3_linear_like(v_proj):
            v_out = int(v_proj.out_features)
            if v_out == int(g_inner.numel()):
                g_v_vec = g_inner
            elif num_kv_heads > 0 and num_q_heads % num_kv_heads == 0 and num_kv_heads * head_dim == v_out:
                gqa = num_q_heads // num_kv_heads
                g_v_vec = g_inner.view(num_kv_heads, gqa, head_dim).sum(dim=1).reshape(v_out)
            elif v_out % int(g_inner.numel()) == 0:
                mult = v_out // int(g_inner.numel())
                g_v_vec = g_inner.view(num_q_heads, 1, head_dim).expand(num_q_heads, mult, head_dim).reshape(v_out)
            else:
                g_v_vec = _match_vector_len(g_inner, v_out).to(dev)
            _record_linear(v_proj, g_v_vec, x_energy=x_e)
            w_v = _get_exl3_linear_weight(v_proj)
            if w_v is not None and int(w_v.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_v.to(dev), g_v_vec)
                del w_v

        head_sens = g_inner.view(num_q_heads, head_dim).mean(dim=1)  # [num_q_heads]

        def _col_energy(lin: Any) -> Any | None:
            w = _get_exl3_linear_weight(lin)
            if w is None:
                return None
            if x_attn_2d is not None and x_attn_2d.numel() > 0 and int(w.shape[0]) == int(x_attn_2d.shape[-1]):
                y = x_attn_2d @ w.to(dev).float()
                e = y.square().mean(dim=0)
                del y
            else:
                e = w.to(dev).float().square().mean(dim=0)
            del w
            med = float(torch.median(e[e > 0]).item()) if bool((e > 0).any().item()) else 1.0
            return e.clamp(min=max(med * 0.05, 1e-6))

        # Q and K projections: per-head Fisher sensitivity weighted by partner channel energy.
        q_e = _col_energy(q_proj) if (q_proj is not None and _is_exl3_linear_like(q_proj)) else None
        k_e = _col_energy(k_proj) if (k_proj is not None and _is_exl3_linear_like(k_proj)) else None

        if q_proj is not None and _is_exl3_linear_like(q_proj):
            q_out = int(q_proj.out_features)
            if q_out % num_q_heads == 0:
                q_hd = q_out // num_q_heads
                g_q = head_sens.unsqueeze(1).expand(num_q_heads, q_hd).reshape(q_out)
                if k_e is not None and num_kv_heads > 0 and num_q_heads % num_kv_heads == 0 and int(k_e.numel()) == num_kv_heads * q_hd:
                    gqa = num_q_heads // num_kv_heads
                    k_exp = k_e.view(num_kv_heads, 1, q_hd).expand(num_kv_heads, gqa, q_hd).reshape(q_out)
                    g_q = g_q * k_exp
            else:
                g_q = torch.full((q_out,), float(head_sens.mean().item()), dtype=torch.float32, device=dev)
            _record_linear(q_proj, g_q, x_energy=x_e)
            w_q = _get_exl3_linear_weight(q_proj)
            if w_q is not None and int(w_q.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_q.to(dev), g_q)
                del w_q

        if k_proj is not None and _is_exl3_linear_like(k_proj):
            k_out = int(k_proj.out_features)
            if num_kv_heads > 0 and num_q_heads % num_kv_heads == 0:
                kv_sens = head_sens.view(num_kv_heads, num_q_heads // num_kv_heads).sum(dim=1)
            else:
                kv_sens = head_sens
            if int(kv_sens.numel()) > 0 and k_out % int(kv_sens.numel()) == 0:
                k_hd = k_out // int(kv_sens.numel())
                g_k = kv_sens.unsqueeze(1).expand(int(kv_sens.numel()), k_hd).reshape(k_out)
                if q_e is not None and num_kv_heads > 0 and num_q_heads % num_kv_heads == 0 and int(q_e.numel()) == num_q_heads * k_hd:
                    q_grp = q_e.view(num_kv_heads, num_q_heads // num_kv_heads, k_hd).mean(dim=1).reshape(k_out)
                    g_k = g_k * q_grp
            else:
                g_k = torch.full((k_out,), float(head_sens.mean().item()), dtype=torch.float32, device=dev)
            _record_linear(k_proj, g_k, x_energy=x_e)
            w_k = _get_exl3_linear_weight(k_proj)
            if w_k is not None and int(w_k.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_k.to(dev), g_k)
                del w_k

        # Fused QKV / QKVZ (e.g. GatedDeltaNet)
        for fused in (qkv_proj, qkvz_proj):
            if fused is not None and _is_exl3_linear_like(fused):
                f_out = int(fused.out_features)
                k_dim = num_kv_heads * k_head_dim
                v_dim = int(g_inner.numel())
                parts_f: list[Any] = []
                if fused is qkv_proj and f_out == 2 * k_dim + v_dim:
                    hs_mean = float(head_sens.mean().item())
                    parts_f = [
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        g_inner,
                    ]
                elif fused is qkvz_proj and f_out == 2 * k_dim + 2 * v_dim:
                    hs_mean = float(head_sens.mean().item())
                    parts_f = [
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        g_inner,
                        g_inner,
                    ]
                g_f = torch.cat(parts_f, dim=0) if parts_f else _match_vector_len(g_inner, f_out).to(dev)
                _record_linear(fused, g_f, x_energy=x_e)
                w_f = _get_exl3_linear_weight(fused)
                if w_f is not None and int(w_f.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_f.to(dev), g_f)
                    del w_f

        return g_in_total

    # Pass 2: backward layer-streamed sensitivity pullback.
    g_resid = g_h_norm.detach().cpu()

    with torch.no_grad():
        for step_idx in range(logit_idx - 1, -1, -1):
            mod, _inst = _unpack_step(steps[step_idx])
            in_states = inputs_by_step.pop(step_idx, None)
            if hasattr(mod, "vocab_size"):
                continue

            sub_linears = _walk_linears(mod)
            has_norm_weight = hasattr(mod, "rms_norm_eps") or hasattr(mod, "eps")
            if not sub_linears and not has_norm_weight:
                continue

            _load_mod_deferred(mod, dev, cfg_stc)
            try:
                g_dev = g_resid.to(dev)
                x_step_2d = _collapse_state_2d(in_states)
                if x_step_2d is not None:
                    x_step_2d = x_step_2d.to(dev)

                # Standalone final norm (RMSNorm / LayerNorm)
                if not sub_linears and has_norm_weight:
                    _, j_norm_sq = _apply_norm_2d(mod, x_step_2d)
                    if j_norm_sq is not None and j_norm_sq.numel() == g_dev.numel():
                        g_dev = g_dev * j_norm_sq
                    elif _norm_weight_vec(mod, dev) is not None:
                        wf = _norm_weight_vec(mod, dev)
                        if wf is not None and wf.numel() == g_dev.numel():
                            g_dev = g_dev * (wf * wf)
                    g_resid = g_dev.detach().cpu()
                    continue

                g_branch = torch.zeros_like(g_dev)

                # MLP / MoE sublayer
                mlp = getattr(mod, "mlp", None)
                if mlp is not None:
                    g_mlp_out = g_dev
                    mlp_post = getattr(mod, "mlp_post_norm", None)
                    w_mp = _norm_weight_vec(mlp_post, dev)
                    if w_mp is not None and w_mp.numel() == g_mlp_out.numel():
                        g_mlp_out = g_mlp_out * (w_mp * w_mp)

                    x_mlp_2d, j_mlp_norm = _apply_norm_2d(getattr(mod, "mlp_norm", None), x_step_2d)
                    x_alt_2d = None
                    if getattr(mod, "alt_mlp_norm", None) is not None and x_step_2d is not None:
                        x_alt_2d, _ = _apply_norm_2d(mod.alt_mlp_norm, x_step_2d)

                    is_moe = (
                        int(getattr(mlp, "num_experts", 0) or 0) > 1
                        or getattr(mlp, "latent_in", None) is not None
                        or getattr(mlp, "shared_experts", None) is not None
                    )
                    if is_moe:
                        g_in_mlp = _process_moe_mlp(mlp, g_mlp_out, x_mlp_2d, x_alt_2d)
                    else:
                        g_in_mlp = _process_dense_mlp(mlp, g_mlp_out, x_mlp_2d)
                    if j_mlp_norm is not None and j_mlp_norm.numel() == g_in_mlp.numel():
                        g_in_mlp = g_in_mlp * j_mlp_norm
                    g_branch += g_in_mlp

                # Attention / Mixer sublayer
                attn = getattr(mod, "attn", None)
                if attn is not None:
                    g_attn_out = g_dev
                    attn_post = getattr(mod, "attn_post_norm", None)
                    w_ap = _norm_weight_vec(attn_post, dev)
                    if w_ap is not None and w_ap.numel() == g_attn_out.numel():
                        g_attn_out = g_attn_out * (w_ap * w_ap)

                    x_attn_2d, j_attn_norm = _apply_norm_2d(getattr(mod, "attn_norm", None), x_step_2d)
                    g_in_attn = _process_attn_or_mixer(attn, g_attn_out, x_attn_2d)
                    if j_attn_norm is not None and j_attn_norm.numel() == g_in_attn.numel():
                        g_in_attn = g_in_attn * j_attn_norm
                    g_branch += g_in_attn

                # Generic sweep for any remaining quantizable Linear (e.g. DSAIndexer, MLA, custom heads)
                x_e_step = float(x_step_2d.square().mean().item()) if x_step_2d is not None and x_step_2d.numel() > 0 else 1.0
                for lin in sub_linears:
                    lkey = str(getattr(lin, "key", ""))
                    if not lkey or lkey in recorded_keys or _is_excluded(lkey):
                        continue
                    if getattr(lin, "qmap", None) is None:
                        continue
                    out_f = int(lin.out_features)
                    if out_f == int(g_dev.numel()):
                        g_lin = g_dev
                    else:
                        w_l = _get_exl3_linear_weight(lin)
                        if w_l is not None:
                            col_e = w_l.to(dev).float().square().mean(dim=0)
                            mean_ce = max(float(col_e.mean().item()), 1e-12)
                            g_lin = (col_e / mean_ce) * float(g_dev.mean().item())
                            del w_l
                        else:
                            g_lin = torch.full((out_f,), float(g_dev.mean().item()), dtype=torch.float32, device=dev)
                    _record_linear(lin, g_lin, x_energy=x_e_step)

                # Propagate residual Fisher diagonal backward with bounded branch gain.
                mean_r = max(float(g_dev.mean().item()), 1e-30)
                mean_b = float(g_branch.mean().item())
                if math.isfinite(mean_b) and mean_b > 0.0:
                    scale_b = min(1.0, 0.25 * mean_r / mean_b)
                    g_dev = g_dev + scale_b * g_branch
                g_mean_new = float(g_dev.mean().item())
                if g_mean_new > 1e6:
                    g_dev = g_dev * (1e6 / g_mean_new)
                elif 0.0 < g_mean_new < 1e-6:
                    g_dev = g_dev * (1e-6 / g_mean_new)
                g_resid = g_dev.detach().cpu()
            finally:
                mod.unload()
                _close_stc()

    if hout_root is not None and raw_sens:
        (hout_root / "_fisher_sens.json").write_text(
            json.dumps(raw_sens, indent=2) + "\n", encoding="utf-8"
        )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    valid_bits = tuple(sorted(set(float(b) for b in allowed_bits if float(b) in VALID_EXL3_BITS)))
    if not valid_bits:
        valid_bits = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)

    med_sens = float(np.median(list(raw_sens.values()))) if raw_sens else 1.0
    groups: list[TensorGroupSens] = []
    for name, (in_f, out_f) in linear_shapes.items():
        rel_sens = max(raw_sens[name] / max(med_sens, 1e-18), 1e-6)
        base_sens = float(rel_sens**0.5)
        kl_map = {
            float(b): base_sens * _EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5)))
            for b in valid_bits
        }
        coupled: str | None = None
        norm_name = _EXPERT_IDX_RE.sub(".experts.*.", name)
        if "gate_proj" in norm_name and ".self_attn." not in norm_name:
            coupled = norm_name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in norm_name:
            coupled = norm_name.replace("up_proj", "mlp_swiglu")
        elif norm_name.endswith((".w1", ".w3")):
            coupled = norm_name[:-3] + ".mlp_swiglu"
        elif _EXPERT_IDX_RE.search(name):
            coupled = norm_name

        groups.append(
            TensorGroupSens(
                name=name,
                numel=in_f * out_f,
                kl_by_bits=kl_map,
                allowed_bits=valid_bits,
                coupled_group=coupled,
            )
        )
    return groups
