"""Tier 3: GA-EB sensitivity anchoring, NatScale Jeffreys calibration, 2D SwiGLU coupling, Balas-Zemel HiGHS MILP, AF-QContext adjoint, and EXL3 recipe generation."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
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
_STANDARD_EXL3_BITS: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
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
    8.0: 0.001,
}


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
    return not (topo.has_dflash2 or topo.has_ple_or_attn_res or topo.has_qsa_indexer or topo.has_mhc)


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

    vars_meta: list[tuple[int, float, int]] = []
    c_obj: list[float] = []
    bit_cost: list[float] = []
    long_cost: list[float] = []
    pol_cost: list[float] = []
    group_slices: list[tuple[int, int]] = []
    group_rate_vars: list[dict[float, list[int]]] = []

    for gi, g in enumerate(groups):
        start = len(vars_meta)
        rate_map: dict[float, list[int]] = {}
        if g.pinned_bits is not None:
            valid_b = [g.pinned_bits] if g.pinned_bits in g.kl_by_bits else []
        else:
            valid_b = [b for b in g.allowed_bits if b in g.kl_by_bits and b in VALID_EXL3_BITS]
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
    for gi, g in enumerate(groups):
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

    has_long = any(g.long_kl_by_bits is not None for g in groups)
    n_rows = len(groups) + 1 + int(has_long) + int(polish_budget > 0.0) + len(coupling_rows)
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

    row = len(groups)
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

    for gi, (s, e) in enumerate(group_slices):
        pick = s + int(np.argmax(res.x[s:e]))
        _, b, p = vars_meta[pick]
        g = groups[gi]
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
        if "gate_proj" in key:
            mate = key.replace("gate_proj", "up_proj")
        elif key.endswith(".w1"):
            mate = key[:-3] + ".w3"
        else:
            role, _ = classify_tensor_role(key)
            mate = (
                key.replace("gate_proj", "up_proj")
                if role in ("ffn_gate", "expert_gate", "shared_gate") and "gate_proj" in key
                else ""
            )
        if mate and mate in overrides and overrides[key] != overrides[mate]:
            locked = max(overrides[key], overrides[mate])
            overrides[key] = locked
            overrides[mate] = locked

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
        if "gate_proj" in norm_name:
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
        lo = max(2.0, round((target_bpw - 1.0) * 2.0) / 2.0)
        hi = min(6.0, round((target_bpw + 1.5) * 2.0) / 2.0)
        allowed_bits = tuple(b for b in VALID_EXL3_BITS if lo <= b <= hi)
    groups = measure_adjoint_sensitivities(
        model,
        input_batches,
        allowed_bits=allowed_bits,
        hout_dir=hout_dir,
        export_full_hout=export_full_hout,
    )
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
        lo = max(2.0, round((target_bpw - 0.5) * 2.0) / 2.0)
        hi = min(6.0, round((target_bpw + 1.5) * 2.0) / 2.0)
        allowed_bits = tuple(b for b in VALID_EXL3_BITS if lo <= b <= hi)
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
        coupled = None
        if "gate_proj" in name:
            coupled = name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in name:
            coupled = name.replace("up_proj", "mlp_swiglu")
        groups.append(
            TensorGroupSens(
                name=name,
                numel=int(numel),
                kl_by_bits=kl_map,
                long_kl_by_bits=long_map,
                allowed_bits=valid_bits,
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
) -> tuple[dict[str, Any], AllocationSolution, dict[str, float]]:
    """Measure exact single-block E2E KL perturbation from a probe EXL3 checkpoint and solve HiGHS MILP.

    Swaps one functional block (e.g., layer.self_attn, layer.mlp, layer.conv, layer.experts) at a time
    from `probe_exl3_dir` into the BF16 reference model, measures true softcap-aware end-to-end Forward KL,
    and optionally disaggregates to per-tensor 416-linear MILP with dual-horizon `long_eval_batches`.
    """
    import gc

    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    from .polish import (
        _chunked_kl_per_token,
        _extract_logit_scaling,
        _reconstruct_exl3_unit_weight,
        load_shard_map,
    )

    if allowed_bits is None:
        lo = max(2.0, round((target_bpw - 0.5) * 2.0) / 2.0)
        hi = min(6.0, round((target_bpw + 1.5) * 2.0) / 2.0)
        allowed_bits = tuple(b for b in VALID_EXL3_BITS if lo <= b <= hi)

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    load_dt = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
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

    model = AutoModelForCausalLM.from_pretrained(
        str(ref_dir),
        torch_dtype=load_dt,
        device_map={"": dev},
        trust_remote_code=True,
    )
    model.eval()
    eff_out_mult, eff_softcap = _extract_logit_scaling(getattr(model, "config", None))
    lm_head_w = model.get_output_embeddings().weight.detach().to(load_dt).to(dev).clone()

    def _get_pre_head(mdl: Any, batch: torch.Tensor) -> torch.Tensor:
        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
        base = getattr(mdl, "model", getattr(mdl, "transformer", None))
        if base is not None:
            out = base(input_ids=ids, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        out = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
        return out.hidden_states[-1]

    with torch.no_grad():
        teacher_h = [_get_pre_head(model, b).detach().to(torch.float16).cpu() for b in eval_batches]
        teacher_h_long = (
            [_get_pre_head(model, b).detach().to(torch.float16).cpu() for b in long_eval_batches]
            if long_eval_batches
            else None
        )

    # Collect quantized linear modules grouped by functional block.
    blocks: dict[str, list[tuple[str, torch.nn.Linear]]] = {}
    tensor_numels: dict[str, int] = {}
    for name, mod in model.named_modules():
        if not name or "lm_head" in name or "embed_tokens" in name:
            continue
        if isinstance(mod, torch.nn.Linear) and f"{name}.trellis" in shard_map:
            blocks.setdefault(_block_group_key(name), []).append((name, mod))
            tensor_numels[name] = int(mod.weight.numel())

    block_kl: dict[str, float] = {}
    long_block_kl: dict[str, float] | None = {} if (long_eval_batches and teacher_h_long is not None) else None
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
                    ).mean().item()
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
                        ).mean().item()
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
            out_path=out_path,
            lambda_long=lambda_long,
            long_nonreg_eps=long_nonreg_eps,
        )
        return recipe, sol, block_kl

    probe_scale = _EMPIRICAL_EXL3_RD.get(float(probe_bpw), 4.0 ** (-(float(probe_bpw) - 2.5)))
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS) or _STANDARD_EXL3_BITS

    groups: list[TensorGroupSens] = []
    block_to_linears: dict[str, list[str]] = {}
    for bkey, members in blocks.items():
        numel = sum(int(lin.weight.numel()) for _, lin in members)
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
        block_to_linears[bkey] = [lname for lname, _ in members]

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
    floor_b = float(expert_floor_bits if expert_floor_bits is not None else max(2.0, base_b - 0.5))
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
        elif ".self_attn." in low or ".attn." in low:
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



