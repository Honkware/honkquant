"""FR3b: Exact EXL3 LDLQ-Adjoint law, AV-CV variance reduction, HiGHS MILP, and minimax --sc auto."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .contract import CODEBOOK_LOCK, VALID_EXL3_BITS, allow_global_r1
from .specs import ModelTopology, RungPlan


@dataclass(frozen=True, slots=True)
class TensorGroupSens:
    name: str
    numel: int
    kl_by_bits: dict[float, float]
    long_kl_by_bits: dict[float, float] | None = None
    row_rel_var: float = 0.0
    allowed_bits: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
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


def exl3_adjoint_kl_second_order(
    mse_scale: float,
    gamma_refit: float,
    trace_d: float,
    sv_sq: np.ndarray,
    g_out_diag: np.ndarray,
) -> float:
    """Exact 2nd-order E2E KL of stock EXL3 v1.7.5 where L^-T, H_k, diag(su) cancel identically."""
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
        return np.full_like(sens_density, math.exp(y_bar)), 0.0

    kappa = np.clip(1.0 - v / obs_var, 0.0, 1.0)
    y_shrunk = y_bar + kappa * (y - y_bar)
    return np.exp(y_shrunk), snr


def _nearest_rate(bits: float, allowed: tuple[float, ...]) -> float:
    return min(allowed, key=lambda b: (abs(b - bits), b))


def _flat_rate(g: TensorGroupSens, target_bpw: float, default_head_bits: int) -> float:
    if g.pinned_bits is not None:
        return g.pinned_bits
    return _nearest_rate(float(default_head_bits) if g.is_head else target_bpw, g.allowed_bits)


def _flat_baseline_kl(
    groups: list[TensorGroupSens],
    target_bpw: float,
    default_head_bits: int = 6,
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
    default_head_bits: int = 6,
    long_nonreg_eps: float = 0.02,
    lambda_long: float = 0.25,
    polish_budget: float = 0.0,
) -> AllocationSolution:
    """Exact HiGHS MILP over discrete EXL3 rates (incl. K=16, pinned_bits, coupled MoE gate/up)."""
    if not groups:
        raise ValueError("groups must be non-empty")

    body_numel = sum(g.numel for g in groups if not g.is_head and g.pinned_bits is None)
    head_numel = sum(g.numel for g in groups if g.is_head and g.pinned_bits is None)
    pinned_bits_total = sum(g.numel * g.pinned_bits for g in groups if g.pinned_bits is not None)
    total_budget = body_numel * target_bpw + head_numel * float(default_head_bits) + pinned_bits_total
    flat_short, flat_long = _flat_baseline_kl(groups, target_bpw, default_head_bits)

    # Variable index table: (group_idx, bits, polish_flag).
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
                if (polish_budget > 0.0 and not g.is_head and g.pinned_bits is None and b <= 3.5)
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

    # Build coupled-rate equality pairs (e.g. MoE gate_proj and up_proj must share K, while down_proj is free).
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

    # Row 0..G-1: one-hot choice per group.
    # Row G: total byte/bit budget <= total_budget.
    # Row G+1 (optional): hard 8K-16K long-context non-regression <= (1 + eps) * flat_long.
    # Row G+2 (optional): polish wall-time budget <= polish_budget.
    # Trailing rows: coupled_group bitrate equality constraints.
    has_long = any(g.long_kl_by_bits is not None for g in groups)
    n_rows = len(groups) + 1 + int(has_long) + int(polish_budget > 0.0) + len(coupling_rows)
    A = np.zeros((n_rows, n_vars), dtype=np.float64)
    lb = np.full(n_rows, -np.inf, dtype=np.float64)
    ub = np.full(n_rows, np.inf, dtype=np.float64)

    for gi, (s, e) in enumerate(group_slices):
        A[gi, s:e] = 1.0
        lb[gi] = 1.0
        ub[gi] = 1.0

    row = len(groups)
    A[row, :] = np.asarray(bit_cost, dtype=np.float64)
    ub[row] = total_budget * (1.0 + 1e-6)
    row += 1

    long_row_idx = -1
    if has_long:
        long_row_idx = row
        A[row, :] = np.asarray(long_cost, dtype=np.float64)
        ub[row] = flat_long * (1.0 + long_nonreg_eps)
        row += 1

    if polish_budget > 0.0:
        A[row, :] = np.asarray(pol_cost, dtype=np.float64)
        ub[row] = polish_budget
        row += 1

    for ref, other, b in coupling_rows:
        for idx in group_rate_vars[ref].get(b, ()):
            A[row, idx] = 1.0
        for idx in group_rate_vars[other].get(b, ()):
            A[row, idx] = -1.0
        lb[row] = 0.0
        ub[row] = 0.0
        row += 1

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lb, ub))
    if (not res.success or res.x is None) and long_row_idx >= 0:
        # Relax hard long-context cap if infeasible on extreme low-bit budgets.
        A_relax = np.delete(A, long_row_idx, axis=0)
        lb_relax = np.delete(lb, long_row_idx)
        ub_relax = np.delete(ub, long_row_idx)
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
    """Rank post-SC tensors (K <= 3.5) by polish gain density G_i = KL_i(K_i)*eta(K_i) / N_i."""
    eta_map = {1.0: 0.16, 1.5: 0.14, 2.0: 0.12, 2.5: 0.08, 3.0: 0.05, 3.5: 0.025}
    total_params = sum(g.numel for g in groups if not g.is_head)
    budget = total_params * max_param_fraction
    scored: list[tuple[float, TensorGroupSens]] = []
    for g in groups:
        if g.is_head:
            continue
        k = bits_by_group[g.name]
        if k > 3.5:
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
    default_head_bits: int = 6,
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

    # Apply James-Stein shrinkage ratios to unpinned body groups before solving MILP.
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

    # Fast parametric bootstrap over measurement noise for the 95% lower confidence bound of gain.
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
    polish_mask = select_post_sc_polish_mask(shrunk_groups, active_bits) if target_bpw <= 3.5 else ()
    use_h_ref = target_bpw >= 4.0
    sigma_floor = 0.025 + 0.06 * (4.0 ** (-(target_bpw - 2.0))) if use_h_ref else 0.025
    polish_mode = "deep" if target_bpw <= 2.5 else ("full" if target_bpw <= 3.5 else "off")

    plan = RungPlan(
        bits=target_bpw,
        alloc_mode=mode,
        head_bits=sol.head_bits if use_sc else default_head_bits,
        codebook=CODEBOOK_LOCK,
        use_h_ref=use_h_ref,
        sigma_reg_floor=sigma_floor,
        use_spinquant_r1=allow_global_r1(topo),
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
