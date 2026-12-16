"""Reference-oracle tests for FR3b allocate.py (Adjoint law, AV-CV, James-Stein minimax, HiGHS MILP)."""

from __future__ import annotations

import numpy as np

from honkquant.allocate import (
    TensorGroupSens,
    antithetic_cv_estimate,
    decide_sc_auto,
    exl3_adjoint_kl_second_order,
    james_stein_shrink,
    solve_joint_milp,
)
from honkquant.contract import inspect_model_topology


def test_exl3_adjoint_law_matches_direct_hessian_trace() -> None:
    rng = np.random.default_rng(11)
    sv = rng.uniform(0.5, 2.0, size=(32,))
    g_out = rng.uniform(0.1, 3.0, size=(32,))
    kl = exl3_adjoint_kl_second_order(0.04, 0.85, 12.5, sv * sv, g_out)
    oracle = 0.5 * 0.04 * 0.85 * 12.5 * float(np.sum((sv ** 2) * g_out))
    assert abs(kl - oracle) < 1e-12


def test_antithetic_cv_slashes_odd_order_noise_variance() -> None:
    rng = np.random.default_rng(19)
    n = 64
    q_true = rng.normal(loc=0.05, scale=0.015, size=n)
    odd_cubic = rng.normal(loc=0.0, scale=0.03, size=n)
    kl_pos = q_true + odd_cubic + rng.normal(0.0, 0.001, size=n)
    kl_neg = q_true - odd_cubic + rng.normal(0.0, 0.001, size=n)

    raw_var = float(np.var(kl_pos, ddof=1) / n / (np.mean(kl_pos) ** 2))
    mean_kl, cv_var, asym = antithetic_cv_estimate(kl_pos, kl_neg, q_vals=q_true, mu_q=0.05)
    assert abs(mean_kl - 0.05) < 0.002
    assert cv_var < raw_var / 25.0
    assert asym > 0.1


def test_james_stein_prevents_winners_curse_on_flat_noisy_dense_model() -> None:
    rng = np.random.default_rng(31)
    # True sensitivity is flat; observed numbers have heavy measurement noise.
    n = 24
    true_sens = np.full(n, 1e-4)
    rel_var = np.full(n, 0.25)
    obs = true_sens * np.exp(rng.normal(0.0, 0.5, size=n))
    shrunk, snr = james_stein_shrink(obs, rel_var, np.ones(n))
    assert snr < 2.0
    # Shrunk estimates have strictly lower log-MSE than raw noisy estimates.
    raw_err = float(np.mean((np.log(obs) - np.log(true_sens)) ** 2))
    shrunk_err = float(np.mean((np.log(shrunk) - np.log(true_sens)) ** 2))
    assert shrunk_err < raw_err


def test_highs_milp_and_minimax_auto_gate_behavior() -> None:
    topo_moe = inspect_model_topology(
        {
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "num_hidden_layers": 8,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "vocab_size": 32000,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_experts": 16,
        }
    )

    def _curve(base_kl: float) -> dict[float, float]:
        return {b: base_kl * (1.96 ** (-2.0 * (b - 3.0))) for b in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)}

    # Skewed MoE-like sensitivities (attention 50x denser sensitivity than experts).
    groups = [
        TensorGroupSens(name="attn_0", numel=100, kl_by_bits=_curve(0.05), long_kl_by_bits=_curve(0.08), row_rel_var=0.002),
        TensorGroupSens(name="attn_1", numel=100, kl_by_bits=_curve(0.04), long_kl_by_bits=_curve(0.07), row_rel_var=0.002),
        TensorGroupSens(name="exp_0", numel=2000, kl_by_bits=_curve(0.01), long_kl_by_bits=_curve(0.005), row_rel_var=0.002),
        TensorGroupSens(name="exp_1", numel=2000, kl_by_bits=_curve(0.01), long_kl_by_bits=_curve(0.005), row_rel_var=0.002),
        TensorGroupSens(
            name="lm_head",
            numel=200,
            kl_by_bits=_curve(0.02),
            allowed_bits=(4.0, 5.0, 6.0, 8.0),
            is_head=True,
        ),
    ]
    sol = solve_joint_milp(groups, target_bpw=3.0, default_head_bits=6, long_nonreg_eps=0.02)
    assert sol.bits_by_group["attn_0"] > sol.bits_by_group["exp_0"]
    assert sol.rel_gain > 0.25

    dec_moe, plan_moe = decide_sc_auto(groups, target_bpw=3.0, topo=topo_moe)
    assert dec_moe.mode == "sc"
    assert plan_moe.alloc_mode == "sc"
    assert plan_moe.polish_mode == "full"
    assert len(plan_moe.polish_mask) >= 1

    # Flat high-noise dense model at 5.0 bpw must cleanly pick "flat" and enable H_ref.
    topo_dense = inspect_model_topology(
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 8,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "vocab_size": 32000,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
        }
    )
    flat_groups = [
        TensorGroupSens(name=f"mlp_{i}", numel=1000, kl_by_bits=_curve(0.01 * (1.0 + 0.02 * i)), row_rel_var=0.15)
        for i in range(6)
    ]
    dec_flat, plan_flat = decide_sc_auto(flat_groups, target_bpw=5.0, topo=topo_dense)
    assert dec_flat.mode == "flat"
    assert plan_flat.use_h_ref is True
    assert plan_flat.polish_mode == "off"


def test_milp_pinned_qsa_and_asymmetric_moe_gate_up_coupling() -> None:
    def _rd(scale: float) -> dict[float, float]:
        return {b: scale * (4.0 ** (-(b - 2.0))) for b in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)}

    groups = [
        TensorGroupSens(
            name="l0.index_qk_proj",
            numel=100,
            kl_by_bits=_rd(0.001),
            allowed_bits=(2.0, 4.0, 8.0),
            pinned_bits=8.0,
        ),
        TensorGroupSens(
            name="l0.experts.gate_proj",
            numel=1000,
            kl_by_bits=_rd(0.02),
            coupled_group="l0_gu",
        ),
        TensorGroupSens(
            name="l0.experts.up_proj",
            numel=1000,
            kl_by_bits=_rd(0.05),
            coupled_group="l0_gu",
        ),
        TensorGroupSens(
            name="l0.experts.down_proj",
            numel=1000,
            kl_by_bits=_rd(0.30),
        ),
    ]
    sol = solve_joint_milp(groups, target_bpw=2.5, default_head_bits=6)
    assert sol.bits_by_group["l0.index_qk_proj"] == 8.0
    assert sol.bits_by_group["l0.experts.gate_proj"] == sol.bits_by_group["l0.experts.up_proj"]
    assert sol.bits_by_group["l0.experts.down_proj"] > sol.bits_by_group["l0.experts.gate_proj"]

