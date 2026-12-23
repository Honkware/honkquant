"""Tests for Tier 3 allocate.py (GA-EB, NatScale, 2D SwiGLU, Balas-Zemel HiGHS MILP, AF-QContext, floors, recipes)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from pack_llama.allocate import (
    TensorGroupSens,
    af_qcontext_alpha,
    antithetic_cv_estimate,
    apply_af_qcontext_adjoint,
    build_swiglu_2d_candidates,
    compute_structural_floors,
    decide_sc_auto,
    exl3_adjoint_kl_second_order,
    ga_eb_anchor,
    generate_recipe,
    james_stein_shrink,
    natscale_calibrate_weights,
    plan_rung,
    solve_joint_milp,
    solve_mckp_highs_pruned,
    write_recipe_yaml,
)
from pack_llama.specs import LayerGeometry
from pack_llama.traits import inspect_topology


def test_exl3_adjoint_law_matches_direct_hessian_trace() -> None:
    rng = np.random.default_rng(11)
    sv = rng.uniform(0.5, 2.0, size=(32,))
    g_out = rng.uniform(0.1, 3.0, size=(32,))
    kl = exl3_adjoint_kl_second_order(0.04, 0.85, 12.5, sv * sv, g_out)
    oracle = 0.5 * 0.04 * 0.85 * 12.5 * float(np.sum((sv**2) * g_out))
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
    n = 24
    true_sens = np.full(n, 1e-4)
    rel_var = np.full(n, 0.25)
    obs = true_sens * np.exp(rng.normal(0.0, 0.5, size=n))
    shrunk, snr = james_stein_shrink(obs, rel_var, np.ones(n))
    assert snr < 2.0
    raw_err = float(np.mean((np.log(obs) - np.log(true_sens)) ** 2))
    shrunk_err = float(np.mean((np.log(shrunk) - np.log(true_sens)) ** 2))
    assert shrunk_err < raw_err


def test_ga_eb_kills_front_heavy_prompt_kl_illusion() -> None:
    layers = np.arange(20)
    geom_prior = np.full(20, 1.0)
    sc_kl = np.full(20, 2.0)
    # Inject a 17x front-heavy prompt-KL illusion on layers 0-2.
    sc_kl[:3] = 34.0

    anchored = ga_eb_anchor(sc_kl, geom_prior, layers, interior_min_layer=5, huber_delta=0.85)
    # Interior layers stay anchored at 2.0.
    assert np.allclose(anchored[5:], 2.0, rtol=1e-9)
    # Front-heavy layers are Huber-clipped to 2.0 * exp(0.85) ~= 4.68, not 34.0.
    assert np.allclose(anchored[:3], 2.0 * math.exp(0.85), rtol=1e-6)


def test_natscale_jeffreys_calibration_and_exact_kl_bypass() -> None:
    g = np.array([0.01, 0.05, 0.2, 1.0, 5.0, 20.0], dtype=np.float64)
    cal, p_star = natscale_calibrate_weights(g, tau=1.0, is_exact_kl=False)
    assert p_star != 1.0
    # Verify achieved Jeffreys divergence to uniform matches tau=1.0.
    q = cal / np.sum(cal)
    u = 1.0 / len(q)
    j_div = float(np.sum((q - u) * (np.log(q) - np.log(u))))
    assert abs(j_div - 1.0) < 1e-4

    # Exact KL probe bypasses calibration.
    exact, p_exact = natscale_calibrate_weights(g, tau=1.0, is_exact_kl=True)
    assert p_exact == 1.0
    assert np.allclose(exact, g)


def test_af_qcontext_strict_zero_above_3bpw_and_smooth_below() -> None:
    assert af_qcontext_alpha(3.0) == 0.0
    assert af_qcontext_alpha(3.5) == 0.0
    assert af_qcontext_alpha(4.0) == 0.0
    assert 0.0 < af_qcontext_alpha(2.5) < af_qcontext_alpha(2.0) < af_qcontext_alpha(1.5)

    base = np.ones(16, dtype=np.float64)
    layers = np.arange(16)
    out_hi = apply_af_qcontext_adjoint(base, layers, num_layers=16, target_bpw=3.0)
    assert np.array_equal(out_hi, base)

    out_lo = apply_af_qcontext_adjoint(base, layers, num_layers=16, target_bpw=2.0)
    assert out_lo[0] > out_lo[-1]
    assert abs(float(np.mean(out_lo)) - 1.0) < 1e-9


def test_solve_mckp_highs_pruned_and_2d_swiglu_coupling() -> None:
    # 1. Exact 2D SwiGLU candidates enforce K_gate == K_up while K_down varies.
    bits = (2.0, 2.5, 3.0, 3.5, 4.0)
    gate_kl = {b: 0.02 * (4.0 ** (-(b - 2.0))) for b in bits}
    up_kl = {b: 0.03 * (4.0 ** (-(b - 2.0))) for b in bits}
    down_kl = {b: 0.40 * (4.0 ** (-(b - 2.0))) for b in bits}
    pairs, c2d, s2d = build_swiglu_2d_candidates(gate_kl, up_kl, down_kl, 1000, 1000, 1000, bits)
    assert len(pairs) == len(bits) * len(bits)

    # Solve 30 SwiGLU blocks (exceeds 2 * core_radius = 24 to exercise Balas-Zemel core reduction).
    rng = np.random.default_rng(7)
    costs = [c2d * rng.uniform(0.5, 2.0) for _ in range(30)]
    sizes = [s2d.copy() for _ in range(30)]
    budget = 30 * 3000 * 3.0
    chosen = solve_mckp_highs_pruned(costs, sizes, budget, core_radius=12)
    assert chosen.shape == (30,)
    used = sum(float(sizes[i][chosen[i]]) for i in range(30))
    assert used <= budget * (1.0 + 1e-6)
    # Down projection is 8x more sensitive than gate+up, so mean K_down must exceed mean K_gu.
    mean_k_gu = float(np.mean([pairs[int(idx)][0] for idx in chosen]))
    mean_k_down = float(np.mean([pairs[int(idx)][1] for idx in chosen]))
    assert mean_k_down > mean_k_gu


def test_structural_floors_glimmer_hybrid_nope_and_spiky_vit() -> None:
    topo = inspect_topology(
        {
            "architectures": ["GenericHybridVLM"],
            "model_type": "generic_vlm",
            "num_hidden_layers": 52,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "vocab_size": 32000,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "layer_types": [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(52)
            ],
            "vision_config": {"depth": 16},
            "index_n_heads": 4,
        }
    )
    geoms = [
        LayerGeometry("lm_head.weight", "lm_head", -1, 2048, 32000),
        LayerGeometry("model.layers.3.self_attn.q_proj.weight", "attn_q", 3, 2048, 2048),
        LayerGeometry("model.layers.0.linear_attn.out_proj.weight", "gdn_out", 0, 2048, 2048),
        LayerGeometry("model.layers.0.input_layernorm.weight", "norm", 0, 1, 2048, force_bf16=True),
        LayerGeometry("v.blk.0.attn.qkv.weight", "vit_qkv", 0, 1024, 3072),
        LayerGeometry("v.blk.3.mlp.fc1.weight", "vit_fc1", 3, 1024, 4096),
        LayerGeometry("v.blk.6.mlp.fc1.weight", "vit_fc1", 6, 1024, 4096),
        LayerGeometry("v.blk.14.mlp.fc2.weight", "vit_fc2", 14, 4096, 1024),
    ]
    floors = compute_structural_floors(topo, geoms, target_bpw=3.0)
    assert floors["lm_head.weight"] == 8.0
    assert floors["model.layers.3.self_attn.q_proj.weight"] == 4.0  # NoPE +1.0 over 3.0 bpw
    assert "model.layers.0.linear_attn.out_proj.weight" not in floors
    assert floors["model.layers.0.input_layernorm.weight"] == 16.0
    assert floors["v.blk.0.attn.qkv.weight"] == 8.0
    assert floors["v.blk.3.mlp.fc1.weight"] == 8.0
    assert floors["v.blk.6.mlp.fc1.weight"] == 6.0
    assert floors["v.blk.14.mlp.fc2.weight"] == 4.5


def test_highs_milp_minimax_auto_gate_and_recipe_yaml(tmp_path: Path) -> None:
    topo_moe = inspect_topology(
        {
            "architectures": ["GenericMoE"],
            "model_type": "generic_moe",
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
        return {
            b: base_kl * (1.96 ** (-2.0 * (b - 3.0)))
            for b in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
        }

    groups = [
        TensorGroupSens(
            name="attn_0", numel=100, kl_by_bits=_curve(0.05), long_kl_by_bits=_curve(0.08), row_rel_var=0.002
        ),
        TensorGroupSens(
            name="attn_1", numel=100, kl_by_bits=_curve(0.04), long_kl_by_bits=_curve(0.07), row_rel_var=0.002
        ),
        TensorGroupSens(
            name="exp_0", numel=2000, kl_by_bits=_curve(0.01), long_kl_by_bits=_curve(0.005), row_rel_var=0.002
        ),
        TensorGroupSens(
            name="exp_1", numel=2000, kl_by_bits=_curve(0.01), long_kl_by_bits=_curve(0.005), row_rel_var=0.002
        ),
        TensorGroupSens(
            name="lm_head",
            numel=200,
            kl_by_bits=_curve(0.02),
            allowed_bits=(4.0, 5.0, 6.0, 8.0),
            is_head=True,
        ),
    ]
    sol = solve_joint_milp(groups, target_bpw=3.0, default_head_bits=8, long_nonreg_eps=0.02)
    assert sol.bits_by_group["attn_0"] > sol.bits_by_group["exp_0"]
    assert sol.rel_gain > 0.25

    dec_moe, plan_moe = decide_sc_auto(groups, target_bpw=3.0, topo=topo_moe)
    assert dec_moe.mode == "sc"
    assert plan_moe.alloc_mode == "sc"
    assert plan_moe.polish_mode == "full"
    assert len(plan_moe.polish_mask) >= 1

    # Flat noisy dense model at 5.0 bpw must pick "flat" and disable polish.
    topo_dense = inspect_topology(
        {
            "architectures": ["GenericDense"],
            "model_type": "generic_dense",
            "num_hidden_layers": 8,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "vocab_size": 32000,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
        }
    )
    flat_groups = [
        TensorGroupSens(
            name=f"mlp_{i}", numel=1000, kl_by_bits=_curve(0.01 * (1.0 + 0.02 * i)), row_rel_var=0.15
        )
        for i in range(6)
    ]
    dec_flat, plan_flat = decide_sc_auto(flat_groups, target_bpw=5.0, topo=topo_dense)
    assert dec_flat.mode == "flat"
    assert plan_flat.use_h_ref is True
    assert plan_flat.polish_mode == "off"

    # plan_rung + generate_recipe + write_recipe_yaml roundtrip with K_gate == K_up lockstep.
    rung = plan_rung(topo_moe, target_bpw=3.0)
    assert rung.head_bits == 8
    assert rung.codebook == "mul1"

    recipe = generate_recipe(
        {
            "model.layers.0.mlp.gate_proj": 2.5,
            "model.layers.0.mlp.up_proj": 3.5,
            "model.layers.0.mlp.down_proj": 4.0,
        },
        head_bits=8,
        target_bpw=3.0,
    )
    assert recipe["overrides"]["model.layers.0.mlp.gate_proj"] == 3.5
    assert recipe["overrides"]["model.layers.0.mlp.up_proj"] == 3.5
    assert recipe["overrides"]["model.layers.0.mlp.down_proj"] == 4.0

    out_yaml = write_recipe_yaml(recipe, tmp_path / "recipe.yml")
    loaded = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert loaded["head_bits"] == 8
    assert loaded["codebook"] == "mul1"
    assert loaded["overrides"]["model.layers.0.mlp.gate_proj"] == 3.5


def test_milp_pinned_qsa_and_asymmetric_moe_gate_up_coupling() -> None:
    def _rd(scale: float) -> dict[float, float]:
        return {
            b: scale * (4.0 ** (-(b - 2.0)))
            for b in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
        }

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
    sol = solve_joint_milp(groups, target_bpw=2.5, default_head_bits=8)
    assert sol.bits_by_group["l0.index_qk_proj"] == 8.0
    assert sol.bits_by_group["l0.experts.gate_proj"] == sol.bits_by_group["l0.experts.up_proj"]
    assert sol.bits_by_group["l0.experts.down_proj"] > sol.bits_by_group["l0.experts.gate_proj"]


def test_adjoint_milp_recipe_end_to_end(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    from pack_llama.allocate import build_adjoint_milp_recipe

    torch.manual_seed(7)

    class _TinyBlock(nn.Module):
        def __init__(self, d: int, scale: float) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)
            with torch.no_grad():
                self.gate_proj.weight.mul_(scale)
                self.up_proj.weight.mul_(scale)
                self.down_proj.weight.mul_(scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 128)
            self.layers = nn.ModuleList([_TinyBlock(128, 1.5), _TinyBlock(128, 0.2)])
            self.lm_head = nn.Linear(128, 64, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for blk in self.layers:
                h = blk(h)
            return self.lm_head(h)

    model = _TinyLM()
    batches = [torch.randint(0, 64, (2, 16), dtype=torch.long) for _ in range(2)]
    out_yaml = tmp_path / "adjoint_rcp.yaml"
    recipe, sol = build_adjoint_milp_recipe(model, batches, target_bpw=3.0, head_bits=8, out_path=out_yaml)

    assert out_yaml.is_file()
    assert sol.rel_gain >= 0.0
    ov = recipe["overrides"]
    assert "layers.0.gate_proj" in ov and "layers.0.up_proj" in ov
    assert ov["layers.0.gate_proj"] == ov["layers.0.up_proj"]
    assert ov["layers.1.gate_proj"] == ov["layers.1.up_proj"]
    # Whole bitrates must be serialized as Python int (not float 4.0) for exllamav3 pybind11
    for v in ov.values():
        if abs(float(v) - round(float(v))) < 1e-6:
            assert isinstance(v, int)
    assert recipe["head_bits"] == 8


def test_build_moe_hybrid_recipe_budget_and_schema(tmp_path) -> None:
    from pack_llama.allocate import build_moe_hybrid_recipe

    # Synthetic 12-layer hybrid Conv/Attn + 8-expert MoE
    numels: dict[str, int] = {}
    for i in range(12):
        if i % 3 == 0:
            for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
                numels[f"model.layers.{i}.self_attn.{p}"] = 100
        else:
            numels[f"model.layers.{i}.conv.in_proj"] = 100
            numels[f"model.layers.{i}.conv.out_proj"] = 100
        if i < 2:
            for p in ("w1", "w2", "w3"):
                numels[f"model.layers.{i}.feed_forward.{p}"] = 300
        else:
            for e in range(8):
                for p in ("w1", "w2", "w3"):
                    numels[f"model.layers.{i}.feed_forward.experts.{e}.{p}"] = 200

    out_yaml = tmp_path / "moe_hybrid.yaml"
    recipe, eff_bpw, info = build_moe_hybrid_recipe(numels, target_bpw=2.5, head_bits=8, out_path=out_yaml)

    assert out_yaml.is_file()
    assert eff_bpw <= 2.5 + 1e-6
    assert recipe["target_bpw"] == 2.5
    tensors = recipe["tensors"]
    assert recipe["head_bits"] == 8 and isinstance(recipe["head_bits"], int)
    assert tensors["model.layers.0.self_attn.q_proj"] == 5
    assert tensors["model.layers.1.conv.in_proj"] == 4
    assert tensors["model.layers.0.feed_forward.w1"] == 4
    # Center MoE layers trimmed to 2.0 while early/late MoE layers stay at 2.5
    assert info["trimmed_expert_layers"]
    assert tensors["model.layers.2.feed_forward.experts.0.w1"] == 2.5
    assert tensors["model.layers.11.feed_forward.experts.0.w1"] == 2.5



def test_stratified_fisher_lwqis_two_level_milp_and_head_gate(tmp_path) -> None:
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file

    from pack_llama.allocate import (
        build_two_level_tensor_milp_recipe,
        disaggregate_block_kl_to_tensors,
        gate_lm_head_bits,
        measure_adjoint_sensitivities,
    )
    from pack_llama.hessian import unpack_upper_tri

    torch.manual_seed(11)

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 128)
            self.q = nn.Linear(128, 128, bias=False)
            self.lm_head = nn.Linear(128, 32, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.q(self.emb(ids)))
            return self.lm_head(h)

    model = _TinyLM()
    batches = [torch.randint(0, 32, (2, 16), dtype=torch.long) for _ in range(3)]
    hout_dir = tmp_path / "hout"
    groups = measure_adjoint_sensitivities(
        model,
        batches,
        hout_dir=hout_dir,
        export_full_hout=True,
        fisher_mode="model_stratified",
        apply_lw_qis=True,
        final_logit_softcapping=20.0,
    )
    # Softcap auto-extraction from model.config matches explicit final_logit_softcapping.
    import types

    model.config = types.SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=20.0)
    groups_auto = measure_adjoint_sensitivities(
        model,
        batches,
        fisher_mode="model_stratified",
        apply_lw_qis=True,
    )
    assert len(groups_auto) == 1 and groups_auto[0].name == "q"
    assert abs(groups_auto[0].kl_by_bits[2.5] - groups[0].kl_by_bits[2.5]) < 1e-6

    assert len(groups) == 1 and groups[0].name == "q"
    st = load_file(str(hout_dir / "q.safetensors"))
    assert "hout_diag" in st and "hout" in st
    h_mat = unpack_upper_tri(st["hout"], 128)
    eigvals = torch.linalg.eigvalsh(h_mat.double())
    assert float(eigvals.min().item()) > 0.0  # Strictly PSD via LW-QIS

    # Disaggregation preserves block KL sum and honors exact_tensor_kl overrides.
    from pack_llama.allocate import _block_group_key

    assert _block_group_key("model.language_model.layers.0.self_attn.q_proj") == "model.language_model.layers.0.self_attn"
    assert _block_group_key("model.language_model.layers.2.feed_forward.experts.3.w1") == "model.language_model.layers.2.feed_forward.experts"
    assert _block_group_key("model.layers.0.self_attn.q_proj") == "model.layers.0.self_attn"
    numels = {
        "model.layers.0.self_attn.q_proj": 128 * 128,
        "model.layers.0.self_attn.o_proj": 128 * 128,
        "model.layers.0.mlp.gate_proj": 128 * 256,
        "model.layers.0.mlp.up_proj": 128 * 256,
        "model.layers.0.mlp.down_proj": 256 * 128,
    }
    block_kl = {"model.layers.0.self_attn": 0.10, "model.layers.0.mlp": 0.20}
    long_block_kl = {"model.layers.0.self_attn": 0.40, "model.layers.0.mlp": 0.10}
    fisher_sens = {
        "model.layers.0.self_attn.q_proj": 1.0,
        "model.layers.0.self_attn.o_proj": 3.0,
        "model.layers.0.mlp.gate_proj": 1.0,
        "model.layers.0.mlp.up_proj": 1.0,
        "model.layers.0.mlp.down_proj": 2.0,
    }
    tkl_lin = disaggregate_block_kl_to_tensors(block_kl, numels, fisher_sens, damp_power=1.0)
    assert abs(tkl_lin["model.layers.0.self_attn.q_proj"] - 0.025) < 1e-6
    assert abs(tkl_lin["model.layers.0.self_attn.o_proj"] - 0.075) < 1e-6
    tkl = disaggregate_block_kl_to_tensors(block_kl, numels, fisher_sens)
    exp_q = 0.10 * (1.0 / (1.0 + 3.0**0.5))
    assert abs(tkl["model.layers.0.self_attn.q_proj"] - exp_q) < 1e-6
    assert abs(tkl["model.layers.0.self_attn.o_proj"] - (0.10 - exp_q)) < 1e-6

    rcp_path = tmp_path / "two_level.yaml"
    recipe, sol, _ = build_two_level_tensor_milp_recipe(
        block_kl,
        numels,
        fisher_sens,
        target_bpw=3.0,
        head_bits=6,
        long_block_kl=long_block_kl,
        out_path=rcp_path,
    )
    assert rcp_path.is_file()
    assert recipe["tensors"]["model.layers.0.mlp.gate_proj"] == recipe["tensors"]["model.layers.0.mlp.up_proj"]
    assert sol.bits_by_group["model.layers.0.self_attn.o_proj"] >= sol.bits_by_group["model.layers.0.self_attn.q_proj"]

    # lm_head gate: return 6 when decoder gain exceeds head KL cost with margin, else 8
    assert gate_lm_head_bits(0.00010, 0.00005, 1000, marginal_kl_per_bit=1e-6) == 6
    assert gate_lm_head_bits(0.01000, 0.00005, 1000, marginal_kl_per_bit=1e-6) == 8


def test_streamed_adjoint_matches_resident_and_keeps_single_layer_resident(tmp_path: Path) -> None:
    import types

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file

    from pack_llama.allocate import (
        measure_adjoint_sensitivities,
        measure_adjoint_sensitivities_streamed,
    )

    class _Rotary(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

    class _Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.rotary_emb = _Rotary(d)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
            # Exercise non-persistent buffer on device to verify _init_empty_parameters preserves it.
            buf_scale = 1.0 + 0.01 * self.rotary_emb.inv_freq.mean()
            h = hidden_states + buf_scale * self.o_proj(torch.tanh(self.q_proj(hidden_states)))
            return (h + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h)),)

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=20.0)
            self.embed_tokens = nn.Embedding(48, 128)
            self.layers = nn.ModuleList([_Block(128), _Block(128), _Block(128)])
            self.norm = nn.LayerNorm(128)
            self.lm_head = nn.Linear(128, 48, bias=False)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for blk in self.layers:
                h = blk(hidden_states=h)[0]
            return self.lm_head(self.norm(h))

    torch.manual_seed(17)
    ref_model = _LM()
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    save_file({k: v.detach().cpu() for k, v in ref_model.state_dict().items()}, str(ref_dir / "model.safetensors"))

    # (a) Equal-length batches (exercises micro-batch packing for model_stratified).
    eq_batches = [
        torch.randint(0, 48, (1, 12), dtype=torch.long),
        torch.randint(0, 48, (1, 12), dtype=torch.long),
    ]
    hout_res = tmp_path / "hout_res"
    hout_str = tmp_path / "hout_str"
    tracker: dict[str, int] = {}

    torch.manual_seed(123)
    g_res = measure_adjoint_sensitivities(ref_model, eq_batches, hout_dir=hout_res, export_full_hout=True)
    # Match exact RNG consumption order: packed batch draws one multinomial call across both rows.
    torch.manual_seed(123)
    g_str = measure_adjoint_sensitivities_streamed(
        ref_dir,
        eq_batches,
        hout_dir=hout_str,
        export_full_hout=True,
        model_factory=lambda _d: _LM(),
        _resident_tracker=tracker,
    )
    assert tracker["max_resident"] == 1
    assert tracker["current_resident"] == 0
    assert {g.name for g in g_res} == {g.name for g in g_str}
    assert sorted(p.name for p in hout_res.glob("*.safetensors")) == sorted(
        p.name for p in hout_str.glob("*.safetensors")
    )

    # Compare exact single-batch equivalence (identical RNG draw) for tight tolerance check.
    single_batch = [torch.randint(0, 48, (2, 12), dtype=torch.long)]
    hout_res_1 = tmp_path / "hout_res_1"
    hout_str_1 = tmp_path / "hout_str_1"
    torch.manual_seed(321)
    g_res_1 = measure_adjoint_sensitivities(ref_model, single_batch, hout_dir=hout_res_1, export_full_hout=True)
    torch.manual_seed(321)
    g_str_1 = measure_adjoint_sensitivities_streamed(
        ref_dir,
        single_batch,
        hout_dir=hout_str_1,
        export_full_hout=True,
        model_factory=lambda _d: _LM(),
    )
    res_map = {g.name: g for g in g_res_1}
    str_map = {g.name: g for g in g_str_1}
    for name in res_map:
        st_r = load_file(str(hout_res_1 / f"{name}.safetensors"))
        st_s = load_file(str(hout_str_1 / f"{name}.safetensors"))
        assert torch.allclose(st_r["hout_diag"], st_s["hout_diag"], rtol=1e-4, atol=1e-5)
        assert torch.allclose(st_r["hout"], st_s["hout"], rtol=1e-4, atol=1e-5)
        assert abs(res_map[name].kl_by_bits[2.5] - str_map[name].kl_by_bits[2.5]) <= (
            1e-4 * abs(res_map[name].kl_by_bits[2.5]) + 1e-5
        )

    # (b) Variable-length SC-style batches stay unpadded and match resident exactly.
    var_batches = [
        torch.randint(0, 48, (1, 7), dtype=torch.long),
        torch.randint(0, 48, (1, 13), dtype=torch.long),
    ]
    hout_res_v = tmp_path / "hout_res_v"
    hout_str_v = tmp_path / "hout_str_v"
    torch.manual_seed(777)
    measure_adjoint_sensitivities(ref_model, var_batches, hout_dir=hout_res_v, export_full_hout=False)
    torch.manual_seed(777)
    measure_adjoint_sensitivities_streamed(
        ref_dir,
        var_batches,
        hout_dir=hout_str_v,
        export_full_hout=False,
        model_factory=lambda _d: _LM(),
    )
    for p in hout_res_v.glob("*.safetensors"):
        sr = load_file(str(p))
        ss = load_file(str(hout_str_v / p.name))
        assert torch.allclose(sr["hout_diag"], ss["hout_diag"], rtol=1e-4, atol=1e-5)

    # (c) Tied lm_head fallback when lm_head.weight is omitted from safetensors.
    tied_dir = tmp_path / "tied_ref"
    tied_dir.mkdir()
    tied_sd = {k: v.detach().cpu() for k, v in ref_model.state_dict().items() if k != "lm_head.weight"}
    save_file(tied_sd, str(tied_dir / "model.safetensors"))
    tied_tracker: dict[str, int] = {}
    g_tied = measure_adjoint_sensitivities_streamed(
        tied_dir,
        single_batch,
        model_factory=lambda _d: _LM(),
        _resident_tracker=tied_tracker,
    )
    assert len(g_tied) == len(g_res_1)
    assert tied_tracker["max_resident"] == 1


def test_streamed_block_kl_matches_resident_multi_wave(tmp_path: Path, monkeypatch) -> None:
    import types

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file

    from pack_llama import polish as polish_mod
    from pack_llama.allocate import measure_exact_block_kl_recipe

    class _Attn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o_proj(torch.tanh(self.q_proj(x)))

    class _MLP(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = _Attn(d)
            self.mlp = _MLP(d)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            h = x + self.self_attn(x)
            return (h + self.mlp(h),)

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=20.0)
            self.embed_tokens = nn.Embedding(48, 128)
            self.layers = nn.ModuleList([_Block(128), _Block(128), _Block(128)])
            self.norm = nn.LayerNorm(128)
            self.lm_head = nn.Linear(128, 48, bias=False)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for blk in self.layers:
                h = blk(h)[0]
            return self.lm_head(self.norm(h))

    torch.manual_seed(29)
    ref_model = _LM()
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    save_file({k: v.detach().cpu() for k, v in ref_model.state_dict().items()}, str(ref_dir / "model.safetensors"))

    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    probe_tensors: dict[str, torch.Tensor] = {}
    for name, mod in ref_model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            # Store deterministic synthetic EXL3 metadata plus a scaled identity marker in suh.
            probe_tensors[f"{name}.trellis"] = torch.zeros((8, 8, 40), dtype=torch.int16)
            probe_tensors[f"{name}.suh"] = torch.full((128,), 0.85, dtype=torch.float16)
            probe_tensors[f"{name}.svh"] = torch.full((128,), 1.0, dtype=torch.float16)
            probe_tensors[f"{name}.mul1"] = torch.tensor([1], dtype=torch.int32)
    save_file(probe_tensors, str(probe_dir / "model.safetensors"))

    def _fake_recon(trellis, suh, *, k_bits, mcg=False, mul1=True, slice_cols=2048):
        scale = suh.float().mean().item()
        eye = torch.eye(trellis.shape[0] * 16, device=trellis.device, dtype=torch.float16)
        return eye * scale

    monkeypatch.setattr(polish_mod, "_reconstruct_exl3_unit_weight", _fake_recon)

    eval_batches = [
        torch.randint(0, 48, (1, 10), dtype=torch.long),
        torch.randint(0, 48, (1, 10), dtype=torch.long),
    ]
    rcp_res, _sol_res, bkl_res = measure_exact_block_kl_recipe(
        ref_dir,
        probe_dir,
        eval_batches,
        target_bpw=3.5,
        head_bits=6,
        device="cpu",
        streaming=False,
        model_factory=lambda _d: _LM(),
    )
    # max_wave_gb=1e-6 forces wave_size=1 (multi-wave fan-out across all 6 blocks).
    rcp_str, _sol_str, bkl_str = measure_exact_block_kl_recipe(
        ref_dir,
        probe_dir,
        eval_batches,
        target_bpw=3.5,
        head_bits=6,
        device="cpu",
        streaming=True,
        max_wave_gb=1e-6,
        model_factory=lambda _d: _LM(),
    )
    assert set(bkl_res.keys()) == set(bkl_str.keys())
    assert len(bkl_res) == 6
    for bkey in bkl_res:
        assert abs(bkl_res[bkey] - bkl_str[bkey]) <= 1e-4 * abs(bkl_res[bkey]) + 1e-6
    assert rcp_res["overrides"] == rcp_str["overrides"]


def test_default_allowed_bits_high_bpw_and_7_rd_entry() -> None:
    from pack_llama.allocate import _EMPIRICAL_EXL3_RD, default_allowed_bits

    assert 7.0 in _EMPIRICAL_EXL3_RD
    assert _EMPIRICAL_EXL3_RD[6.0] > _EMPIRICAL_EXL3_RD[7.0] > _EMPIRICAL_EXL3_RD[8.0]
    b295 = default_allowed_bits(2.95)
    assert 2.0 in b295 and 5.0 in b295
    b425 = default_allowed_bits(4.25)
    assert 3.5 in b425 and 6.0 in b425
    b50 = default_allowed_bits(5.0)
    assert 4.0 in b50 and 7.0 in b50
    b60 = default_allowed_bits(6.0)
    assert 5.0 in b60 and 7.0 in b60 and 8.0 in b60


def test_two_level_milp_hybrid_full_attn_floor() -> None:
    from pack_llama.allocate import build_two_level_tensor_milp_recipe
    from pack_llama.specs import ModelTopology

    topo = ModelTopology(
        arch="GenericHybrid",
        num_layers=4,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=2,
        nope_layers=(3,),
        sliding_layers=(0, 1, 2),
    )
    tensor_numels = {}
    block_kl = {}
    fisher = {}
    for lidx in range(4):
        attn_kl = 0.0001 if lidx == 3 else 0.0020
        block_kl[f"model.layers.{lidx}.self_attn"] = attn_kl
        block_kl[f"model.layers.{lidx}.mlp"] = 0.0015
        for proj, n in (
            ("self_attn.q_proj", 256 * 256),
            ("self_attn.k_proj", 128 * 256),
            ("self_attn.v_proj", 128 * 256),
            ("self_attn.o_proj", 256 * 256),
            ("self_attn.gate_proj", 256 * 256),
            ("mlp.gate_proj", 512 * 256),
            ("mlp.up_proj", 512 * 256),
            ("mlp.down_proj", 256 * 512),
        ):
            name = f"model.layers.{lidx}.{proj}"
            tensor_numels[name] = n
            fisher[name] = 1.0 if lidx != 3 else 0.2

    _rcp, sol, _ = build_two_level_tensor_milp_recipe(
        block_kl,
        tensor_numels,
        fisher,
        target_bpw=4.25,
        head_bits=8,
        topo=topo,
    )
    # Global NoPE layer 3 must keep k/v >= target+1.0 (5.25 -> >=6.0) and q/o/gate >= target (4.25 -> >=5.0).
    assert sol.bits_by_group["model.layers.3.self_attn.k_proj"] >= 5.25
    assert sol.bits_by_group["model.layers.3.self_attn.v_proj"] >= 5.25
    assert sol.bits_by_group["model.layers.3.self_attn.q_proj"] >= 4.25
    assert sol.bits_by_group["model.layers.3.self_attn.o_proj"] >= 4.25
    assert sol.bits_by_group["model.layers.3.self_attn.gate_proj"] >= 4.25
    # MLP gate/up remain locked together.
    assert sol.bits_by_group["model.layers.3.mlp.gate_proj"] == sol.bits_by_group["model.layers.3.mlp.up_proj"]
    assert abs(sol.total_bits - 4.25) <= 0.15


