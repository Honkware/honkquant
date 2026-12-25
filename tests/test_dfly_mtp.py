"""CPU unit tests for native DFly2 / DFly2-LC MTP support and pack_llama.mtp_opt."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from pack_llama.allocate import _find_decoder_layer_list
from pack_llama.cli import main as cli_main
from pack_llama.contract import allow_global_r1
from pack_llama.contract import inspect_model_topology as detect_topology
from pack_llama.geometry import _FORCE_BF16_ROLES, classify_tensor_role
from pack_llama.mtp_opt import (
    DEFAULT_MTP_CAL_PROMPTS,
    apply_svh_scale_inplace,
    build_mtp_h_data,
    solve_gated_svh_ridge,
    solve_mtp_mixed_recipe,
)
from pack_llama.publish import (
    FidelityVariant,
    build_deterministic_shard_plan,
    render_model_card,
)
from pack_llama.runner import estimate_model_footprint
from pack_llama.specs import ArchTrait
from pack_llama.traits import inspect_topology as inspect_model_topology


def _make_dfly_dir(root: Path, *, dfly_layers: int | None, include_dfly_tensors: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, object] = {
        "architectures": ["HyV4FlashForCausalLM"],
        "model_type": "hy_v4_flash",
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "vocab_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }
    if dfly_layers is not None:
        cfg["dfly_num_hidden_layers"] = dfly_layers
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(256, 64),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64),
        "model.layers.0.mlp.down_proj.weight": torch.randn(64, 128),
        "model.layers.1.self_attn.q_proj.weight": torch.randn(64, 64),
        "lm_head.weight": torch.randn(256, 64),
    }
    if include_dfly_tensors:
        tensors.update(
            {
                "model.dfly_layers.eh_proj.weight": torch.randn(64, 128),
                "model.dfly_layers.0.self_attn.q_proj.weight": torch.randn(64, 64),
                "model.dfly_layers.final_norm.weight": torch.ones(64),
                "model.dfly_layers.logit_correction.down_proj.weight": torch.randn(16, 64),
                "model.dfly_layers.logit_correction.out_proj.weight": torch.randn(256, 16),
                "model.dfly_layers.logit_correction.slot_scale": torch.ones(7),
                "model.dfly_layers.confidence_head.proj.weight": torch.randn(1, 80),
            }
        )
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_dfly_mtp_topology_and_traits_detection(tmp_path: Path) -> None:
    # Active DFly (dfly_num_hidden_layers=5)
    active_dir = _make_dfly_dir(tmp_path / "active", dfly_layers=5, include_dfly_tensors=True)
    topo_t = inspect_model_topology(active_dir)
    topo_c = detect_topology(active_dir)
    for topo in (topo_t, topo_c):
        assert topo.has_dfly_mtp is True
        assert topo.has_mtp is True
        assert allow_global_r1(topo) is False
    assert bool(topo_t.traits & ArchTrait.SPECULATIVE_HEAD) is True

    # Explicitly disabled DFly (dfly_num_hidden_layers=0) even with dfly_layers tensors present
    disabled_dir = _make_dfly_dir(tmp_path / "disabled", dfly_layers=0, include_dfly_tensors=True)
    topo_dt = inspect_model_topology(disabled_dir)
    topo_dc = detect_topology(disabled_dir)
    for topo in (topo_dt, topo_dc):
        assert topo.has_dfly_mtp is False
        assert topo.has_mtp is False
        assert allow_global_r1(topo) is True
    assert bool(topo_dt.traits & ArchTrait.SPECULATIVE_HEAD) is False

    # Tensor-only fallback when dfly_num_hidden_layers is omitted
    fallback_dir = _make_dfly_dir(tmp_path / "fallback", dfly_layers=None, include_dfly_tensors=True)
    topo_ft = inspect_model_topology(fallback_dir)
    topo_fc = detect_topology(fallback_dir)
    assert topo_ft.has_dfly_mtp is True
    assert topo_ft.has_mtp is True
    assert topo_fc.has_dfly_mtp is True
    assert topo_fc.has_mtp is True
    assert bool(topo_ft.traits & ArchTrait.SPECULATIVE_HEAD) is True


def test_dfly_geometry_roles_and_bf16_pins() -> None:
    role_norm, _ = classify_tensor_role("model.dfly_layers.final_norm.weight")
    assert role_norm == "norm"
    assert role_norm in _FORCE_BF16_ROLES

    role_slot, _ = classify_tensor_role("model.dfly_layers.logit_correction.slot_scale")
    assert role_slot == "dflash_selector"
    assert role_slot in _FORCE_BF16_ROLES

    role_conf, _ = classify_tensor_role("model.dfly_layers.confidence_head.proj.weight")
    assert role_conf == "dflash_selector"
    assert role_conf in _FORCE_BF16_ROLES

    role_eh, _ = classify_tensor_role("model.dfly_layers.eh_proj.weight")
    assert role_eh == "mtp_eh"


def test_publish_dfly_shard_isolation_and_v176_default() -> None:
    sizes = {
        "model.embed_tokens.weight": 100,
        "model.layers.0.mlp.down_proj.weight": 200,
        "model.dfly_layers.0.self_attn.q_proj.weight": 50,
        "model.dfly_layers.eh_proj.weight": 60,
        "lm_head.weight": 100,
    }
    plan = build_deterministic_shard_plan(sizes)
    assert plan["model.dfly_layers.0.self_attn.q_proj.weight"] == plan["model.dfly_layers.eh_proj.weight"]
    assert plan["model.dfly_layers.eh_proj.weight"] != plan["model.layers.0.mlp.down_proj.weight"]
    assert plan["model.dfly_layers.eh_proj.weight"] != plan["lm_head.weight"]
    assert plan["model.dfly_layers.eh_proj.weight"] != plan["model.embed_tokens.weight"]

    card = render_model_card(
        title="Hy4.1-flash EXL3 4.0bpw",
        repo_id="Honkware/Hy4.1-flash-EXL3-4.00bpw",
        base_model="tencent/Hy4.1-flash",
        license_id="apache-2.0",
        bpw=4.0,
        vram_gib=78.0,
        variants=[
            FidelityVariant(
                name="4.0bpw",
                vram_gib=78.0,
                mean_kld=0.05,
                is_active=True,
            )
        ],
        capability_cols=[("GPQA-Diamond", None, True)],
    )
    assert "exllamav3 >= 1.7.6" in card
    assert chr(0x2014) not in card
    assert ("&" + "mdash;") not in card


def test_runner_and_allocate_exclude_dfly_layers(tmp_path: Path) -> None:
    d = _make_dfly_dir(tmp_path / "dfly_excl", dfly_layers=5, include_dfly_tensors=True)
    topo = inspect_model_topology(d)
    est = estimate_model_footprint(d, topo=topo)
    for k in est["tensor_numels"]:
        assert "dfly" not in k.lower()

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dfly_layers = torch.nn.ModuleList(
                [torch.nn.Sequential(torch.nn.Linear(8, 8)) for _ in range(5)]
            )
            self.decoder_blocks = torch.nn.ModuleList(
                [torch.nn.Sequential(torch.nn.Linear(8, 8)) for _ in range(2)]
            )

    found = _find_decoder_layer_list(_FakeModel())
    assert found is not None
    name, mod_list = found
    assert name == "decoder_blocks"
    assert len(mod_list) == 2


def test_mtp_opt_cpu_primitives() -> None:
    assert len(DEFAULT_MTP_CAL_PROMPTS) == 24

    stats = {
        "model.dfly_layers.eh_proj": {"params": 1_000_000, "kl_rfn010": 0.05},
        "model.dfly_layers.logit_correction.down_proj": {"params": 1_000_000, "kl_rfn010": 0.05},
        "model.dfly_layers.0.mlp.down_proj": {"params": 10_000_000, "kl_rfn010": 0.01},
        "model.dfly_layers.0.mlp.gate_proj": {"params": 10_000_000, "kl_rfn010": 0.005},
    }
    recipe = solve_mtp_mixed_recipe(stats, target_bpw=4.0, min_k=3, max_k=8)
    assert recipe["min_k"] == 3
    assert recipe["max_k"] == 8
    assert recipe["achieved_linear_bpw"] <= 4.05
    for _k, bit_k in recipe["tensors"].items():
        assert 3 <= bit_k <= 8
    # Critical high-KL small projections should receive strictly more bits than large low-KL gate_proj.
    assert recipe["tensors"]["model.dfly_layers.eh_proj"] > recipe["tensors"]["model.dfly_layers.0.mlp.gate_proj"]
    assert recipe["tensors"]["model.dfly_layers.logit_correction.down_proj"] > recipe["tensors"]["model.dfly_layers.0.mlp.gate_proj"]

    # Gated .svh ridge solver: recovers known per-channel scale on clean data.
    g = torch.Generator().manual_seed(42)
    true_scale = torch.linspace(0.94, 1.06, 16)
    yq_tr = torch.randn(128, 16, generator=g)
    yq_va = torch.randn(64, 16, generator=g)
    y_tr = yq_tr * true_scale.unsqueeze(0)
    y_va = yq_va * true_scale.unsqueeze(0)
    s_u, mse_b, mse_a = solve_gated_svh_ridge(yq_tr, y_tr, yq_va, y_va, ridge_alpha=0.01)
    assert s_u is not None
    assert mse_a < mse_b * 0.5
    assert torch.allclose(s_u, true_scale, atol=0.02)

    # Zero-regression gate: returns None when train fit worsens validation MSE.
    bad_y_tr = yq_tr * 1.15
    bad_y_va = yq_va * 0.85
    s_bad, mse_bb, mse_ba = solve_gated_svh_ridge(yq_tr, bad_y_tr, yq_va, bad_y_va)
    assert s_bad is None
    assert mse_ba == mse_bb

    # apply_svh_scale_inplace preserves padded tail and clears sv = None.
    fake_lin = SimpleNamespace(
        svh=torch.full((24,), 2.0, dtype=torch.float32),
        sv=torch.ones(24, dtype=torch.float32),
    )
    scale16 = torch.linspace(0.9, 1.1, 16)
    apply_svh_scale_inplace(fake_lin, scale16)
    assert fake_lin.sv is None
    assert torch.allclose(fake_lin.svh[:16], 2.0 * scale16, atol=1e-5)
    assert torch.allclose(fake_lin.svh[16:], torch.full((8,), 2.0), atol=1e-6)

    # build_mtp_h_data wraps pre-normalized covariance with count=1.
    h_in = torch.eye(8, dtype=torch.float64)
    hd = build_mtp_h_data(h_in, key="model.dfly_layers.eh_proj", in_features=8, num_total=128, device="cpu")
    assert hd["count"] == 1
    assert hd["packed"] is False
    assert hd["finalized"] is False
    assert hd["H"].dtype == torch.float32
    assert tuple(hd["H"].shape) == (8, 8)
    with pytest.raises(ValueError, match="expected H_in shape"):
        build_mtp_h_data(torch.eye(4), key="bad", in_features=8, num_total=128, device="cpu")


def test_cli_mtp_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = _make_dfly_dir(tmp_path / "cli_dfly", dfly_layers=5, include_dfly_tensors=True)
    rc = cli_main(
        [
            "mtp",
            "-i",
            str(d),
            "-w",
            str(tmp_path / "work"),
            "-o",
            str(tmp_path / "mtp.safetensors"),
            "-b",
            "4.0",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["has_dfly_mtp"] is True
    assert payload["has_mtp"] is True
    assert payload["target_bpw"] == 4.0
    assert payload["min_exl3_version"] == "1.7.6"
