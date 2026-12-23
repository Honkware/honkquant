"""Tests for Tier 1 traits.py and Tier 2 geometry.py."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from pack_llama.geometry import classify_tensor_role, compute_tensor_geometry, inspect_checkpoint
from pack_llama.specs import ArchTrait
from pack_llama.traits import detect_traits, inspect_topology


def test_detect_traits_zero_model_name_hardcoding() -> None:
    # Completely generic model_type and architecture name: traits must come purely from structure.
    cfg = {
        "architectures": ["AnonymousCustomModel"],
        "model_type": "anonymous_v1",
        "num_hidden_layers": 16,
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "vocab_size": 32000,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "num_experts": 32,
        "num_experts_per_tok": 2,
        "kv_lora_rank": 512,
        "full_gate": True,
        "v_norm": True,
        "num_nextn_predict_layers": 1,
        "layer_types": [
            "linear_attention" if i % 4 != 3 else "full_attention" for i in range(16)
        ],
        "vision_config": {"depth": 12},
    }
    tok_cfg = {
        "chat_template": "{% if enable_thinking %}<think>\n{% endif %}",
        "additional_special_tokens": ["<think>", "</think>"],
    }
    traits = detect_traits(
        cfg,
        tensor_names=["model.layers.0.self_attn.gate_proj.weight"],
        tokenizer_config=tok_cfg,
        norm_weight_means=[0.04, 0.08],
    )
    assert traits & ArchTrait.SPARSE_MOE
    assert traits & ArchTrait.RECURRENT_SSM
    assert traits & ArchTrait.MLA_DSA
    assert traits & ArchTrait.SPIKY_VIT
    assert traits & ArchTrait.SPECULATIVE_HEAD
    assert traits & ArchTrait.HAS_ATTN_GATE
    assert traits & ArchTrait.HAS_V_NORM
    assert traits & ArchTrait.HAS_ONE_PLUS_W
    assert traits & ArchTrait.HAS_THINK_TOKENS


def test_detect_dense_global_slid_and_nope_layers() -> None:
    # Hybrid full_attention vs sliding_attention.
    cfg_slid = {
        "architectures": ["GenericHybrid"],
        "model_type": "generic",
        "num_hidden_layers": 8,
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "vocab_size": 32000,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
    }
    topo_slid = inspect_topology(cfg_slid)
    assert topo_slid.traits & ArchTrait.DENSE_GLOBAL_SLID
    assert topo_slid.nope_layers == (3, 7)
    assert topo_slid.sliding_layers == (0, 1, 2, 4, 5, 6)
    assert topo_slid.is_hybrid

    # Explicit no_rope_layers 0/1 mask (0 means NoPE).
    cfg_nrl = {
        "architectures": ["GenericNoPE"],
        "model_type": "generic",
        "num_hidden_layers": 6,
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "vocab_size": 32000,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "no_rope_layers": [1, 1, 0, 1, 1, 0],
    }
    topo_nrl = inspect_topology(cfg_nrl)
    assert topo_nrl.nope_layers == (2, 5)
    assert topo_nrl.is_hybrid


def test_inspect_topology_reads_one_plus_w_and_speculative_tensors(tmp_path: Path) -> None:
    cfg = {
        "architectures": ["GenericHybridSpec"],
        "model_type": "generic_hybrid",
        "num_hidden_layers": 52,
        "hidden_size": 256,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "layer_types": [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(52)
        ],
        "dflash_config": {"num_layers": 5},
        "index_n_heads": 4,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"additional_special_tokens": ["<think>", "</think>"]}),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.0.input_layernorm.weight": torch.full((256,), 0.05, dtype=torch.bfloat16),
            "model.layers.3.self_attn.gate_proj.weight": torch.randn((256, 256), dtype=torch.float16),
            "visual.blocks.0.attn.qkv.weight": torch.randn((384, 256), dtype=torch.float16),
            "visual.blocks.11.mlp.fc2.weight": torch.randn((256, 512), dtype=torch.float16),
        },
        str(tmp_path / "model.safetensors"),
    )

    topo = inspect_topology(tmp_path)
    assert len(topo.nope_layers) == 13
    assert topo.has_gdn_or_mamba
    assert topo.has_dflash2
    assert topo.has_qsa_indexer
    assert topo.has_full_gate
    assert topo.has_one_plus_w
    assert topo.has_think_tokens
    assert topo.num_vision_layers == 12
    assert topo.traits & ArchTrait.HAS_ONE_PLUS_W
    assert topo.traits & ArchTrait.HAS_ATTN_GATE
    assert topo.traits & ArchTrait.SPECULATIVE_HEAD
    assert topo.traits & ArchTrait.SPIKY_VIT


def test_compute_tensor_geometry_metrics_and_bf16_auto_pins() -> None:
    torch.manual_seed(0)

    # 1. Well-conditioned Gaussian weight: no BF16 pin.
    w_clean = torch.randn((256, 512), dtype=torch.float32)
    g_clean = compute_tensor_geometry("model.layers.4.mlp.down_proj.weight", w_clean, "ffn_down", 4)
    assert g_clean.in_dim == 512 and g_clean.out_dim == 256
    assert 1.0 <= g_clean.r_max < 2.5
    assert 1.0 <= g_clean.block_energy_ratio < 1.5
    assert g_clean.diag_ratio < 0.05
    assert g_clean.dead_frac == 0.0
    assert 0.0 <= g_clean.nsds < 0.5
    assert not g_clean.force_bf16

    # 2. Spiky 128-col block + dead columns + row skew.
    w_spiky = torch.randn((256, 512), dtype=torch.float32) * 0.1
    w_spiky[:, :128] *= 5.0
    w_spiky[:, 500:] = 0.0
    w_spiky[0, :128] *= 10.0
    g_spiky = compute_tensor_geometry("visual.blocks.0.mlp.fc1.weight", w_spiky, "vit_fc1", 0)
    assert g_spiky.block_energy_ratio > 2.0
    assert g_spiky.r_max > 5.0
    assert abs(g_spiky.dead_frac - (12.0 / 512.0)) < 1e-6
    assert g_spiky.nsds > 0.8
    assert g_spiky.row_skew > 0.5

    # 3. MTP eh_proj [I | W] triggers square-block diag_ratio > 0.25 -> force_bf16.
    w_eh = torch.cat([torch.eye(256), torch.randn((256, 256)) * 0.05], dim=1)
    g_eh = compute_tensor_geometry("model.mtp.eh_proj.weight", w_eh, "mtp_eh", -1)
    assert g_eh.diag_ratio > 0.25
    assert g_eh.force_bf16

    # 4. Non-128 in_dim, small out_dim <= 128, and protected roles all force BF16.
    g_odd = compute_tensor_geometry("model.layers.0.linear.weight", torch.randn((256, 192)), "linear", 0)
    assert g_odd.force_bf16

    g_small = compute_tensor_geometry("model.layers.0.small.weight", torch.randn((64, 256)), "linear", 0)
    assert g_small.force_bf16

    for name in (
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.linear_attn.conv1d.weight",
        "visual.merger.mlp.0.weight",
        "visual.patch_embed.proj.weight",
        "model.layers.0.mhc.h_res.weight",
        "dflash.conv.kernel_projection.weight",
        "dflash.candidate_selector.hidden_projection.weight",
    ):
        role, idx = classify_tensor_role(name)
        g_pin = compute_tensor_geometry(name, torch.randn((256, 256)), role, idx)
        assert g_pin.force_bf16, f"Expected force_bf16=True for {name} (role={role})"


def test_inspect_checkpoint_cpu_and_sample_limit(tmp_path: Path) -> None:
    cfg = {
        "architectures": ["GenericDense"],
        "model_type": "generic",
        "num_hidden_layers": 2,
        "hidden_size": 256,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.randn((256, 256), dtype=torch.float16),
            "model.layers.0.mlp.down_proj.weight": torch.randn((256, 512), dtype=torch.float16),
            "model.layers.0.input_layernorm.weight": torch.ones((256,), dtype=torch.float16),
            "lm_head.weight": torch.randn((1024, 256), dtype=torch.float16),
        },
        str(tmp_path / "model.safetensors"),
    )

    topo, geoms = inspect_checkpoint(tmp_path)
    assert topo.num_layers == 2
    assert len(geoms) == 4
    by_name = {g.name: g for g in geoms}
    assert by_name["model.layers.0.input_layernorm.weight"].force_bf16
    assert not by_name["model.layers.0.mlp.down_proj.weight"].force_bf16

    _, limited = inspect_checkpoint(tmp_path, sample_limit=2)
    assert len(limited) == 2


def test_inspect_topology_dflash_draft_variants_and_target_distinction(tmp_path: Path) -> None:
    for arch, exp_ver in (
        ("DFlashDraftModel", 1),
        ("DFlash2DraftModel", 2),
        ("DFlashLagunaForCausalLM", 1),
        ("MuseGlimmerAssistantModel", 1),
    ):
        topo = inspect_topology(
            {
                "architectures": [arch],
                "model_type": "dflash",
                "num_hidden_layers": 5,
                "hidden_size": 256,
                "intermediate_size": 512,
                "vocab_size": 1024,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "target_layer_ids": [1, 2, 3],
            }
        )
        assert topo.is_dflash_draft is True
        assert topo.dflash_version == exp_ver
        assert topo.has_dflash2 is False
        assert bool(topo.traits & ArchTrait.SPECULATIVE_HEAD)

    # Anonymous arch structural fallback: fc.weight + target_layer_ids.
    t1 = inspect_topology(
        {
            "architectures": ["CustomDraft"],
            "num_hidden_layers": 5,
            "hidden_size": 256,
            "vocab_size": 1024,
            "target_layer_ids": [0, 2],
        },
        tensor_names=["fc.weight", "layers.0.self_attn.q_proj.weight"],
    )
    assert (t1.is_dflash_draft, t1.dflash_version, t1.has_dflash2) == (True, 1, False)

    t2 = inspect_topology(
        {
            "architectures": ["CustomDraft"],
            "num_hidden_layers": 5,
            "hidden_size": 256,
            "vocab_size": 1024,
            "dflash_config": {"target_layer_ids": [0, 2], "selector_rank": 64},
        },
        tensor_names=[
            "fc.weight",
            "layers.0.attention_conv.kernel_projection.weight",
        ],
    )
    assert (t2.is_dflash_draft, t2.dflash_version, t2.has_dflash2) == (True, 2, False)

    # Target model with dflash_config + layer_rope_theta zeros stays target-side.
    tgt = inspect_topology(
        {
            "architectures": ["GenericHybridTarget"],
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "vocab_size": 1024,
            "dflash_config": {"num_layers": 5},
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
        },
        tensor_names=["model.layers.0.self_attn.q_proj.weight"],
    )
    assert (tgt.is_dflash_draft, tgt.dflash_version, tgt.has_dflash2) == (False, 0, True)
    assert tgt.nope_layers == (3,)


def test_geometry_dflash_fc_kernel_projection_and_bare_norms() -> None:
    from pack_llama.geometry import _FORCE_BF16_NAME_RE

    for fc_name in ("fc.weight", "encoder.fc.weight", "fc"):
        role, idx = classify_tensor_role(fc_name)
        assert (role, idx) == ("dflash_fc", -1)
    g_fc = compute_tensor_geometry("fc.weight", torch.randn((256, 512)), "dflash_fc", -1)
    assert g_fc.force_bf16 is False

    for kp_name in (
        "layers.0.attention_conv.kernel_projection.weight",
        "layers.2.mlp_conv.kernel_projection.weight",
        "dflash.conv.kernel_projection.weight",
    ):
        role, idx = classify_tensor_role(kp_name)
        assert role == "dflash_selector"
        assert _FORCE_BF16_NAME_RE.search(kp_name) is not None
        g_kp = compute_tensor_geometry(kp_name, torch.randn((256, 256)), "linear", idx)
        assert g_kp.force_bf16 is True

    for norm_name in (
        "hidden_norm.weight",
        "norm.weight",
        "aux_hidden_norms.0.weight",
        "encoder.output_norm_enc.weight",
    ):
        role, _ = classify_tensor_role(norm_name)
        assert role == "norm"
        g_n = compute_tensor_geometry(norm_name, torch.ones((256,)), role, -1)
        assert g_n.force_bf16 is True

    assert classify_tensor_role("visual.blocks.0.mlp.fc1.weight") == ("vit_fc1", 0)
    assert classify_tensor_role("visual.blocks.0.mlp.fc2.weight") == ("vit_fc2", 0)

