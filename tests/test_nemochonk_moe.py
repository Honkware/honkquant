"""Tests for NemoChonk / 512-expert MoE readiness and lossless Mistral->HF converter."""

from __future__ import annotations

import json
from pathlib import Path

from pack_llama.allocate import build_moe_hybrid_recipe, default_allowed_bits
from pack_llama.contract import inspect_model_topology
from pack_llama.encode import _enforce_gate_up_lockstep
from pack_llama.geometry import classify_tensor_role
from pack_llama.mistral_convert import (
    build_hf_nemochonk_config,
    build_key_mapping,
    convert_mistral_nemochonk_to_hf,
    parse_hybrid_layer_pattern,
)
from pack_llama.runner import build_launch_recipe

_SAMPLE_PARAMS = {
    "dim": 3072,
    "n_layers": 72,
    "head_dim": 256,
    "hidden_dim": 12288,
    "n_heads": 16,
    "n_kv_heads": 1,
    "vocab_size": 262144,
    "nope": "nope",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6},
    "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
    "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "expert_latent_rms_norm": True,
        "routed_scale": 3.16,
        "shortcut_moe_pos1": True,
        "router_bias_space": "score",
    },
    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "shortcut_moe": True},
    "vision_encoder": {
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "patch_size": 14,
        "spatial_merge_size": 2,
    },
    "converted": {"PackMxfp4RoutedExperts": True},
}


def test_parse_hybrid_pattern_and_config() -> None:
    blocks = parse_hybrid_layer_pattern(_SAMPLE_PARAMS["hybrid_layer_pattern"])
    assert len(blocks) == 40
    assert sum(1 for b in blocks if b["mixer_type"] == "sparse_mqa") == 8
    assert sum(1 for b in blocks if b["ffn_type"] == "moe") == 28
    assert sum(1 for b in blocks if b["ffn_type"] == "dense") == 4

    hf_cfg = build_hf_nemochonk_config(_SAMPLE_PARAMS)
    assert hf_cfg["architectures"] == ["NemoChonkForConditionalGeneration"]
    assert hf_cfg["text_config"]["num_hidden_layers"] == 40
    assert hf_cfg["text_config"]["moe_num_experts"] == 512
    assert hf_cfg["vision_config"]["num_hidden_layers"] == 30


def test_mistral_key_mapping_shortcut_moe_and_qscale() -> None:
    keys = [
        "tok_embeddings.weight",
        "output.weight",
        "norm.weight",
        "wide_residual_readout.read_logit",
        "layers.0.attention.wq.weight",
        "layers.0.attention.decay.A_log",
        "layers.0.attention_connection.writer.discount.retention_logit",
        "layers.1.ffn.ffn.w1.weight",
        "layers.5.attention.wq.qscale_weight",
        "layers.5.attention.indexer.wq_b.qscale_weight",
        "layers.5.shared_experts.w1.qscale_weight",
        "layers.5.experts.0.w1.weight",
        "layers.5.experts.0.w1.weight_scale",
        "layers.12.experts.0.w1.weight",
        "layers.12.attention.indexer.wk.weight",
        "mtp_linear.weight",
        "mtp_linear.qscale_weight",
        "mtp_layers.0.experts.0.w1.weight",
        "vision_encoder.transformer.layers.0.attention.wq.weight",
    ]
    km = build_key_mapping(_SAMPLE_PARAMS, keys)
    assert km["layers.5.attention.wq.qscale_weight"] == "model.language_model.layers.3.mixer.q_proj.weight_scale"
    assert km["layers.5.attention.indexer.wq_b.qscale_weight"] == "model.language_model.layers.3.mixer.indexer_wq_b.weight_scale"
    assert km["layers.5.shared_experts.w1.qscale_weight"] == "model.language_model.layers.3.ffn.shared_w1.weight_scale"
    assert km["layers.12.experts.0.w1.weight"] == "model.language_model.layers.7.ffn.experts.0.w1.weight"
    assert km["layers.0.attention_connection.writer.discount.retention_logit"] == "model.language_model.layers.0.attention_connection.writer.retention_logit"
    assert km["mtp_linear.weight"] == "mtp.fc.weight"
    assert km["mtp_linear.qscale_weight"] == "mtp.fc.weight_scale"
    assert km["output.weight"] == "lm_head.weight"


def test_convert_mistral_nemochonk_dry_run(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "params.json").write_text(json.dumps(_SAMPLE_PARAMS), encoding="utf-8")
    (src / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"output.weight": "consolidated-00001-of-00001.safetensors", "layers.5.attention.wq.qscale_weight": "consolidated-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    res = convert_mistral_nemochonk_to_hf(src, tmp_path / "dst", dry_run=True)
    assert res["dry_run"] is True
    assert res["num_tensors"] == 2
    assert res["num_qscale_renamed"] == 1


def test_nemochonk_topology_roles_and_launch_recipe() -> None:
    hf_cfg = build_hf_nemochonk_config(_SAMPLE_PARAMS)
    topo = inspect_model_topology(hf_cfg)
    assert topo.is_moe is True
    assert topo.has_gdn_or_mamba is True
    assert topo.has_qsa_indexer is True
    assert topo.has_mhc is True
    assert len(topo.nope_layers) == 8  # only '*' blocks, not all 40

    assert classify_tensor_role("layers.0.attention_connection.writer.retention_logit")[0] == "mhc"
    assert classify_tensor_role("model.vision_tower.layers.0.feed_forward.w1.weight")[0] == "vit_fc1"
    assert classify_tensor_role("vision_encoder.transformer.layers.0.attention.wq.weight")[0] == "vit_linear"
    assert classify_tensor_role("model.language_model.layers.3.ffn.routed_expert_down_proj.weight")[0] == "expert_latent_in"
    assert classify_tensor_role("model.language_model.layers.3.ffn.shared_w1.weight")[0] == "shared_gate"
    assert classify_tensor_role("model.language_model.layers.3.ffn.router_biases")[0] == "router"
    assert classify_tensor_role("output.weight")[0] == "lm_head"
    assert classify_tensor_role("tok_embeddings.weight")[0] == "embed"

    rcp = build_launch_recipe(topo, 1.70, head_bits=4, mtp_bits=2, vision_bits=6)
    assert "*.mixer.*" in rcp
    assert "*.ffn.shared_w1" in rcp
    assert "*.ffn.experts.*.w1" in rcp
    assert "index_qk_proj" not in rcp
    assert "*.self_attn.*" not in rcp


def test_low_bit_moe_feasibility_and_w1_w3_lockstep() -> None:
    assert 1.0 in default_allowed_bits(1.70)
    assert 1.0 not in default_allowed_bits(3.12)

    numels = {
        "model.language_model.layers.0.mixer.q_proj": 5000,
        "model.language_model.layers.0.ffn.experts.0.w1": 10000,
        "model.language_model.layers.1.ffn.experts.0.w1": 10000,
    }
    _, eff, info = build_moe_hybrid_recipe(numels, 1.70, head_bits=4, attn_bits=4.0)
    assert info["trimmed_expert_layers"]
    assert eff < 1.9

    locked = _enforce_gate_up_lockstep({"layer.0.w1": 2.0, "layer.0.w3": 3.0, "layer.0.w2": 2.5})
    assert locked["layer.0.w1"] == 3.0
    assert locked["layer.0.w3"] == 3.0
    assert locked["layer.0.w2"] == 2.5
