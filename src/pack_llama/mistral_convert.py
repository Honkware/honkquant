"""Lossless Mistral consolidated -> HF NemoChonkForConditionalGeneration converter.

Rewrites Mistral native consolidated checkpoints (params.json + tekken.json +
consolidated-*.safetensors) into the HF layout expected by exllamav3 v1.7.5 while
preserving native packed MXFP4 expert weights (U8 + E8M0 weight_scale) and FP8
weights with zero extra rounding or BF16 expansion (~63 GB disk).
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_KEY_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
_VISION_LAYER_RE = re.compile(r"^vision_encoder\.transformer\.layers\.(\d+)\.(.+)$")


def parse_hybrid_layer_pattern(pattern: str) -> list[dict[str, Any]]:
    """Parse NemoChonk hybrid_layer_pattern into decoder block specs matching exllamav3."""
    blocks: list[dict[str, Any]] = []
    for sublayer_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append(
                {
                    "block_idx": len(blocks),
                    "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                    "mixer_sublayer_idx": sublayer_idx,
                    "ffn_type": "none",
                    "ffn_sublayer_idx": None,
                }
            )
        elif ch in ("-", "E"):
            if not blocks:
                raise ValueError(f"FFN {ch!r} at sublayer {sublayer_idx} has no preceding mixer")
            if blocks[-1]["ffn_type"] != "none":
                raise ValueError(f"Back-to-back FFNs at sublayer {sublayer_idx} in pattern {pattern!r}")
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sublayer_idx"] = sublayer_idx
        else:
            raise ValueError(f"Unknown character {ch!r} in hybrid_layer_pattern {pattern!r}")
    return blocks


def build_hf_nemochonk_config(params: dict[str, Any]) -> dict[str, Any]:
    """Translate Mistral params.json into HF NemoChonkForConditionalGeneration config.json."""
    pattern = str(params["hybrid_layer_pattern"])
    blocks = parse_hybrid_layer_pattern(pattern)
    n_blocks = len(blocks)

    dsa = params.get("dsa") or {}
    moe = params.get("moe") or {}
    gdp = params.get("gdp") or {}
    mtp = params.get("mtp") or {}
    mtp_dsa = mtp.get("dsa") or dsa
    vis = params.get("vision_encoder") or {}
    wr = ((params.get("residual") or {}).get("wide_residual")) or {}
    decay_cfg = gdp.get("decay") or {}

    text_cfg: dict[str, Any] = {
        "bos_token_id": 1,
        "dsa_head_dim": int(dsa.get("head_dim", 128)),
        "dsa_n_heads": int(dsa.get("n_heads", 4)),
        "dsa_norm_eps": float(dsa.get("norm_eps", 1e-6)),
        "dsa_topk": int(dsa.get("topk", 2048)),
        "dtype": "bfloat16",
        "eos_token_id": 2,
        "ffn_type": str(params.get("ffn_type", "squared_relu")),
        "gdp_conv_kernel_size": int(gdp.get("conv_kernel_size", 4)),
        "gdp_decay_lower_bound": decay_cfg.get("lower_bound"),
        "gdp_n_qk_heads": int(gdp.get("n_qk_heads", 24)),
        "gdp_n_v_heads": int(gdp.get("n_v_heads", 24)),
        "gdp_num_householder": int(gdp.get("num_householder", 3)),
        "gdp_qk_head_dim": int(gdp.get("qk_head_dim", 128)),
        "gdp_v_head_dim": int(gdp.get("v_head_dim", 64)),
        "head_dim": int(params.get("head_dim", 256)),
        "hidden_size": int(params["dim"]),
        "hybrid_layer_pattern": pattern,
        "intermediate_size": int(params["hidden_dim"]),
        "is_encoder_decoder": False,
        "max_position_embeddings": int(params.get("max_position_embeddings", 1048576)),
        "model_type": "nemochonk_text",
        "moe_expert_hidden_dim": int(moe.get("expert_hidden_dim", 4096)),
        "moe_expert_latent_dim": int(moe.get("expert_latent_dim", 768)),
        "moe_expert_latent_rms_norm": bool(moe.get("expert_latent_rms_norm", True)),
        "moe_num_experts": int(moe.get("num_experts", 512)),
        "moe_num_experts_per_tok": int(moe.get("num_experts_per_tok", 10)),
        "moe_num_shared_experts": int(moe.get("num_shared_experts", 1)),
        "moe_packed_mxfp4": bool(
            (params.get("converted") or {}).get("PackMxfp4RoutedExperts", True)
        ),
        "moe_routed_scale": float(moe.get("routed_scale", 3.16)),
        "moe_router_bias_space": str(moe.get("router_bias_space", "score")),
        "moe_shortcut_pos1": bool(moe.get("shortcut_moe_pos1", True)),
        "mtp_depth": int(mtp.get("depth", 3)),
        "mtp_dsa_head_dim": int(mtp_dsa.get("head_dim", dsa.get("head_dim", 128))),
        "mtp_dsa_n_heads": int(mtp_dsa.get("n_heads", dsa.get("n_heads", 4))),
        "mtp_dsa_norm_eps": float(mtp_dsa.get("norm_eps", dsa.get("norm_eps", 1e-6))),
        "mtp_dsa_topk": int(mtp_dsa.get("topk", dsa.get("topk", 2048))),
        "mtp_is_moe": bool(mtp.get("is_moe", True)),
        "mtp_norm_strategy": str(mtp.get("norm_strategy", "megatron")),
        "mtp_num_hidden_layers": int(mtp.get("n_layers", 0)),
        "mtp_shortcut_moe": bool(mtp.get("shortcut_moe", True)),
        "num_attention_heads": int(params["n_heads"]),
        "num_hidden_layers": n_blocks,
        "num_key_value_heads": int(params["n_kv_heads"]),
        "nope": params.get("nope"),
        "pad_token_id": 11,
        "residual_in_fp32": False,
        "rms_norm_eps": float(params.get("norm_eps", 1e-5)),
        "squared_relu_tanh_clamp_scale": float(params.get("squared_relu_tanh_clamp_scale", 16.0)),
        "tie_word_embeddings": bool(params.get("tied_embeddings", False)),
        "unemb_logits_in_fp32": bool(params.get("unemb_logits_in_fp32", True)),
        "vocab_size": int(params["vocab_size"]),
        "wide_residual_max_forget": float(wr.get("max_forget", 0.1)),
        "wide_residual_num_streams": int(wr.get("num_residuals", 3)),
    }

    hf_cfg: dict[str, Any] = {
        "adapter_bias": bool(vis.get("adapter_bias", False)),
        "add_pre_mm_projector_layer_norm": bool(vis.get("add_pre_mm_projector_layer_norm", True)),
        "architectures": ["NemoChonkForConditionalGeneration"],
        "bos_token_id": 1,
        "dtype": "bfloat16",
        "eos_token_id": 2,
        "hidden_size": int(params["dim"]),
        "image_break_token_id": int(vis.get("image_break_token_id", 12)),
        "image_end_token_id": int(vis.get("image_end_token_id", 13)),
        "image_token_id": int(vis.get("image_token_id", 10)),
        "max_position_embeddings": int(params.get("max_position_embeddings", 1048576)),
        "model_type": "nemochonk",
        "num_hidden_layers": n_blocks,
        "pad_token_id": 11,
        "projector_hidden_act": "gelu_pytorch_tanh" if vis.get("projector_gelu_tanh_approximate", True) else "gelu",
        "spatial_merge_size": int(vis.get("spatial_merge_size", 2)),
        "text_config": text_cfg,
        "tie_word_embeddings": bool(params.get("tied_embeddings", False)),
        "vocab_size": int(params["vocab_size"]),
    }

    if vis:
        v_hidden = int(vis.get("hidden_size", 2048))
        v_heads = int(vis.get("num_attention_heads", 16))
        hf_cfg["vision_config"] = {
            "dtype": "bfloat16",
            "head_dim": v_hidden // v_heads,
            "hidden_act": "silu",
            "hidden_size": v_hidden,
            "image_size": int(vis.get("image_size", 1540)),
            "intermediate_size": int(vis.get("intermediate_size", 6144)),
            "model_type": "nemochonk_vision",
            "num_attention_heads": v_heads,
            "num_channels": int(vis.get("num_channels", 3)),
            "num_hidden_layers": int(vis.get("num_hidden_layers", 30)),
            "patch_size": int(vis.get("patch_size", 14)),
            "rms_norm_eps": float(params.get("norm_eps", 1e-5)),
            "rope_theta": float(vis.get("rope_theta", 10000.0)),
        }
    return hf_cfg


def _map_mixer_subkey(sub: str) -> str:
    """Map Mistral attention.* leaf names to exllamav3 NemoChonk .mixer.* leaf names."""
    replacements = (
        ("attention.wq.", "mixer.q_proj."),
        ("attention.wk.", "mixer.k_proj."),
        ("attention.wv.", "mixer.v_proj."),
        ("attention.wo.", "mixer.o_proj."),
        ("attention.wo_gate.", "mixer.o_gate_proj."),
        ("attention.w_beta.", "mixer.beta_proj."),
        ("attention.w_decay.", "mixer.decay_proj."),
        ("attention.decay.A_log", "mixer.A_log"),
        ("attention.decay.dt_bias", "mixer.dt_bias"),
        ("attention.q_conv1d.", "mixer.q_conv1d."),
        ("attention.k_conv1d.", "mixer.k_conv1d."),
        ("attention.v_conv1d.", "mixer.v_conv1d."),
        ("attention.o_norm.", "mixer.o_norm."),
        ("attention.indexer.k_norm.", "mixer.indexer_k_norm."),
        ("attention.indexer.q_input_norm.", "mixer.indexer_q_input_norm."),
        ("attention.indexer.weights_proj.", "mixer.indexer_weights_proj."),
        ("attention.indexer.wk.", "mixer.indexer_wk."),
        ("attention.indexer.wq_b.", "mixer.indexer_wq_b."),
    )
    for src, dst in replacements:
        if sub.startswith(src):
            return dst + sub[len(src) :]
    if sub.startswith("attention_connection.writer.discount.retention_logit"):
        return "attention_connection.writer.retention_logit"
    if sub.startswith("attention_connection.") or sub.startswith("attention_norm."):
        return sub
    return sub


def _map_ffn_subkey(sub: str) -> str:
    """Map Mistral FFN/MoE leaf names to exllamav3 NemoChonk .ffn.* leaf names."""
    if sub.startswith("ffn.ffn."):
        return "ffn." + sub[len("ffn.ffn.") :]
    if sub.startswith("ffn_connection.writer.discount.retention_logit"):
        return "ffn_connection.writer.retention_logit"
    if sub.startswith("ffn_connection.") or sub.startswith("ffn_norm."):
        return sub
    if sub.startswith("shared_experts."):
        return "ffn.shared_" + sub[len("shared_experts.") :]
    if sub.startswith(
        (
            "experts.",
            "gate.",
            "routed_expert_down_proj.",
            "routed_expert_up_proj.",
            "routed_expert_norm.",
            "router_biases",
            "shortcut_moe_pre_norm.",
            "shortcut_moe_reader.",
        )
    ):
        return "ffn." + sub
    return sub


def map_mistral_nemochonk_key(
    key: str,
    mixer_sub_to_block: dict[int, int],
    ffn_sub_to_block: dict[int, int],
) -> str:
    """Map a single Mistral consolidated NemoChonk tensor key to HF NemoChonkForConditionalGeneration."""
    # Convert Mistral .qscale_weight -> .weight_scale so exllamav3 Linear.load_fp16 consumes it natively.
    # Map via a synthetic ".weight" suffix so trailing-dot leaf rules (attention.wq., indexer.wq_b.) match.
    if key.endswith(".qscale_weight"):
        mapped_w = map_mistral_nemochonk_key(
            key[: -len(".qscale_weight")] + ".weight",
            mixer_sub_to_block,
            ffn_sub_to_block,
        )
        return mapped_w[: -len(".weight")] + ".weight_scale"
    out_suffix = ""
    base = key

    top_map = {
        "tok_embeddings.weight": "model.language_model.embed_tokens.weight",
        "output.weight": "lm_head.weight",
        "norm.weight": "model.language_model.norm.weight",
        "wide_residual_readout.read_logit": "model.language_model.wide_residual_readout.read_logit",
        "mtp_linear": "mtp.fc",
        "mtp_linear.weight": "mtp.fc.weight",
        "mtp_norm.weight": "mtp.norm.weight",
        "mtp_norm_e.weight": "mtp.pre_fc_norm_embedding.weight",
        "mtp_norm_h.weight": "mtp.pre_fc_norm_hidden.weight",
        "patch_merger.merging_layer.weight": "model.multi_modal_projector.patch_merger.weight",
        "pre_mm_projector_norm.weight": "model.multi_modal_projector.pre_mm_projector_norm.weight",
        "vision_encoder.ln_pre.weight": "model.vision_tower.ln_pre.weight",
        "vision_encoder.patch_conv.weight": "model.vision_tower.patch_conv.weight",
        "vision_language_adapter.w_in.weight": "model.multi_modal_projector.w_in.weight",
        "vision_language_adapter.w_out.weight": "model.multi_modal_projector.w_out.weight",
    }
    if base in top_map:
        return top_map[base] + out_suffix

    m_vis = _VISION_LAYER_RE.match(base)
    if m_vis:
        v_idx, v_sub = m_vis.group(1), m_vis.group(2)
        for src, dst in (
            ("attention.wq.", "attention.q_proj."),
            ("attention.wk.", "attention.k_proj."),
            ("attention.wv.", "attention.v_proj."),
            ("attention.wo.", "attention.o_proj."),
        ):
            if v_sub.startswith(src):
                v_sub = dst + v_sub[len(src) :]
                break
        return f"model.vision_tower.layers.{v_idx}.{v_sub}{out_suffix}"

    m_mtp = _MTP_KEY_RE.match(base)
    if m_mtp:
        mtp_idx, sub = m_mtp.group(1), m_mtp.group(2)
        if sub.startswith(("attention.", "attention_norm.")):
            mapped_sub = _map_mixer_subkey(sub)
        else:
            mapped_sub = _map_ffn_subkey(sub)
        return f"mtp.layers.{mtp_idx}.{mapped_sub}{out_suffix}"

    m_lay = _LAYER_KEY_RE.match(base)
    if m_lay:
        sub_idx = int(m_lay.group(1))
        sub = m_lay.group(2)
        if sub.startswith(("attention.", "attention_connection.", "attention_norm.")):
            if sub_idx not in mixer_sub_to_block:
                raise KeyError(f"Unmapped mixer sublayer {sub_idx} for key {key}")
            blk = mixer_sub_to_block[sub_idx]
            return f"model.language_model.layers.{blk}.{_map_mixer_subkey(sub)}{out_suffix}"
        if sub_idx not in ffn_sub_to_block:
            raise KeyError(f"Unmapped FFN sublayer {sub_idx} for key {key}")
        blk = ffn_sub_to_block[sub_idx]
        return f"model.language_model.layers.{blk}.{_map_ffn_subkey(sub)}{out_suffix}"

    raise KeyError(f"Unrecognized Mistral NemoChonk key: {key}")


def build_key_mapping(
    params: dict[str, Any],
    keys: list[str] | tuple[str, ...],
) -> dict[str, str]:
    """Build complete old_key -> new_hf_key mapping and fail loudly on any unmapped or colliding key."""
    blocks = parse_hybrid_layer_pattern(str(params["hybrid_layer_pattern"]))
    mixer_map = {int(b["mixer_sublayer_idx"]): int(b["block_idx"]) for b in blocks}
    ffn_map: dict[int, int] = {}
    for b in blocks:
        blk = int(b["block_idx"])
        if b["ffn_type"] == "moe":
            # Mistral numbers shortcut-MoE sublayers with the preceding mixer index (shortcut_moe_pos1).
            ffn_map[int(b["mixer_sublayer_idx"])] = blk
        if b["ffn_sublayer_idx"] is not None:
            ffn_map.setdefault(int(b["ffn_sublayer_idx"]), blk)
    mapping: dict[str, str] = {}
    seen_dst: dict[str, str] = {}
    for k in keys:
        # In Mistral consolidated NemoChonk checkpoints, *.qscale_weight is a float32
        # block-32 scale (blk_absmax / 448) accompanying ALREADY full-scale BF16 weights.
        # Renaming it to .weight_scale causes exllamav3 apply_fp8_scales_ to rescale BF16 by ~1e-4.
        # Keep MXFP4 uint8 *.weight_scale tensors untouched.
        if k.endswith(".qscale_weight"):
            continue
        dst = map_mistral_nemochonk_key(k, mixer_map, ffn_map)
        if dst in seen_dst:
            raise ValueError(f"Key collision mapping both {seen_dst[dst]!r} and {k!r} -> {dst!r}")
        seen_dst[dst] = k
        mapping[k] = dst
    return mapping


def convert_mistral_nemochonk_to_hf(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    dry_run: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Stream-convert Mistral consolidated NemoChonk checkpoint into HF format without losing MXFP4/FP8 packing."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    params_path = src / "params.json"
    if not params_path.is_file():
        raise FileNotFoundError(f"Missing params.json in {src}")
    params = json.loads(params_path.read_text(encoding="utf-8"))
    hf_cfg = build_hf_nemochonk_config(params)

    idx_path = src / "consolidated.safetensors.index.json"
    if idx_path.is_file():
        raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = {str(k): str(v) for k, v in raw_idx.get("weight_map", {}).items()}
    else:
        weight_map = {}
        from safetensors import safe_open

        for shard in sorted(src.glob("consolidated*.safetensors")):
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in f.keys():  # noqa: SIM118
                    weight_map[str(k)] = shard.name

    if not weight_map:
        raise FileNotFoundError(f"No consolidated safetensors found in {src}")

    key_map = build_key_mapping(params, sorted(weight_map.keys()))
    qscale_dropped = sum(1 for k in weight_map if k.endswith(".qscale_weight"))

    if dry_run:
        return {
            "dry_run": True,
            "src_dir": str(src),
            "dst_dir": str(dst),
            "num_tensors": len(key_map),
            "num_qscale_dropped": qscale_dropped,
            "num_blocks": hf_cfg["num_hidden_layers"],
            "sample_mappings": dict(list(key_map.items())[:12]),
        }

    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")

    # Copy tokenizer/license metadata files if present.
    for fname in ("tekken.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "LICENSE.md"):
        sp = src / fname
        if sp.is_file():
            shutil.copy2(sp, dst / fname)

    from safetensors import safe_open
    from safetensors.torch import save_file

    by_shard: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if k not in key_map:
            continue
        by_shard.setdefault(sh, []).append(k)

    shards_sorted = sorted(by_shard.keys())
    new_weight_map: dict[str, str] = {}
    for idx, sh_name in enumerate(shards_sorted, start=1):
        out_name = f"model-{idx:05d}-of-{len(shards_sorted):05d}.safetensors"
        if log:
            log(f"converting shard {idx}/{len(shards_sorted)}: {sh_name} -> {out_name} ({len(by_shard[sh_name])} tensors)")
        tensors_out: dict[str, Any] = {}
        with safe_open(str(src / sh_name), framework="pt", device="cpu") as f:
            for old_k in by_shard[sh_name]:
                new_k = key_map[old_k]
                tensors_out[new_k] = f.get_tensor(old_k)
                new_weight_map[new_k] = out_name
        save_file(tensors_out, str(dst / out_name), metadata={"format": "pt"})
        tensors_out.clear()

    idx_out = {
        "metadata": {"converted_by": "pack-llama mistral_convert", "packed_mxfp4": True},
        "weight_map": new_weight_map,
    }
    (dst / "model.safetensors.index.json").write_text(json.dumps(idx_out, indent=2) + "\n", encoding="utf-8")

    return {
        "src_dir": str(src),
        "dst_dir": str(dst),
        "num_tensors": len(new_weight_map),
        "num_shards": len(shards_sorted),
        "num_qscale_dropped": qscale_dropped,
        "num_blocks": hf_cfg["num_hidden_layers"],
    }
