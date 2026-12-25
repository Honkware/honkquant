"""Tier 1: Architecture trait detection and model topology inspection with zero model-name hardcoding."""

from __future__ import annotations

import json
import os
import re
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .specs import ArchTrait, ModelTopology

_VISION_LAYER_RE = re.compile(
    r"(?:^|\.)(?:visual\.blocks|vision_tower\.[^.]+\.layers|vision_model\.encoder\.layers|v\.blk)\.(\d+)\."
)
_NORM_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|"
    r"post_feedforward_layernorm|final_layernorm|norm)\.weight$"
)
_MOE_TENSOR_RE = re.compile(r"(?:^|\.)(?:experts\.\d+|block_sparse_moe|routed_expert)")
_SSM_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:linear_attn|mamba|ssm|conv1d|A_log|dt_bias|in_proj_a|in_proj_b|in_proj_qkvz)(?:\.|$)"
)
_MLA_DSA_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:kv_a_proj|kv_b_proj|q_a_proj|index_qk_proj|indexer)(?:\.|$)"
)
_VIT_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:visual|vision_tower|vision_model|v\.blk|patch_embed)(?:\.|$)"
)
_SPEC_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:mtp|eh_proj|dflash|candidate_selector|(?:attention_conv|mlp_conv|conv)\.kernel_projection)(?:\.|$)"
)
_ATTN_GATE_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:self_attn|attn)\.(?:gate_proj|o_gate_proj|g_proj)(?:\.|$)"
)
_V_NORM_TENSOR_RE = re.compile(r"(?:^|\.)(?:v_norm|value_norm)(?:\.|$)")
_DFLASH_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:dflash|candidate_selector|(?:attention_conv|mlp_conv|conv)\.kernel_projection)(?:\.|$)"
)
_QSA_TENSOR_RE = re.compile(r"(?:^|\.)(?:index_qk_proj|indexer)(?:\.|$)")
_MTP_TENSOR_RE = re.compile(r"(?:^|\.)(?:mtp|eh_proj)(?:\.|$)")
_DFLY_TENSOR_RE = re.compile(r"(?:^|\.)(?:dfly_layers|dfly)(?:\.|$)")
_THINK_TOKEN_MARKERS = ("<think>", "</think>", "<thought>", "</thought>", "<|thought|>")
_DFLASH_DRAFT_ARCH_VERSION: dict[str, int] = {
    "DFlashDraftModel": 1,
    "DFlash2DraftModel": 2,
    "DFlashLagunaForCausalLM": 1,
    "MuseGlimmerAssistantModel": 1,
}


def detect_dflash_draft(
    raw: dict[str, Any],
    cfg: dict[str, Any],
    archs: Iterable[str],
    names: Iterable[str],
) -> tuple[bool, int]:
    """Detect whether a checkpoint is a standalone DFlash draft model and its version (1 or 2)."""
    for a in archs:
        ver = _DFLASH_DRAFT_ARCH_VERSION.get(str(a))
        if ver is not None:
            return True, ver
    name_list = list(names)
    dflash_cfg = (
        cfg.get("dflash_config")
        if isinstance(cfg.get("dflash_config"), dict)
        else (raw.get("dflash_config") if isinstance(raw.get("dflash_config"), dict) else {})
    )
    has_target_layer_ids = bool(
        cfg.get("target_layer_ids")
        or raw.get("target_layer_ids")
        or dflash_cfg.get("target_layer_ids")
    )
    has_top_fc = any(n in ("fc.weight", "encoder.fc.weight") for n in name_list)
    if has_top_fc and has_target_layer_ids:
        is_v2 = bool(
            dflash_cfg.get("selector_rank")
            or cfg.get("selector_rank")
            or raw.get("selector_rank")
            or dflash_cfg.get("conv_kernel_size")
            or cfg.get("conv_kernel_size")
            or any("candidate_selector" in n or "kernel_projection" in n for n in name_list)
        )
        return True, (2 if is_v2 else 1)
    return False, 0


def detect_dfly_mtp(
    raw: dict[str, Any],
    cfg: dict[str, Any],
    names: Iterable[str] = (),
) -> bool:
    """Detect whether DFly2 / DFly2-LC MTP is active (respecting dfly_num_hidden_layers=0)."""
    dfly_layers_cfg = cfg.get("dfly_num_hidden_layers", raw.get("dfly_num_hidden_layers"))
    if dfly_layers_cfg is not None:
        return int(dfly_layers_cfg or 0) > 0
    return any(_DFLY_TENSOR_RE.search(n) for n in names)


def read_safetensors_header(shard_path: Path | str) -> tuple[dict[str, Any], int]:
    """Read safetensors JSON header and data base offset without loading tensor payloads."""
    path = Path(shard_path)
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header length in {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"truncated safetensors header in {path}")
    return json.loads(hdr_bytes.decode("utf-8")), 8 + hdr_len


def _read_1d_tensor_mean(shard_path: Path, entry: dict[str, Any], data_base: int) -> float | None:
    """Read a small 1D F32/F16/BF16 tensor via os.pread and return its arithmetic mean."""
    dtype = str(entry.get("dtype", ""))
    shape = entry.get("shape") or []
    offsets = entry.get("data_offsets")
    if len(shape) != 1 or not offsets or len(offsets) != 2:
        return None
    n = int(shape[0])
    if n <= 0 or n > 65536:
        return None
    start, end = int(offsets[0]), int(offsets[1])
    nbytes = end - start
    if nbytes <= 0:
        return None

    fd = os.open(str(shard_path), os.O_RDONLY)
    try:
        raw = os.pread(fd, nbytes, data_base + start)
    finally:
        os.close(fd)

    if len(raw) != nbytes:
        return None
    if dtype == "F32" and nbytes == n * 4:
        vals = struct.unpack(f"<{n}f", raw)
        return sum(vals) / n
    if dtype == "F16" and nbytes == n * 2:
        vals = struct.unpack(f"<{n}e", raw)
        return sum(vals) / n
    if dtype == "BF16" and nbytes == n * 2:
        u16 = struct.unpack(f"<{n}H", raw)
        total = 0.0
        for v in u16:
            total += struct.unpack("<f", struct.pack("<I", v << 16))[0]
        return total / n
    return None


def _has_think_tokens(
    config: dict[str, Any],
    tokenizer_config: dict[str, Any] | None = None,
) -> bool:
    cfg = config.get("text_config", config)
    if any(
        cfg.get(k) or config.get(k)
        for k in ("think_start_token", "think_end_token", "think_token_id", "enable_thinking")
    ):
        return True
    if not tokenizer_config:
        return False

    serialized_parts: list[str] = []
    chat_tpl = tokenizer_config.get("chat_template")
    if isinstance(chat_tpl, str):
        serialized_parts.append(chat_tpl)
    elif isinstance(chat_tpl, list):
        serialized_parts.extend(str(item) for item in chat_tpl)

    add_special = tokenizer_config.get("additional_special_tokens")
    if isinstance(add_special, list):
        serialized_parts.extend(str(tok) for tok in add_special)

    added_dec = tokenizer_config.get("added_tokens_decoder")
    if isinstance(added_dec, dict):
        for meta in added_dec.values():
            if isinstance(meta, dict) and "content" in meta:
                serialized_parts.append(str(meta["content"]))

    blob = "\n".join(serialized_parts)
    return any(marker in blob for marker in _THINK_TOKEN_MARKERS)


def _extract_nope_and_sliding_layers(
    cfg: dict[str, Any],
    num_layers: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    layer_types = cfg.get("layer_types") or []
    nope_layers: list[int] = []
    sliding_layers: list[int] = []
    full_layers: list[int] = []
    has_non_full = False

    for idx, lt in enumerate(layer_types):
        lts = str(lt).lower()
        if "sliding" in lts:
            sliding_layers.append(idx)
            has_non_full = True
        elif any(tag in lts for tag in ("linear", "mamba", "delta", "ssm", "recurrent", "gdn")):
            has_non_full = True
        if "nope" in lts:
            nope_layers.append(idx)
        elif "full" in lts or "global" in lts:
            full_layers.append(idx)

    # Explicit no_rope_layers (either 0/1 mask of length num_layers or explicit layer index list).
    if not nope_layers and cfg.get("no_rope_layers") is not None:
        raw_nrl = cfg["no_rope_layers"]
        if isinstance(raw_nrl, list) and raw_nrl:
            if len(raw_nrl) == num_layers and all(
                isinstance(x, (bool, int)) and x in (0, 1, True, False) for x in raw_nrl
            ):
                nope_layers = [i for i, flag in enumerate(raw_nrl) if not flag]
            else:
                nope_layers = [int(i) for i in raw_nrl if isinstance(i, int) and 0 <= i < num_layers]

    if not nope_layers and (cfg.get("nope_layer_interval") or cfg.get("no_rope_layer_interval")):
        iv = int(cfg.get("nope_layer_interval") or cfg.get("no_rope_layer_interval"))
        if iv > 0:
            nope_layers = [i for i in range(num_layers) if (i + 1) % iv == 0]

    # Hybrid layer_types mixing full_attention with linear_attention or sliding_attention:
    # the full_attention layers are the global anchor / NoPE-protected layers.
    if not nope_layers and full_layers and has_non_full:
        nope_layers = full_layers

    # Hybrid layer_rope_theta containing 0/0.0 alongside positive floats marks NoPE global layers.
    if not nope_layers:
        raw_thetas = cfg.get("layer_rope_theta")
        if (
            isinstance(raw_thetas, list)
            and len(raw_thetas) == num_layers
            and num_layers > 0
            and any(isinstance(t, (int, float)) and float(t) == 0.0 for t in raw_thetas)
            and any(isinstance(t, (int, float)) and float(t) > 0.0 for t in raw_thetas)
        ):
            nope_layers = [
                i for i, t in enumerate(raw_thetas) if isinstance(t, (int, float)) and float(t) == 0.0
            ]

    if not nope_layers and cfg.get("nope") == "nope" and num_layers > 0:
        nope_layers = list(range(num_layers))

    if not sliding_layers and cfg.get("sliding_window") and cfg.get("sliding_window_pattern"):
        pat = int(cfg["sliding_window_pattern"])
        if pat > 1 and num_layers > 0:
            sliding_layers = [i for i in range(num_layers) if (i + 1) % pat != 0]

    return tuple(sorted(set(nope_layers))), tuple(sorted(set(sliding_layers)))


def detect_traits(
    config: dict[str, Any],
    tensor_names: Iterable[str] = (),
    *,
    tokenizer_config: dict[str, Any] | None = None,
    norm_weight_means: Iterable[float] | None = None,
) -> ArchTrait:
    """Detect composable ArchTrait flags purely from structural config and tensor names."""
    cfg = config.get("text_config", config)
    moe_cfg = cfg.get("moe") if isinstance(cfg.get("moe"), dict) else {}
    names = list(tensor_names)
    traits = ArchTrait.NONE

    num_layers = int(cfg.get("num_hidden_layers", cfg.get("n_layers", cfg.get("n_layer", 0))) or 0)
    nope_layers, sliding_layers = _extract_nope_and_sliding_layers(cfg, num_layers)
    layer_types = cfg.get("layer_types") or []
    hybrid_pat = str(cfg.get("hybrid_layer_pattern", ""))

    # DENSE_GLOBAL_SLID: mixes sliding/local attention with full/global attention.
    has_full_in_types = any(
        "full" in str(lt).lower() or "global" in str(lt).lower() for lt in layer_types
    )
    if (sliding_layers and (has_full_in_types or (num_layers > 0 and len(sliding_layers) < num_layers))) or (
        bool(cfg.get("sliding_window")) and bool(nope_layers)
    ):
        traits |= ArchTrait.DENSE_GLOBAL_SLID

    # SPARSE_MOE: multiple routed experts in config or tensor names.
    num_experts = int(
        cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("moe_num_experts")
        or moe_cfg.get("num_experts")
        or 1
    )
    if num_experts > 1 or any(_MOE_TENSOR_RE.search(n) for n in names):
        traits |= ArchTrait.SPARSE_MOE

    # RECURRENT_SSM: GDN, Mamba/Mamba2, DeltaNet, or linear attention layers.
    has_ssm = (
        any(
            any(tag in str(lt).lower() for tag in ("linear", "mamba", "delta", "ssm", "gdn", "recurrent"))
            for lt in layer_types
        )
        or any(ch in hybrid_pat for ch in ("M", "L", "G"))
        or bool(
            cfg.get("gdp_n_qk_heads")
            or cfg.get("linear_num_key_heads")
            or cfg.get("linear_num_value_heads")
            or cfg.get("mamba_d_state")
            or cfg.get("ssm_state_size")
            or cfg.get("state_size")
            or cfg.get("d_state")
        )
        or any(_SSM_TENSOR_RE.search(n) for n in names)
    )
    if has_ssm:
        traits |= ArchTrait.RECURRENT_SSM

    # MLA_DSA: Multi-head Latent Attention or DeepSeek/QSA sparse attention indexer.
    has_mla_dsa = (
        int(cfg.get("kv_lora_rank", 0) or 0) > 0
        or int(cfg.get("q_lora_rank", 0) or 0) > 0
        or bool(
            cfg.get("index_n_heads")
            or cfg.get("indexer_n_heads")
            or cfg.get("dsa_n_heads")
            or cfg.get("dsa")
            or cfg.get("qsa_indexer")
            or cfg.get("sparse_attention")
        )
        or any(_MLA_DSA_TENSOR_RE.search(n) for n in names)
    )
    if has_mla_dsa:
        traits |= ArchTrait.MLA_DSA

    # SPIKY_VIT: Vision encoder / ViT blocks.
    has_vit = (
        bool(config.get("vision_config") or cfg.get("vision_encoder") or config.get("visual"))
        or any(_VIT_TENSOR_RE.search(n) for n in names)
    )
    if has_vit:
        traits |= ArchTrait.SPIKY_VIT

    # SPECULATIVE_HEAD: MTP or DFlash-2 draft heads (or standalone DFlash draft models).
    archs = config.get("architectures") or cfg.get("architectures") or []
    is_dflash_draft, _ = detect_dflash_draft(config, cfg, archs, names)
    has_dfly_mtp = detect_dfly_mtp(config, cfg, names)
    has_spec = (
        is_dflash_draft
        or has_dfly_mtp
        or int(cfg.get("num_nextn_predict_layers", 0) or 0) > 0
        or int(cfg.get("mtp_num_hidden_layers", 0) or 0) > 0
        or bool(cfg.get("mtp") or cfg.get("has_mtp") or cfg.get("dflash_config") or config.get("dflash_config"))
        or any(_SPEC_TENSOR_RE.search(n) and not _DFLY_TENSOR_RE.search(n) for n in names)
    )
    if has_spec:
        traits |= ArchTrait.SPECULATIVE_HEAD

    # HAS_ATTN_GATE: full_gate=True, attn_output_gate, headwise_gate, or self_attn.gate_proj.
    has_attn_gate = (
        bool(
            cfg.get("full_gate")
            or cfg.get("attn_output_gate")
            or cfg.get("headwise_gate")
            or cfg.get("headwise_attn_output_gate")
            or cfg.get("use_attn_gate")
        )
        or any(_ATTN_GATE_TENSOR_RE.search(n) for n in names)
    )
    if has_attn_gate:
        traits |= ArchTrait.HAS_ATTN_GATE

    # HAS_V_NORM: explicit V-norm flag or v_norm tensor.
    has_v_norm = (
        bool(cfg.get("v_norm") or cfg.get("use_v_norm") or cfg.get("value_norm"))
        or any(_V_NORM_TENSOR_RE.search(n) for n in names)
    )
    if has_v_norm:
        traits |= ArchTrait.HAS_V_NORM

    # HAS_ONE_PLUS_W: (1 + w) RMSNorm parameterization via config or norm weight mean < 0.35.
    has_one_plus_w = bool(
        cfg.get("rms_norm_offset")
        or cfg.get("one_plus_weight")
        or cfg.get("norm_add_unit_offset")
    )
    if not has_one_plus_w and norm_weight_means is not None:
        means = [float(m) for m in norm_weight_means]
        if means and any(abs(m) < 0.35 for m in means):
            has_one_plus_w = True
    if has_one_plus_w:
        traits |= ArchTrait.HAS_ONE_PLUS_W

    # HAS_THINK_TOKENS: reasoning / thinking tokens in config or tokenizer_config.
    if _has_think_tokens(config, tokenizer_config):
        traits |= ArchTrait.HAS_THINK_TOKENS

    return traits


def _scan_dir_metadata(model_dir: Path) -> tuple[list[str], list[float]]:
    """Collect tensor names and up to 4 norm weight means from safetensors headers."""
    tensor_names: list[str] = []
    norm_means: list[float] = []

    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        idx_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = idx_data.get("weight_map") or {}
        tensor_names = list(weight_map.keys())
        # Sample up to 4 norm tensors directly from their shard files.
        shard_cache: dict[str, tuple[dict[str, Any], int]] = {}
        for name in tensor_names:
            if len(norm_means) >= 4:
                break
            if not _NORM_TENSOR_RE.search(name):
                continue
            shard_name = weight_map[name]
            shard_path = model_dir / shard_name
            if not shard_path.exists():
                continue
            if shard_name not in shard_cache:
                shard_cache[shard_name] = read_safetensors_header(shard_path)
            hdr, base = shard_cache[shard_name]
            if name in hdr:
                mean_val = _read_1d_tensor_mean(shard_path, hdr[name], base)
                if mean_val is not None:
                    norm_means.append(mean_val)
        return tensor_names, norm_means

    for shard_path in sorted(model_dir.glob("*.safetensors")):
        hdr, base = read_safetensors_header(shard_path)
        for name, entry in hdr.items():
            if name == "__metadata__":
                continue
            tensor_names.append(name)
            if len(norm_means) < 4 and _NORM_TENSOR_RE.search(name):
                mean_val = _read_1d_tensor_mean(shard_path, entry, base)
                if mean_val is not None:
                    norm_means.append(mean_val)

    return tensor_names, norm_means


def inspect_topology(
    model_dir: Path | str | dict[str, Any],
    tensor_names: Iterable[str] = (),
    *,
    tokenizer_config: dict[str, Any] | None = None,
) -> ModelTopology:
    """Inspect a checkpoint directory or config dict and return a complete ModelTopology."""
    norm_means: list[float] = []
    names = list(tensor_names)
    tok_cfg = tokenizer_config

    if isinstance(model_dir, dict):
        raw = model_dir
    else:
        path = Path(model_dir)
        if path.is_dir():
            cfg_file = path / "config.json"
            if not cfg_file.exists() and (path / "params.json").exists():
                cfg_file = path / "params.json"
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            if tok_cfg is None:
                tok_file = path / "tokenizer_config.json"
                if tok_file.exists():
                    tok_cfg = json.loads(tok_file.read_text(encoding="utf-8"))
            if not names:
                names, norm_means = _scan_dir_metadata(path)
        else:
            raw = json.loads(path.read_text(encoding="utf-8"))

    cfg = raw.get("text_config", raw)
    archs = raw.get("architectures") or cfg.get("architectures") or []
    arch = str(archs[0]) if archs else str(cfg.get("model_type", "unknown"))
    moe_cfg = cfg.get("moe") if isinstance(cfg.get("moe"), dict) else {}

    num_layers = int(cfg.get("num_hidden_layers", cfg.get("n_layers", cfg.get("n_layer", 0))) or 0)
    hidden = int(cfg.get("hidden_size", cfg.get("dim", cfg.get("n_embd", 0))) or 0)
    interm = int(
        cfg.get(
            "intermediate_size",
            cfg.get("hidden_dim", cfg.get("moe_intermediate_size", moe_cfg.get("expert_hidden_dim", hidden * 4))),
        )
        or 0
    )
    vocab = int(cfg.get("vocab_size", 0) or 0)
    num_q = int(cfg.get("num_attention_heads", cfg.get("n_heads", 1)) or 1)
    num_kv = int(cfg.get("num_key_value_heads", cfg.get("n_kv_heads", num_q)) or num_q)
    head_dim = int(cfg.get("head_dim", hidden // max(1, num_q)) or (hidden // max(1, num_q)))

    num_experts = int(
        cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("moe_num_experts")
        or moe_cfg.get("num_experts")
        or 1
    )
    k_experts = int(
        cfg.get("num_experts_per_tok")
        or cfg.get("moe_num_experts_per_tok")
        or moe_cfg.get("num_experts_per_tok")
        or cfg.get("top_k", 1)
        or 1
    )
    has_shared = bool(
        cfg.get("shared_expert_intermediate_size")
        or cfg.get("n_shared_experts")
        or cfg.get("moe_num_shared_experts")
        or moe_cfg.get("num_shared_experts")
        or cfg.get("has_shared_expert")
        or any("shared_expert" in n for n in names)
    )

    kv_lora = int(cfg.get("kv_lora_rank", 0) or 0)
    q_lora = int(cfg.get("q_lora_rank", 0) or 0)
    has_mla = kv_lora > 0 or any("kv_a_proj" in n for n in names)

    nope_layers, sliding_layers = _extract_nope_and_sliding_layers(cfg, num_layers)
    traits = detect_traits(
        raw,
        names,
        tokenizer_config=tok_cfg,
        norm_weight_means=norm_means if norm_means else None,
    )

    vision_cfg = (
        raw.get("vision_config")
        if isinstance(raw.get("vision_config"), dict)
        else (cfg.get("vision_encoder") if isinstance(cfg.get("vision_encoder"), dict) else {})
    )
    num_vision_layers = int(
        vision_cfg.get("depth")
        or vision_cfg.get("num_hidden_layers")
        or vision_cfg.get("num_layers")
        or 0
    )
    if num_vision_layers == 0 and names:
        vis_idxs: set[int] = set()
        for n in names:
            m = _VISION_LAYER_RE.search(n)
            if m:
                vis_idxs.add(int(m.group(1)))
        if vis_idxs:
            num_vision_layers = max(vis_idxs) + 1

    has_qk_norm = bool(
        cfg.get("qk_layernorm")
        or cfg.get("use_qk_norm")
        or any("q_norm" in n or "k_norm" in n for n in names)
    )
    has_v_norm = bool(traits & ArchTrait.HAS_V_NORM)
    has_full_gate = bool(
        cfg.get("full_gate")
        or cfg.get("attn_output_gate")
        or any(_ATTN_GATE_TENSOR_RE.search(n) for n in names)
    )
    has_headwise_gate = bool(cfg.get("headwise_gate") or cfg.get("headwise_attn_output_gate"))
    has_gdn = bool(traits & ArchTrait.RECURRENT_SSM) or isinstance(cfg.get("gdp"), dict)
    is_dflash_draft, dflash_version = detect_dflash_draft(raw, cfg, archs, names)
    has_dflash2 = (not is_dflash_draft) and bool(
        cfg.get("dflash_config")
        or raw.get("dflash_config")
        or any(_DFLASH_TENSOR_RE.search(n) for n in names)
    )
    has_ple = bool(cfg.get("ple_dim") or cfg.get("attn_residual"))
    residual_cfg = cfg.get("residual") if isinstance(cfg.get("residual"), dict) else {}
    has_mhc = bool(
        cfg.get("hc_mult")
        or cfg.get("hc_count")
        or cfg.get("hyper_connections")
        or cfg.get("wide_residual_num_streams")
        or isinstance(cfg.get("wide_residual"), dict)
        or isinstance(residual_cfg.get("wide_residual"), dict)
        or any(
            k in n
            for n in names
            for k in (".mhc.", "hyper_connection", "attention_connection", "ffn_connection", "wide_residual")
        )
    )
    has_qsa = bool(
        cfg.get("index_n_heads")
        or cfg.get("indexer_n_heads")
        or cfg.get("dsa_n_heads")
        or cfg.get("dsa")
        or cfg.get("qsa_indexer")
        or cfg.get("sparse_attention")
        or any(_QSA_TENSOR_RE.search(n) for n in names)
    )
    has_dfly_mtp = detect_dfly_mtp(raw, cfg, names)
    has_mtp = has_dfly_mtp or bool(
        int(cfg.get("num_nextn_predict_layers", 0) or 0) > 0
        or int(cfg.get("mtp_num_hidden_layers", 0) or 0) > 0
        or cfg.get("mtp")
        or cfg.get("has_mtp")
        or any(_MTP_TENSOR_RE.search(n) and not _DFLY_TENSOR_RE.search(n) for n in names)
    )
    has_vision = bool(traits & ArchTrait.SPIKY_VIT) or num_vision_layers > 0
    has_think = bool(traits & ArchTrait.HAS_THINK_TOKENS)
    has_one_plus_w = bool(traits & ArchTrait.HAS_ONE_PLUS_W)

    act_fn = str(cfg.get("ffn_type", cfg.get("hidden_act", cfg.get("activation_function", "silu")))).lower()
    act_limit = float(
        cfg.get("squared_relu_tanh_clamp_scale", cfg.get("act_limit", cfg.get("swiglu_limit", 0.0))) or 0.0
    )
    partial_rotary = float(cfg.get("partial_rotary_factor", 1.0) or 1.0)

    return ModelTopology(
        arch=arch,
        num_layers=num_layers,
        hidden_size=hidden,
        intermediate_size=interm,
        vocab_size=vocab,
        head_dim=head_dim,
        num_q_heads=num_q,
        num_kv_heads=num_kv,
        num_experts=num_experts,
        num_experts_per_tok=k_experts,
        has_shared_expert=has_shared,
        has_qk_norm=has_qk_norm,
        has_v_norm=has_v_norm,
        has_full_gate=has_full_gate,
        has_headwise_gate=has_headwise_gate,
        has_mla=has_mla,
        kv_lora_rank=kv_lora,
        q_lora_rank=q_lora,
        has_gdn_or_mamba=has_gdn,
        has_dflash2=has_dflash2,
        is_dflash_draft=is_dflash_draft,
        dflash_version=dflash_version,
        has_ple_or_attn_res=has_ple,
        has_mhc=has_mhc,
        has_qsa_indexer=has_qsa,
        has_mtp=has_mtp,
        has_dfly_mtp=has_dfly_mtp,
        has_vision=has_vision,
        num_vision_layers=num_vision_layers,
        has_think_tokens=has_think,
        has_one_plus_w=has_one_plus_w,
        act_limit=act_limit,
        activation_fn=act_fn,
        nope_layers=nope_layers,
        sliding_layers=sliding_layers,
        partial_rotary_factor=partial_rotary,
        traits=traits,
    )
