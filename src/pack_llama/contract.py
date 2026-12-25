"""FR1: Stock exllamav3 v1.7.5 binary contract, topology detection, and safe shard patcher."""

from __future__ import annotations

import json
import os
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .specs import ModelTopology
from .traits import detect_dflash_draft, detect_dfly_mtp

METHOD_ID = "pack_llama_v2"
LEGACY_METHOD_IDS: frozenset[str] = frozenset({"honkquant_v1"})
SUPPORTED_METHOD_IDS: frozenset[str] = frozenset({METHOD_ID, *LEGACY_METHOD_IDS})
CODEBOOK_LOCK = "mul1"
GLIMMER_EOS_TOKEN_ID = 200008
# Exact std of the 65,536-state mul1 Irwin-Hall codebook (stock quantize.py uses 3inst's 1.24371).
MUL1_CODEBOOK_STD = 1.00031
VALID_EXL3_BITS: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0)
HALF_INT_BITS: frozenset[float] = frozenset({1.5, 2.5, 3.5})

# Adding a new .bias to any of these breaks MultiLinear, SlicedMultiLinear, or fused MoE in v1.7.5.
_FORBIDDEN_NEW_BIAS_RE = re.compile(
    r"(^|\.)(q_proj|k_proj|v_proj|g_proj|o_gate_proj|gate_proj|up_proj|qkv_proj|qkvz_proj|in_proj|in_proj_qkv|in_proj_z|w1|w3)\.bias$"
    r"|\.experts\.\d+\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.bias$"
)
_SAFE_NEW_BIAS_RE = re.compile(
    r"(^|\.)(o_proj|out_proj|down_proj|shared_experts\.down_proj|shared_w2|w2"
    r"|routed_expert_down_proj|routed_expert_up_proj|lm_head"
    r"|conv1d|in_proj_a|in_proj_b|beta_proj|decay_proj)\.bias$"
)
_INTERM_BIAS_LEAVES: frozenset[str] = frozenset(
    {"q_proj", "k_proj", "v_proj", "g_proj", "o_gate_proj", "gate_proj", "up_proj", "in_proj_qkv", "in_proj_z", "w1", "w3"}
)
_OUTPUT_BIAS_LEAVES: frozenset[str] = frozenset({"o_proj", "out_proj", "down_proj", "w2", "shared_w2"})

_SAFETENSORS_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "I8": torch.int8,
}
if hasattr(torch, "float8_e4m3fn"):
    _SAFETENSORS_DTYPE_TO_TORCH["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _SAFETENSORS_DTYPE_TO_TORCH["F8_E5M2"] = torch.float8_e5m2


def inspect_model_topology(config_source: Path | str | dict[str, Any]) -> ModelTopology:
    tensor_names: list[str] = []
    if isinstance(config_source, dict):
        raw = config_source
    else:
        path = Path(config_source)
        if path.is_dir():
            cfg_file = path / "config.json"
            if not cfg_file.exists() and (path / "params.json").exists():
                cfg_file = path / "params.json"
            idx_file = path / "model.safetensors.index.json"
            if idx_file.exists():
                try:
                    idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
                    tensor_names = list((idx_data.get("weight_map") or {}).keys())
                except (OSError, json.JSONDecodeError):
                    tensor_names = []
            else:
                for shard in sorted(path.glob("*.safetensors")):
                    try:
                        hdr, _ = read_safetensors_header(shard)
                        tensor_names.extend(k for k in hdr if k != "__metadata__")
                    except (OSError, ValueError, json.JSONDecodeError):
                        continue
        else:
            cfg_file = path
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))

    cfg = raw.get("text_config", raw)
    archs = raw.get("architectures") or cfg.get("architectures") or []
    arch = str(archs[0]) if archs else str(cfg.get("model_type", "unknown"))
    arch_low = arch.lower()
    mtype = str(cfg.get("model_type", "")).lower()
    moe_cfg = cfg.get("moe") if isinstance(cfg.get("moe"), dict) else {}

    num_layers = int(cfg.get("num_hidden_layers", cfg.get("n_layers", cfg.get("n_layer", 0))))
    hidden = int(cfg.get("hidden_size", cfg.get("dim", cfg.get("n_embd", 0))))
    interm = int(
        cfg.get(
            "intermediate_size",
            cfg.get("hidden_dim", cfg.get("moe_intermediate_size", moe_cfg.get("expert_hidden_dim", hidden * 4))),
        )
    )
    vocab = int(cfg.get("vocab_size", 0))
    num_q = int(cfg.get("num_attention_heads", cfg.get("n_heads", 1)))
    num_kv = int(cfg.get("num_key_value_heads", cfg.get("n_kv_heads", num_q)))
    head_dim = int(cfg.get("head_dim", hidden // max(1, num_q)))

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
    )
    has_shared = bool(
        cfg.get("shared_expert_intermediate_size")
        or cfg.get("n_shared_experts")
        or cfg.get("moe_num_shared_experts")
        or moe_cfg.get("num_shared_experts")
        or cfg.get("has_shared_expert")
    )

    kv_lora = int(cfg.get("kv_lora_rank", 0) or 0)
    q_lora = int(cfg.get("q_lora_rank", 0) or 0)
    has_mla = kv_lora > 0 or ("deepseek" in mtype and kv_lora > 0)

    layer_types = cfg.get("layer_types") or []
    hybrid_pat = str(cfg.get("hybrid_layer_pattern", ""))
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
        if "nope" in lts or ("full_attention" in lts and cfg.get("nope_layer_interval")):
            nope_layers.append(idx)
        elif "full" in lts or "global" in lts:
            full_layers.append(idx)
    if not nope_layers and cfg.get("no_rope_layers"):
        nope_layers = [int(i) for i, flag in enumerate(cfg["no_rope_layers"]) if not flag]
    if not nope_layers and cfg.get("nope_layer_interval"):
        iv = int(cfg["nope_layer_interval"])
        nope_layers = [i for i in range(num_layers) if (i + 1) % iv == 0]
    if not nope_layers and full_layers and has_non_full:
        nope_layers = full_layers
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
        if hybrid_pat and "*" in hybrid_pat:
            block_i = -1
            stars: list[int] = []
            for ch in hybrid_pat:
                if ch in ("M", "*"):
                    block_i += 1
                    if ch == "*":
                        stars.append(block_i)
            nope_layers = stars
        else:
            nope_layers = list(range(num_layers))

    has_gdn = (
        any("linear" in str(lt).lower() or "mamba" in str(lt).lower() or "delta" in str(lt).lower() for lt in layer_types)
        or "M" in hybrid_pat
        or bool(cfg.get("gdp_n_qk_heads"))
        or isinstance(cfg.get("gdp"), dict)
        or "mamba" in arch_low
        or "nemotronh" in arch_low
        or "nemochonk" in arch_low
        or "qwen3_5" in mtype
        or "qwen3_next" in mtype
    )
    has_qk_norm = bool(
        cfg.get("qk_layernorm")
        or cfg.get("use_qk_norm")
        or "qwen3" in mtype
        or "gemma3" in mtype
        or "gemma4" in mtype
        or "glimmer" in arch_low
    )
    has_v_norm = bool(cfg.get("v_norm") or "gemma4" in mtype)
    has_full_gate = bool(cfg.get("attn_output_gate") or cfg.get("full_gate") or "qwen3_5" in mtype)
    has_headwise_gate = bool(cfg.get("headwise_gate") or cfg.get("headwise_attn_output_gate"))
    is_dflash_draft, dflash_version = detect_dflash_draft(raw, cfg, archs, tensor_names)
    has_dflash2 = (not is_dflash_draft) and bool(
        cfg.get("dflash_config") or raw.get("dflash_config") or "dflash" in arch_low or "glimmer" in arch_low
    )
    has_ple = bool(cfg.get("ple_dim") or cfg.get("attn_residual") or "inkling" in arch_low)
    residual_cfg = cfg.get("residual") if isinstance(cfg.get("residual"), dict) else {}
    has_mhc = bool(
        cfg.get("hc_mult")
        or cfg.get("hc_count")
        or cfg.get("hyper_connections")
        or cfg.get("wide_residual_num_streams")
        or isinstance(cfg.get("wide_residual"), dict)
        or isinstance(residual_cfg.get("wide_residual"), dict)
    )
    has_qsa = bool(
        cfg.get("index_n_heads")
        or cfg.get("indexer_n_heads")
        or cfg.get("dsa_n_heads")
        or cfg.get("dsa")
        or cfg.get("qsa_indexer")
        or cfg.get("sparse_attention")
        or "qsa" in arch_low
        or "nemochonk" in arch_low
        or "qwen4" in mtype
        or "qwen3_8" in mtype
    )
    has_dfly_mtp = detect_dfly_mtp(raw, cfg, tensor_names)
    has_mtp = has_dfly_mtp or bool(
        int(cfg.get("num_nextn_predict_layers", 0) or 0) > 0
        or cfg.get("mtp_num_hidden_layers")
        or cfg.get("mtp")
        or cfg.get("has_mtp")
    )
    has_vision = bool(raw.get("vision_config") or cfg.get("vision_encoder"))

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
        act_limit=act_limit,
        activation_fn=act_fn,
        nope_layers=tuple(sorted(set(nope_layers))),
        sliding_layers=tuple(sorted(set(sliding_layers))),
        partial_rotary_factor=partial_rotary,
    )


def allow_global_r1(topo: ModelTopology) -> bool:
    """Global R1 breaks DFlash-2 taps, DFly MTP taps, PLE/AttnResidual, DSA LayerNorm, and mHC/GatedResidual."""
    return not (
        topo.has_dflash2
        or topo.is_dflash_draft
        or topo.has_dfly_mtp
        or topo.has_ple_or_attn_res
        or topo.has_qsa_indexer
        or topo.has_mhc
    )


def min_cal_seqlen(topo: ModelTopology) -> int:
    """Stock v1.7.5 attn.py:1032 skips QSA indexer when seqlen <= 2051; require >= 4096."""
    return 4096 if topo.has_qsa_indexer else 2048


def is_safe_new_bias_key(key: str) -> bool:
    if _FORBIDDEN_NEW_BIAS_RE.search(key):
        return False
    return bool(_SAFE_NEW_BIAS_RE.search(key))


def read_safetensors_header(shard_path: Path) -> tuple[dict[str, Any], int]:
    """Return (header_dict, data_base_offset) without mapping tensor payloads."""
    with open(shard_path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header length in {shard_path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"truncated safetensors header in {shard_path}")
    return json.loads(hdr_bytes.decode("utf-8")), 8 + hdr_len


def patch_tensor_in_place(
    shard_path: Path | str,
    key: str,
    tensor: torch.Tensor,
    header_cache: dict[Path, tuple[dict[str, Any], int]] | None = None,
) -> None:
    """Overwrite a single tensor's bytes in place inside an existing safetensors shard."""
    path = Path(shard_path)
    if header_cache is not None and path in header_cache:
        header, base = header_cache[path]
    else:
        header, base = read_safetensors_header(path)
        if header_cache is not None:
            header_cache[path] = (header, base)

    if key not in header:
        raise KeyError(f"tensor {key!r} not found in {path}")
    meta = header[key]
    expected_dtype = _SAFETENSORS_DTYPE_TO_TORCH.get(meta["dtype"])
    if expected_dtype is None:
        raise ValueError(f"unsupported safetensors dtype {meta['dtype']!r} for {key}")
    if list(tensor.shape) != list(meta["shape"]):
        raise ValueError(f"shape mismatch for {key}: got {list(tensor.shape)}, expected {meta['shape']}")

    start, end = meta["data_offsets"]
    expected_nbytes = end - start
    arr = tensor.detach().to(device="cpu", dtype=expected_dtype).contiguous()
    # numpy does not support bfloat16 directly; view raw bytes via uint8.
    raw = arr.view(torch.uint8).numpy().tobytes()
    if len(raw) != expected_nbytes:
        raise ValueError(f"byte length mismatch for {key}: got {len(raw)}, expected {expected_nbytes}")

    fd = os.open(path, os.O_RDWR)
    try:
        written = os.pwrite(fd, raw, base + start)
        if written != expected_nbytes:
            raise OSError(f"short pwrite for {key}: {written} != {expected_nbytes}")
        os.fsync(fd)
    finally:
        os.close(fd)


def patch_tensors_in_place_batched(
    shard_path: Path | str,
    updates: dict[str, torch.Tensor],
    header_cache: dict[Path, tuple[dict[str, Any], int]] | None = None,
) -> int:
    """Overwrite multiple tensors in place inside one safetensors shard with a single fsync."""
    if not updates:
        return 0
    path = Path(shard_path)
    if header_cache is not None and path in header_cache:
        header, base = header_cache[path]
    else:
        header, base = read_safetensors_header(path)
        if header_cache is not None:
            header_cache[path] = (header, base)

    prepared: list[tuple[str, int, bytes]] = []
    for key, tensor in updates.items():
        if key not in header:
            raise KeyError(f"tensor {key!r} not found in {path}")
        meta = header[key]
        expected_dtype = _SAFETENSORS_DTYPE_TO_TORCH.get(meta["dtype"])
        if expected_dtype is None:
            raise ValueError(f"unsupported safetensors dtype {meta['dtype']!r} for {key}")
        if list(tensor.shape) != list(meta["shape"]):
            raise ValueError(f"shape mismatch for {key}: got {list(tensor.shape)}, expected {meta['shape']}")
        start, end = meta["data_offsets"]
        expected_nbytes = end - start
        arr = tensor.detach().to(device="cpu", dtype=expected_dtype).contiguous()
        raw = arr.view(torch.uint8).numpy().tobytes()
        if len(raw) != expected_nbytes:
            raise ValueError(f"byte length mismatch for {key}: got {len(raw)}, expected {expected_nbytes}")
        prepared.append((key, base + start, raw))

    fd = os.open(path, os.O_RDWR)
    try:
        for key, offset, raw in prepared:
            written = os.pwrite(fd, raw, offset)
            if written != len(raw):
                raise OSError(f"short pwrite for {key}: {written} != {len(raw)}")
        os.fsync(fd)
    finally:
        os.close(fd)
    return len(prepared)


def _infer_exl3_bits(trellis_shape: list[int]) -> float:
    # trellis shape is [K/16, N/16, 16 * K_bits] stored as int16 (for half-bits, last dim is 16*K_bits).
    if len(trellis_shape) != 3:
        return 0.0
    return round(trellis_shape[2] / 16.0, 2)


def check_glimmer_eos(config: dict[str, Any]) -> bool:
    """Verify that a Glimmer config includes required EOS token id 200008."""
    eos = config.get("eos_token_id")
    if isinstance(eos, int):
        return eos == GLIMMER_EOS_TOKEN_ID
    if isinstance(eos, (list, tuple)):
        return GLIMMER_EOS_TOKEN_ID in eos
    return False


def _is_glimmer_checkpoint(root: Path, topo: ModelTopology | None) -> bool:
    if topo is not None and topo.is_dflash_draft:
        return False
    if topo is not None and "glimmer" in topo.arch.lower():
        return True
    cfg_path = root / "config.json"
    if not cfg_path.exists():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    mtype = str(raw.get("model_type", "")).lower()
    arch_list = [str(a).lower() for a in (raw.get("architectures") or [])]
    if any("assistant" in a for a in arch_list):
        return False
    archs = " ".join(arch_list)
    return "glimmer" in mtype or "glimmer" in archs


def validate_export_contract(
    out_dir: Path | str,
    topo: ModelTopology | None = None,
    base_bias_keys: frozenset[str] | set[str] | None = None,
    require_provenance: bool = True,
) -> list[str]:
    """Inspect exported safetensors headers and config; return list of contract violations."""
    root = Path(out_dir)
    errors: list[str] = []

    qcfg_path = root / "quantization_config.json"
    if require_provenance:
        if not qcfg_path.exists():
            errors.append("missing quantization_config.json")
        else:
            qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
            method_tag = qcfg.get("pack_llama_method") or qcfg.get("honkquant_method")
            if method_tag not in SUPPORTED_METHOD_IDS:
                errors.append(
                    f"quantization_config.json method={method_tag!r}, "
                    f"expected one of {sorted(SUPPORTED_METHOD_IDS)}"
                )

    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        errors.append(f"no .safetensors files found in {root}")
        return errors

    all_meta: dict[str, dict[str, Any]] = {}
    for shard in shards:
        header, _ = read_safetensors_header(shard)
        for k, v in header.items():
            if k == "__metadata__":
                continue
            all_meta[k] = v

    # Collect per-module EXL3 descriptors keyed by module prefix.
    modules: dict[str, dict[str, Any]] = defaultdict(dict)
    known_base_biases = set(base_bias_keys or ())

    for key, meta in all_meta.items():
        if "ngram_embedding" in key:
            continue
        if key.endswith(".trellis"):
            prefix = key[: -len(".trellis")]
            modules[prefix]["trellis"] = meta
            if meta["dtype"] != "I16":
                errors.append(f"{key}: expected I16 dtype, got {meta['dtype']}")
            bits = _infer_exl3_bits(meta["shape"])
            if bits not in VALID_EXL3_BITS:
                errors.append(f"{key}: unsupported EXL3 bitrate {bits} from shape {meta['shape']}")
            modules[prefix]["bits"] = bits
        elif key.endswith(".suh"):
            prefix = key[: -len(".suh")]
            modules[prefix]["suh"] = meta
            if meta["dtype"] != "F16":
                errors.append(f"{key}: expected F16 dtype, got {meta['dtype']}")
        elif key.endswith(".svh"):
            prefix = key[: -len(".svh")]
            modules[prefix]["svh"] = meta
            if meta["dtype"] != "F16":
                errors.append(f"{key}: expected F16 dtype, got {meta['dtype']}")
        elif key.endswith(".mul1"):
            modules[key[: -len(".mul1")]]["codebook"] = "mul1"
        elif key.endswith(".mcg"):
            modules[key[: -len(".mcg")]]["codebook"] = "mcg"
        elif (
            key.endswith(".bias")
            and key not in known_base_biases
            and ".visual." not in key
            and ".vision_tower." not in key
            and _FORBIDDEN_NEW_BIAS_RE.search(key)
        ):
            errors.append(f"{key}: synthesized bias on fused projection disables stock v1.7.5 fast paths")

    # Verify every EXL3 linear uses mul1 and has matching suh/svh (stock NG8 n-gram PLE shards use trellis-only layout).
    for prefix, info in modules.items():
        if "trellis" not in info or "ngram_embedding" in prefix:
            continue
        cb = info.get("codebook", "3inst")
        if cb != CODEBOOK_LOCK:
            errors.append(f"{prefix}: codebook is {cb!r}, must be {CODEBOOK_LOCK!r} to keep stock v1.7.5 fast paths")
        if "suh" not in info or "svh" not in info:
            errors.append(f"{prefix}: missing suh or svh tensor alongside trellis")

    # Verify fused sibling parity: (k_proj, v_proj), (gate_proj, up_proj), (w1, w3), and MoE expert groups.
    layer_groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for prefix, info in modules.items():
        if "trellis" not in info or "ngram_embedding" in prefix:
            continue
        parent, _, leaf = prefix.rpartition(".")
        layer_groups[parent][leaf] = info

    for parent, leaves in layer_groups.items():
        for a, b in (
            ("k_proj", "v_proj"),
            ("gate_proj", "up_proj"),
            ("w1", "w3"),
            ("in_proj_qkv", "in_proj_z"),
        ):
            if (
                a in leaves
                and b in leaves
                and leaves[a].get("bits") == leaves[b].get("bits")
                and leaves[a].get("codebook") != leaves[b].get("codebook")
            ):
                errors.append(f"{parent}.{a}/{b}: codebook mismatch breaks MultiLinear fusion")

        # Hard K_gate == K_up lockstep constraint (exllamav3 MultiLinear / Issue #502).
        for g_leaf, u_leaf in (("gate_proj", "up_proj"), ("w1", "w3")):
            if (
                g_leaf in leaves
                and u_leaf in leaves
                and leaves[g_leaf].get("bits") != leaves[u_leaf].get("bits")
            ):
                errors.append(
                    f"{parent}.{g_leaf}/{u_leaf}: K_gate ({leaves[g_leaf].get('bits')}) != "
                    f"K_up ({leaves[u_leaf].get('bits')}) violates MultiLinear lockstep (Issue #502)"
                )

        # GDP3 / GatedDeltaNet split fusion requires {q_proj, k_proj, v_proj, o_gate_proj} to share identical EXL3 K.
        if "o_gate_proj" in leaves:
            gdp_sibs = [k for k in ("q_proj", "k_proj", "v_proj", "o_gate_proj") if k in leaves]
            gdp_bits = {leaves[k].get("bits") for k in gdp_sibs}
            if len(gdp_bits) > 1 or 16.0 in gdp_bits:
                errors.append(
                    f"{parent}: GDP3 sibling bitrates {sorted(gdp_bits)} break BC_GatedDeltaNetSplit fusion"
                )

        # BC_GatedMLP pybind11 crash in stock v1.7.5 (mlp.py:908) when gate/up are EXL3 and down_proj is FP16.
        if ("gate_proj" in leaves or "up_proj" in leaves) and "down_proj" not in leaves:
            down_fp = f"{parent}.down_proj.weight"
            if down_fp in all_meta:
                errors.append(
                    f"{down_fp}: FP16 down_proj paired with EXL3 gate/up crashes stock BC_GatedMLP (use 8-bit EXL3)"
                )

        # QSA/DSA index_qk_proj double-trap: FP16 disables BC_Attention CUDA graphs; K != 8 risks sparse collapse;
        # and stock attn.py:554 multi_qkv_bc fuses {q_proj, k_proj, v_proj, indexer.index_qk_proj} when bitrates match.
        for idx_fp in (f"{parent}.index_qk_proj.weight", f"{parent}.indexer.index_qk_proj.weight"):
            if idx_fp in all_meta and any(k in leaves for k in ("q_proj", "k_proj", "v_proj", "o_proj")):
                errors.append(
                    f"{idx_fp}: FP16 index_qk_proj disables stock BC_Attention CUDA graphs on QSA/DSA layers (pin to 8-bit EXL3)"
                )
        idx_leaf = leaves.get("index_qk_proj") or layer_groups.get(f"{parent}.indexer", {}).get("index_qk_proj")
        if idx_leaf is not None and not (
            parent.startswith(("mtp.", "dfly_layers.", "model.dfly_layers."))
            or ".mtp." in parent
            or ".dfly_layers." in parent
        ):
            idx_bits = idx_leaf.get("bits", 0.0)
            if idx_bits != 8.0:
                errors.append(
                    f"{parent}.index_qk_proj: quantized at {idx_bits} bpw (must be K=8 EXL3 to prevent sparse-indexer collapse)"
                )
            if all(k in leaves for k in ("q_proj", "k_proj", "v_proj")):
                qkv_bits = {leaves[k].get("bits") for k in ("q_proj", "k_proj", "v_proj")}
                if len(qkv_bits) == 1 and idx_bits not in qkv_bits:
                    errors.append(
                        f"{parent}: index_qk_proj ({idx_bits} bpw) != q/k/v ({next(iter(qkv_bits))} bpw) breaks multi_qkv_bc fusion"
                    )

        # Stock graph.cu:219-248 silent CUDA-graph OOB bug when BOTH an intermediate projection and an output
        # projection on the same block carry newly synthesized .bias tensors.
        new_interm_b = [
            k for k in _INTERM_BIAS_LEAVES if f"{parent}.{k}.bias" in all_meta and f"{parent}.{k}.bias" not in known_base_biases
        ]
        new_out_b = [
            k for k in _OUTPUT_BIAS_LEAVES if f"{parent}.{k}.bias" in all_meta and f"{parent}.{k}.bias" not in known_base_biases
        ]
        if new_interm_b and new_out_b:
            errors.append(
                f"{parent}: paired synthesized biases ({new_interm_b} + {new_out_b}) trigger stock graph.cu CUDA-graph OOB"
            )

    # Verify MoE experts keep uniform (K, codebook) within each role and K_gate == K_up (allowing K_down != K_gate).
    moe_roles: dict[tuple[str, str], set[tuple[float, str]]] = defaultdict(set)
    moe_re = re.compile(r"^(.*\.experts)\.\d+\.(gate_proj|up_proj|down_proj|w1|w2|w3)$")
    for prefix, info in modules.items():
        m = moe_re.match(prefix)
        if m and "trellis" in info:
            moe_roles[(m.group(1), m.group(2))].add((info["bits"], info.get("codebook", "3inst")))
    for (root_key, role), combos in moe_roles.items():
        if len(combos) > 1:
            errors.append(f"{root_key}.*.{role}: non-uniform expert (K, codebook) {sorted(combos)} breaks fused MoE")
    moe_roots = {r for r, _ in moe_roles}
    for root_key in sorted(moe_roots):
        for g_role, u_role in (("gate_proj", "up_proj"), ("w1", "w3")):
            if (
                (root_key, g_role) in moe_roles
                and (root_key, u_role) in moe_roles
                and moe_roles[(root_key, g_role)] != moe_roles[(root_key, u_role)]
            ):
                errors.append(
                    f"{root_key}: {g_role} vs {u_role} bitrate/codebook mismatch breaks fused exl3_moe_coop_dp4a"
                )

    if topo is not None and (topo.has_dflash2 or topo.is_dflash_draft) and qcfg_path.exists():
        qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
        if qcfg.get("spinquant_r1_applied"):
            errors.append("spinquant_r1_applied=True on DFlash-2 target breaks stock DFlash-2 drafter taps")

    # Enforce Glimmer EOS 200008 when checkpoint config or topology identifies Glimmer.
    if _is_glimmer_checkpoint(root, topo):
        checked_any = False
        eos_ok = False
        for fname in ("generation_config.json", "config.json"):
            fpath = root / fname
            if fpath.exists():
                checked_any = True
                data = json.loads(fpath.read_text(encoding="utf-8"))
                if "eos_token_id" in data:
                    if check_glimmer_eos(data):
                        eos_ok = True
                    else:
                        errors.append(
                            f"{fname}: Glimmer checkpoint missing required EOS token id {GLIMMER_EOS_TOKEN_ID} "
                            f"(got {data.get('eos_token_id')!r})"
                        )
        if checked_any and not eos_ok and not any("EOS token id" in e for e in errors):
            errors.append(
                f"Glimmer checkpoint missing required eos_token_id={GLIMMER_EOS_TOKEN_ID} in config.json/generation_config.json"
            )

    return errors


def assert_export_contract(
    out_dir: Path | str,
    topo: ModelTopology | None = None,
    base_bias_keys: frozenset[str] | set[str] | None = None,
    require_provenance: bool = True,
) -> None:
    violations = validate_export_contract(out_dir, topo, base_bias_keys, require_provenance)
    if violations:
        joined = "\n  - ".join(violations)
        raise RuntimeError(f"Stock exllamav3 v1.7.5 contract violation:\n  - {joined}")
