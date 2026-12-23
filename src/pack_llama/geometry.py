"""Tier 2: FP64 tensor geometry profiler and zero-VRAM safetensors checkpoint inspector."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .specs import LayerGeometry, ModelTopology
from .traits import inspect_topology

_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h|blk)\.(\d+)\.")
_FORCE_BF16_ROLES: frozenset[str] = frozenset(
    {
        "norm",
        "router",
        "conv1d",
        "merger",
        "patch_embed",
        "mhc",
        "dflash_selector",
    }
)
_FORCE_BF16_NAME_RE = re.compile(
    r"(?:^|\.)(?:conv1d|A_log|dt_bias|D|layer_scalar|mhc|hyper_connection|"
    r"merger|mm_projector|multi_modal_projector|patch_embed|patch_embedding|"
    r"(?:attention_conv|mlp_conv|conv)\.kernel_projection|candidate_selector\.hidden_projection|"
    r"input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|"
    r"post_feedforward_layernorm|final_layernorm|q_norm|k_norm|v_norm|hidden_norm|aux_hidden_norms|output_norm_enc|norm|"
    r"mlp\.gate|block_sparse_moe\.gate|router)(?:\.|$)"
)


def classify_tensor_role(name: str) -> tuple[str, int]:
    """Classify a tensor name into (canonical_role, layer_idx)."""
    m = _LAYER_IDX_RE.search(name)
    layer_idx = int(m.group(1)) if m else -1
    low = name.lower()

    if "conv.kernel_projection" in low or "candidate_selector" in low:
        return "dflash_selector", layer_idx
    if any(
        k in low
        for k in (
            "mhc",
            "hyper_connection",
            "h_pre",
            "h_post",
            "h_res",
            "wide_residual",
            "attention_connection",
            "ffn_connection",
            "shortcut_moe_reader",
        )
    ):
        return "mhc", layer_idx
    if any(k in low for k in ("patch_embed", "patch_embedding", "patch_conv")):
        return "patch_embed", layer_idx
    if any(k in low for k in ("merger", "mm_projector", "multi_modal_projector", "vision_language_adapter")):
        return "merger", layer_idx
    if any(k in low for k in ("conv1d", "a_log", "dt_bias")) or low.endswith(".d"):
        return "conv1d", layer_idx
    if (
        any(k in low for k in ("layernorm", "rmsnorm", "layer_scalar", "aux_hidden_norms", "ln_pre"))
        or low in ("norm.weight", "norm.bias", "hidden_norm.weight", "hidden_norm.bias")
        or low.endswith(
            (
                ".norm.weight",
                ".norm.bias",
                ".hidden_norm.weight",
                ".hidden_norm.bias",
                ".output_norm_enc.weight",
                ".routed_expert_norm.weight",
                ".shortcut_moe_pre_norm.weight",
                ".o_norm.weight",
                "q_norm.weight",
                "k_norm.weight",
                "v_norm.weight",
            )
        )
    ):
        return "norm", layer_idx
    if (
        any(
            k in low
            for k in (
                "mlp.gate.weight",
                "ffn.gate.weight",
                "block_sparse_moe.gate.weight",
                ".router.",
                "router_biases",
                "load_balancing_bias",
                "e_score_correction_bias",
                "expert_bias",
            )
        )
        or low.endswith(".gate.weight")
    ):
        return "router", layer_idx
    if "index_qk_proj" in low or ".indexer." in low or "indexer_" in low:
        return "qsa_indexer", layer_idx
    if "eh_proj" in low or "fc_hidden" in low:
        return "mtp_eh", layer_idx
    if low in ("fc", "fc.weight", "fc.bias", "encoder.fc", "encoder.fc.weight", "encoder.fc.bias"):
        return "dflash_fc", -1
    if "lm_head" in low or low in ("output.weight", "output.bias"):
        return "lm_head", -1
    if any(k in low for k in ("embed_tokens", "word_embeddings", ".wte.", "tok_embeddings")):
        return "embed", -1

    is_vision = any(k in low for k in ("visual.", "vision_tower.", "vision_model.", "vision_encoder.", "v.blk."))
    if is_vision:
        if "qkv" in low:
            return "vit_qkv", layer_idx
        if "proj" in low and "attn" in low:
            return "vit_proj", layer_idx
        if "fc1" in low or "up_proj" in low or "gate_proj" in low or ".w1." in low or ".w3." in low:
            return "vit_fc1", layer_idx
        if "fc2" in low or "down_proj" in low or ".w2." in low:
            return "vit_fc2", layer_idx
        return "vit_linear", layer_idx

    if any(k in low for k in ("linear_attn.", "mamba.", "ssm.", "gdp.", "gated_deltanet.")) or (
        ".mixer." in low and any(k in low for k in ("o_gate_proj", "beta_proj", "decay_proj", "w_beta", "w_decay"))
    ):
        if "out_proj" in low or "o_proj" in low:
            return "gdn_out", layer_idx
        return "gdn_in", layer_idx

    if "routed_expert_down_proj" in low or "latent_in" in low:
        return "expert_latent_in", layer_idx
    if "routed_expert_up_proj" in low or "latent_out" in low:
        return "expert_latent_out", layer_idx

    if "shared_expert" in low or "shared_w1" in low or "shared_w2" in low:
        if "gate_proj" in low or ".w1." in low or "shared_w1" in low or "linear_fc1" in low:
            return "shared_gate", layer_idx
        if "up_proj" in low or ".w3." in low:
            return "shared_up", layer_idx
        if "down_proj" in low or ".w2." in low or "shared_w2" in low or "linear_fc2" in low:
            return "shared_down", layer_idx

    if ".experts." in low or "routed_expert" in low:
        if "gate_proj" in low or ".w1." in low or "fc1" in low:
            return "expert_gate", layer_idx
        if "up_proj" in low or ".w3." in low:
            return "expert_up", layer_idx
        if "down_proj" in low or ".w2." in low or "fc2" in low:
            return "expert_down", layer_idx

    if any(k in low for k in ("self_attn.", ".attn.", ".mixer.", "self_attention.")):
        if "gate_proj" in low or "o_gate_proj" in low or "g_proj" in low:
            return "attn_gate", layer_idx
        if "qkv_proj" in low or "linear_qkv" in low or low.endswith(".qkv"):
            return "attn_qkv", layer_idx
        if "q_proj" in low or low.endswith(".wq.weight"):
            return "attn_q", layer_idx
        if "k_proj" in low or low.endswith(".wk.weight"):
            return "attn_k", layer_idx
        if "v_proj" in low or low.endswith(".wv.weight"):
            return "attn_v", layer_idx
        if "o_proj" in low or "out_proj" in low or "linear_proj" in low or low.endswith(".wo.weight"):
            return "attn_o", layer_idx

    if "gate_proj" in low or ".w1." in low or "linear_fc1" in low:
        return "ffn_gate", layer_idx
    if "up_proj" in low or ".w3." in low:
        return "ffn_up", layer_idx
    if "down_proj" in low or ".w2." in low or "linear_fc2" in low:
        return "ffn_down", layer_idx

    return "linear", layer_idx


def _square_block_diag_ratio(w2d: np.ndarray) -> float:
    """Compute max square-block diagonal energy ratio (catches MTP eh_proj [I | W] and identity mixers)."""
    out_dim, in_dim = w2d.shape
    d = min(out_dim, in_dim)
    if d < 2:
        return 0.0

    best = 0.0
    if out_dim == in_dim:
        tot = float(np.sum(w2d * w2d))
        if tot <= 1e-30:
            return 0.0
        diag_e = float(np.sum(np.diag(w2d) ** 2))
        return diag_e / tot

    if in_dim > out_dim and in_dim % out_dim == 0:
        n_blocks = in_dim // out_dim
        for b in range(n_blocks):
            blk = w2d[:, b * d : (b + 1) * d]
            tot = float(np.sum(blk * blk))
            if tot > 1e-30:
                ratio = float(np.sum(np.diag(blk) ** 2)) / tot
                if ratio > best:
                    best = ratio
        return best

    if out_dim > in_dim and out_dim % in_dim == 0:
        n_blocks = out_dim // in_dim
        for b in range(n_blocks):
            blk = w2d[b * d : (b + 1) * d, :]
            tot = float(np.sum(blk * blk))
            if tot > 1e-30:
                ratio = float(np.sum(np.diag(blk) ** 2)) / tot
                if ratio > best:
                    best = ratio
        return best

    # General rectangular fallback: leading d x d submatrix diagonal over full energy.
    tot = float(np.sum(w2d * w2d))
    if tot <= 1e-30:
        return 0.0
    diag_e = float(np.sum(np.diag(w2d[:d, :d]) ** 2))
    return diag_e / tot


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def compute_tensor_geometry(
    name: str,
    weight: torch.Tensor,
    role: str,
    layer_idx: int,
) -> LayerGeometry:
    """Compute FP64 activation-matched neuron geometry and BF16 auto-pin decision."""
    w = weight.detach().to(device="cpu", dtype=torch.float64).numpy()
    if w.ndim == 0:
        out_dim, in_dim = 1, 1
        w2d = w.reshape(1, 1)
    elif w.ndim == 1:
        out_dim, in_dim = int(w.shape[0]), 1
        w2d = w.reshape(out_dim, 1)
    elif w.ndim == 2:
        out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
        w2d = w
    else:
        out_dim, in_dim = int(w.shape[-2]), int(w.shape[-1])
        w2d = w.reshape(-1, in_dim)

    w_sq = w2d * w2d
    col_energy = np.sum(w_sq, axis=0, dtype=np.float64)
    row_energy = np.sum(w_sq, axis=1, dtype=np.float64)

    mean_col_e = float(np.mean(col_energy)) if col_energy.size else 0.0
    med_col_e = float(np.median(col_energy)) if col_energy.size else 0.0
    max_col_e = float(np.max(col_energy)) if col_energy.size else 0.0
    denom_col = med_col_e if med_col_e > 1e-30 else max(mean_col_e, 1e-30)
    r_max = (max_col_e / denom_col) if max_col_e > 1e-30 else 1.0

    # 128-column block energy ratio (gates LPT permutation and block-128 scale init).
    if in_dim >= 256:
        n_blocks = in_dim // 128
        blk_e = col_energy[: n_blocks * 128].reshape(n_blocks, 128).sum(axis=1)
        med_blk = float(np.median(blk_e))
        max_blk = float(np.max(blk_e))
        blk_denom = med_blk if med_blk > 1e-30 else max(float(np.mean(blk_e)), 1e-30)
        block_energy_ratio = (max_blk / blk_denom) if max_blk > 1e-30 else 1.0
    else:
        block_energy_ratio = 1.0

    # Dead input-neuron fraction.
    dead_thresh = max(1e-24, 1e-12 * mean_col_e)
    dead_frac = float(np.mean(col_energy <= dead_thresh)) if col_energy.size else 0.0

    # Square-block diagonal energy ratio.
    diag_ratio = _square_block_diag_ratio(w2d) if w.ndim >= 2 else 0.0

    # NSDS via MAD-Sigmoid + excess-kurtosis Soft-OR.
    if col_energy.size >= 4 and max_col_e > 1e-30:
        mad = float(np.median(np.abs(col_energy - med_col_e))) * 1.4826
        mad_denom = max(mad, 1e-12 * max(med_col_e, mean_col_e, 1e-30))
        z_mad = (max_col_e - med_col_e) / mad_denom
        s_mad = _sigmoid((z_mad - 6.0) / 2.0)

        flat = w2d.ravel()
        mu = float(np.mean(flat))
        centered = flat - mu
        var = float(np.mean(centered * centered))
        kurt_excess = float(np.mean(centered**4)) / (var * var) - 3.0 if var > 1e-30 else 0.0
        s_kurt = _sigmoid((kurt_excess - 6.0) / 3.0)
        nsds = 1.0 - (1.0 - s_mad) * (1.0 - s_kurt)
    else:
        nsds = 0.0

    # Row-energy skew (scale-invariant CV of row RMS norms).
    row_rms = np.sqrt(np.maximum(row_energy, 0.0))
    mean_row_rms = float(np.mean(row_rms)) if row_rms.size else 0.0
    row_skew = (float(np.std(row_rms)) / mean_row_rms) if mean_row_rms > 1e-30 else 0.0

    force_bf16 = (
        (in_dim % 128 != 0)
        or (out_dim <= 128)
        or (diag_ratio > 0.25)
        or (role in _FORCE_BF16_ROLES)
        or bool(_FORCE_BF16_NAME_RE.search(name))
    )

    return LayerGeometry(
        name=name,
        role=role,
        layer_idx=layer_idx,
        in_dim=in_dim,
        out_dim=out_dim,
        r_max=float(r_max),
        block_energy_ratio=float(block_energy_ratio),
        diag_ratio=float(diag_ratio),
        dead_frac=float(dead_frac),
        nsds=float(nsds),
        row_skew=float(row_skew),
        force_bf16=bool(force_bf16),
    )


def inspect_checkpoint(
    model_dir: Path | str,
    sample_limit: int | None = None,
) -> tuple[ModelTopology, list[LayerGeometry]]:
    """Inspect safetensors checkpoint on CPU (0 GPU VRAM) and return (topology, geometries)."""
    path = Path(model_dir)
    topo = inspect_topology(path)
    geometries: list[LayerGeometry] = []

    shards = sorted(path.glob("*.safetensors"))
    count = 0
    for shard in shards:
        if sample_limit is not None and count >= sample_limit:
            break
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                if sample_limit is not None and count >= sample_limit:
                    break
                role, layer_idx = classify_tensor_role(key)
                tensor = f.get_tensor(key)
                geometries.append(compute_tensor_geometry(key, tensor, role, layer_idx))
                count += 1

    return topo, geometries
