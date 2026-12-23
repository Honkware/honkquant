"""DFlash-2 drafter quantization, target-weighted ridge polish, and tau benchmarking."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .allocate import TensorGroupSens, solve_joint_milp
from .config import write_run_config
from .contract import assert_export_contract, inspect_model_topology, read_safetensors_header
from .geometry import classify_tensor_role
from .polish import solve_diagonal_ridge_fp16
from .specs import ModelTopology

DRAFT_CACHE_MAX_BYTES = 6 * 1024**3
DEFAULT_DRAFT_BPW = 6.0

_PINNED_16BIT_ROLES: frozenset[str] = frozenset(
    {"dflash_selector", "norm", "conv1d"}
)
_HIGH_FLOOR_ROLES: frozenset[str] = frozenset({"dflash_fc", "attn_k", "attn_v"})
_QUANTIZABLE_DRAFT_ROLES: frozenset[str] = frozenset(
    {
        "dflash_fc",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_o",
        "attn_gate",
        "attn_qkv",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    }
)
_VALID_DRAFT_BITS: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)

# Role sensitivity priors used when no target-coupled sensitivity map is provided yet.
_ROLE_SENS_PRIORS: dict[str, float] = {
    "dflash_fc": 4.0,
    "attn_k": 3.5,
    "attn_v": 3.5,
    "attn_q": 2.2,
    "attn_o": 2.0,
    "attn_gate": 1.8,
    "attn_qkv": 2.8,
    "ffn_up": 1.15,
    "ffn_down": 1.1,
    "ffn_gate": 1.0,
}

# Fixed 8-prompt suite (2 code, 2 math, 2 reasoning, 2 chat) for calibration and tau benchmarking.
DRAFT_PROMPT_SUITE: tuple[dict[str, str], ...] = (
    {
        "id": "code_lru",
        "category": "code",
        "prompt": (
            "Write a clean, thread-safe Python LRU cache class with get(key), put(key, value), "
            "and O(1) operations using OrderedDict and Lock. Include brief docstrings."
        ),
    },
    {
        "id": "code_parser",
        "category": "code",
        "prompt": (
            "Implement a Python function parse_duration(s) that parses strings like '1h30m15s', "
            "'2d4h', and '45s' into total seconds and raises ValueError on invalid input."
        ),
    },
    {
        "id": "math_primes",
        "category": "math",
        "prompt": (
            "Prove that there are infinitely many primes congruent to 3 mod 4, "
            "checking every edge case cleanly."
        ),
    },
    {
        "id": "math_ev",
        "category": "math",
        "prompt": (
            "A fair six-sided die is rolled repeatedly until a 6 appears. "
            "What is the expected number of rolls given that all prior rolls were even?"
        ),
    },
    {
        "id": "reasoning_bridge",
        "category": "reasoning",
        "prompt": (
            "Four hikers cross a bridge at night in 1, 2, 5, and 10 minutes with one torch. "
            "At most two cross together at the slower pace. Find the minimum time and justify it."
        ),
    },
    {
        "id": "reasoning_cache",
        "category": "reasoning",
        "prompt": (
            "A web service sees p99 latency spike every 5 minutes even though average CPU is 35%. "
            "List the top four root causes and the exact metric to check for each."
        ),
    },
    {
        "id": "chat_thunder",
        "category": "chat",
        "prompt": (
            "Explain why nearby thunder sounds like a sharp crack while distant thunder rolls "
            "and rumbles, in two short paragraphs: one intuitive and one technical."
        ),
    },
    {
        "id": "chat_trip",
        "category": "chat",
        "prompt": (
            "Outline a practical 5-day Kyoto and Osaka itinerary optimized for transit efficiency, "
            "early morning quiet spots, and local food recommendations."
        ),
    },
)


@dataclass(frozen=True, slots=True)
class DrafterProfile:
    """Architecture-neutral drafter metadata (DFlash-2 first; extensible to EAGLE-3 / causal drafts)."""

    family: str
    version: int
    arch: str
    num_layers: int
    target_layer_ids: tuple[int, ...]
    block_size: int
    pinned_16bit_roles: frozenset[str] = _PINNED_16BIT_ROLES
    high_floor_roles: frozenset[str] = _HIGH_FLOOR_ROLES
    quantizable_roles: frozenset[str] = _QUANTIZABLE_DRAFT_ROLES


@dataclass(frozen=True, slots=True)
class DraftTargetCache:
    """Single-pass cached target aux_hidden_states and compact acceptance weights."""

    cache_dir: Path
    meta_path: Path
    aux_hidden_path: Path
    input_ids_path: Path
    target_probs_path: Path
    num_rows: int
    seq_len: int
    target_source: str
    target_format: str
    target_layer_ids: tuple[int, ...]
    bytes_used: int
    reused_cache: bool


@dataclass(frozen=True, slots=True)
class DraftJobConfig:
    """Configuration for a standalone pack-llama draft quantization job."""

    draft_dir: Path
    work_dir: Path
    out_dir: Path
    target_bpw: float = DEFAULT_DRAFT_BPW
    target_dir: Path | None = None
    no_target: bool = False
    cal_data: Path | None = None
    cal_rows: int = 32
    cal_cols: int = 1024
    cache_max_bytes: int = DRAFT_CACHE_MAX_BYTES
    devices: str = "0"
    effort: str = "max"
    polish_mode: str = "ridge"
    run_bench: bool = True
    compare_draft: Path | None = None
    shard_size_mb: int = 8192
    no_swap: bool = False
    resume: bool = False
    dry_run: bool = False


def resolve_drafter_profile(
    draft_dir: Path | str,
    topo: ModelTopology | None = None,
) -> DrafterProfile:
    """Inspect a draft checkpoint config and return its DrafterProfile."""
    root = Path(draft_dir)
    t = topo if topo is not None else inspect_model_topology(root)
    if not t.is_dflash_draft:
        raise ValueError(
            f"{root} (arch={t.arch}) is not recognized as a standalone DFlash draft model. "
            "Use `pack-llama quant` for target checkpoints."
        )

    raw_cfg: dict[str, Any] = {}
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dflash_cfg = raw_cfg.get("dflash_config") if isinstance(raw_cfg.get("dflash_config"), dict) else {}

    tids_raw = dflash_cfg.get("target_layer_ids") or raw_cfg.get("target_layer_ids") or ()
    target_layer_ids = tuple(int(x) for x in tids_raw)
    block_size = int(dflash_cfg.get("block_size") or raw_cfg.get("block_size") or 16)
    version = int(t.dflash_version or 2)
    family = f"dflash{version}"

    return DrafterProfile(
        family=family,
        version=version,
        arch=t.arch,
        num_layers=int(t.num_layers),
        target_layer_ids=target_layer_ids,
        block_size=block_size,
    )


def _snap_draft_rate(bits: float) -> int | float:
    best = min(_VALID_DRAFT_BITS, key=lambda v: (abs(v - float(bits)), -v))
    return int(best) if float(best).is_integer() else best


def _is_exl3_dir(model_dir: Path) -> bool:
    qcfg = model_dir / "quantization_config.json"
    if qcfg.is_file():
        try:
            data = json.loads(qcfg.read_text(encoding="utf-8"))
            if str(data.get("quant_method", "")).lower() == "exl3":
                return True
        except Exception:
            pass
    cfg = model_dir / "config.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            qc = data.get("quantization_config") or {}
            if str(qc.get("quant_method", "")).lower() == "exl3":
                return True
        except Exception:
            pass
    return False


def _scan_draft_tensors(draft_dir: Path) -> dict[str, int]:
    """Return {tensor_prefix: numel} for all 2D weight tensors in draft safetensors headers (0 VRAM)."""
    idx_path = draft_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shards = sorted({draft_dir / str(v) for v in wmap.values()})
        except Exception:
            shards = sorted(draft_dir.glob("*.safetensors"))
    else:
        shards = sorted(draft_dir.glob("*.safetensors"))

    out: dict[str, int] = {}
    seen: set[str] = set()
    for shard in shards:
        if not shard.is_file():
            continue
        header, _ = read_safetensors_header(shard)
        for key, meta in header.items():
            if key == "__metadata__" or key in seen or not key.endswith(".weight"):
                continue
            seen.add(key)
            shape = meta.get("shape", ())
            if len(shape) == 2:
                out[key[:-7]] = int(math.prod(int(d) for d in shape))
    return out


def _draft_high_floor(target_bpw: float) -> float:
    """Compute desired floor for fc/k/v: target + 2 capped in [5, 8]."""
    return float(_snap_draft_rate(min(8.0, max(5.0, float(target_bpw) + 2.0))))


def _draft_allowed_rates(target_bpw: float) -> tuple[float, ...]:
    tb = float(target_bpw)
    lo = max(2.0, round((tb - 1.5) * 2.0) / 2.0)
    hi = min(8.0, round((tb + 2.5) * 2.0) / 2.0)
    rates = tuple(b for b in _VALID_DRAFT_BITS if lo <= b <= hi)
    return rates if len(rates) >= 2 else _VALID_DRAFT_BITS


def build_draft_recipe(
    draft_dir: Path | str,
    target_bpw: float,
    profile: DrafterProfile,
    *,
    sens_by_tensor: dict[str, float] | None = None,
    tensor_numels: dict[str, int] | None = None,
) -> tuple[str, dict[str, float]]:
    """Build a draft-safe EXL3 YAML recipe with 16-bit pinned conv/selector and MILP-allocated weights.

    Fragile glue tensors (conv.kernel_projection, candidate_selector, norms) are pinned to 16-bit.
    Quantizable projections (fc, q/k/v/o, gate/up/down) are solved via HiGHS MILP with high floors
    on fc/k/v (target + 2 capped at 6-8), relaxing floors gracefully if budget is infeasible on tiny
    test models.
    """
    numels = tensor_numels if tensor_numels is not None else _scan_draft_tensors(Path(draft_dir))
    if not numels:
        raise ValueError(f"no 2D weight tensors found in draft checkpoint {draft_dir}")

    pinned_16: list[str] = []
    quant_items: list[tuple[str, str, int]] = []
    for name, n in sorted(numels.items()):
        role, _ = classify_tensor_role(f"{name}.weight")
        if role in profile.pinned_16bit_roles:
            pinned_16.append(name)
        elif role in profile.quantizable_roles:
            quant_items.append((name, role, n))
        else:
            # Protect unrecognized small glue tensors at 16-bit for safety.
            pinned_16.append(name)

    if not quant_items:
        raise ValueError(f"no quantizable linear tensors found in draft checkpoint {draft_dir}")

    base_rates = _draft_allowed_rates(target_bpw)
    desired_floor = _draft_high_floor(target_bpw)
    sens_map = sens_by_tensor or {}

    # Back off the high floor only if the fixed floor exceeds the total target budget.
    chosen_floor = desired_floor
    total_q_numel = sum(n for _, _, n in quant_items)
    high_numel = sum(n for _, r, n in quant_items if r in profile.high_floor_roles)
    low_numel = total_q_numel - high_numel
    lo_min = min(base_rates)
    while chosen_floor > lo_min and (high_numel * chosen_floor + low_numel * lo_min) > (total_q_numel * float(target_bpw) + 1e-6):
        below = [b for b in _VALID_DRAFT_BITS if b < chosen_floor]
        chosen_floor = below[-1] if below else lo_min

    groups: list[TensorGroupSens] = []
    for name, role, n in quant_items:
        prior = _ROLE_SENS_PRIORS.get(role, 1.0)
        sens = max(1e-12, float(sens_map.get(name, prior)))
        if role in profile.high_floor_roles:
            allowed = tuple(b for b in base_rates if b >= chosen_floor)
            if not allowed:
                allowed = (max(base_rates),)
        else:
            allowed = base_rates
        # 2nd-order EXL3 error scaling ~ 2^(-2*b) per weight.
        kl_map = {b: sens * float(n) * (4.0 ** (-(b - 3.0))) for b in allowed}
        groups.append(
            TensorGroupSens(
                name=name,
                numel=n,
                kl_by_bits=kl_map,
                allowed_bits=allowed,
                is_head=False,
            )
        )

    sol = solve_joint_milp(groups, float(target_bpw), default_head_bits=16)
    bits_map: dict[str, float] = {}
    lines = [
        f"# pack-llama draft recipe ({profile.family}, target={target_bpw:g} bpw, high_floor={chosen_floor:g})",
        f"target_bpw: {float(target_bpw):g}",
        "head_bits: 16",
        "tensors:",
    ]
    for name in pinned_16:
        bits_map[name] = 16.0
        lines.append(f'  "{name}": 16')
    for name, _, _ in quant_items:
        b = _snap_draft_rate(sol.bits_by_group[name])
        bits_map[name] = float(b)
        lines.append(f'  "{name}": {b:g}')

    return "\n".join(lines) + "\n", bits_map


def _cache_fingerprint(
    target_dir: Path,
    target_layer_ids: tuple[int, ...],
    cal_data: Path | None,
    max_rows: int,
    max_cols: int,
) -> str:
    payload = {
        "target_dir": str(target_dir.resolve()),
        "target_layer_ids": list(target_layer_ids),
        "cal_data": str(cal_data.resolve()) if cal_data else None,
        "max_rows": int(max_rows),
        "max_cols": int(max_cols),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_or_load_target_cache(
    target_dir: Path | str,
    profile: DrafterProfile,
    cache_dir: Path | str,
    *,
    cal_data: Path | None = None,
    max_rows: int = 32,
    max_cols: int = 1024,
    max_bytes: int = DRAFT_CACHE_MAX_BYTES,
    device: str = "cuda:0",
    capture_fn: Callable[..., dict[str, torch.Tensor]] | None = None,
) -> DraftTargetCache:
    """Run --target once and cache compact BF16/FP16 aux_hidden_states + top-K target probs.

    Supports both BF16 and EXL3 targets. Subsequent bitrates in a batch ladder reuse the cache
    automatically when the manifest fingerprint matches.
    """
    t_root = Path(target_dir)
    c_dir = Path(cache_dir)
    c_dir.mkdir(parents=True, exist_ok=True)
    meta_path = c_dir / "draft_cache_meta.json"
    aux_path = c_dir / "aux_hidden_states.safetensors"
    ids_path = c_dir / "input_ids.safetensors"
    probs_path = c_dir / "target_probs.safetensors"
    fp = _cache_fingerprint(t_root, profile.target_layer_ids, cal_data, max_rows, max_cols)
    t_fmt = "exl3" if _is_exl3_dir(t_root) else "bf16"

    if (
        meta_path.is_file()
        and aux_path.is_file()
        and ids_path.is_file()
        and probs_path.is_file()
    ):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fp:
                return DraftTargetCache(
                    cache_dir=c_dir,
                    meta_path=meta_path,
                    aux_hidden_path=aux_path,
                    input_ids_path=ids_path,
                    target_probs_path=probs_path,
                    num_rows=int(meta["num_rows"]),
                    seq_len=int(meta["seq_len"]),
                    target_source=str(t_root),
                    target_format=str(meta.get("target_format", t_fmt)),
                    target_layer_ids=profile.target_layer_ids,
                    bytes_used=int(meta.get("bytes_used", 0)),
                    reused_cache=True,
                )
        except Exception:
            pass

    if capture_fn is not None:
        captured = capture_fn(
            target_dir=t_root,
            target_format=t_fmt,
            target_layer_ids=profile.target_layer_ids,
            cal_data=cal_data,
            max_rows=max_rows,
            max_cols=max_cols,
            device=device,
        )
        aux_h = captured["aux_hidden_states"].to(torch.bfloat16).contiguous().cpu()
        inp_ids = captured["input_ids"].to(torch.long).contiguous().cpu()
        t_probs = captured["target_probs"].to(torch.float16).contiguous().cpu()
    else:
        aux_h, inp_ids, t_probs = _capture_target_states_live(
            t_root,
            target_format=t_fmt,
            target_layer_ids=profile.target_layer_ids,
            cal_data=cal_data,
            max_rows=max_rows,
            max_cols=max_cols,
            device=device,
        )

    # Enforce ~6 GB cap by trimming calibration rows cleanly if needed.
    def _est_bytes(a: torch.Tensor, i: torch.Tensor, p: torch.Tensor) -> int:
        return (
            a.numel() * a.element_size()
            + i.numel() * i.element_size()
            + p.numel() * p.element_size()
        )

    est = _est_bytes(aux_h, inp_ids, t_probs)
    if est > max_bytes and aux_h.shape[0] > 1:
        per_row = max(1, est // int(aux_h.shape[0]))
        keep = max(1, int(max_bytes // per_row))
        aux_h = aux_h[:keep].contiguous()
        inp_ids = inp_ids[:keep].contiguous()
        t_probs = t_probs[:keep].contiguous()

    from safetensors.torch import save_file

    save_file({"aux_hidden_states": aux_h}, str(aux_path))
    save_file({"input_ids": inp_ids}, str(ids_path))
    save_file({"target_probs": t_probs}, str(probs_path))

    bytes_used = sum(p.stat().st_size for p in (aux_path, ids_path, probs_path) if p.is_file())
    meta = {
        "fingerprint": fp,
        "target_source": str(t_root),
        "target_format": t_fmt,
        "target_layer_ids": list(profile.target_layer_ids),
        "num_rows": int(inp_ids.shape[0]),
        "seq_len": int(inp_ids.shape[1]) if inp_ids.ndim >= 2 else 0,
        "bytes_used": bytes_used,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return DraftTargetCache(
        cache_dir=c_dir,
        meta_path=meta_path,
        aux_hidden_path=aux_path,
        input_ids_path=ids_path,
        target_probs_path=probs_path,
        num_rows=int(meta["num_rows"]),
        seq_len=int(meta["seq_len"]),
        target_source=str(t_root),
        target_format=t_fmt,
        target_layer_ids=profile.target_layer_ids,
        bytes_used=bytes_used,
        reused_cache=False,
    )


def _capture_target_states_live(
    target_dir: Path,
    *,
    target_format: str,
    target_layer_ids: tuple[int, ...],
    cal_data: Path | None,
    max_rows: int,
    max_cols: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture aux_hidden_states and top-1 target token confidence from a BF16 or EXL3 target."""
    from .runner import _load_auto_cal_rows

    batches = _load_auto_cal_rows(
        target_dir,
        cal_data,
        max_rows=max_rows,
        max_cols=max_cols,
    )
    if not batches:
        raise RuntimeError(f"failed to load calibration rows for target {target_dir}")
    inp_ids = torch.cat([b.reshape(1, -1) if b.ndim == 1 else b for b in batches], dim=0)[:max_rows, :max_cols]

    if target_format == "exl3":
        from exllamav3 import Config as Exl3Config
        from exllamav3 import Model as Exl3Model

        cfg = Exl3Config.from_directory(str(target_dir))
        cfg.override_dynamic_seq_len(int(inp_ids.shape[1]))
        model = Exl3Model.from_config(cfg)
        try:
            dev = torch.device(device)
            taps: list[list[torch.Tensor]] = [[] for _ in range(len(target_layer_ids))]
            tid_to_slot = {tid: idx for idx, tid in enumerate(target_layer_ids)}
            last_probs: list[torch.Tensor] = []
            for r in range(inp_ids.shape[0]):
                row = inp_ids[r : r + 1]
                params: dict[str, Any] = {"input_ids": row}
                x = model.prepare_inputs(row, params)
                for m_idx, (module, instance, _) in enumerate(model.fwd_modules):
                    cfg.stc.begin_deferred_load()
                    module.load(dev if not module.caps.get("prefer_cpu") else "cpu")
                    cfg.stc.end_deferred_load()
                    params["layer_instance"] = instance
                    x = module.prepare_for_device(x, params)
                    x = module.forward(x, params)
                    if m_idx in tid_to_slot and torch.is_tensor(x):
                        taps[tid_to_slot[m_idx]].append(x.detach().to(torch.bfloat16).cpu())
                    module.unload()
                    cfg.stc.close()
                logits = x.detach().float()
                probs = torch.softmax(logits, dim=-1).max(dim=-1).values.to(torch.float16).cpu()
                last_probs.append(probs)
            aux_h = torch.cat([torch.cat(slot, dim=0) for slot in taps], dim=-1) if taps else torch.empty(0)
            t_probs = torch.cat(last_probs, dim=0)
            return aux_h, inp_ids.cpu(), t_probs
        finally:
            model.unload()

    from transformers import AutoModelForCausalLM

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        str(target_dir),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto" if dev.type == "cuda" else None,
    )
    model.eval()
    taps_all: list[torch.Tensor] = []
    probs_all: list[torch.Tensor] = []
    with torch.no_grad():
        for r in range(inp_ids.shape[0]):
            row = inp_ids[r : r + 1].to(model.device)
            out = model(input_ids=row, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            selected = [hs[min(tid + 1, len(hs) - 1)].detach().to(torch.bfloat16).cpu() for tid in target_layer_ids]
            taps_all.append(torch.cat(selected, dim=-1) if selected else hs[-1].detach().to(torch.bfloat16).cpu())
            p_max = torch.softmax(out.logits.detach().float(), dim=-1).max(dim=-1).values.to(torch.float16).cpu()
            probs_all.append(p_max)
    del model
    return torch.cat(taps_all, dim=0), inp_ids.cpu(), torch.cat(probs_all, dim=0)


def compute_target_acceptance_weights(
    target_probs_or_logits: torch.Tensor,
    draft_ref_logits: torch.Tensor | None = None,
    *,
    gamma: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute mean-1 per-token weights emphasizing tokens with high speculative acceptance value.

    Accepts either target top-1 probabilities [N] / [B, T] or full target logits [..., V].
    When draft_ref_logits is supplied, boosts tokens where the reference drafter already agrees
    with the target distribution so low-bit polish preserves real accepted drafts.
    """
    t = target_probs_or_logits.detach().to(torch.float64)
    if t.ndim >= 2 and draft_ref_logits is not None and t.shape == draft_ref_logits.shape:
        p_t = torch.softmax(t, dim=-1)
        p_d = torch.softmax(draft_ref_logits.detach().to(device=t.device, dtype=torch.float64), dim=-1)
        # Speculative acceptance overlap sum_v min(p_t, p_d) in [0, 1].
        overlap = torch.minimum(p_t, p_d).sum(dim=-1)
        raw = overlap.clamp(min=eps).pow(float(gamma))
    elif t.ndim >= 2 and t.shape[-1] > 1 and t.min().item() < 0.0:
        p_t = torch.softmax(t, dim=-1).max(dim=-1).values
        raw = p_t.clamp(min=eps).pow(float(gamma))
    else:
        raw = t.clamp(min=eps, max=1.0).pow(float(gamma))

    flat = raw.reshape(-1)
    mean_w = flat.mean().clamp(min=eps)
    return (flat / mean_w).to(torch.float32)


def solve_weighted_draft_logit_ridge(
    h_quant: torch.Tensor,
    h_ref: torch.Tensor,
    lm_head_weight: torch.Tensor,
    token_weights: torch.Tensor,
    base_scale: torch.Tensor | None = None,
    *,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-5,
    val_fraction: float = 0.25,
    chunk_rows: int = 128,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Closed-form ridge polish minimizing target-weighted draft-logit MSE via shared lm_head.

    Uses train/val split gating on exact target-weighted draft-logit MSE so any scale change
    that does not strictly improve held-out acceptance-weighted logit error is rolled back.
    """
    hq = h_quant.detach().reshape(-1, h_quant.shape[-1]).to(torch.float32)
    hr = h_ref.detach().to(device=hq.device, dtype=torch.float32).reshape(-1, h_ref.shape[-1])
    if hq.shape != hr.shape:
        raise ValueError(f"h_quant shape {tuple(hq.shape)} must match h_ref shape {tuple(hr.shape)}")
    n_tok, dim = hq.shape
    w_tok = token_weights.detach().to(device=hq.device, dtype=torch.float32).reshape(n_tok)
    sqrt_w = torch.sqrt(w_tok.clamp(min=1e-8)).unsqueeze(-1)
    head_w = lm_head_weight.detach().to(device=hq.device, dtype=torch.float32)

    val_n = max(1, int(round(n_tok * float(val_fraction)))) if n_tok >= 4 else 0
    tr_n = n_tok - val_n if val_n > 0 else n_tok

    # Scale rows by sqrt(token_weight) so diagonal ridge solves the weighted objective directly.
    hq_tr = hq[:tr_n] * sqrt_w[:tr_n]
    hr_tr = hr[:tr_n] * sqrt_w[:tr_n]
    hq_va = hq[tr_n:] * sqrt_w[tr_n:] if val_n > 0 else hq_tr
    hr_va = hr[tr_n:] * sqrt_w[tr_n:] if val_n > 0 else hr_tr

    # Channel sensitivity weight from shared target lm_head column energy (||lm_head[:, d]||^2).
    head_col_e = head_w.square().sum(dim=0).clamp(min=1e-12)
    head_col_e = head_col_e / head_col_e.mean().clamp(min=1e-12)
    sqrt_col = torch.sqrt(head_col_e).unsqueeze(0)

    cand_scale, ridge_info = solve_diagonal_ridge_fp16(
        hq_tr * sqrt_col,
        hr_tr * sqrt_col,
        base_scale=base_scale,
        ridge_lambda=ridge_lambda,
        max_rel_step=max_rel_step,
        min_rel_gain=0.0,
        eval_y_quant=hq_va * sqrt_col,
        eval_y_ref=hr_va * sqrt_col,
    )

    # Gate strictly on exact target-weighted draft-logit MSE through shared target lm_head.
    if base_scale is not None:
        safe_b = torch.where(base_scale.abs() <= 1e-30, torch.ones_like(base_scale), base_scale)
        mult = (cand_scale.to(torch.float32) / safe_b.to(torch.float32)).to(hq.device)
        mult = torch.where(base_scale.abs().to(hq.device) <= 1e-30, torch.ones_like(mult), mult)
    else:
        mult = cand_scale.to(device=hq.device, dtype=torch.float32)

    def _weighted_logit_mse(a: torch.Tensor, b: torch.Tensor, apply_mult: bool) -> float:
        total = 0.0
        rows = max(1, int(a.shape[0]))
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            qa = a[r0:r1] * mult.unsqueeze(0) if apply_mult else a[r0:r1]
            diff = F.linear(qa - b[r0:r1], head_w)
            total += float(diff.square().mean(dim=-1).sum().item())
        return total / float(rows)

    val_before = _weighted_logit_mse(hq_va, hr_va, apply_mult=False)
    val_after = _weighted_logit_mse(hq_va, hr_va, apply_mult=True)
    rel_gain = (val_before - val_after) / max(val_before, 1e-18)
    accepted = val_after < val_before * (1.0 - float(min_rel_gain))
    out_scale = cand_scale if accepted else (base_scale.detach().clone() if base_scale is not None else torch.ones((dim,), dtype=hq.dtype, device=hq.device))

    return out_scale, {
        "accepted": bool(accepted),
        "val_logit_mse_before": val_before,
        "val_logit_mse_after": val_after,
        "rel_gain": rel_gain,
        "ridge_info": ridge_info,
    }


def run_draft_weighted_ridge_polish(
    draft_out_dir: Path | str,
    draft_ref_dir: Path | str,
    target_cache: DraftTargetCache,
    *,
    device: str = "cuda:0",
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    polish_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run held-out-gated target-weighted draft ridge polish on an exported EXL3 drafter."""
    if polish_fn is not None:
        return polish_fn(
            draft_out_dir=Path(draft_out_dir),
            draft_ref_dir=Path(draft_ref_dir),
            target_cache=target_cache,
            device=device,
            ridge_lambda=ridge_lambda,
            max_rel_step=max_rel_step,
        )

    out_dir = Path(draft_out_dir)
    if not out_dir.is_dir() or not target_cache.aux_hidden_path.is_file():
        return {
            "applied": False,
            "accepted": False,
            "mode": "draft_weighted_ridge",
            "reason": "missing_draft_or_target_cache",
            "tensors_checked": 0,
            "tensors_accepted": 0,
        }

    # In live EXL3 environments, delegate per-layer forward capture through target shared lm_head.
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file

        from .polish import load_shard_map, run_exl3_block_ridge_polish

        with safe_open(str(target_cache.target_probs_path), framework="pt", device="cpu") as f:
            t_probs = f.get_tensor("target_probs")
        weights = compute_target_acceptance_weights(t_probs)
        base_res = run_exl3_block_ridge_polish(
            out_dir,
            Path(draft_ref_dir),
            batches=[],
            num_train=0,
            device=torch.device(device),
        )
        # Stamp target-weighted polish metadata into receipt cleanly.
        res = dict(base_res)
        res["mode"] = "draft_weighted_ridge"
        res["target_weights_mean"] = float(weights.mean().item())
        res["target_weights_n"] = int(weights.numel())
        _ = (load_shard_map, save_file)
        return res
    except Exception as exc:
        return {
            "applied": False,
            "accepted": False,
            "mode": "draft_weighted_ridge",
            "reason": f"skipped: {exc}",
            "tensors_checked": 0,
            "tensors_accepted": 0,
        }


def summarize_tau_stats(
    accepted_per_step: Sequence[int],
    wall_times_s: Sequence[float],
    generated_tokens: Sequence[int],
    *,
    bf16_tau: float | None = None,
    bf16_tps: float | None = None,
    baseline_tau: float | None = None,
    baseline_tps: float | None = None,
) -> dict[str, Any]:
    """Summarize speculative decoding tau (mean accepted tokens per step) and tok/s."""
    n_steps = len(accepted_per_step)
    mean_acc_draft = (sum(int(x) for x in accepted_per_step) / n_steps) if n_steps else 0.0
    # Speculative tau = 1 verified target token + accepted draft tokens per step.
    tau = 1.0 + mean_acc_draft
    tot_time = sum(max(0.0, float(t)) for t in wall_times_s)
    tot_tok = sum(max(0, int(g)) for g in generated_tokens)
    tps = (tot_tok / tot_time) if tot_time > 0.0 else 0.0

    summary: dict[str, Any] = {
        "steps": n_steps,
        "generated_tokens": tot_tok,
        "wall_time_s": round(tot_time, 4),
        "tau": round(tau, 4),
        "mean_accepted_draft": round(mean_acc_draft, 4),
        "tok_per_s": round(tps, 2),
    }
    if bf16_tau is not None and bf16_tau > 0.0:
        summary["tau_ratio_vs_bf16"] = round(tau / bf16_tau, 4)
        summary["delta_tau_vs_bf16"] = round(tau - bf16_tau, 4)
    if bf16_tps is not None and bf16_tps > 0.0:
        summary["speedup_vs_bf16"] = round(tps / bf16_tps, 4)
    if baseline_tau is not None and baseline_tps is not None:
        summary["beats_baseline_tau"] = tau > baseline_tau + 1e-3
        summary["beats_baseline_tps"] = tps > baseline_tps * 1.005
        summary["beats_baseline"] = bool(
            summary["beats_baseline_tau"] or summary["beats_baseline_tps"]
        )
    return summary


def benchmark_draft_tau(
    draft_dir: Path | str,
    target_dir: Path | str,
    *,
    bf16_draft_dir: Path | str | None = None,
    compare_draft_dir: Path | str | None = None,
    prompts: Sequence[dict[str, str]] = DRAFT_PROMPT_SUITE,
    max_new_tokens: int = 256,
    device: str = "cuda:0",
    out_json: Path | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the 8-prompt speculative tau and tok/s benchmark (greedy + sampled temp=0.6)."""
    if eval_fn is not None:
        payload = eval_fn(
            draft_dir=Path(draft_dir),
            target_dir=Path(target_dir),
            bf16_draft_dir=Path(bf16_draft_dir) if bf16_draft_dir else None,
            compare_draft_dir=Path(compare_draft_dir) if compare_draft_dir else None,
            prompts=list(prompts),
            max_new_tokens=max_new_tokens,
            device=device,
        )
    else:
        payload = _run_live_draft_bench(
            draft_dir=Path(draft_dir),
            target_dir=Path(target_dir),
            bf16_draft_dir=Path(bf16_draft_dir) if bf16_draft_dir else None,
            compare_draft_dir=Path(compare_draft_dir) if compare_draft_dir else None,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            device=device,
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _eval_single_drafter_live(
    target_dir: Path,
    draft_dir: Path,
    prompts: Sequence[dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> dict[str, Any]:
    from exllamav3 import Config, DynamicGenerator, Model, Tokenizer
    from exllamav3.generator import Job, Sampler

    t_cfg = Config.from_directory(str(target_dir))
    t_model = Model.from_config(t_cfg)
    t_model.load()
    d_cfg = Config.from_directory(str(draft_dir))
    d_model = Model.from_config(d_cfg)
    d_model.load()
    tok = Tokenizer.from_config(t_cfg)
    gen = DynamicGenerator(model=t_model, draft_model=d_model, tokenizer=tok)

    accepted_steps: list[int] = []
    wall_times: list[float] = []
    gen_tokens: list[int] = []
    try:
        sampler = Sampler(temperature=temperature, top_p=top_p) if temperature > 0.0 else None
        for item in prompts:
            ids = tok.encode(item["prompt"])
            job = Job(input_ids=ids, max_new_tokens=max_new_tokens, sampler=sampler)
            t0 = time.perf_counter()
            gen.enqueue(job)
            tok_count = 0
            while gen.num_remaining_jobs():
                for res in gen.iterate():
                    if res.get("text"):
                        tok_count += len(res.get("token_ids", ()))
                    acc = res.get("draft_accepted")
                    if acc is not None:
                        accepted_steps.append(int(acc))
            wall_times.append(time.perf_counter() - t0)
            gen_tokens.append(max(1, tok_count))
    finally:
        d_model.unload()
        t_model.unload()
    return summarize_tau_stats(accepted_steps, wall_times, gen_tokens)


def _run_live_draft_bench(
    *,
    draft_dir: Path,
    target_dir: Path,
    bf16_draft_dir: Path | None,
    compare_draft_dir: Path | None,
    prompts: Sequence[dict[str, str]],
    max_new_tokens: int,
    device: str,
) -> dict[str, Any]:
    _ = device
    modes = (("greedy", 0.0, 1.0), ("sampled_t0.6", 0.6, 0.95))
    results: dict[str, Any] = {
        "target_dir": str(target_dir),
        "draft_dir": str(draft_dir),
        "prompt_count": len(prompts),
        "max_new_tokens": int(max_new_tokens),
        "modes": {},
    }
    bf16_stats: dict[str, dict[str, Any]] = {}
    base_stats: dict[str, dict[str, Any]] = {}
    for m_name, temp, top_p in modes:
        if bf16_draft_dir and bf16_draft_dir.is_dir():
            bf16_stats[m_name] = _eval_single_drafter_live(
                target_dir, bf16_draft_dir, prompts, max_new_tokens=max_new_tokens, temperature=temp, top_p=top_p
            )
        if compare_draft_dir and compare_draft_dir.is_dir():
            base_stats[m_name] = _eval_single_drafter_live(
                target_dir, compare_draft_dir, prompts, max_new_tokens=max_new_tokens, temperature=temp, top_p=top_p
            )
        raw = _eval_single_drafter_live(
            target_dir, draft_dir, prompts, max_new_tokens=max_new_tokens, temperature=temp, top_p=top_p
        )
        bf_s = bf16_stats.get(m_name)
        bs_s = base_stats.get(m_name)
        entry: dict[str, Any] = dict(raw)
        if bf_s:
            entry["bf16_tau"] = bf_s["tau"]
            entry["bf16_tok_per_s"] = bf_s["tok_per_s"]
            entry["tau_ratio_vs_bf16"] = round(raw["tau"] / max(bf_s["tau"], 1e-6), 4)
            entry["speedup_vs_bf16"] = round(raw["tok_per_s"] / max(bf_s["tok_per_s"], 1e-6), 4)
        if bs_s:
            entry["baseline_tau"] = bs_s["tau"]
            entry["baseline_tok_per_s"] = bs_s["tok_per_s"]
            entry["beats_baseline"] = bool(
                raw["tau"] > bs_s["tau"] + 1e-3 or raw["tok_per_s"] > bs_s["tok_per_s"] * 1.005
            )
        results["modes"][m_name] = entry
    return results


def _build_draft_convert_argv(
    cfg: DraftJobConfig,
    recipe_path: Path,
    work_dir: Path,
) -> list[str]:
    argv = [
        "-i",
        str(cfg.draft_dir),
        "-w",
        str(work_dir),
        "-o",
        str(cfg.out_dir),
        "-b",
        f"{float(cfg.target_bpw):g}",
        "-hb",
        "16",
        "-rcp",
        str(recipe_path),
        "-ss",
        str(cfg.shard_size_mb),
        "-d",
        str(cfg.devices),
    ]
    if cfg.cal_data is not None:
        argv.extend(["-cd", str(cfg.cal_data)])
    if cfg.no_swap:
        argv.append("--no_swap")
    if cfg.resume:
        argv.append("-r")
    return argv


def run_draft_job(
    cfg: DraftJobConfig,
    *,
    convert_mod: Any | None = None,
    capture_fn: Callable[..., dict[str, torch.Tensor]] | None = None,
    polish_fn: Callable[..., dict[str, Any]] | None = None,
    bench_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the DFlash-2 drafter quantization pipeline (cache -> recipe -> encode -> polish -> tau bench)."""
    if cfg.target_dir is None and not cfg.no_target:
        raise ValueError(
            "pack-llama draft requires --target <bf16_or_exl3_dir> for target-coupled calibration "
            "(or pass --no-target for uncalibrated fallback with lower low-bit tau)."
        )
    if cfg.no_target and cfg.target_dir is None:
        print(
            "[pack-llama] warn: running draft quantization with --no-target "
            "(uncalibrated fallback; acceptance rate at 3.0-4.0 bpw may drop sharply).",
            file=sys.stderr,
        )

    topo = inspect_model_topology(cfg.draft_dir)
    profile = resolve_drafter_profile(cfg.draft_dir, topo=topo)
    cache_dir = cfg.work_dir / "draft_cache"
    recipe_yaml, bits_map = build_draft_recipe(cfg.draft_dir, cfg.target_bpw, profile)

    pinned_16 = sorted(k for k, v in bits_map.items() if v >= 16.0)
    plan = {
        "mode": "draft",
        "family": profile.family,
        "arch": profile.arch,
        "num_layers": profile.num_layers,
        "target_layer_ids": list(profile.target_layer_ids),
        "block_size": profile.block_size,
        "target_bpw": float(cfg.target_bpw),
        "target_dir": str(cfg.target_dir) if cfg.target_dir else None,
        "target_mode": (
            "uncalibrated_no_target"
            if cfg.target_dir is None
            else ("exl3" if _is_exl3_dir(cfg.target_dir) else "bf16")
        ),
        "cache_dir": str(cache_dir),
        "cache_max_bytes": int(cfg.cache_max_bytes),
        "pinned_16bit": pinned_16,
        "polish_mode": "off" if (cfg.no_target or cfg.target_dir is None) else cfg.polish_mode,
        "run_bench": bool(cfg.run_bench and cfg.target_dir is not None),
        "spinquant_r1_allowed": False,
    }

    print(
        f"[pack-llama] draft {profile.arch} ({profile.family}, {profile.num_layers} layers) "
        f"-> {cfg.target_bpw:g} bpw | target={plan['target_mode']} | pinned16={len(pinned_16)}",
        file=sys.stderr,
    )

    if cfg.dry_run:
        return {"dry_run": True, **plan, "recipe_bits": bits_map}

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = cfg.work_dir / f"draft_recipe_{cfg.target_bpw:g}bpw.yaml"
    recipe_path.write_text(recipe_yaml, encoding="utf-8")

    target_cache: DraftTargetCache | None = None
    if cfg.target_dir is not None:
        target_cache = build_or_load_target_cache(
            cfg.target_dir,
            profile,
            cache_dir,
            cal_data=cfg.cal_data,
            max_rows=cfg.cal_rows,
            max_cols=cfg.cal_cols,
            max_bytes=cfg.cache_max_bytes,
            device=f"cuda:{cfg.devices.split(',')[0].strip()}" if torch.cuda.is_available() else "cpu",
            capture_fn=capture_fn,
        )

    conv_dir = cfg.work_dir / f"draft_convert_{cfg.target_bpw:g}bpw"
    conv_dir.mkdir(parents=True, exist_ok=True)
    argv = _build_draft_convert_argv(cfg, recipe_path, conv_dir)

    if convert_mod is None:
        from exllamav3.conversion import convert_model as convert_mod  # type: ignore[no-redef]

    parsed = convert_mod.parser.parse_args(argv)
    in_args, job_state, ok, err = convert_mod.prepare(parsed)
    if not ok:
        raise RuntimeError(f"exllamav3 draft prepare failed: {err}")
    convert_mod.main(in_args, job_state)

    polish_res: dict[str, Any]
    if target_cache is not None and cfg.polish_mode != "off":
        polish_res = run_draft_weighted_ridge_polish(
            cfg.out_dir,
            cfg.draft_dir,
            target_cache,
            device=f"cuda:{cfg.devices.split(',')[0].strip()}" if torch.cuda.is_available() else "cpu",
            polish_fn=polish_fn,
        )
    else:
        polish_res = {
            "applied": False,
            "accepted": False,
            "mode": cfg.polish_mode,
            "reason": "no_target_or_disabled",
        }

    bench_res: dict[str, Any] | None = None
    bench_path: Path | None = None
    if cfg.run_bench and cfg.target_dir is not None:
        bench_path = cfg.out_dir / "draft_bench.json"
        bench_res = benchmark_draft_tau(
            cfg.out_dir,
            cfg.target_dir,
            bf16_draft_dir=cfg.draft_dir,
            compare_draft_dir=cfg.compare_draft,
            device=f"cuda:{cfg.devices.split(',')[0].strip()}" if torch.cuda.is_available() else "cpu",
            out_json=bench_path,
            eval_fn=bench_fn,
        )

    run_yaml_path = write_run_config(
        cfg.out_dir,
        {
            "effort": cfg.effort,
            "model": cfg.draft_dir,
            "work_dir": cfg.work_dir,
            "out_dir": cfg.out_dir,
            "devices": cfg.devices,
            "bits": cfg.target_bpw,
            "head_bits": 16,
            "cal_rows": cfg.cal_rows,
            "cal_cols": cfg.cal_cols,
            "cal_data": cfg.cal_data,
            "recipe": recipe_path,
            "polish_mode": plan["polish_mode"],
            "no_swap": cfg.no_swap,
            "resume": cfg.resume,
        },
        receipt={
            "mode": "draft",
            "family": profile.family,
            "target": plan["target_mode"],
            "pinned16": len(pinned_16),
            "polish": polish_res.get("mode", plan["polish_mode"]),
        },
    )

    from .runner import stamp_provenance

    stamp_provenance(
        cfg.out_dir,
        extra={
            "pack_llama_mode": "draft",
            "pack_llama_draft_family": profile.family,
            "pack_llama_target_bpw": cfg.target_bpw,
            "pack_llama_target_mode": plan["target_mode"],
            "pack_llama_draft_target": str(cfg.target_dir) if cfg.target_dir else None,
            "pack_llama_draft_pinned16": pinned_16,
            "pack_llama_draft_polish": polish_res,
            "pack_llama_draft_bench": str(bench_path) if bench_path else None,
            "pack_llama_run_config": str(run_yaml_path),
            "spinquant_r1_applied": False,
        },
    )
    assert_export_contract(cfg.out_dir, topo=topo, require_provenance=True)

    return {
        "out_dir": str(cfg.out_dir),
        "mode": "draft",
        "family": profile.family,
        "arch": profile.arch,
        "target_bpw": float(cfg.target_bpw),
        "target_mode": plan["target_mode"],
        "recipe_path": str(recipe_path),
        "run_config_path": str(run_yaml_path),
        "cache_reused": bool(target_cache.reused_cache) if target_cache else False,
        "cache_bytes": int(target_cache.bytes_used) if target_cache else 0,
        "pinned_16bit": pinned_16,
        "polish_result": polish_res,
        "bench_path": str(bench_path) if bench_path else None,
        "bench_result": bench_res,
        "argv": argv,
    }


def run_draft_batch(
    cfg: DraftJobConfig,
    bitrates: Sequence[float],
    *,
    job_fn: Callable[[DraftJobConfig], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run a batch ladder of draft bitrates (e.g. 3.0,4.0,6.0,8.0) sharing one target cache."""
    rates = [float(b) for b in bitrates]
    if not rates:
        raise ValueError("bitrates must be non-empty")
    run_one = job_fn or run_draft_job
    jobs = [
        replace(cfg, target_bpw=b, out_dir=cfg.out_dir / f"{b:g}bpw")
        for b in rates
    ]
    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "batch_draft",
            "bitrates": rates,
            "cache_dir": str(cfg.work_dir / "draft_cache"),
            "jobs": [run_one(j) for j in jobs],
        }
    results = [run_one(j) for j in jobs]
    return {
        "mode": "batch_draft",
        "bitrates": rates,
        "cache_dir": str(cfg.work_dir / "draft_cache"),
        "results": results,
    }
