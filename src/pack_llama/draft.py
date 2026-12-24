"""DFlash-2 drafter quantization, target-weighted ridge polish, and tau benchmarking."""

from __future__ import annotations

import contextlib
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
from .contract import (
    assert_export_contract,
    inspect_model_topology,
    patch_tensors_in_place_batched,
    read_safetensors_header,
)
from .draft_opt import (
    compute_draft_hout_diag_from_grads,
    compute_survival_weighted_token_weights,
    optimal_shrink_hessian,
    paired_bootstrap_gate,
    recommend_hreg,
    solve_subspace_draft_ridge,
)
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

# Disjoint 50-prompt suite (10 code, 10 math, 10 reasoning, 10 chat, 10 structured) for no-regression gating.
DRAFT_EVAL_SUITE_50: tuple[dict[str, str], ...] = (
    # Code (10)
    {"id": "eval_code_01", "category": "code", "prompt": "Write a Python function to merge overlapping integer intervals sorted in ascending order."},
    {"id": "eval_code_02", "category": "code", "prompt": "Implement an iterative binary search in Rust that returns Option<usize> for the leftmost match."},
    {"id": "eval_code_03", "category": "code", "prompt": "Write a TypeScript generic debounce utility with cancel() and flush() methods."},
    {"id": "eval_code_04", "category": "code", "prompt": "Write a Python context manager that atomically replaces a target file using a temp file and os.replace."},
    {"id": "eval_code_05", "category": "code", "prompt": "Implement topological sort with cycle detection using Kahn's algorithm in Python."},
    {"id": "eval_code_06", "category": "code", "prompt": "Write a Go HTTP middleware that logs method, path, status code, and duration in milliseconds."},
    {"id": "eval_code_07", "category": "code", "prompt": "Implement a circular ring buffer of fixed capacity in C with push and pop returning bool."},
    {"id": "eval_code_08", "category": "code", "prompt": "Write a Python decorator that retries a function on transient exceptions with exponential backoff and jitter."},
    {"id": "eval_code_09", "category": "code", "prompt": "Implement a trie data structure in Python supporting insert, search, and starts_with."},
    {"id": "eval_code_10", "category": "code", "prompt": "Write a bash function that safely trims leading and trailing whitespace without spawning awk or sed."},
    # Math (10)
    {"id": "eval_math_01", "category": "math", "prompt": "Compute the eigenvalues and normalized eigenvectors of the matrix [[4, 1], [1, 4]]."},
    {"id": "eval_math_02", "category": "math", "prompt": "Prove by induction that the sum of the first n odd positive integers equals n squared."},
    {"id": "eval_math_03", "category": "math", "prompt": "Find the integral of x * e^(2x) dx using integration by parts and verify by differentiating."},
    {"id": "eval_math_04", "category": "math", "prompt": "How many distinct 5-card poker hands contain exactly one pair? Show the combinatorial derivation."},
    {"id": "eval_math_05", "category": "math", "prompt": "Solve the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2 and a_1 = 5."},
    {"id": "eval_math_06", "category": "math", "prompt": "Show that sqrt(3) is irrational using a concise proof by contradiction."},
    {"id": "eval_math_07", "category": "math", "prompt": "Compute 7^100 mod 13 using Fermat's little theorem and show every reduction step."},
    {"id": "eval_math_08", "category": "math", "prompt": "A coin lands heads with probability p. Derive the variance of the number of flips until the first head."},
    {"id": "eval_math_09", "category": "math", "prompt": "Find the minimum distance from the point (2, 3) to the line 3x + 4y - 10 = 0."},
    {"id": "eval_math_10", "category": "math", "prompt": "Explain why the harmonic series diverges using Cauchy's grouping comparison test."},
    # Reasoning (10)
    {"id": "eval_reas_01", "category": "reasoning", "prompt": "Three switches outside a closed room control three incandescent bulbs inside. You may enter once. How do you identify each switch?"},
    {"id": "eval_reas_02", "category": "reasoning", "prompt": "A database replica lags behind primary every night at 2 AM during low user traffic. List four likely causes and how to verify each."},
    {"id": "eval_reas_03", "category": "reasoning", "prompt": "You have 12 coins and one counterfeit coin of unknown weight (lighter or heavier). Outline a 3-weighing balance scale plan."},
    {"id": "eval_reas_04", "category": "reasoning", "prompt": "Compare optimistic locking and pessimistic locking for a high-contention inventory checkout service."},
    {"id": "eval_reas_05", "category": "reasoning", "prompt": "A microservice shows rising RSS memory over days despite flat heap usage in the language profiler. Diagnose the top suspects."},
    {"id": "eval_reas_06", "category": "reasoning", "prompt": "Explain the trade-offs between write-through, write-back, and write-around caching for an analytics dashboard."},
    {"id": "eval_reas_07", "category": "reasoning", "prompt": "Two trains start 180 km apart toward each other at 40 km/h and 50 km/h. A bird flies back and forth at 80 km/h until they meet. Total bird distance?"},
    {"id": "eval_reas_08", "category": "reasoning", "prompt": "A distributed job queue processes some tasks twice after a network partition. Explain how to make the consumer idempotent."},
    {"id": "eval_reas_09", "category": "reasoning", "prompt": "Why does adding an index speed up SELECT queries yet slow down high-throughput INSERT workloads?"},
    {"id": "eval_reas_10", "category": "reasoning", "prompt": "You deploy a new model version and latency improves 20%, yet conversion drops 2%. Design an investigation checklist."},
    # Chat (10)
    {"id": "eval_chat_01", "category": "chat", "prompt": "Give three practical tips for adjusting to a 9-hour eastward jet lag shift over a long weekend."},
    {"id": "eval_chat_02", "category": "chat", "prompt": "Explain how noise-canceling headphones work to a curious middle-school student in plain language."},
    {"id": "eval_chat_03", "category": "chat", "prompt": "Write a brief, polite email declining a meeting invite while proposing an async written update."},
    {"id": "eval_chat_04", "category": "chat", "prompt": "Compare cast iron, carbon steel, and stainless steel skillets for everyday home cooking."},
    {"id": "eval_chat_05", "category": "chat", "prompt": "Suggest a balanced beginner 3-day-per-week bodyweight strength routine requiring no equipment."},
    {"id": "eval_chat_06", "category": "chat", "prompt": "Why do stars twinkle at night while planets usually appear to shine steadily?"},
    {"id": "eval_chat_07", "category": "chat", "prompt": "Outline the core steps to brew a clean pour-over coffee using a V60 dripper."},
    {"id": "eval_chat_08", "category": "chat", "prompt": "Give five concise editing habits that make technical documentation easier to scan and trust."},
    {"id": "eval_chat_09", "category": "chat", "prompt": "Explain the difference between weather and climate using one concrete everyday analogy."},
    {"id": "eval_chat_10", "category": "chat", "prompt": "Recommend a packing checklist for a 3-day rainy mountain cabin trip with limited car space."},
    # Structured (10)
    {"id": "eval_str_01", "category": "structured", "prompt": "Return a JSON object describing a REST endpoint for creating an invoice with fields path, method, request_body, and response_codes."},
    {"id": "eval_str_02", "category": "structured", "prompt": "Write a SQL query using a CTE and window function to find the top 3 earners per department."},
    {"id": "eval_str_03", "category": "structured", "prompt": "Write a valid GitHub Actions YAML workflow that runs pytest and ruff on pull requests to main."},
    {"id": "eval_str_04", "category": "structured", "prompt": "Convert this sentence into JSON with keys person, action, location, and date: 'Alice presented the Q4 audit in Seattle on January 14.'"},
    {"id": "eval_str_05", "category": "structured", "prompt": "Write a PostgreSQL DDL table definition for orders with UUID primary key, foreign key to customers, status check constraint, and created_at."},
    {"id": "eval_str_06", "category": "structured", "prompt": "Write a concise Dockerfile for a multi-stage Python 3.12 application running as a non-root user."},
    {"id": "eval_str_07", "category": "structured", "prompt": "Provide a Markdown table comparing SQLite, PostgreSQL, and DuckDB across concurrency, hosting model, and best use case."},
    {"id": "eval_str_08", "category": "structured", "prompt": "Write a JSON Schema (draft 2020-12) validating a user profile with required username, email, and optional integer age >= 0."},
    {"id": "eval_str_09", "category": "structured", "prompt": "Write a SQL query to detect duplicate emails in a users table and return each email with its occurrence count."},
    {"id": "eval_str_10", "category": "structured", "prompt": "Write a clean nginx server block proxying /api/ to localhost:8000 with standard forwarded headers."},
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
    hess_dir: Path | None = None
    eval_suite: str = "quick"
    skip_fc_hin: bool = True
    out_scales: str = "auto"
    h1: bool = False
    hreg: float | None = None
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


def _extract_layer_index(name: str) -> int | None:
    parts = name.split(".")
    for i, tok in enumerate(parts):
        if tok == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return None
    return None


def build_draft_recipe(
    draft_dir: Path | str,
    target_bpw: float,
    profile: DrafterProfile,
    *,
    sens_by_tensor: dict[str, float] | None = None,
    tensor_numels: dict[str, int] | None = None,
    hess_meta: dict[str, Any] | None = None,
    layer_depth_prior: float | None = None,
) -> tuple[str, dict[str, float]]:
    """Build a draft-safe EXL3 YAML recipe with 16-bit pinned conv/selector and MILP-allocated weights.

    Fragile glue tensors (conv.kernel_projection, candidate_selector, norms) are pinned to 16-bit.
    Quantizable projections (fc, q/k/v/o, gate/up/down) are solved via HiGHS MILP with high floors
    on fc/k/v (target + 2 capped at 6-8), relaxing floors gracefully if budget is infeasible on tiny
    test models. When ``hess_meta`` (from ``capture_draft_hessians_prefill``) is provided, applies
    per-layer geometric error-amplification sensitivity (early layers feed all downstream layers)
    and optional empirical Hessian trace/importance modulation.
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
    hm = hess_meta or {}
    depth_gamma = (0.15 if hm else 0.0) if layer_depth_prior is None else float(layer_depth_prior)
    max_layers = max(1, int(profile.num_layers))

    # Median mean_diag across available Hessian entries for dimensionless energy scaling.
    diag_vals = sorted(
        float(v["mean_diag"])
        for k, v in hm.items()
        if not k.startswith("_") and isinstance(v, dict) and float(v.get("mean_diag", 0.0) or 0.0) > 0.0
    )
    med_diag = diag_vals[len(diag_vals) // 2] if diag_vals else 0.0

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
        if name in sens_map:
            sens = max(1e-12, float(sens_map[name]))
        else:
            sens = prior
            l_idx = _extract_layer_index(name)
            if l_idx is not None and depth_gamma != 0.0 and max_layers > 1:
                # Early draft layers amplify error through every downstream block.
                frac_early = float(max(0, max_layers - 1 - l_idx)) / float(max(1, max_layers - 1))
                sens *= 1.0 + depth_gamma * frac_early
            h_entry = hm.get(name)
            if isinstance(h_entry, dict):
                # Optional explicit importance or bounded log-ratio of input trace energy.
                if "importance" in h_entry and float(h_entry["importance"]) > 0.0:
                    sens *= max(0.5, min(2.5, float(h_entry["importance"])))
                elif med_diag > 0.0 and float(h_entry.get("mean_diag", 0.0) or 0.0) > 0.0:
                    e_ratio = float(h_entry["mean_diag"]) / med_diag
                    sens *= max(0.75, min(1.5, math.pow(e_ratio, 0.15)))
                # Extra protection if the tensor carries real output Fisher hout_diag.
                if h_entry.get("has_hout_diag"):
                    sens *= 1.05
            sens = max(1e-12, float(sens))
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
        # candidate_selector.hidden_projection has qmap=None in exllamav3 v1.7.5 (unbudgeted);
        # omitting it from YAML prevents allocation.py unknown-key errors while keeping it 16-bit.
        if "candidate_selector" in name:
            continue
        lines.append(f'  "{name}": 16')
    for name, _, _ in quant_items:
        b = _snap_draft_rate(sol.bits_by_group[name])
        bits_map[name] = float(b)
        lines.append(f'  "{name}": {b:g}')

    return "\n".join(lines) + "\n", bits_map


def shrink_hessian_toward_diag(
    h_mat: torch.Tensor,
    n_tokens: int,
    *,
    min_full_rank_ratio: float = 4.0,
    base_ridge: float = 1e-4,
    iso_floor: float = 0.05,
    method: str = "oas",
    target_diag_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Shrink empirical H_in toward a structured diagonal/isotropic target when n_tokens is small.

    Defaults to analytical Oracle Approximating Shrinkage (OAS) with effective-rank adaptive
    ridge so rank-deficient low-token captures (e.g. down_proj dim=18944 with < 4*dim tokens)
    preserve channel variance heterogeneity without overfitting Marchenko-Pastur noise spikes.
    Also supports ``method="ledoit_wolf"`` and legacy ``method="linear"``.
    """
    return optimal_shrink_hessian(
        h_mat,
        n_tokens,
        min_full_rank_ratio=min_full_rank_ratio,
        base_ridge=base_ridge,
        iso_floor=iso_floor,
        method=method,
        target_diag_weight=target_diag_weight,
    )


def should_hot_patch(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    tau_eps: float = 0.001,
    tps_margin: float = 1.005,
    sampled_tau_tol: float = 0.02,
    bootstrap_confidence: float = 0.90,
) -> tuple[bool, str]:
    """Strict no-regression hot-patch gate for DFlash-2 drafters.

    Accepts candidate only when deterministic greedy tau strictly beats baseline (without a
    material drop in fixed-seed sampled tau), OR greedy tau ties within tau_eps while greedy
    tok/s improves by >= tps_margin and sampled tau does not regress. When ``per_prompt``
    records are present on both runs, applies a paired bootstrap confidence gate to reject
    noisy wins caused by one or two outlier prompts.
    """
    c_g = candidate.get("modes", candidate).get("greedy", candidate)
    b_g = baseline.get("modes", baseline).get("greedy", baseline)
    c_s = candidate.get("modes", candidate).get("sampled_t0.6")
    b_s = baseline.get("modes", baseline).get("sampled_t0.6")

    cg_tau = float(c_g["tau"])
    bg_tau = float(b_g["tau"])
    cg_tps = float(c_g["tok_per_s"])
    bg_tps = float(b_g["tok_per_s"])

    sampled_ok = True
    if c_s is not None and b_s is not None:
        sampled_ok = float(c_s["tau"]) >= float(b_s["tau"]) - float(sampled_tau_tol)

    c_pp = c_g.get("per_prompt")
    b_pp = b_g.get("per_prompt")
    paired_info: dict[str, Any] | None = None
    if isinstance(c_pp, list) and isinstance(b_pp, list) and c_pp and b_pp:
        b_map = {str(r.get("id", i)): float(r["tau"]) for i, r in enumerate(b_pp) if "tau" in r}
        c_vals: list[float] = []
        b_vals: list[float] = []
        for i, r in enumerate(c_pp):
            pid = str(r.get("id", i))
            if pid in b_map and "tau" in r:
                c_vals.append(float(r["tau"]))
                b_vals.append(b_map[pid])
        if len(c_vals) >= 4:
            paired_info = paired_bootstrap_gate(
                c_vals,
                b_vals,
                min_mean_delta=float(tau_eps),
                confidence=float(bootstrap_confidence),
            )

    if cg_tau > bg_tau + float(tau_eps) and sampled_ok:
        if paired_info is not None and not paired_info["passed"]:
            return False, (
                f"paired_bootstrap_rejected (tau {bg_tau:.4f}->{cg_tau:.4f}, "
                f"ci=[{paired_info['ci_low']:.4f}, {paired_info['ci_high']:.4f}], "
                f"wins={paired_info['wins']}/{paired_info['n_pairs']})"
            )
        suffix = (
            f" [paired ci={paired_info['ci_low']:.4f}..{paired_info['ci_high']:.4f}]"
            if paired_info is not None
            else ""
        )
        return True, f"greedy_tau_win ({bg_tau:.4f} -> {cg_tau:.4f}){suffix}"
    if abs(cg_tau - bg_tau) <= float(tau_eps) and cg_tps >= bg_tps * float(tps_margin) and sampled_ok:
        return True, f"greedy_tps_win ({bg_tps:.2f} -> {cg_tps:.2f} tok/s)"
    return False, f"no_clear_win (tau {bg_tau:.4f}->{cg_tau:.4f}, tps {bg_tps:.2f}->{cg_tps:.2f}, sampled_ok={sampled_ok})"


def _apply_rms_weight(x: torch.Tensor, norm_mod: Any, eps: float = 1e-6) -> torch.Tensor:
    """Apply an exllamav3 RMSNorm module weight in FP32 with safe fallback."""
    if norm_mod is None:
        return x
    w = getattr(norm_mod, "weight", None)
    if w is None and hasattr(norm_mod, "get_tensors"):
        ts = norm_mod.get_tensors()
        if ts:
            w = next(iter(ts.values()))
    r_eps = float(getattr(norm_mod, "rms_norm_eps", getattr(norm_mod, "eps", eps)))
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + r_eps)
    if w is not None:
        y = y * w.to(device=y.device, dtype=y.dtype)
    return y


def _build_masked_draft_block(
    anchor_embed: torch.Tensor,
    mask_embed: torch.Tensor,
    block_len: int,
) -> torch.Tensor:
    """Build exact DFlash-2 runtime block input ``[anchor, mask_token_id x (block_len - 1)]``.

    At runtime, ``block_size - 1`` of ``block_size`` input positions (15/16 = 93.75%) are
    ``mask_token_id`` embeddings rather than real text tokens.
    """
    b_len = max(1, int(block_len))
    anchor = anchor_embed[:, :1, :]
    if b_len == 1:
        return anchor
    bsz = int(anchor.shape[0])
    m_vec = mask_embed.to(device=anchor.device, dtype=anchor.dtype).reshape(1, 1, -1)
    return torch.cat([anchor, m_vec.expand(bsz, b_len - 1, -1)], dim=1)


def _extract_linear_weight_oi(
    lin_mod: Any,
    *,
    dtype: torch.dtype = torch.float16,
    device_out: Any = "cpu",
) -> torch.Tensor | None:
    """Extract linear weight in ``[out_features, in_features]`` layout across FP16/EXL3 modules."""
    inner = getattr(lin_mod, "inner", None)
    if inner is not None and hasattr(inner, "get_weight_tensor"):
        w = inner.get_weight_tensor()
        if torch.is_tensor(w):
            in_f = getattr(lin_mod, "in_features", None)
            out_f = getattr(lin_mod, "out_features", None)
            if in_f is not None and out_f is not None and tuple(w.shape) == (int(in_f), int(out_f)):
                w = w.T
            return w.detach().to(device=device_out, dtype=dtype).contiguous()
    if hasattr(lin_mod, "weight") and torch.is_tensor(lin_mod.weight):
        return lin_mod.weight.detach().to(device=device_out, dtype=dtype).contiguous()
    if hasattr(lin_mod, "get_tensors"):
        for tk, tv in lin_mod.get_tensors().items():
            if (tk.endswith(".weight") or tk == "weight") and torch.is_tensor(tv):
                return tv.detach().to(device=device_out, dtype=dtype).contiguous()
    return None


def _grouped_dynamic_convolve_torch(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable pure-PyTorch grouped dynamic causal conv matching exllamav3 arch_specific/dflash2.py."""
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.float().view(batch, length, groups, group_size)
    dyn = dynamic.float().view(batch, length, base.shape[0], groups, 1)
    out = torch.zeros_like(blocks)
    for offset in range(min(int(base.shape[0]), int(length))):
        values = blocks[:, : length - offset]
        kernel = base[offset].float().to(hidden.device).view(1, 1, groups, group_size)
        weights = kernel + dyn[:, offset:, offset]
        pad_out = out[:, offset:] + weights * values
        out = pad_out if offset == 0 else torch.cat([out[:, :offset], pad_out], dim=1)
    out = out.view(batch, length, hidden_size)
    if residual is not None:
        return residual.float() + out
    return out


def _apply_rope_torch(
    q: torch.Tensor | None,
    k: torch.Tensor | None,
    rope: Any,
    *,
    position_offset: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Exact differentiable pure-PyTorch RoPE matching exllamav3 NeoX/GPT-J conventions."""
    if rope is None:
        return q, k
    inv_freq = getattr(rope, "inv_freq", None)
    if inv_freq is None or not torch.is_tensor(inv_freq):
        return q, k
    ref = q if q is not None else k
    if ref is None:
        return q, k
    seq_len = int(ref.shape[1])
    inv_f = inv_freq.to(device=ref.device, dtype=torch.float32)
    rot_dim = int(inv_f.numel()) * 2
    attn_factor = float(getattr(rope, "attn_factor", 1.0))
    rope_cfg = getattr(rope, "rope_settings", None)
    style_val = int(getattr(rope_cfg, "rope_style", 2))

    pos = torch.arange(position_offset, position_offset + seq_len, device=ref.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_f)
    cos = (torch.cos(freqs) * attn_factor).view(1, seq_len, 1, -1)
    sin = (torch.sin(freqs) * attn_factor).view(1, seq_len, 1, -1)

    def _rot(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        tf = t.float()
        head_dim = int(tf.shape[-1])
        x_rot = tf[..., :rot_dim]
        if style_val == 1:
            # GPT-J interleaved pairs
            x1 = x_rot[..., 0::2]
            x2 = x_rot[..., 1::2]
            r1 = x1 * cos - x2 * sin
            r2 = x2 * cos + x1 * sin
            y_rot = torch.stack((r1, r2), dim=-1).flatten(-2)
        else:
            # NeoX split-half rotation (default for DFlash / DFlash-2)
            half = rot_dim // 2
            x1 = x_rot[..., :half]
            x2 = x_rot[..., half:]
            y_rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        out = torch.cat((y_rot, tf[..., rot_dim:]), dim=-1) if rot_dim < head_dim else y_rot
        return out.to(t.dtype) if not torch.is_grad_enabled() else out

    return _rot(q), _rot(k)


def _apply_k_rope_ctx(attn: Any, ck: torch.Tensor, *, position_offset: int = 0) -> torch.Tensor:
    """Apply k_norm + RoPE at ``position_offset`` to context keys (matching dflash.py:195-206)."""
    norm_eps = float(getattr(attn, "norm_eps", 1e-6))
    k_norm = getattr(attn, "k_norm", None)
    k_norm_t = getattr(attn, "k_norm_tensor", None)
    if k_norm is not None:
        ck = _apply_rms_weight(ck, k_norm, norm_eps)
    elif k_norm_t is not None:
        ck_f = ck.float()
        ck = ck_f * torch.rsqrt(ck_f.square().mean(dim=-1, keepdim=True) + norm_eps) * k_norm_t.to(device=ck.device, dtype=torch.float32)
    rope = getattr(attn, "rope", None)
    _, ck_r = _apply_rope_torch(None, ck, rope, position_offset=position_offset)
    return ck_r if ck_r is not None else ck


def _dflash2_block_attention_forward(
    blk: Any,
    q_in: torch.Tensor,
    ctx_k: torch.Tensor | None,
    ctx_v: torch.Tensor | None,
    *,
    position_offset: int = 0,
    is_causal: bool = True,
) -> torch.Tensor:
    """Exact block self+cross attention for DFlash2Block matching exllamav3 semantics.

    Runs attn_norm -> attn_conv.prepare -> q_proj / q_norm / k_norm / RoPE ->
    scaled dot-product attention over ``[ctx_k, q_k]`` / ``[ctx_v, q_v]`` -> o_proj ->
    attn_conv.finish(residual=x), so ``o_proj`` inputs and downstream post-attention
    residuals feeding ``mlp_norm -> mlp_conv -> mlp`` are exact across every layer.
    """
    attn = blk.attn
    x = q_in.float()
    bsz, q_len, hidden = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])

    y_norm = blk.attn_norm.forward(x, {}, out_dtype=torch.half)
    y_conv, k_dyn = blk.attn_conv.prepare(y_norm, {})

    num_q = int(getattr(attn, "num_q_heads", 1))
    num_kv = int(getattr(attn, "num_kv_heads", num_q))
    head_dim = int(getattr(attn, "head_dim", hidden // max(1, num_q)))

    q = attn.q_proj.forward(y_conv, {}).view(bsz, q_len, num_q, head_dim)
    qk = attn.k_proj.forward(y_conv, {}).view(bsz, q_len, num_kv, head_dim)
    qv = attn.v_proj.forward(y_conv, {}).view(bsz, q_len, num_kv, head_dim)

    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    q_norm_t = getattr(attn, "q_norm_tensor", None)
    k_norm_t = getattr(attn, "k_norm_tensor", None)
    norm_eps = float(getattr(attn, "norm_eps", 1e-6))

    if q_norm is not None:
        q = _apply_rms_weight(q, q_norm, norm_eps).to(q.dtype)
    elif q_norm_t is not None:
        q = q.float() * torch.rsqrt(q.float().square().mean(dim=-1, keepdim=True) + norm_eps)
        q = (q * q_norm_t.to(device=q.device, dtype=torch.float32)).to(q.dtype)

    if k_norm is not None:
        qk = _apply_rms_weight(qk, k_norm, norm_eps).to(qk.dtype)
    elif k_norm_t is not None:
        qk = qk.float() * torch.rsqrt(qk.float().square().mean(dim=-1, keepdim=True) + norm_eps)
        qk = (qk * k_norm_t.to(device=qk.device, dtype=torch.float32)).to(qk.dtype)

    rope = getattr(attn, "rope", None)
    if rope is not None:
        if not torch.is_grad_enabled() and hasattr(rope, "apply"):
            pos_t = torch.full((bsz,), int(position_offset), dtype=torch.int32, device=q.device)
            with contextlib.suppress(Exception):
                q, qk = rope.apply(q, qk, 0, pos_t, None, False, None, None, norm_eps, 0.0, None)
        else:
            q_r, qk_r = _apply_rope_torch(q, qk, rope, position_offset=position_offset)
            q = q_r if q_r is not None else q
            qk = qk_r if qk_r is not None else qk

    if ctx_k is not None and ctx_v is not None and ctx_k.shape[1] > 0:
        k_all = torch.cat([ctx_k.to(device=qk.device, dtype=qk.dtype), qk], dim=1)
        v_all = torch.cat([ctx_v.to(device=qv.device, dtype=qv.dtype), qv], dim=1)
        ctx_len = int(ctx_k.shape[1])
    else:
        k_all, v_all, ctx_len = qk, qv, 0

    # Expand GQA heads for portable SDPA execution.
    if num_kv != num_q:
        rep = num_q // max(1, num_kv)
        k_all = k_all.repeat_interleave(rep, dim=2)
        v_all = v_all.repeat_interleave(rep, dim=2)

    q_t = q.transpose(1, 2).float()
    k_t = k_all.transpose(1, 2).float()
    v_t = v_all.transpose(1, 2).float()

    # Every query attends to all preceding context tokens; block-to-block obeys is_causal.
    attn_mask = None
    if is_causal and q_len > 1:
        tot_len = ctx_len + q_len
        qi = torch.arange(q_len, device=q_t.device).unsqueeze(1)
        ki = torch.arange(tot_len, device=q_t.device).unsqueeze(0)
        allowed = ki <= (ctx_len + qi)
        attn_mask = torch.zeros((q_len, tot_len), dtype=q_t.dtype, device=q_t.device)
        attn_mask.masked_fill_(~allowed, float("-inf"))

    attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)
    attn_out = attn_out.transpose(1, 2).reshape(bsz, q_len, num_q * head_dim).to(y_conv.dtype)
    o_out = attn.o_proj.forward(attn_out, {})
    x = blk.attn_conv.finish(o_out, k_dyn, residual=x)

    y_mlp_in = blk.mlp_norm.forward(x, {}, out_dtype=torch.half)
    y_mlp_conv, m_dyn = blk.mlp_conv.prepare(y_mlp_in, {})
    m_out = blk.mlp.forward(y_mlp_conv, {})
    x = blk.mlp_conv.finish(m_out, m_dyn, residual=x)
    return x


def _dflash2_block_autograd_forward(
    blk: Any,
    q_in: torch.Tensor,
    ctx_k: torch.Tensor | None,
    ctx_v: torch.Tensor | None,
    weights_oi: dict[str, torch.Tensor],
    captured_out_refs: dict[str, torch.Tensor],
    *,
    position_offset: int = 0,
    is_causal: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch differentiable DFlash2Block forward for exact ``hout_diag`` autograd.

    Avoids non-autograd exllamav3 CUDA extensions (LinearFP16, ext.rope, ext.dflash2_dynconv,
    ext.rms_norm) so every draft Linear output carries live ``requires_grad=True``.
    """

    def _lin(mod: Any, inp: torch.Tensor) -> torch.Tensor:
        key = str(getattr(mod, "key", ""))
        w = weights_oi.get(key)
        if w is None:
            w = _extract_linear_weight_oi(mod, dtype=torch.float32, device_out=inp.device)
        if w is None:
            raise RuntimeError(f"missing linear weight for autograd key {key!r}")
        out = F.linear(inp.to(w.dtype), w).float()
        if key and out.requires_grad:
            captured_out_refs[key] = out
        return out

    def _conv_prepare(conv: Any, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        proj_mod = getattr(conv, "proj", conv)
        dyn = _lin(proj_mod, inp)
        k_sz = int(getattr(conv, "kernel_size", 2))
        groups = int(getattr(conv, "groups", 1))
        g_sz = int(getattr(conv, "group_size", inp.shape[-1] // max(1, groups)))
        dyn = dyn.view(*inp.shape[:-1], 2, k_sz, groups)
        y = _grouped_dynamic_convolve_torch(inp, dyn[..., 0, :, :], conv.base_kernel[0], g_sz)
        return y, dyn[..., 1, :, :]

    def _conv_finish(conv: Any, inp: torch.Tensor, dyn: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        groups = int(getattr(conv, "groups", 1))
        g_sz = int(getattr(conv, "group_size", inp.shape[-1] // max(1, groups)))
        return _grouped_dynamic_convolve_torch(inp, dyn, conv.base_kernel[1], g_sz, residual=residual)

    attn = blk.attn
    x = q_in.float()
    bsz, q_len, hidden = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    norm_eps = float(getattr(attn, "norm_eps", 1e-6))

    y_norm = _apply_rms_weight(x, blk.attn_norm, norm_eps)
    y_conv, k_dyn = _conv_prepare(blk.attn_conv, y_norm)

    num_q = int(getattr(attn, "num_q_heads", 1))
    num_kv = int(getattr(attn, "num_kv_heads", num_q))
    head_dim = int(getattr(attn, "head_dim", hidden // max(1, num_q)))

    q = _lin(attn.q_proj, y_conv).view(bsz, q_len, num_q, head_dim)
    qk = _lin(attn.k_proj, y_conv).view(bsz, q_len, num_kv, head_dim)
    qv = _lin(attn.v_proj, y_conv).view(bsz, q_len, num_kv, head_dim)

    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    q_norm_t = getattr(attn, "q_norm_tensor", None)
    k_norm_t = getattr(attn, "k_norm_tensor", None)
    if q_norm is not None:
        q = _apply_rms_weight(q, q_norm, norm_eps)
    elif q_norm_t is not None:
        q = q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + norm_eps) * q_norm_t.to(device=q.device, dtype=torch.float32)
    if k_norm is not None:
        qk = _apply_rms_weight(qk, k_norm, norm_eps)
    elif k_norm_t is not None:
        qk = qk * torch.rsqrt(qk.square().mean(dim=-1, keepdim=True) + norm_eps) * k_norm_t.to(device=qk.device, dtype=torch.float32)

    q_r, qk_r = _apply_rope_torch(q, qk, getattr(attn, "rope", None), position_offset=position_offset)
    q = q_r if q_r is not None else q
    qk = qk_r if qk_r is not None else qk

    if ctx_k is not None and ctx_v is not None and ctx_k.shape[1] > 0:
        k_all = torch.cat([ctx_k.float().to(qk.device), qk], dim=1)
        v_all = torch.cat([ctx_v.float().to(qv.device), qv], dim=1)
        ctx_len = int(ctx_k.shape[1])
    else:
        k_all, v_all, ctx_len = qk, qv, 0

    if num_kv != num_q:
        rep = num_q // max(1, num_kv)
        k_all = k_all.repeat_interleave(rep, dim=2)
        v_all = v_all.repeat_interleave(rep, dim=2)

    q_t = q.transpose(1, 2)
    k_t = k_all.transpose(1, 2)
    v_t = v_all.transpose(1, 2)

    attn_mask = None
    if is_causal and q_len > 1:
        tot_len = ctx_len + q_len
        qi = torch.arange(q_len, device=q_t.device).unsqueeze(1)
        ki = torch.arange(tot_len, device=q_t.device).unsqueeze(0)
        allowed = ki <= (ctx_len + qi)
        attn_mask = torch.zeros((q_len, tot_len), dtype=q_t.dtype, device=q_t.device)
        attn_mask.masked_fill_(~allowed, float("-inf"))

    attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)
    attn_out = attn_out.transpose(1, 2).reshape(bsz, q_len, num_q * head_dim)
    o_out = _lin(attn.o_proj, attn_out)
    x = _conv_finish(blk.attn_conv, o_out, k_dyn, x)

    y_mlp_in = _apply_rms_weight(x, blk.mlp_norm, norm_eps)
    y_mlp_conv, m_dyn = _conv_prepare(blk.mlp_conv, y_mlp_in)
    gates = getattr(blk.mlp, "gates", None) or [blk.mlp.gate_proj]
    ups = getattr(blk.mlp, "ups", None) or [blk.mlp.up_proj]
    downs = getattr(blk.mlp, "downs", None) or [blk.mlp.down_proj]
    m_out = None
    for g_mod, u_mod, d_mod in zip(gates, ups, downs, strict=True):
        gate_out = _lin(g_mod, y_mlp_conv)
        up_out = _lin(u_mod, y_mlp_conv)
        act_out = F.silu(gate_out) * up_out
        part = _lin(d_mod, act_out)
        m_out = part if m_out is None else (m_out + part)
    assert m_out is not None
    x = _conv_finish(blk.mlp_conv, m_out, m_dyn, x)
    return x


def _load_hess_meta(hess_dir: Path | None) -> dict[str, Any]:
    if hess_dir is None:
        return {}
    meta_path = Path(hess_dir) / "_draft_hess_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _hess_dir_has_hout_diag(hess_dir: Path | None) -> bool:
    if hess_dir is None or not Path(hess_dir).is_dir():
        return False
    meta = _load_hess_meta(hess_dir)
    if any(isinstance(v, dict) and v.get("has_hout_diag") for k, v in meta.items() if not k.startswith("_")):
        return True
    for sf in Path(hess_dir).glob("*.safetensors"):
        if sf.name.startswith("_"):
            continue
        try:
            header, _ = read_safetensors_header(sf)
            if "hout_diag" in header or "hout" in header:
                return True
        except Exception:
            continue
    return False


def capture_draft_hessians_prefill(
    target_dir: Path | str,
    draft_dir: Path | str,
    hess_dir: Path | str,
    token_rows: Sequence[torch.Tensor],
    *,
    target_layer_ids: Sequence[int] | None = None,
    tap_shift: int | None = None,
    block_size: int = 16,
    min_full_rank_ratio: float = 4.0,
    skip_fc_hin: bool = True,
    shrink_method: str = "oas",
    token_weights: Sequence[torch.Tensor] | None = None,
    compute_hout: bool = False,
    selector_eta: float = 0.25,
    top_k: int = 16,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Batched prefill target-coupled H_in (and optional hout_diag) capture for DFlash-2.

    Fixes vs naive draft capture:
    - Resolves ``tap_shift`` directly from the drafter config (0 for DFlash-2, 1 for DFlash-1).
    - Matches target layers safely via ``getattr(mod, "layer_idx", step_i - 1)``.
    - Handles ``input_layer.aux_norms`` and ``input_embedding_scale`` when present.
    - Runs exact full block attention (q_norm, k_norm, RoPE, SDPA over ``[ctx_k, q_k]``) so
      ``o_proj`` and all downstream post-attention MLP residuals are exact across every layer.
    - Applies analytical OAS shrinkage (variance-preserving diagonal target + effective-rank
      adaptive ridge) to prevent rank-deficient Marchenko-Pastur overfitting.
    - Optionally weights H_in accumulation by survival/acceptance ``token_weights`` and exports
      exact per-tensor ``hout_diag`` via autograd through top-K unary KL + selector subspace
      loss for stock ``exllamav3 -hess <dir> -h1 --out_scales yaqa``.
    """
    import gc

    from exllamav3 import Cache, Config, Model
    from exllamav3.modules import Linear
    from safetensors.torch import save_file

    from .hessian import pack_upper_tri

    h_root = Path(hess_dir)
    h_root.mkdir(parents=True, exist_ok=True)
    prof = resolve_drafter_profile(draft_dir)
    d_cfg = Config.from_directory(str(draft_dir))
    resolved_shift = int(getattr(d_cfg, "tap_shift", 0)) if tap_shift is None else int(tap_shift)
    tids = tuple(int(x) for x in (target_layer_ids if target_layer_ids is not None else prof.target_layer_ids))
    if not tids:
        raise ValueError(f"no target_layer_ids resolved for {draft_dir}")
    tap_set = {tid + resolved_shift for tid in tids}
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    # Pass 1: batched prefill through target model to collect exact aux_hidden_states + mask embed on CPU.
    t_cfg = Config.from_directory(str(target_dir))
    t_model = Model.from_config(t_cfg)
    max_seq = max(int(r.shape[-1]) for r in token_rows)
    t_cache = Cache(t_model, max_num_tokens=max(2048, max_seq), max_batch_size=1)
    t_model.load()
    taps_by_row: list[torch.Tensor] = []
    embeds_by_row: list[torch.Tensor] = []
    lm_head_weight: torch.Tensor | None = None
    mask_embed_cpu: torch.Tensor | None = None
    mask_token_id = int(getattr(d_cfg, "mask_token_id", 0))
    embed_modules = 1
    if len(getattr(t_model, "modules", ())) > 1:
        second_key = str(getattr(t_model.modules[1], "key", ""))
        if second_key.endswith("embed_norm"):
            embed_modules = 2
    try:
        if compute_hout and getattr(t_model, "logit_layer_idx", None) is not None:
            lm_mod = t_model.modules[t_model.logit_layer_idx]
            lm_head_weight = _extract_linear_weight_oi(lm_mod, dtype=torch.float16, device_out="cpu")

        with torch.no_grad():
            # Compute exact target mask_token_id embedding for [anchor, mask x (block_size-1)] blocks.
            m_ids = torch.tensor([[mask_token_id]], dtype=torch.long, device="cpu")
            m_x: Any = m_ids
            m_params: dict[str, Any] = {"input_ids": m_ids}
            for e_mod in t_model.modules[:embed_modules]:
                m_x = e_mod.prepare_for_device(m_x, m_params)
                m_x = e_mod.forward(m_x, m_params)
            if torch.is_tensor(m_x):
                mask_embed_cpu = m_x.detach().to(torch.float16).cpu()

            for row in token_rows:
                ids = row.reshape(1, -1).to(dtype=torch.long, device="cpu")
                params: dict[str, Any] = {"input_ids": ids}
                x = ids
                row_taps: dict[int, torch.Tensor] = {}
                max_tap = max(tap_set)
                for step_i, step in enumerate(t_model.fwd_modules):
                    mod, inst = (step[0], step[1]) if isinstance(step, tuple) else (step.module, step)
                    params["layer_instance"] = inst
                    x = mod.prepare_for_device(x, params)
                    x = mod.forward(x, params)
                    if step_i == (embed_modules - 1) and torch.is_tensor(x):
                        embeds_by_row.append(x.detach().to(torch.float16).cpu())
                    raw_lid = getattr(mod, "layer_idx", None)
                    layer_id = int(raw_lid) if raw_lid is not None else (step_i - 1)
                    if step_i > 0 and layer_id in tap_set and torch.is_tensor(x):
                        row_taps[layer_id] = x.detach().to(torch.float16).cpu()
                    if len(row_taps) == len(tap_set) or (step_i > 0 and layer_id >= max_tap and len(row_taps) > 0):
                        break
                ordered = [row_taps[tid + resolved_shift] for tid in tids if (tid + resolved_shift) in row_taps]
                if not ordered:
                    raise RuntimeError(f"no target layer taps matched tap_set={sorted(tap_set)}")
                taps_by_row.append(torch.cat(ordered, dim=-1).contiguous())
    finally:
        t_model.unload()
        del t_model, t_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 2: batched forward through BF16 drafter using exact masked blocks and context RoPE.
    d_model = Model.from_config(d_cfg)
    d_model.load()
    all_linears: dict[str, Any] = {}
    linears: dict[str, Any] = {}
    stack = list(d_model.modules)
    while stack:
        m = stack.pop()
        if isinstance(m, Linear):
            k = str(getattr(m, "key", ""))
            if k:
                all_linears[k] = m
            if k and "kernel_projection" not in k and "candidate_selector" not in k and not (skip_fc_hin and k == "fc"):
                linears[k] = m
        stack.extend(getattr(m, "modules", []))

    h_acc: dict[str, torch.Tensor] = {}
    cpu_bufs: dict[str, list[torch.Tensor]] = {}
    cpu_buf_rows: dict[str, int] = {}
    cpu_flush_rows = 1024
    w_counts: dict[str, float] = {}
    t_counts: dict[str, int] = {}
    hout_acc: dict[str, torch.Tensor] = {}
    hout_counts: dict[str, int] = {}
    orig_fwds: dict[str, Any] = {}
    current_row_w: list[torch.Tensor | None] = [None]

    def _flush_cpu_buf(k_name: str) -> None:
        chunks = cpu_bufs.get(k_name)
        if not chunks:
            return
        buf = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        h_acc[k_name].addmm_(buf.T, buf)
        chunks.clear()
        cpu_buf_rows[k_name] = 0

    # Keep large (e.g. 18944x18944) H_in accumulators on GPU when free VRAM has >= 6 GiB headroom
    # (400x faster than CPU addmm_); otherwise fall back to buffered CPU accumulation.
    gpu_budget = 0
    if dev.type == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(dev)
        head_reserve = (lm_head_weight.numel() * 2) if (compute_hout and lm_head_weight is not None) else 0
        gpu_budget = max(0, int(free_b) - head_reserve - 6 * (1024**3))
    gpu_used_acc = 0

    for k, lin in sorted(linears.items()):
        in_f = int(lin.in_features)
        mat_bytes = in_f * in_f * 4
        if dev.type == "cuda" and (in_f <= 8192 or (gpu_used_acc + mat_bytes <= gpu_budget)):
            acc_dev = str(dev)
            gpu_used_acc += mat_bytes
        else:
            acc_dev = "cpu"
        h_acc[k] = torch.zeros((in_f, in_f), dtype=torch.float32, device=acc_dev)
        if acc_dev == "cpu":
            cpu_bufs[k] = []
            cpu_buf_rows[k] = 0
        w_counts[k] = 0.0
        t_counts[k] = 0
        orig_fwds[k] = lin.forward

        def _make_hook(fn: Any, k_name: str, a_dev: str) -> Any:
            def _hook(x_in: Any, params_in: Any = None, **kwargs: Any) -> Any:
                if torch.is_tensor(x_in) and x_in.ndim >= 2:
                    xf = x_in.detach().reshape(-1, x_in.shape[-1]).float()
                    n_rows = int(xf.shape[0])
                    if n_rows > 0:
                        rw = current_row_w[0]
                        if rw is not None and rw.numel() == n_rows:
                            wf = rw.to(device=xf.device, dtype=torch.float32).clamp(min=0.0)
                            xs = xf * torch.sqrt(wf).unsqueeze(-1)
                            w_sum = float(wf.sum().item())
                        else:
                            xs = xf
                            w_sum = float(n_rows)
                        if a_dev == "cpu":
                            cpu_bufs[k_name].append(xs.cpu())
                            cpu_buf_rows[k_name] += n_rows
                            if cpu_buf_rows[k_name] >= cpu_flush_rows:
                                _flush_cpu_buf(k_name)
                        else:
                            h_acc[k_name].addmm_(xs.T, xs)
                        w_counts[k_name] += w_sum
                        t_counts[k_name] += n_rows
                return fn(x_in, **kwargs) if params_in is None else fn(x_in, params_in, **kwargs)

            return _hook

        lin.forward = _make_hook(orig_fwds[k], k, acc_dev)

    blocks = [m for m in getattr(d_model, "modules", []) if hasattr(m, "attn") and hasattr(m, "mlp")]
    final_norm = next(
        (m for m in reversed(getattr(d_model, "modules", [])) if getattr(m, "key", "") == "norm"),
        None,
    )
    sel_mod = getattr(d_model, "selector", None)
    sel_proj_w: torch.Tensor | None = None
    if sel_mod is not None and hasattr(sel_mod, "hidden_proj"):
        sel_proj_w = _extract_linear_weight_oi(sel_mod.hidden_proj, dtype=torch.float32, device_out=dev)

    input_layer = getattr(d_model, "input_layer", None)
    emb_scale = float(getattr(input_layer, "input_embedding_scale", 1.0)) if input_layer is not None else 1.0
    aux_norms = list(getattr(input_layer, "aux_norms", ())) if input_layer is not None else []
    n_taps = len(tids)
    out_mult = float(getattr(d_cfg, "output_multiplier", 1.0))
    softcap = float(getattr(d_cfg, "final_logit_softcapping", 0.0))

    # Learned mask_embedding (if shipped by drafter) overrides target embedding table row.
    learned_mask_emb = getattr(input_layer, "mask_embedding", None) if input_layer is not None else None
    if torch.is_tensor(learned_mask_emb):
        mask_vec = learned_mask_emb.detach().to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
    elif mask_embed_cpu is not None:
        mask_vec = mask_embed_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, -1) * emb_scale
    else:
        mask_vec = None

    # Evenly spaced subset (up to 64 rows) for differentiable hout_diag capture.
    n_total_rows = len(taps_by_row)
    max_hout_rows = 64
    if compute_hout and lm_head_weight is not None and blocks and n_total_rows > 0:
        if n_total_rows <= max_hout_rows:
            hout_rows = list(range(n_total_rows))
        else:
            hout_rows = sorted(
                {
                    int(round(i * (n_total_rows - 1) / float(max_hout_rows - 1)))
                    for i in range(max_hout_rows)
                }
            )
    else:
        hout_rows = []

    autograd_weights: dict[str, torch.Tensor] = {}
    head_d: torch.Tensor | None = None
    stride = max(1, int(block_size))

    def _prepare_row_ctx_and_q(taps_t: torch.Tensor, emb_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ch = taps_t.to(device=dev, dtype=torch.float16)
        if aux_norms and len(aux_norms) == n_taps and ch.shape[-1] % n_taps == 0:
            chunks = ch.chunk(n_taps, dim=-1)
            normed_chunks = [
                _apply_rms_weight(c_part, an).to(torch.float16)
                for c_part, an in zip(chunks, aux_norms, strict=True)
            ]
            ch = torch.cat(normed_chunks, dim=-1)
        qi = emb_t.to(device=dev, dtype=torch.float32) * emb_scale
        rmv = mask_vec if mask_vec is not None else qi[:, :1, :]
        return ch, qi, rmv

    try:
        # Pass 2a: exact [anchor, mask x (B-1)] H_in capture across all rows (no autograd weight copies yet).
        for row_idx, (taps, emb) in enumerate(zip(taps_by_row, embeds_by_row, strict=True)):
            row_w = (
                token_weights[row_idx].detach().reshape(-1)
                if (token_weights is not None and row_idx < len(token_weights))
                else None
            )
            ctx_h, q_in, row_mask_vec = _prepare_row_ctx_and_q(taps, emb)
            b_len = int(q_in.shape[1])

            with torch.no_grad():
                current_row_w[0] = row_w if (row_w is not None and row_w.numel() == b_len) else None
                if input_layer is not None:
                    proj_h = input_layer.proj.forward(ctx_h, {}, out_dtype=torch.half)
                    norm_h = input_layer.norm.forward(proj_h, {}, out_dtype=torch.half)
                else:
                    norm_h = ctx_h

                # Context K/V projections with exact k_norm + RoPE at position 0 (dflash.py:195-206).
                cur_ctx_k: list[torch.Tensor] = []
                cur_ctx_v: list[torch.Tensor] = []
                for blk in blocks:
                    attn = blk.attn
                    num_kv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                    head_dim = int(getattr(attn, "head_dim", norm_h.shape[-1] // max(1, num_kv)))
                    ck = attn.k_proj.forward(norm_h, {}).view(norm_h.shape[0], norm_h.shape[1], num_kv, head_dim)
                    cv = attn.v_proj.forward(norm_h, {}).view(norm_h.shape[0], norm_h.shape[1], num_kv, head_dim)
                    ck = _apply_k_rope_ctx(attn, ck, position_offset=0).to(cv.dtype)
                    cur_ctx_k.append(ck)
                    cur_ctx_v.append(cv)

                # Propagate each masked block [anchor_p0, mask x (block_size-1)] independently
                # through ALL draft layers attending to ctx_k/v[:, :p0+1].
                for p0 in range(0, b_len, stride):
                    p1 = min(p0 + stride, b_len)
                    blk_len = p1 - p0
                    current_row_w[0] = row_w[p0:p1] if (row_w is not None and row_w.numel() == b_len) else None
                    x_blk = _build_masked_draft_block(q_in[:, p0 : p0 + 1, :], row_mask_vec, blk_len)
                    for b_idx, blk in enumerate(blocks):
                        layer_type = d_cfg.layer_types[b_idx] if b_idx < len(getattr(d_cfg, "layer_types", ())) else "full_attention"
                        is_causal = (
                            bool(getattr(d_cfg, "is_causal", True))
                            if layer_type == "sliding_attention"
                            else bool(getattr(d_cfg, "is_causal", False) or False)
                        )
                        ck_slice = cur_ctx_k[b_idx][:, : p0 + 1, :, :]
                        cv_slice = cur_ctx_v[b_idx][:, : p0 + 1, :, :]
                        x_blk = _dflash2_block_attention_forward(
                            blk,
                            x_blk,
                            ck_slice,
                            cv_slice,
                            position_offset=p0,
                            is_causal=is_causal,
                        )

            if (row_idx + 1) % 32 == 0 or (row_idx + 1) == n_total_rows:
                print(
                    f"[pack-llama] draft hess capture: {row_idx + 1}/{n_total_rows} rows",
                    file=sys.stderr,
                    flush=True,
                )

        for k_name in list(cpu_bufs):
            _flush_cpu_buf(k_name)

        # Offload GPU H_in accumulators to CPU before allocating autograd weights for Pass 2b (~7+ GB freed).
        if hout_rows:
            for k_name in list(h_acc.keys()):
                if h_acc[k_name].device.type != "cpu":
                    h_acc[k_name] = h_acc[k_name].cpu()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            head_d = lm_head_weight.to(device=dev, dtype=torch.float16)
            ag_dtype = torch.float16 if dev.type == "cuda" else torch.float32
            for lk, lmod in all_linears.items():
                if "candidate_selector" in lk:
                    continue
                w_oi = _extract_linear_weight_oi(lmod, dtype=ag_dtype, device_out=dev)
                if w_oi is not None:
                    autograd_weights[lk] = w_oi

            # Pass 2b: differentiable pure-PyTorch hout_diag pass on evenly spaced mid-sequence masked blocks.
            for h_idx, row_idx in enumerate(hout_rows):
                ctx_h, q_in, row_mask_vec = _prepare_row_ctx_and_q(taps_by_row[row_idx], embeds_by_row[row_idx])
                b_len = int(q_in.shape[1])
                p0_g = min(b_len // 2, max(0, b_len - stride))
                blk_len_g = min(stride, b_len - p0_g)
                if blk_len_g <= 1:
                    continue
                captured_q_refs: dict[str, torch.Tensor] = {}
                captured_ctx_refs: dict[str, torch.Tensor] = {}
                with torch.enable_grad():
                    ctx_slice = ctx_h[:, : p0_g + 1, :].detach().float().requires_grad_(True)
                    if input_layer is not None and "fc" in autograd_weights:
                        w_fc = autograd_weights["fc"]
                        proj_hg = F.linear(ctx_slice.to(w_fc.dtype), w_fc).float()
                        if proj_hg.requires_grad:
                            captured_ctx_refs["fc"] = proj_hg
                        norm_hg = _apply_rms_weight(proj_hg, input_layer.norm)
                    else:
                        norm_hg = ctx_slice

                    x_blk_g = _build_masked_draft_block(
                        q_in[:, p0_g : p0_g + 1, :],
                        row_mask_vec,
                        blk_len_g,
                    ).detach().requires_grad_(True)
                    xg_cur = x_blk_g
                    for b_idx, blk in enumerate(blocks):
                        attn = blk.attn
                        num_kv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                        head_dim = int(getattr(attn, "head_dim", norm_hg.shape[-1] // max(1, num_kv)))
                        k_key = str(getattr(attn.k_proj, "key", ""))
                        v_key = str(getattr(attn.v_proj, "key", ""))
                        wk = autograd_weights.get(k_key)
                        wv = autograd_weights.get(v_key)
                        if wk is None or wv is None:
                            continue
                        ck_flat = F.linear(norm_hg.to(wk.dtype), wk).float()
                        cv_flat = F.linear(norm_hg.to(wv.dtype), wv).float()
                        if k_key and ck_flat.requires_grad:
                            captured_ctx_refs[k_key] = ck_flat
                        if v_key and cv_flat.requires_grad:
                            captured_ctx_refs[v_key] = cv_flat
                        ck_g = _apply_k_rope_ctx(
                            attn,
                            ck_flat.view(1, p0_g + 1, num_kv, head_dim),
                            position_offset=0,
                        )
                        cv_g = cv_flat.view(1, p0_g + 1, num_kv, head_dim)
                        layer_type = d_cfg.layer_types[b_idx] if b_idx < len(getattr(d_cfg, "layer_types", ())) else "full_attention"
                        is_causal = (
                            bool(getattr(d_cfg, "is_causal", True))
                            if layer_type == "sliding_attention"
                            else bool(getattr(d_cfg, "is_causal", False) or False)
                        )
                        xg_cur = _dflash2_block_autograd_forward(
                            blk,
                            xg_cur,
                            ck_g,
                            cv_g,
                            autograd_weights,
                            captured_q_refs,
                            position_offset=p0_g,
                            is_causal=is_causal,
                        )

                    # Match dflash2.py:340: score ONLY predicted positions 1..block_size-1 (never row 0 anchor).
                    h_post_pred = _apply_rms_weight(xg_cur[:, 1:, :], final_norm)
                    logits_g = F.linear(h_post_pred.to(head_d.dtype), head_d).float() * out_mult
                    if softcap > 0.0:
                        logits_g = torch.tanh(logits_g / softcap) * softcap
                    with torch.no_grad():
                        top_vals, top_idx = torch.topk(logits_g.detach(), k=min(int(top_k), head_d.shape[0]), dim=-1)
                        p_ref = torch.softmax(top_vals, dim=-1)
                    log_p_k = torch.log_softmax(logits_g.gather(-1, top_idx), dim=-1)
                    loss_kl = -(p_ref * log_p_k).sum(dim=-1).mean()
                    if sel_proj_w is not None and float(selector_eta) > 0.0:
                        sel_g = F.linear(h_post_pred, sel_proj_w)
                        loss_total = loss_kl + float(selector_eta) * 0.5 * sel_g.square().mean()
                    else:
                        loss_total = loss_kl

                    merged_refs = dict(captured_q_refs)
                    merged_refs.update(captured_ctx_refs)
                    diags = compute_draft_hout_diag_from_grads(merged_refs, loss_total)
                    for dk, dv in diags.items():
                        if not torch.isfinite(dv).all():
                            continue
                        if dk not in hout_acc:
                            hout_acc[dk] = dv.clone()
                            hout_counts[dk] = 1
                        else:
                            hout_acc[dk].add_(dv)
                            hout_counts[dk] += 1
                    captured_q_refs.clear()
                    captured_ctx_refs.clear()
                if (h_idx + 1) % 16 == 0 or (h_idx + 1) == len(hout_rows):
                    print(
                        f"[pack-llama] draft hout_diag capture: {h_idx + 1}/{len(hout_rows)} rows ({len(hout_acc)} tensors)",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        autograd_weights.clear()
        head_d = None
        for k, fn in orig_fwds.items():
            linears[k].forward = fn
        d_model.unload()
        del d_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta: dict[str, Any] = {}
    all_keys = sorted(set(h_acc.keys()) | set(hout_acc.keys()))
    for k in all_keys:
        n_tok = t_counts.get(k, 0)
        w_tot = w_counts.get(k, 0.0)
        has_hin = k in h_acc and n_tok > 0 and w_tot > 0.0
        has_hout = k in hout_acc and hout_counts.get(k, 0) > 0
        if not has_hin and not has_hout:
            continue
        payload: dict[str, torch.Tensor] = {}
        entry: dict[str, Any] = {"has_hout_diag": has_hout}
        if has_hin:
            m_mean = (h_acc[k] / float(w_tot)).cpu()
            shrunk, s_info = shrink_hessian_toward_diag(
                m_mean,
                n_tok,
                min_full_rank_ratio=min_full_rank_ratio,
                method=shrink_method,
            )
            payload["hin"] = pack_upper_tri(shrunk)
            entry.update(
                {
                    "n_tokens": n_tok,
                    "weighted_tokens": round(float(w_tot), 2),
                    "dim": int(shrunk.shape[0]),
                    **s_info,
                }
            )
            del m_mean, shrunk
        if has_hout:
            payload["hout_diag"] = (hout_acc[k] / float(hout_counts[k])).contiguous().cpu()
        save_file(payload, str(h_root / f"{k}.safetensors"))
        meta[k] = entry
        del payload

    meta["_summary"] = {
        "tap_shift": resolved_shift,
        "target_layer_ids": list(tids),
        "shrink_method": shrink_method,
        "skip_fc_hin": bool(skip_fc_hin),
        "compute_hout": bool(compute_hout),
        "hout_tensors": sum(1 for k, v in meta.items() if not k.startswith("_") and isinstance(v, dict) and v.get("has_hout_diag")),
        "recommended_hreg": recommend_hreg(meta),
        "num_tensors": len([k for k in meta if not k.startswith("_")]),
    }
    (h_root / "_draft_hess_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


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
    load_kw: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "trust_remote_code": True,
        "device_map": "auto" if dev.type == "cuda" else None,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(str(target_dir), **load_kw)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(str(target_dir), **load_kw)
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
    margin_beta: float = 0.0,
    block_size: int | None = None,
    gamma_pos: float = 0.85,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute mean-1 per-token weights emphasizing tokens with high speculative acceptance value.

    Accepts either target top-1 probabilities [N] / [B, T] or full target logits [..., V].
    When draft_ref_logits is supplied, uses exact Leviathan et al. acceptance overlap
    ``sum_v min(p_t, p_d) = 1 - TV(p_t, p_d)``. When ``block_size`` is provided, applies
    exact block-drafting prefix survival x continuation derivatives.
    """
    return compute_survival_weighted_token_weights(
        target_probs_or_logits,
        draft_ref_logits,
        gamma_acc=gamma,
        margin_beta=margin_beta,
        block_size=block_size,
        gamma_pos=gamma_pos,
        eps=eps,
    )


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


def _find_svh_shards(out_dir: Path) -> dict[str, Path]:
    """Map ``<module_key>.svh`` tensor names to their safetensors shard path."""
    idx_path = out_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            return {
                str(k): out_dir / str(v)
                for k, v in wmap.items()
                if str(k).endswith(".svh")
            }
        except Exception:
            pass
    out: dict[str, Path] = {}
    for sf in sorted(out_dir.glob("*.safetensors")):
        try:
            header, _ = read_safetensors_header(sf)
            for k in header:
                if k.endswith(".svh"):
                    out[k] = sf
        except Exception:
            continue
    return out


def _polish_target_keys(svh_map: dict[str, Path], *, include_context_kv: bool = True) -> list[str]:
    """Select stock-safe ``.svh`` output-scale keys for closed-form DFlash-2 ridge polish.

    Never patches ``.suh`` alone (invalidates Hadamard-rotated trellis input without re-encoding).
    """
    keep: list[str] = []
    for key in sorted(svh_map):
        if key.endswith((".o_proj.svh", ".down_proj.svh")) or (
            include_context_kv and key.endswith((".k_proj.svh", ".v_proj.svh"))
        ):
            keep.append(key)
    return keep


def run_draft_weighted_ridge_polish(
    draft_out_dir: Path | str,
    draft_ref_dir: Path | str,
    target_cache: DraftTargetCache,
    *,
    device: str = "cuda:0",
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-5,
    selector_eta: float = 0.25,
    top_k: int = 16,
    include_context_kv: bool = True,
    val_fraction: float = 0.25,
    max_polish_tokens: int = 4096,
    polish_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run held-out-gated closed-form subspace ridge ``.svh`` polish on an exported EXL3 drafter.

    Patches ONLY ``.svh`` output scales (preserving packed trellis and Hadamard gauge safety)
    using exact coupled Hadamard normal equations minimizing the combined top-K unary KL/margin
    Fisher and frozen ``candidate_selector.hidden_projection`` pairwise subspace error.
    Strictly rolls back any tensor whose held-out validation error does not improve (including
    post-RMSNorm directional gating for final-layer residual projections).
    """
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
    ref_dir = Path(draft_ref_dir)
    if not out_dir.is_dir() or not target_cache.aux_hidden_path.is_file():
        return {
            "applied": False,
            "accepted": False,
            "mode": "draft_subspace_ridge_svh",
            "reason": "missing_draft_or_target_cache",
            "tensors_checked": 0,
            "tensors_accepted": 0,
        }

    import gc

    from safetensors import safe_open

    try:
        with safe_open(str(target_cache.target_probs_path), framework="pt", device="cpu") as f:
            t_probs = f.get_tensor("target_probs")
        with safe_open(str(target_cache.aux_hidden_path), framework="pt", device="cpu") as f:
            aux_h = f.get_tensor("aux_hidden_states")
        with safe_open(str(target_cache.input_ids_path), framework="pt", device="cpu") as f:
            inp_ids = f.get_tensor("input_ids")

        weights, w_diag = compute_survival_weighted_token_weights(
            t_probs,
            return_diagnostics=True,
        )
        svh_map = _find_svh_shards(out_dir)
        target_keys = _polish_target_keys(svh_map, include_context_kv=include_context_kv)
        if not target_keys:
            return {
                "applied": False,
                "accepted": False,
                "mode": "draft_subspace_ridge_svh",
                "reason": "no_patchable_svh_keys",
                "tensors_checked": 0,
                "tensors_accepted": 0,
                "target_weights_mean": float(weights.mean().item()),
                "target_weights_ess": w_diag["effective_sample_size"],
            }

        from exllamav3 import Config, Model
        from exllamav3.modules import Linear

        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        r_cfg = Config.from_directory(str(ref_dir))
        q_cfg = Config.from_directory(str(out_dir))
        norm_eps = float(getattr(r_cfg, "rms_norm_eps", 1e-6))

        # Load shared target lm_head weight + exact token/mask embeddings on CPU first.
        lm_head_w: torch.Tensor | None = None
        target_embeds_by_row: list[torch.Tensor] = []
        mask_embed_cpu: torch.Tensor | None = None
        mask_token_id = int(getattr(r_cfg, "mask_token_id", 0))
        t_src = Path(target_cache.target_source)
        if t_src.is_dir():
            t_cfg = Config.from_directory(str(t_src))
            t_model = Model.from_config(t_cfg)
            embed_modules = 1
            if len(getattr(t_model, "modules", ())) > 1 and str(getattr(t_model.modules[1], "key", "")).endswith("embed_norm"):
                embed_modules = 2
            loaded_mods: list[Any] = []
            try:
                if getattr(t_model, "logit_layer_idx", None) is not None:
                    lm_mod = t_model.modules[t_model.logit_layer_idx]
                    lm_mod.load(device=dev)
                    loaded_mods.append(lm_mod)
                    lm_head_w = _extract_linear_weight_oi(lm_mod, dtype=torch.float32, device_out="cpu")
                    if hasattr(lm_mod, "unload"):
                        lm_mod.unload()
                        loaded_mods.remove(lm_mod)

                e_mods = list(t_model.modules[:embed_modules])
                for e_mod in e_mods:
                    e_mod.load(device=dev)
                    loaded_mods.append(e_mod)
                with torch.no_grad():
                    m_ids = torch.tensor([[mask_token_id]], dtype=torch.long, device="cpu")
                    m_x: Any = m_ids
                    m_params: dict[str, Any] = {"input_ids": m_ids}
                    for e_mod in e_mods:
                        m_x = e_mod.prepare_for_device(m_x, m_params)
                        m_x = e_mod.forward(m_x, m_params)
                    if torch.is_tensor(m_x):
                        mask_embed_cpu = m_x.detach().to(torch.float16).cpu()

                    tok_budget = int(max_polish_tokens)
                    seen_e = 0
                    for r_i in range(int(aux_h.shape[0])):
                        if seen_e >= tok_budget:
                            break
                        seq_len = int(aux_h.shape[1])
                        take = min(seq_len, tok_budget - seen_e)
                        ids_r = inp_ids[r_i : r_i + 1, :take].to(dtype=torch.long, device="cpu")
                        e_x: Any = ids_r
                        e_params: dict[str, Any] = {"input_ids": ids_r}
                        for e_mod in e_mods:
                            e_x = e_mod.prepare_for_device(e_x, e_params)
                            e_x = e_mod.forward(e_x, e_params)
                        if not torch.is_tensor(e_x):
                            raise RuntimeError("target embedding module returned non-tensor")
                        target_embeds_by_row.append(e_x.detach().to(torch.float16).cpu())
                        seen_e += take
            finally:
                for mod in reversed(loaded_mods):
                    if hasattr(mod, "unload"):
                        mod.unload()
                del t_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if mask_embed_cpu is None or not target_embeds_by_row:
                raise RuntimeError("failed to extract target token/mask embeddings for draft polish")

        def _collect_linears(model: Any) -> dict[str, Any]:
            found: dict[str, Any] = {}
            stk = list(getattr(model, "modules", []))
            while stk:
                mod = stk.pop()
                if isinstance(mod, Linear):
                    mk = str(getattr(mod, "key", ""))
                    if mk:
                        found[mk] = mod
                stk.extend(getattr(mod, "modules", []))
            return found

        capture_phase: list[str] = ["idle"]

        def _install_cap(
            lin_map: dict[str, Any],
            keys: list[str],
            sink: dict[str, list[torch.Tensor]],
            saved: dict[str, Any],
        ) -> None:
            for mk in keys:
                lin = lin_map[mk]
                saved[mk] = lin.forward
                is_kv = mk.endswith((".k_proj", ".v_proj"))
                is_resid = mk.endswith((".o_proj", ".down_proj"))

                def _make(orig: Any, key_name: str, kv_flag: bool, resid_flag: bool) -> Any:
                    def _wrapped(x_in: Any, params_in: Any = None, **kw: Any) -> Any:
                        y = orig(x_in, **kw) if params_in is None else orig(x_in, params_in, **kw)
                        phase = capture_phase[0]
                        if torch.is_tensor(y) and y.ndim >= 2:
                            if phase == "context" and kv_flag:
                                sink[key_name].append(y.detach().reshape(-1, y.shape[-1]).float().cpu())
                            elif phase == "block" and resid_flag:
                                # Slice to predicted positions 1..block_len-1 (matching dflash2.py:340).
                                if y.ndim >= 3 and y.shape[1] > 1:
                                    sink[key_name].append(y[:, 1:, :].detach().reshape(-1, y.shape[-1]).float().cpu())
                                elif y.ndim == 2 and y.shape[0] > 1:
                                    sink[key_name].append(y[1:, :].detach().float().cpu())
                        return y

                    return _wrapped

                lin.forward = _make(saved[mk], mk, is_kv, is_resid)

        row_stride_w = int(aux_h.shape[1]) if aux_h.ndim >= 2 else 0
        ctx_weight_indices: list[int] = []
        pred_weight_indices: list[int] = []

        def _run_model_capture(mdl: Any, cfg_obj: Any, *, record_indices: bool = False) -> None:
            blocks = [m for m in getattr(mdl, "modules", []) if hasattr(m, "attn") and hasattr(m, "mlp")]
            inp_layer = getattr(mdl, "input_layer", None)
            emb_scale = float(getattr(inp_layer, "input_embedding_scale", 1.0)) if inp_layer is not None else 1.0
            learned_mask = getattr(inp_layer, "mask_embedding", None) if inp_layer is not None else None
            if torch.is_tensor(learned_mask):
                mask_vec = learned_mask.detach().to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
            elif mask_embed_cpu is not None:
                mask_vec = mask_embed_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, -1) * emb_scale
            else:
                mask_vec = None

            tok_budget = int(max_polish_tokens)
            seen = 0
            stride = max(1, int(getattr(cfg_obj, "block_size", 16)))
            with torch.inference_mode():
                for r_i in range(int(aux_h.shape[0])):
                    if seen >= tok_budget:
                        break
                    ctx_h = aux_h[r_i : r_i + 1].to(device=dev, dtype=torch.float16)
                    seq_len = int(ctx_h.shape[1])
                    take = min(seq_len, tok_budget - seen)
                    ctx_h = ctx_h[:, :take, :]
                    if inp_layer is not None:
                        proj_h = inp_layer.proj.forward(ctx_h, {}, out_dtype=torch.half)
                        norm_h = inp_layer.norm.forward(proj_h, {}, out_dtype=torch.half)
                    else:
                        norm_h = ctx_h

                    if r_i < len(target_embeds_by_row):
                        q_in = target_embeds_by_row[r_i][:, :take, :].to(device=dev, dtype=torch.float32) * emb_scale
                    else:
                        q_in = norm_h.float()
                    row_mask_vec = mask_vec if mask_vec is not None else q_in[:, :1, :]

                    # Context K/V pass with exact k_norm + RoPE at position 0 (dflash.py:195-206).
                    capture_phase[0] = "context"
                    ctx_k_list: list[torch.Tensor] = []
                    ctx_v_list: list[torch.Tensor] = []
                    for blk in blocks:
                        attn = blk.attn
                        nkv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                        hd = int(getattr(attn, "head_dim", norm_h.shape[-1] // max(1, nkv)))
                        ck = attn.k_proj.forward(norm_h, {}).view(1, take, nkv, hd)
                        cv = attn.v_proj.forward(norm_h, {}).view(1, take, nkv, hd)
                        ck = _apply_k_rope_ctx(attn, ck, position_offset=0).to(cv.dtype)
                        ctx_k_list.append(ck)
                        ctx_v_list.append(cv)
                    if record_indices:
                        base_off = r_i * row_stride_w
                        ctx_weight_indices.extend(range(base_off, base_off + take))

                    # Independent masked-block forward [anchor_p0, mask x (block_size-1)] across all layers.
                    capture_phase[0] = "block"
                    for p0 in range(0, take, stride):
                        p1 = min(p0 + stride, take)
                        blk_len = p1 - p0
                        if blk_len <= 1:
                            continue
                        x_blk = _build_masked_draft_block(q_in[:, p0 : p0 + 1, :], row_mask_vec, blk_len)
                        for b_idx, blk in enumerate(blocks):
                            layer_type = cfg_obj.layer_types[b_idx] if b_idx < len(getattr(cfg_obj, "layer_types", ())) else "full_attention"
                            is_causal = (
                                bool(getattr(cfg_obj, "is_causal", True))
                                if layer_type == "sliding_attention"
                                else bool(getattr(cfg_obj, "is_causal", False) or False)
                            )
                            cks = ctx_k_list[b_idx][:, : p0 + 1, :, :]
                            cvs = ctx_v_list[b_idx][:, : p0 + 1, :, :]
                            x_blk = _dflash2_block_attention_forward(
                                blk,
                                x_blk,
                                cks,
                                cvs,
                                position_offset=p0,
                                is_causal=is_causal,
                            )
                        if record_indices:
                            base_off = r_i * row_stride_w
                            pred_weight_indices.extend(range(base_off + p0 + 1, base_off + p1))
                    capture_phase[0] = "idle"
                    seen += take

        # Pass 1 (ref only): load -> capture -> unload to cut peak VRAM ~40%.
        sel_proj_w: torch.Tensor | None = None
        final_norm_w: torch.Tensor | None = None
        r_outs: dict[str, list[torch.Tensor]] = {}
        r_keys: list[str] = []
        r_model = Model.from_config(r_cfg)
        r_model.load()
        r_linears = _collect_linears(r_model)
        r_keys = [k[:-4] for k in target_keys if k[:-4] in r_linears]
        r_outs = {k: [] for k in r_keys}
        r_saved: dict[str, Any] = {}
        try:
            sel_mod = getattr(r_model, "selector", None)
            if sel_mod is not None and hasattr(sel_mod, "hidden_proj"):
                sel_proj_w = _extract_linear_weight_oi(sel_mod.hidden_proj, dtype=torch.float32, device_out="cpu")
            final_norm = next(
                (m for m in reversed(getattr(r_model, "modules", [])) if getattr(m, "key", "") == "norm"),
                None,
            )
            if final_norm is not None:
                fw = getattr(final_norm, "weight", None)
                if torch.is_tensor(fw):
                    final_norm_w = fw.detach().to(torch.float32).cpu()
            _install_cap(r_linears, r_keys, r_outs, r_saved)
            _run_model_capture(r_model, r_cfg, record_indices=True)
        finally:
            capture_phase[0] = "idle"
            for mk, fn in r_saved.items():
                r_linears[mk].forward = fn
            r_model.unload()
            del r_model, r_linears, r_saved
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Pass 2 (quant only): load -> capture -> unload.
        q_outs: dict[str, list[torch.Tensor]] = {}
        mod_keys: list[str] = []
        q_model = Model.from_config(q_cfg)
        q_model.load()
        q_linears = _collect_linears(q_model)
        mod_keys = [mk for mk in r_keys if mk in q_linears]
        q_outs = {k: [] for k in mod_keys}
        q_saved: dict[str, Any] = {}
        try:
            _install_cap(q_linears, mod_keys, q_outs, q_saved)
            _run_model_capture(q_model, q_cfg, record_indices=False)
        finally:
            capture_phase[0] = "idle"
            for mk, fn in q_saved.items():
                q_linears[mk].forward = fn
            q_model.unload()
            del q_model, q_linears, q_saved
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Stage shared metric matrices on dev ONCE after models are unloaded.
        lm_head_dev = lm_head_w.to(device=dev, dtype=torch.float32) if lm_head_w is not None else None
        sel_proj_dev = sel_proj_w.to(device=dev, dtype=torch.float32) if sel_proj_w is not None else None
        final_norm_dev = final_norm_w.to(device=dev, dtype=torch.float32) if final_norm_w is not None else None
        del lm_head_w, sel_proj_w, final_norm_w

        # Solve closed-form subspace ridge per tensor on dev and patch ONLY accepted .svh tensors in place.
        num_layers = int(getattr(r_cfg, "num_hidden_layers", 1))
        final_layer_prefix = f"layers.{max(0, num_layers - 1)}."
        out_mult = float(getattr(r_cfg, "output_multiplier", 1.0))
        softcap = float(getattr(r_cfg, "final_logit_softcapping", 0.0))

        n_w = int(weights.numel())
        ctx_w_idx = torch.tensor([i for i in ctx_weight_indices if i < n_w], dtype=torch.long) if ctx_weight_indices else None
        pred_w_idx = torch.tensor([i for i in pred_weight_indices if i < n_w], dtype=torch.long) if pred_weight_indices else None
        ctx_weights = weights[ctx_w_idx] if (ctx_w_idx is not None and ctx_w_idx.numel() > 0) else weights
        pred_weights = weights[pred_w_idx] if (pred_w_idx is not None and pred_w_idx.numel() > 0) else weights

        # Precompute shard updates grouped by shard file (single fsync per shard).
        updates_by_shard: dict[Path, dict[str, torch.Tensor]] = {}
        accepted_keys: list[str] = []
        gains: list[float] = []
        checked = 0
        header_cache: dict[Path, tuple[dict[str, Any], int]] = {}

        try:
            for mk in mod_keys:
                svh_key = f"{mk}.svh"
                if not r_outs.get(mk) or not q_outs.get(mk):
                    continue
                hr = torch.cat(r_outs[mk], dim=0)
                hq = torch.cat(q_outs[mk], dim=0)
                mk_w = ctx_weights if mk.endswith((".k_proj", ".v_proj")) else pred_weights
                n_min = min(int(hr.shape[0]), int(hq.shape[0]), int(mk_w.numel()))
                if n_min < 8:
                    continue
                hr_d = hr[:n_min].to(device=dev, dtype=torch.float32)
                hq_d = hq[:n_min].to(device=dev, dtype=torch.float32)
                wt_d = mk_w[:n_min].to(device=dev, dtype=torch.float32)
                checked += 1

                shard_p = svh_map[svh_key]
                with safe_open(str(shard_p), framework="pt", device="cpu") as f:
                    base_svh = f.get_tensor(svh_key).clone()
                base_d = base_svh.to(device=dev)

                is_final_resid = mk.startswith(final_layer_prefix) and mk.endswith((".o_proj", ".down_proj"))
                if lm_head_dev is not None and hr_d.shape[-1] == lm_head_dev.shape[-1]:
                    new_svh_d, info = solve_subspace_draft_ridge(
                        hq_d,
                        hr_d,
                        lm_head_dev,
                        wt_d,
                        selector_hidden_proj=sel_proj_dev,
                        base_scale=base_d,
                        top_k=top_k,
                        selector_eta=selector_eta,
                        output_multiplier=out_mult,
                        final_logit_softcapping=softcap,
                        ridge_lambda=ridge_lambda,
                        max_rel_step=max_rel_step,
                        min_rel_gain=min_rel_gain,
                        val_fraction=val_fraction,
                        apply_post_rmsnorm=is_final_resid,
                        norm_weight=final_norm_dev if is_final_resid else None,
                        norm_eps=norm_eps,
                    )
                    rel_gain = float(info["rel_gain"])
                    acc = bool(info["accepted"])
                else:
                    # For projected dims (e.g. GQA k_proj/v_proj != hidden_size), run weighted diagonal ridge.
                    sw = torch.sqrt(wt_d.clamp(min=1e-8)).unsqueeze(-1)
                    val_n = max(1, int(round(n_min * float(val_fraction))))
                    tr_n = n_min - val_n
                    new_svh_d, r_info = solve_diagonal_ridge_fp16(
                        hq_d[:tr_n] * sw[:tr_n],
                        hr_d[:tr_n] * sw[:tr_n],
                        base_scale=base_d,
                        ridge_lambda=ridge_lambda,
                        max_rel_step=max_rel_step,
                        min_rel_gain=min_rel_gain,
                        eval_y_quant=hq_d[tr_n:] * sw[tr_n:],
                        eval_y_ref=hr_d[tr_n:] * sw[tr_n:],
                    )
                    acc = bool(r_info.get("accepted", False))
                    vb = float(r_info.get("before_mse", 0.0) or 0.0)
                    va = float(r_info.get("after_mse", vb) or vb)
                    rel_gain = (vb - va) / max(vb, 1e-18)

                new_svh = new_svh_d.detach().cpu()
                del hr_d, hq_d, wt_d, base_d, new_svh_d
                if acc and not torch.equal(new_svh, base_svh):
                    updates_by_shard.setdefault(shard_p, {})[svh_key] = new_svh
                    accepted_keys.append(svh_key)
                    gains.append(rel_gain)
        finally:
            del lm_head_dev, sel_proj_dev, final_norm_dev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        patched_total = 0
        for shard_p, upd in updates_by_shard.items():
            patched_total += patch_tensors_in_place_batched(shard_p, upd, header_cache=header_cache)

        return {
            "applied": True,
            "accepted": patched_total > 0,
            "mode": "draft_subspace_ridge_svh",
            "reason": "patched" if patched_total > 0 else "no_val_improvement",
            "tensors_checked": checked,
            "tensors_accepted": patched_total,
            "patched_keys": accepted_keys,
            "mean_rel_gain": round(sum(gains) / len(gains), 6) if gains else 0.0,
            "target_weights_mean": float(weights.mean().item()),
            "target_weights_ess": w_diag["effective_sample_size"],
            "suh_untouched_invariant": True,
            "mask_block_polish": True,
        }
    except Exception as exc:
        return {
            "applied": False,
            "accepted": False,
            "mode": "draft_subspace_ridge_svh",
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


def _resolve_eval_prompts(
    prompts: Sequence[dict[str, str]] | None,
    eval_suite: str,
) -> tuple[dict[str, str], ...]:
    if prompts is not None:
        return tuple(prompts)
    if str(eval_suite) == "50":
        return DRAFT_EVAL_SUITE_50
    return DRAFT_PROMPT_SUITE


def benchmark_draft_tau(
    draft_dir: Path | str,
    target_dir: Path | str,
    *,
    bf16_draft_dir: Path | str | None = None,
    compare_draft_dir: Path | str | None = None,
    prompts: Sequence[dict[str, str]] | None = None,
    eval_suite: str = "quick",
    max_new_tokens: int = 256,
    device: str = "cuda:0",
    out_json: Path | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the speculative tau and tok/s benchmark (greedy + sampled temp=0.6).

    Use ``eval_suite="quick"`` (default 8-prompt suite) or ``eval_suite="50"``
    (disjoint 50-prompt no-regression suite).
    """
    resolved_prompts = _resolve_eval_prompts(prompts, eval_suite)
    if eval_fn is not None:
        payload = eval_fn(
            draft_dir=Path(draft_dir),
            target_dir=Path(target_dir),
            bf16_draft_dir=Path(bf16_draft_dir) if bf16_draft_dir else None,
            compare_draft_dir=Path(compare_draft_dir) if compare_draft_dir else None,
            prompts=list(resolved_prompts),
            max_new_tokens=max_new_tokens,
            device=device,
        )
    else:
        payload = _run_live_draft_bench(
            draft_dir=Path(draft_dir),
            target_dir=Path(target_dir),
            bf16_draft_dir=Path(bf16_draft_dir) if bf16_draft_dir else None,
            compare_draft_dir=Path(compare_draft_dir) if compare_draft_dir else None,
            prompts=resolved_prompts,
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
    device: str = "cuda:0",
    seed_base: int = 42,
) -> dict[str, Any]:
    """Evaluate a drafter using exact exllamav3 v1.7.5 Generator + Cache APIs.

    Constructs both caches with ``max_history=block_size - 1`` BEFORE ``.load()``, runs a
    warmup pass, synchronizes CUDA around timed regions, uses deterministic per-prompt
    seeds for ``sampled_t0.6``, reads ``job.draft_stats`` tuples ``(pos, window, accepted)``,
    and records ``per_prompt`` metrics for paired bootstrap hot-patch gating.
    """
    import gc

    from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
    from exllamav3.generator.sampler import ArgmaxSampler, ComboSampler

    d_cfg = Config.from_directory(str(draft_dir))
    d_model = Model.from_config(d_cfg)
    block_size = int(getattr(d_cfg, "block_size", 16))
    max_history = int(d_model.caps.get("default_draft_size", max(0, block_size - 1)))
    cache_size = max(2048, int(max_new_tokens) + 1024)
    draft_cache = Cache(d_model, max_num_tokens=cache_size, max_batch_size=1)
    d_model.load(device=device)

    t_cfg = Config.from_directory(str(target_dir))
    t_model = Model.from_config(t_cfg)
    t_cache = Cache(
        t_model,
        max_num_tokens=cache_size,
        max_batch_size=1,
        max_history=max_history,
    )
    t_model.load(device=device)
    tok = Tokenizer.from_config(t_cfg)
    gen = Generator(
        model=t_model,
        cache=t_cache,
        tokenizer=tok,
        draft_model=d_model,
        draft_cache=draft_cache,
        max_batch_size=1,
        record_draft_stats=True,
    )

    accepted_steps: list[int] = []
    wall_times: list[float] = []
    gen_tokens: list[int] = []
    per_prompt: list[dict[str, Any]] = []
    try:
        sampler = (
            ComboSampler(temperature=float(temperature), top_p=float(top_p))
            if temperature > 0.0
            else ArgmaxSampler()
        )
        # Warmup pass so CUDA kernels and Triton autotuners do not skew prompt 0 timing.
        if prompts:
            warm_ids = tok.encode(prompts[0]["prompt"]).reshape(1, -1).to("cpu")
            warm_job = Job(input_ids=warm_ids, max_new_tokens=16, sampler=ArgmaxSampler())
            gen.enqueue(warm_job)
            while gen.num_remaining_jobs():
                gen.iterate()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        for idx, item in enumerate(prompts):
            ids = tok.encode(item["prompt"]).reshape(1, -1).to("cpu")
            prompt_seed = (int(seed_base) + idx) if temperature > 0.0 else None
            job = Job(
                input_ids=ids,
                max_new_tokens=int(max_new_tokens),
                sampler=sampler,
                seed=prompt_seed,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen.enqueue(job)
            tok_count = 0
            while gen.num_remaining_jobs():
                for res in gen.iterate():
                    t_ids = res.get("token_ids")
                    if t_ids is not None:
                        tok_count += int(t_ids.numel()) if torch.is_tensor(t_ids) else len(t_ids)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            p_acc = [int(tup[2]) for tup in getattr(job, "draft_stats", ())]
            accepted_steps.extend(p_acc)
            wall_times.append(elapsed)
            n_tok = max(1, tok_count)
            gen_tokens.append(n_tok)
            p_tau = 1.0 + (sum(p_acc) / len(p_acc) if p_acc else 0.0)
            per_prompt.append(
                {
                    "id": item.get("id", f"p_{idx}"),
                    "category": item.get("category", "unknown"),
                    "steps": len(p_acc),
                    "generated_tokens": n_tok,
                    "wall_time_s": round(elapsed, 4),
                    "tau": round(p_tau, 4),
                    "tok_per_s": round(n_tok / max(elapsed, 1e-6), 2),
                }
            )
    finally:
        del gen, t_cache, draft_cache
        d_model.unload()
        t_model.unload()
        del d_model, t_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = summarize_tau_stats(accepted_steps, wall_times, gen_tokens)
    summary["per_prompt"] = per_prompt
    return summary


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
                target_dir,
                bf16_draft_dir,
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=top_p,
                device=device,
            )
        if compare_draft_dir and compare_draft_dir.is_dir():
            base_stats[m_name] = _eval_single_drafter_live(
                target_dir,
                compare_draft_dir,
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=top_p,
                device=device,
            )
        raw = _eval_single_drafter_live(
            target_dir,
            draft_dir,
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_p=top_p,
            device=device,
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
    out_scales = str(cfg.out_scales or "auto")
    has_hout_diag = _hess_dir_has_hout_diag(cfg.hess_dir)
    if out_scales == "auto" and has_hout_diag:
        out_scales = "yaqa"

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
        "-cb",
        "mul1",
        "--out_scales",
        out_scales,
        "-rcp",
        str(recipe_path),
        "-ss",
        str(cfg.shard_size_mb),
        "-d",
        str(cfg.devices),
    ]
    if cfg.hess_dir is not None:
        argv.extend(["-hess", str(cfg.hess_dir)])
        if cfg.h1:
            argv.append("-h1")
        hreg_val = cfg.hreg
        if hreg_val is None:
            meta = _load_hess_meta(cfg.hess_dir)
            summary = meta.get("_summary") if isinstance(meta.get("_summary"), dict) else {}
            if summary.get("recommended_hreg") is not None:
                hreg_val = float(summary["recommended_hreg"])
            elif meta:
                hreg_val = recommend_hreg(meta)
        if hreg_val is not None:
            argv.extend(["-hreg", f"{float(hreg_val):g}"])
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
    hess_meta = _load_hess_meta(cfg.hess_dir) if cfg.hess_dir is not None else None
    recipe_yaml, bits_map = build_draft_recipe(
        cfg.draft_dir,
        cfg.target_bpw,
        profile,
        hess_meta=hess_meta,
    )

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
        "hess_dir": str(cfg.hess_dir) if cfg.hess_dir else None,
        "eval_suite": str(cfg.eval_suite),
        "skip_fc_hin": bool(cfg.skip_fc_hin),
        "out_scales": str(cfg.out_scales),
        "h1": bool(cfg.h1),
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
            eval_suite=cfg.eval_suite,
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
            "pack_llama_draft_hess_dir": str(cfg.hess_dir) if cfg.hess_dir else None,
            "pack_llama_draft_eval_suite": str(cfg.eval_suite),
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
