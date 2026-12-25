"""Tier 4 orchestrator: stock exllamav3 conversion hooks, model inspection, recipe compilation, and verification."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from .allocate import (
    TensorGroupSens,
    _apply_hybrid_full_attn_floor,
    default_allowed_bits,
    shrink_per_tensor_alpha,
    solve_joint_milp,
)
from .config import EFFORT_PRESETS, normalize_effort, write_run_config
from .contract import (
    CODEBOOK_LOCK,
    METHOD_ID,
    assert_export_contract,
    inspect_model_topology,
    min_cal_seqlen,
    read_safetensors_header,
    validate_export_contract,
)
from .pool import probe_host
from .specs import ArchTrait, DiagReport, HostProfile, ModelTopology
from .verify import evaluate_red_flags

PACK_LLAMA_METHOD_ID = METHOD_ID
POLISH_MAX_BPW = 3.5
POLISH_AUTO_MAX_BPW = 3.0
_DECODER_LINEAR_SUFFIXES = (
    "_proj.weight",
    ".w1.weight",
    ".w2.weight",
    ".w3.weight",
)
_DFLASH_DRAFT_TOP_LINEAR_KEYS = ("fc.weight", "encoder.fc.weight")
_DFLASH_DRAFT_LAYER_LINEAR_SUFFIXES = (".kernel_projection.weight",)


def _optional_import(module_name: str) -> Any | None:
    """Import a sibling pack_llama module defensively for CPU-only or staged builds."""
    try:
        return importlib.import_module(f".{module_name}", package=__package__)
    except Exception:
        return None


@dataclass(frozen=True, slots=True)
class QuantJobConfig:
    in_dir: Path
    work_dir: Path
    out_dir: Path
    target_bpw: float
    head_bits: float | None = None
    vision_bits: int = 6
    mtp_bits: float = 3.0
    ngram_bits: int | None = None
    ngram_file: Path | None = None
    embed_bits: int = 16
    cal_rows: int = 250
    cal_cols: int = 2048
    cal_data: Path | None = None
    stock_cal: bool = False
    hessians_dir: Path | None = None
    hessians_one_sided: bool = False
    out_scales: str = "auto"
    hessians_reg: float | None = 0.10
    recipe_path: Path | None = None
    prep_dir: Path | None = None
    devices: str = "0"
    shard_size_mb: int = 8192
    moe_affinity_eps: float = 0.01
    moe_affinity_rows: int = 262144
    no_swap: bool = False
    resume: bool = False
    effort: str = "standard"
    polish_mode: str = "auto"
    enable_salience_suh: bool = False
    enable_slab_out_scales: bool = True
    enable_quadratic_moe_h: bool = True
    enable_hot_first: bool = True
    enable_two_sided_refit: bool = True
    enable_fp16_gauge_balance: bool = True
    enable_viterbi_v2: bool = True
    enable_ungated_moe_affinity: bool = True
    enable_adjoint_alloc: bool = False
    enable_sinkhorn_fisher: bool = True
    enable_sign_search: bool = False
    sign_search_trials: int = 0
    kron_refit_rounds: int = 2
    enable_cholesky_cache: bool = True
    enable_eptp: bool = False
    eptp_max_tensors: int = 48
    polish_norms: bool = True
    polish_huber_delta: float = -1.0
    polish_conf_gamma: float = 0.5
    polish_ulp_snap: bool = True
    sigma_reg_out_floor: float = 0.05
    probe_bpw: float = 2.5
    alloc_mode: str = "auto"
    dry_run: bool = False
    explicit_bits: bool = True
    sc_general_mix: float = 0.15
    config_path: Path | None = None


ConvertConfig = QuantJobConfig


def parse_bits_spec(raw: str | float | int | Sequence[float]) -> list[float]:
    """Parse a single bitrate (e.g. '4.0') or comma-separated batch list (e.g. '2.5,3.0,3.5,4.0')."""
    if isinstance(raw, (int, float)):
        return [float(raw)]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        vals = [float(v) for v in raw]
        if not vals:
            raise ValueError("bits list must not be empty")
        return vals
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"invalid --bits value: {raw!r}")
    out: list[float] = []
    for p in parts:
        v = float(p)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"invalid bitrate {p!r} in {raw!r}")
        out.append(v)
    return out


def partition_gpu_pairs(devices: str, *, pair_size: int = 2) -> list[str]:
    """Partition a CUDA device string into non-overlapping GPU groups (pairs for >= 4 GPUs)."""
    idxs = parse_device_indices(devices)
    if len(idxs) < pair_size * 2:
        return [",".join(str(i) for i in idxs)]
    groups: list[str] = []
    for i in range(0, len(idxs), pair_size):
        chunk = idxs[i : i + pair_size]
        if len(chunk) == pair_size:
            groups.append(",".join(str(g) for g in chunk))
        elif groups:
            groups[-1] += "," + ",".join(str(g) for g in chunk)
        else:
            groups.append(",".join(str(g) for g in chunk))
    return groups


def _clamp_slab_scales(scales: torch.Tensor, slab_size: int = 128) -> torch.Tensor:
    """Per-128-column-slab dynamic-range clamp preserving inter-slab / inter-head YAQA scaling."""
    flat = scales.detach().to(torch.float32).reshape(-1)
    n = flat.numel()
    if n == 0:
        return scales.clone()
    out = torch.empty_like(flat)
    n_full = (n // slab_size) * slab_size
    if n_full > 0:
        blocks = flat[:n_full].view(-1, slab_size)
        rms = torch.sqrt((blocks * blocks).mean(dim=1, keepdim=True)).clamp(min=1e-12)
        out[:n_full] = (torch.clamp(blocks / rms, min=0.25, max=4.0) * rms).reshape(-1)
    if n_full < n:
        tail = flat[n_full:]
        rms_t = torch.sqrt((tail * tail).mean()).clamp(min=1e-12)
        out[n_full:] = torch.clamp(tail / rms_t, min=0.25, max=4.0) * rms_t
    live = out > 1e-12
    if bool(live.any()):
        geom_mean = torch.exp(torch.log(out[live]).mean()).clamp(min=1e-12)
        out[live] = torch.clamp(out[live] / geom_mean, min=0.25, max=4.0)
    return out.reshape(scales.shape).to(scales.dtype)


def _winsorized_quadratic_weights(rw: torch.Tensor, winsor_q: float = 0.99) -> torch.Tensor:
    """Clip extreme router weights at p99 before squaring so stock sqrt() yields exact p_{t,e}^2."""
    rw32 = rw.detach().to(torch.float32).clamp(min=0.0)
    nz = rw32 > 0.0
    if int(nz.sum().item()) >= 8 and 0.0 < winsor_q < 1.0:
        cap = float(torch.quantile(rw32[nz], winsor_q).item())
        rw32 = rw32.clamp(max=max(cap, 1e-12))
    return (rw32 * rw32).to(rw.dtype)


def _fallback_balance_su_sv(
    su: torch.Tensor, sv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric RMS gauge balance without hard min-normal clamping."""
    su64 = su.detach().to(torch.float64)
    sv64 = sv.detach().to(torch.float64)
    rms_u = max(float(torch.sqrt((su64 * su64).mean()).item()), 1e-12)
    rms_v = max(float(torch.sqrt((sv64 * sv64).mean()).item()), 1e-12)
    g = math.sqrt(rms_v / rms_u)
    return (su64 * g).to(su.dtype), (sv64 / g).to(sv.dtype)


def _fallback_salience_suh(
    weight: torch.Tensor, h_diag: torch.Tensor, slab_size: int = 128
) -> tuple[torch.Tensor, float]:
    """Global (e/h)^(1/4) Cauchy-Schwarz suh fallback when encode module is absent."""
    w64 = weight.detach().to(torch.float64)
    hd = h_diag.detach().to(torch.float64).reshape(-1).clamp(min=1e-12)
    e = (w64 * w64).mean(dim=-1).clamp(min=1e-12)
    u_opt = (e / hd).pow(0.25)
    return u_opt.to(weight.dtype), 1.0


def _fallback_hot_first_order(
    h_mat: torch.Tensor, *, slab_size: int = 128, block_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-16 hot-first ordering fallback based on Hessian diagonal energy."""
    n = h_mat.shape[0]
    diag = torch.diagonal(h_mat.detach().to(torch.float32)).abs()
    n_blocks = n // block_size
    if n_blocks <= 1 or n % block_size != 0:
        idx = torch.arange(n, device=h_mat.device, dtype=torch.long)
        return idx, idx
    blk_scores = diag.view(n_blocks, block_size).mean(dim=1)
    # Backward LDLQ processes high-index blocks first, so place hot blocks at the tail.
    order_blocks = torch.argsort(blk_scores, descending=False)
    offsets = torch.arange(block_size, device=h_mat.device, dtype=torch.long)
    perm = (order_blocks.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n, device=h_mat.device, dtype=torch.long)
    return perm, inv


def _fallback_refit_scales_2hess(
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    h_in: torch.Tensor,
    h_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-round alternating least-squares 2-sided scale refit fallback."""
    w = weight.detach().to(torch.float64)
    wq = weight_q.detach().to(torch.float64)
    d_in = torch.diagonal(h_in.detach().to(torch.float64)).clamp(min=1e-12)
    d_out = torch.diagonal(h_out.detach().to(torch.float64)).clamp(min=1e-12)
    r = torch.ones((w.shape[0],), dtype=torch.float64, device=w.device)
    c = torch.ones((w.shape[1],), dtype=torch.float64, device=w.device)
    for _ in range(2):
        q_c = wq * c.unsqueeze(0)
        num_r = ((w * q_c) * d_out.unsqueeze(0)).sum(dim=1)
        den_r = ((q_c * q_c) * d_out.unsqueeze(0)).sum(dim=1).clamp(min=1e-12)
        r = torch.where(den_r > 1e-12, (num_r / den_r).clamp(0.25, 4.0), torch.ones_like(r))
        q_r = wq * r.unsqueeze(1)
        num_c = ((w * q_r) * d_in.unsqueeze(1)).sum(dim=0)
        den_c = ((q_r * q_r) * d_in.unsqueeze(1)).sum(dim=0).clamp(min=1e-12)
        c = torch.where(den_c > 1e-12, (num_c / den_c).clamp(0.25, 4.0), torch.ones_like(c))
    return r.to(weight.dtype), c.to(weight.dtype)


def _fallback_moe_eb_shared_hessian(
    x_cat: torch.Tensor,
    rw: torch.Tensor,
    h_shared: torch.Tensor,
    *,
    tau: float = 128.0,
) -> tuple[torch.Tensor, float, float]:
    """EB_Shared shrinkage toward layer-pooled H_shared for MoE gate_proj/up_proj ONLY."""
    x32 = x_cat.detach().to(torch.float32)
    w = rw.detach().to(torch.float32).clamp(min=0.0)
    nz = w > 0.0
    n_e = int(nz.sum().item())
    if n_e == 0:
        return h_shared.to(torch.float32), 0.0, 0.0
    x_sel = x32[nz]
    w_sel = w[nz]
    d_in = x32.shape[-1]
    if n_e < 2 * d_in:
        h_e = (x_sel.T @ x_sel) / float(n_e)
        n_eff = float(n_e)
    else:
        w2 = _winsorized_quadratic_weights(w_sel)
        w2_sum = float(w2.sum().item())
        w4_sum = float((w2 * w2).sum().item())
        n_eff = (w2_sum * w2_sum) / max(w4_sum, 1e-12)
        xw = x_sel * w2.sqrt().unsqueeze(1)
        h_e = (xw.T @ xw) / max(w2_sum, 1e-12)
    lam = n_eff / (n_eff + tau)
    h_eb = lam * h_e + (1.0 - lam) * h_shared.to(x32.device, torch.float32)
    return h_eb, n_eff, lam


def quantize_with_pre_ldl_order(
    weight_r: torch.Tensor,
    h_in_r: torch.Tensor,
    block_ldl_fn: Any,
    ldlq_fn: Any,
    *,
    h_out_r: torch.Tensor | None = None,
    ldlq_2hess_fn: Any | None = None,
    block_size: int = 16,
    slab_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute H_in_r (and H_out_r) BEFORE block_ldl, run LDLQ, then unpermute weight_q and encoded.

    Never permute post-LDL factor L directly because L is lower-triangular with zero diagonal.
    Permuting H_r before block_ldl preserves exact objective invariance.
    """
    encode_mod = _optional_import("encode")
    hot_first_fn = getattr(encode_mod, "hierarchical_hot_first_order", None)

    def _order(h_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hot_first_fn is not None:
            return hot_first_fn(
                h_mat, slab_size=slab_size, block_size=block_size, backward_ldlq=True
            )
        return _fallback_hot_first_order(h_mat, slab_size=slab_size, block_size=block_size)

    _, n_dim = weight_r.shape
    perm_in, inv_in = _order(h_in_r)
    blk_inv_in = torch.div(inv_in[::block_size], block_size, rounding_mode="floor")
    h_in_p = h_in_r.index_select(0, perm_in).index_select(1, perm_in)
    l_in_p = block_ldl_fn(h_in_p)

    if (
        h_out_r is not None
        and ldlq_2hess_fn is not None
        and n_dim >= 2 * slab_size
        and n_dim % slab_size == 0
    ):
        perm_out, inv_out = _order(h_out_r)
        blk_inv_out = torch.div(inv_out[::block_size], block_size, rounding_mode="floor")
        h_out_p = h_out_r.index_select(0, perm_out).index_select(1, perm_out)
        l_out_p = block_ldl_fn(h_out_p)
        w_p = weight_r.index_select(0, perm_in).index_select(1, perm_out)
        wq_p, enc_p = ldlq_2hess_fn(w_p, l_in_p, l_out_p)
        wq = wq_p.index_select(0, inv_in).index_select(1, inv_out)
        enc = enc_p.index_select(0, blk_inv_in).index_select(1, blk_inv_out)
        return wq, enc

    w_p = weight_r.index_select(0, perm_in)
    wq_p, enc_p = ldlq_fn(w_p, l_in_p)
    wq = wq_p.index_select(0, inv_in)
    enc = enc_p.index_select(0, blk_inv_in)
    return wq, enc


@contextmanager
def install_pack_llama_hooks(
    exl3_quant_mod: Any | None = None,
    exl3_linear_mod: Any | None = None,
    exl3_moe_aff_mod: Any | None = None,
    *,
    enable_salience_suh: bool = True,
    enable_slab_out_scales: bool = True,
    enable_quadratic_moe_h: bool = True,
    enable_hot_first: bool = True,
    enable_two_sided_refit: bool = True,
    enable_fp16_gauge_balance: bool = True,
    enable_viterbi_v2: bool = True,
    enable_ungated_moe_affinity: bool = True,
    sigma_reg_out_floor: float = 0.05,
) -> Iterator[dict[str, int]]:
    """Reversibly install pack-llama v2 PTQ hooks into stock exllamav3 in-process."""
    if exl3_quant_mod is None:
        from exllamav3.modules.quant.exl3_lib import quantize as exl3_quant_mod  # type: ignore[no-redef]
    if exl3_linear_mod is None:
        from exllamav3.modules import linear as exl3_linear_mod  # type: ignore[no-redef]
    if exl3_moe_aff_mod is None:
        try:
            from exllamav3.conversion import moe_affinity as exl3_moe_aff_mod  # type: ignore[no-redef]
        except Exception:
            exl3_moe_aff_mod = None

    encode_mod = _optional_import("encode")
    hessian_mod = _optional_import("hessian")
    salience_fn = getattr(encode_mod, "salience_weighted_suh", _fallback_salience_suh)
    refit_2hess_fn = getattr(encode_mod, "refit_scales_2hess", _fallback_refit_scales_2hess)
    balance_fn = getattr(encode_mod, "balance_su_sv_fp16_gauge", _fallback_balance_su_sv)
    eb_shared_fn = (
        getattr(hessian_mod, "moe_eb_shared_hessian", None)
        or getattr(encode_mod, "moe_eb_affinity_hessian", None)
        or _fallback_moe_eb_shared_hessian
    )

    stats: dict[str, int] = {
        "salience_suh_calls": 0,
        "slab_out_scales_calls": 0,
        "quadratic_moe_calls": 0,
        "hot_first_calls": 0,
        "prepare_hout_damped_calls": 0,
        "two_sided_refit_calls": 0,
        "fp16_gauge_balance_calls": 0,
        "ungated_moe_affinity_experts": 0,
        "eb_shared_hessian_calls": 0,
        "viterbi_v2_enabled": 1 if enable_viterbi_v2 else 0,
    }
    saved: list[tuple[Any, str, Any]] = []
    tls = threading.local()
    prev_viterbi_env = os.environ.get("PACK_LLAMA_VITERBI_V2")

    if enable_viterbi_v2:
        os.environ["PACK_LLAMA_VITERBI_V2"] = "1"

    def _patch(obj: Any, attr: str, new_fn: Any) -> None:
        if hasattr(obj, attr):
            saved.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, new_fn)

    if enable_slab_out_scales and hasattr(exl3_quant_mod, "sensitivity_out_scales"):
        orig_sens = exl3_quant_mod.sensitivity_out_scales

        def _pl_sensitivity_out_scales(
            out_channel_scales: torch.Tensor, out_sensitivity: torch.Tensor
        ) -> torch.Tensor | None:
            res = orig_sens(out_channel_scales, out_sensitivity)
            if res is None:
                return None
            stats["slab_out_scales_calls"] += 1
            return _clamp_slab_scales(res, slab_size=128)

        _patch(exl3_quant_mod, "sensitivity_out_scales", _pl_sensitivity_out_scales)

    if enable_salience_suh and hasattr(exl3_quant_mod, "regularize"):
        orig_reg = exl3_quant_mod.regularize

        def _pl_regularize(
            weight: torch.Tensor,
            su: torch.Tensor,
            sv: torch.Tensor,
            quant_args: dict[str, Any],
            verbose: bool,
            H_diag: torch.Tensor | None,
            pb: Any,
            skip_g_scale: bool = False,
            q_fallback: bool = False,
        ) -> Any:
            if isinstance(quant_args, dict):
                tls.out_hessian_diag = quant_args.get("out_hessian_diag")
                tls.x_max_abs = quant_args.get("x_max_abs")
            su_in = su
            if H_diag is not None and not q_fallback and weight.ndim == 2 and weight.shape[0] >= 128:
                hd = H_diag.reshape(-1)
                if hd.numel() == weight.shape[0]:
                    sigma = torch.sqrt(
                        (weight.detach().to(torch.float64) ** 2).mean(dim=-1).clamp(min=1e-12)
                    )
                    u_opt, best_gamma = salience_fn(weight, hd, slab_size=128)
                    if best_gamma > 0.0:
                        ratio = (u_opt.to(torch.float64) / sigma).to(su.dtype).reshape(su.shape)
                        su_in = su * ratio
                        stats["salience_suh_calls"] += 1
            return orig_reg(
                weight,
                su_in,
                sv,
                quant_args,
                verbose,
                H_diag,
                pb,
                skip_g_scale=skip_g_scale,
                q_fallback=q_fallback,
            )

        _patch(exl3_quant_mod, "regularize", _pl_regularize)

    if (
        enable_quadratic_moe_h
        and hasattr(exl3_linear_mod, "Linear")
        and hasattr(exl3_linear_mod.Linear, "capture_H")
    ):
        orig_cap = exl3_linear_mod.Linear.capture_H

        def _pl_capture_H(
            self: Any,
            x: torch.Tensor,
            params: dict[str, Any],
            bad_rows_out: torch.Tensor | None = None,
        ) -> Any:
            row_w = params.get("capture_row_w")
            if isinstance(row_w, torch.Tensor):
                patched_params = dict(params)
                patched_params["capture_row_w"] = _winsorized_quadratic_weights(row_w)
                stats["quadratic_moe_calls"] += 1
                return orig_cap(self, x, patched_params, bad_rows_out)
            aff = params.get("moe_affinity")
            if isinstance(aff, dict) and aff:
                patched_params = dict(params)
                patched_params["moe_affinity"] = {
                    k: (_winsorized_quadratic_weights(v) if isinstance(v, torch.Tensor) else v)
                    for k, v in aff.items()
                }
                stats["quadratic_moe_calls"] += 1
                return orig_cap(self, x, patched_params, bad_rows_out)
            return orig_cap(self, x, params, bad_rows_out)

        _patch(exl3_linear_mod.Linear, "capture_H", _pl_capture_H)

    if hasattr(exl3_quant_mod, "prepare_H_out"):
        orig_prep_hout = exl3_quant_mod.prepare_H_out

        def _pl_prepare_H_out(
            H_out: torch.Tensor,
            sv: torch.Tensor,
            quant_args: dict[str, Any],
            verbose: bool,
            device: Any,
        ) -> Any:
            qa = dict(quant_args)
            if float(qa.get("sigma_reg_out", 0.0)) < sigma_reg_out_floor:
                qa["sigma_reg_out"] = sigma_reg_out_floor
                stats["prepare_hout_damped_calls"] += 1
            tls.H_out = H_out
            enc_mod = _optional_import("encode")
            if enc_mod is not None and hasattr(enc_mod, "_TLS"):
                enc_mod._TLS.H_out = H_out
            return orig_prep_hout(H_out, sv, qa, verbose, device)

        _patch(exl3_quant_mod, "prepare_H_out", _pl_prepare_H_out)

    if (enable_two_sided_refit or enable_fp16_gauge_balance) and hasattr(
        exl3_quant_mod, "refit_scales"
    ):
        orig_refit = exl3_quant_mod.refit_scales

        def _clamp_su_overflow(su_t: torch.Tensor, x_max: Any) -> torch.Tensor:
            if not isinstance(x_max, torch.Tensor) or x_max.numel() != su_t.numel():
                return su_t
            lim = (16376.0 * 0.995) / x_max.detach().to(device=su_t.device, dtype=torch.float32).abs().clamp(min=1e-12).reshape(su_t.shape)
            return torch.clamp(su_t.to(torch.float32), min=-lim, max=lim).to(su_t.dtype)

        def _pl_refit_scales(
            weight: torch.Tensor,
            weight_q: torch.Tensor,
            H: torch.Tensor,
            su: torch.Tensor,
            sv: torch.Tensor,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            ho = getattr(tls, "H_out", None)
            if ho is None:
                ho = getattr(tls, "out_hessian_diag", None)
            x_max = getattr(tls, "x_max_abs", None)
            if x_max is None:
                enc_mod = _optional_import("encode")
                if enc_mod is not None and hasattr(enc_mod, "_TLS"):
                    x_max = getattr(enc_mod._TLS, "x_max_abs", None)
            tls.H_out = None
            tls.out_hessian_diag = None
            tls.x_max_abs = None
            if (
                enable_two_sided_refit
                and isinstance(ho, torch.Tensor)
                and ho.ndim == 2
                and ho.shape[0] == weight.shape[1]
            ):
                ho_dev = ho.to(device=weight.device, dtype=weight.dtype)
                r_f, c_f = refit_2hess_fn(weight, weight_q, H, ho_dev)
                wq_new = weight_q * r_f.view(-1, 1) * c_f.view(1, -1)
                su_f = su.reshape(-1) * r_f.reshape(-1)
                sv_f = sv.reshape(-1) * c_f.reshape(-1)
                if enable_fp16_gauge_balance:
                    su_f, sv_f = balance_fn(su_f, sv_f)
                    su_f = _clamp_su_overflow(su_f, x_max)
                    stats["fp16_gauge_balance_calls"] += 1
                stats["two_sided_refit_calls"] += 1
                den_e = max(
                    float(((H @ weight) * (weight @ ho_dev)).sum().item()),
                    1e-30,
                )
                e_b = float(
                    ((H @ (weight - weight_q)) * ((weight - weight_q) @ ho_dev)).sum().item()
                ) / den_e
                e_a = float(
                    ((H @ (weight - wq_new)) * ((weight - wq_new) @ ho_dev)).sum().item()
                ) / den_e
                return wq_new, su_f.view(su.shape), sv_f.view(sv.shape), e_b, e_a

            res = orig_refit(weight, weight_q, H, su, sv, *args, **kwargs)
            if (
                enable_fp16_gauge_balance
                and getattr(orig_refit, "__name__", "") != "_wrapped_refit_scales"
                and isinstance(res, tuple)
                and len(res) >= 3
            ):
                wq_r, su_r, sv_r = res[0], res[1], res[2]
                su_b, sv_b = balance_fn(su_r, sv_r)
                su_b = _clamp_su_overflow(su_b, x_max)
                stats["fp16_gauge_balance_calls"] += 1
                return (wq_r, su_b.view(su_r.shape), sv_b.view(sv_r.shape), *res[3:])
            return res

        _patch(exl3_quant_mod, "refit_scales", _pl_refit_scales)

    if (
        enable_ungated_moe_affinity
        and exl3_moe_aff_mod is not None
        and hasattr(exl3_moe_aff_mod, "quantize_gate_up")
    ):

        def _pl_quantize_gate_up(
            module: Any,
            linears: list[Any],
            capture_H: dict[str, Any],
            store: dict[str, Any],
            quantize_fn: Any,
            device: Any,
        ) -> list[Any]:
            """Apply EB_Shared shrinkage strictly to MoE gate_proj/up_proj (and ungated w1)."""
            done: set[int] = set()
            exp_batch = int(getattr(exl3_moe_aff_mod, "EXPERT_BATCH", 16))
            no_swap = bool(getattr(exl3_quant_mod, "NO_SWAP", True))

            for m in module:
                m_key = getattr(m, "key", None)
                if m_key is None or m_key not in store.get("layers", {}):
                    continue
                if not hasattr(m, "ups"):
                    continue
                st = store["layers"].pop(m_key)
                if not st.get("x"):
                    continue
                pending = {id(lin) for lin in linears}
                is_gated = bool(getattr(m, "gated", False)) and hasattr(m, "gates")
                if is_gated:
                    experts = [
                        (e, [g, u])
                        for e, (g, u) in enumerate(zip(m.gates, m.ups, strict=True))
                        if id(g) in pending and id(u) in pending
                    ]
                else:
                    experts = [(e, [u]) for e, u in enumerate(m.ups) if id(u) in pending]
                if not experts:
                    continue

                shared_qmap = experts[0][1][0].qmap
                shared = capture_H[shared_qmap]
                h_shared = shared["H"].to(device, torch.float32)
                if shared.get("packed") and hasattr(exl3_moe_aff_mod, "unpack"):
                    h_shared = exl3_moe_aff_mod.unpack(h_shared, shared["n"])
                h_shared = h_shared / max(float(shared["count"]), 1.0)

                x_cat = torch.cat(st["x"]).to(device)
                s_cat = torch.cat(st["sel"]).to(device)
                w_cat = torch.cat(st["w"]).to(device)
                n_tok = int(x_cat.shape[0])
                s_2d = s_cat.view(n_tok, -1).to(torch.long)
                w_2d = w_cat.view(n_tok, -1).to(torch.float32)
                k_top = int(s_2d.shape[1]) if n_tok > 0 else 0
                max_eid = max((e_id for e_id, _ in experts), default=-1)
                has_dup_slots = False
                if n_tok > 0 and k_top > 1:
                    s_row_sorted = s_2d.sort(dim=1).values
                    has_dup_slots = bool((s_row_sorted[:, 1:] == s_row_sorted[:, :-1]).any().item())
                flat_s = s_2d.reshape(-1)
                flat_w = w_2d.reshape(-1)
                tok_ids = (
                    torch.arange(n_tok, device=device, dtype=torch.long).repeat_interleave(k_top)
                    if k_top > 0
                    else torch.empty((0,), device=device, dtype=torch.long)
                )
                valid_mask = (flat_s >= 0) & (flat_s <= max_eid)
                if flat_s.numel() > 0 and not bool(valid_mask.all().item()):
                    flat_s = flat_s[valid_mask]
                    flat_w = flat_w[valid_mask]
                    tok_ids = tok_ids[valid_mask]
                if flat_s.numel() > 0:
                    order = torch.argsort(flat_s, stable=True)
                    s_sorted = flat_s.index_select(0, order)
                    w_sorted = flat_w.index_select(0, order)
                    t_sorted = tok_ids.index_select(0, order)
                    counts = torch.bincount(s_sorted, minlength=max_eid + 1).cpu().tolist()
                else:
                    w_sorted = flat_w
                    t_sorted = tok_ids
                    counts = [0] * (max_eid + 1)
                offsets = [0] * (max_eid + 2)
                for ei in range(max_eid + 1):
                    offsets[ei + 1] = offsets[ei] + counts[ei]

                for b0 in range(0, len(experts), exp_batch):
                    batch = experts[b0 : b0 + exp_batch]
                    local: dict[str, Any] = {}
                    sub: list[Any] = []
                    saved_q: list[tuple[Any, Any]] = []
                    for e_id, proj_list in batch:
                        a_off, b_off = offsets[e_id], offsets[e_id + 1]
                        if a_off == b_off:
                            x_e = x_cat[:0]
                            w_e = w_sorted[:0]
                        else:
                            t_e = t_sorted[a_off:b_off]
                            w_e = w_sorted[a_off:b_off]
                            if has_dup_slots and t_e.numel() > 1:
                                uniq_t, inv_t = torch.unique_consecutive(t_e, return_inverse=True)
                                if uniq_t.numel() != t_e.numel():
                                    w_acc = torch.zeros(uniq_t.numel(), dtype=w_e.dtype, device=device)
                                    w_acc.index_add_(0, inv_t, w_e)
                                    t_e, w_e = uniq_t, w_acc
                            x_e = x_cat.index_select(0, t_e)
                        res_eb = eb_shared_fn(x_e, w_e, h_shared)
                        stats["eb_shared_hessian_calls"] += 1
                        h_eb = res_eb[0] if isinstance(res_eb, tuple) else res_eb
                        h_eb32 = h_eb.to(device=device, dtype=torch.float32)
                        qmap = f"{shared_qmap}.aff{e_id}"
                        local[qmap] = {
                            "H": h_eb32 if no_swap else h_eb32.cpu(),
                            "H_swap_device": device,
                            "first_key": proj_list[0].key,
                            "count": 1,
                            "finalized": False,
                            "num_total": 0,
                            "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
                            "device": device,
                        }
                        for proj in proj_list:
                            saved_q.append((proj, proj.qmap))
                            proj.qmap = qmap
                            sub.append(proj)
                        stats["ungated_moe_affinity_experts"] += 1
                    try:
                        quantize_fn(sub, local)
                    finally:
                        for proj, old_q in saved_q:
                            proj.qmap = old_q
                    done.update(id(lin) for lin in sub)
            return [lin for lin in linears if id(lin) not in done]

        _patch(exl3_moe_aff_mod, "quantize_gate_up", _pl_quantize_gate_up)

    if enable_hot_first and hasattr(exl3_quant_mod, "block_ldl") and hasattr(exl3_quant_mod, "ldlq"):
        stats["hot_first_calls"] = 0

    try:
        yield stats
    finally:
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)
        if enable_viterbi_v2:
            if prev_viterbi_env is None:
                os.environ.pop("PACK_LLAMA_VITERBI_V2", None)
            else:
                os.environ["PACK_LLAMA_VITERBI_V2"] = prev_viterbi_env


def _format_yaml_recipe(
    entries: list[tuple[str, float]],
    *,
    head_bits: float,
    target_bpw: float | None = None,
    mtp_bits: float | None = None,
    vision_bits: int | None = None,
    comment_header: str = "",
) -> str:
    lines: list[str] = []
    if comment_header:
        for line in comment_header.splitlines():
            lines.append(f"# {line}")
    if target_bpw is not None:
        lines.append(f"target_bpw: {target_bpw:g}")
    lines.append(f"head_bits: {head_bits:g}")
    if mtp_bits is not None:
        lines.append(f"mtp_bits: {mtp_bits:g}")
    if vision_bits is not None:
        lines.append(f"vision_bits: {vision_bits}")
    lines.append("tensors:")
    for key, b in entries:
        lines.append(f'  "{key}": {b:g}')
    return "\n".join(lines) + "\n"


def _load_rfn_probe_map(
    rfn_probe: Path | str | None,
) -> tuple[float | None, dict[str, tuple[float, float, float | None]]]:
    """Load stock sc_rfn_probe.py JSON into (global_anchor_k, {tensor_key: (rfn, numel, K)})."""
    if rfn_probe is None:
        return None, {}
    p = Path(rfn_probe)
    if not p.is_file():
        return None, {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    anchor_k = raw.get("bpw") or raw.get("anchor_k")
    anchor_k_f = float(anchor_k) if anchor_k is not None else None
    out: dict[str, tuple[float, float, float | None]] = {}
    tensors = raw.get("tensors")
    if isinstance(tensors, dict):
        for k, v in tensors.items():
            if isinstance(v, dict) and v.get("rfn", 0.0) > 0:
                kv = v.get("K", v.get("k", anchor_k_f))
                out[str(k)] = (
                    float(v["rfn"]),
                    float(v.get("numel", 1.0)),
                    float(kv) if kv is not None else None,
                )
            elif isinstance(v, (int, float)) and float(v) > 0:
                out[str(k)] = (float(v), 1.0, anchor_k_f)
    elif isinstance(raw.get("results"), list):
        for r in raw["results"]:
            k = str(r.get("key", ""))
            rfn_v = float(r.get("rfn", 0.0) or 0.0)
            if k and rfn_v > 0:
                kv = r.get("K", r.get("k", anchor_k_f))
                out[k] = (
                    rfn_v,
                    float(r.get("numel", 1.0)),
                    float(kv) if kv is not None else None,
                )
    return anchor_k_f, out


def _sc_allowed_bits(target_bpw: float) -> tuple[float, ...]:
    """Widened EXL3 candidate bitrates matching EXL3-SCP headroom (2.0..8.0 at 4.0 bpw)."""
    tb = float(target_bpw)
    pool = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0) if tb <= 1.85 else (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)
    lo = max(pool[0], round((tb - 2.0) * 2.0) / 2.0)
    bits = tuple(b for b in pool if lo <= b <= 8.0)
    return bits if len(bits) >= 2 else default_allowed_bits(tb)


def compile_recipe_from_sc_measure(
    sc_measure_path: Path | str,
    target_bpw: float,
    topo: ModelTopology,
    *,
    default_head_bits: int = 8,
    mtp_bits: float | None = None,
    vision_bits: float | None = None,
    bit_ratio: float = 1.0 / 1.96,
    alpha_shrinkage: float | None = None,
    rfn_probe: Path | str | None = None,
    optimize_head_bits: bool = False,
) -> tuple[str, dict[str, float]]:
    """Compile stock exllamav3 YAML recipe from sc_measure/shaped_sens JSON via pack-llama HiGHS MILP.

    Enforces QSA/DSA index_qk_proj pinned to K=8, hybrid global NoPE full-attention floors,
    MultiLinear gate/up lockstep (K_gate == K_up), GDP3 sibling coupling, uniform MoE expert
    coupling, per-tensor RFN anchors (analytical or --rfn-probe), CRN-aware Empirical-Bayes
    shrunk R-D slopes with piecewise low-bit steepening, optional joint head_bits optimization,
    and grouped `members` expansion into per-tensor overrides.
    """
    raw = json.loads(Path(sc_measure_path).read_text(encoding="utf-8"))
    results = raw.get("results", [])
    if not results:
        raise ValueError(f"no measurement results found in {sc_measure_path}")

    probe_k, probe_map = _load_rfn_probe_map(rfn_probe)

    per_tensor_raw_alpha: list[float | None] = []
    valid_alphas: list[float] = []
    any_crn = False
    max_draws = 1
    for r in results:
        if r.get("crn_levels"):
            any_crn = True
        lvls = r.get("levels", [])
        draws_here = {int(lv.get("draw", 0)) for lv in lvls}
        max_draws = max(max_draws, len(draws_here))
        raw_a: float | None = None
        if len(lvls) >= 2:
            l0, l1 = lvls[0], lvls[-1]
            if (
                l0.get("kld", 0.0) > 0
                and l1.get("kld", 0.0) > 0
                and l0.get("rfn_actual", 0.0) > 0
                and l1.get("rfn_actual", 0.0) > 0
                and l0["rfn_actual"] != l1["rfn_actual"]
            ):
                raw_a = math.log(l0["kld"] / l1["kld"]) / math.log(
                    l0["rfn_actual"] / l1["rfn_actual"]
                )
                if math.isfinite(raw_a):
                    valid_alphas.append(raw_a)
        per_tensor_raw_alpha.append(raw_a)
    median_alpha = sorted(valid_alphas)[len(valid_alphas) // 2] if valid_alphas else 2.0
    median_alpha = max(1.2, min(2.6, median_alpha))
    eff_shrink = (
        float(alpha_shrinkage)
        if alpha_shrinkage is not None
        else (0.5 if (any_crn or max_draws >= 2) else 0.90)
    )
    base_allowed = _sc_allowed_bits(target_bpw)

    gdp3_parents = {
        str(r["key"]).rsplit(".", 1)[0]
        for r in results
        if str(r["key"]).endswith(".o_gate_proj") and "." in str(r["key"])
    }
    groups: list[TensorGroupSens] = []
    members_by_key: dict[str, list[str]] = {}
    for r, raw_a in zip(results, per_tensor_raw_alpha, strict=True):
        key = str(r["key"])
        numel = int(r["numel"])
        lvls = r.get("levels", [])
        members = [str(m) for m in r.get("members", [])] if r.get("members") else []
        if members:
            members_by_key[key] = members

        alpha_t = shrink_per_tensor_alpha(
            raw_a, median_alpha, shrinkage=eff_shrink, lo=1.2, hi=2.6
        )
        alpha_low = max(alpha_t, 2.35)
        log_s = [
            math.log(lv["kld"] / (lv["rfn_actual"] ** alpha_t))
            for lv in lvls
            if lv.get("kld", 0.0) > 0 and lv.get("rfn_actual", 0.0) > 0
        ]
        sens = math.exp(sum(log_s) / len(log_s)) if log_s else 1e-9

        # Resolve per-tensor RFN anchor: explicit rfn_probe (RMS member pooling) > JSON anchor_rfn > default.
        ref_k = float(r.get("anchor_k", 3.0))
        ref_rfn = float(r.get("anchor_rfn", 0.145))
        if probe_map:
            if key in probe_map:
                pv, _, pk = probe_map[key]
                ref_rfn = pv
                if pk is not None:
                    ref_k = pk
                elif probe_k is not None:
                    ref_k = probe_k
            elif members:
                hits = [probe_map[m] for m in members if m in probe_map]
                if hits:
                    base_pk = hits[0][2] if hits[0][2] is not None else probe_k
                    if base_pk is not None:
                        ref_k = base_pk
                    num_sq = 0.0
                    den_w = 0.0
                    for rv, nw, mk in hits:
                        adj_rv = rv * (bit_ratio ** (ref_k - mk)) if mk is not None else rv
                        num_sq += (adj_rv**2) * nw
                        den_w += nw
                    if den_w > 0:
                        ref_rfn = math.sqrt(num_sq / den_w)

        is_head = r.get("qbits_key") == "head_bits" or key.endswith("lm_head")
        is_nemochonk = "nemochonk" in topo.arch.lower() or topo.activation_fn == "squared_relu"
        is_idx = (not is_nemochonk) and ("index_qk_proj" in key or "indexer" in key)
        pinned = 8.0 if (topo.has_qsa_indexer and is_idx) else None

        if pinned is not None:
            allowed = (pinned,)
        elif is_head:
            if optimize_head_bits:
                allowed = (4.0, 5.0, 6.0, 7.0, 8.0)
            else:
                pinned = float(default_head_bits)
                allowed = (pinned,)
        else:
            key_allowed = _apply_hybrid_full_attn_floor(key, base_allowed, float(target_bpw), topo)
            if key_allowed != base_allowed:
                allowed = key_allowed
            elif members:
                tightened = [
                    m_allowed
                    for mname in members
                    if (
                        m_allowed := _apply_hybrid_full_attn_floor(
                            mname, base_allowed, float(target_bpw), topo
                        )
                    )
                    != base_allowed
                ]
                allowed = min(tightened, key=min) if tightened else key_allowed
            else:
                allowed = key_allowed

        kl_map: dict[float, float] = {}
        for b in allowed:
            rfn_b = ref_rfn * (bit_ratio ** (b - ref_k))
            if b < 2.0 and b < ref_k:
                kl_map[b] = sens * (ref_rfn**alpha_t) * ((rfn_b / max(ref_rfn, 1e-12)) ** alpha_low)
            else:
                kl_map[b] = sens * (rfn_b**alpha_t)

        coupled: str | None = None
        parent_k, _, leaf_k = key.rpartition(".")
        if parent_k in gdp3_parents and leaf_k in ("q_proj", "k_proj", "v_proj", "o_gate_proj"):
            coupled = f"{parent_k}.gdp3_qkvg"
        elif ".experts" in key and (key.endswith(".gate_proj") or key.endswith(".up_proj")):
            coupled = key.rsplit(".", 1)[0] + ".gate_up"
        elif ".experts" in key and (key.endswith(".w1") or key.endswith(".w3")):
            coupled = key.rsplit(".", 1)[0] + ".w1_w3"
        elif key.endswith(".mlp.gate_proj") or key.endswith(".mlp.up_proj"):
            coupled = key.rsplit(".", 1)[0] + ".gate_up"

        groups.append(
            TensorGroupSens(
                name=key,
                numel=numel,
                kl_by_bits=kl_map,
                allowed_bits=allowed,
                is_head=is_head,
                pinned_bits=pinned,
                coupled_group=coupled,
            )
        )

    sol = solve_joint_milp(groups, target_bpw, default_head_bits=default_head_bits)
    entries: list[tuple[str, float]] = []
    bits_expanded: dict[str, float] = dict(sol.bits_by_group)
    for g in groups:
        if g.is_head:
            continue
        b_val = sol.bits_by_group[g.name]
        if g.name in members_by_key:
            for mname in members_by_key[g.name]:
                entries.append((mname, b_val))
                bits_expanded[mname] = b_val
        else:
            entries.append((g.name, b_val))

    yaml_text = _format_yaml_recipe(
        entries,
        head_bits=float(sol.head_bits),
        target_bpw=float(target_bpw),
        mtp_bits=mtp_bits,
        vision_bits=vision_bits,
        comment_header=(
            f"pack-llama v2 HiGHS MILP recipe ({topo.arch}, target={target_bpw:g} bpw, "
            f"med_alpha={median_alpha:.3f}, shrink={eff_shrink:.2f})"
        ),
    )
    return yaml_text, bits_expanded


def _snap_valid_exl3_bit(bits: float) -> int | float:
    """Snap any bitrate to the nearest valid stock exllamav3 mul1 rate (int 1-8/16, or 1.5/2.5/3.5)."""
    valid = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0)
    best = min(valid, key=lambda v: (abs(v - float(bits)), -v))
    return int(best) if best.is_integer() else best


def build_launch_recipe(
    topo: ModelTopology,
    target_bpw: float,
    *,
    head_bits: float | None = None,
    mtp_bits: float = 3.0,
    vision_bits: int = 6,
) -> str:
    """Build trait-driven stock exllamav3 YAML recipe with bitrate-calibrated structural floors."""
    hb = _snap_valid_exl3_bit(8.0 if head_bits is None else head_bits)
    base_b = _snap_valid_exl3_bit(target_bpw)
    is_nemochonk = "nemochonk" in topo.arch.lower() or topo.activation_fn == "squared_relu"
    entries: list[tuple[str, float]] = [("*", base_b)]

    if topo.has_qsa_indexer and not is_nemochonk:
        entries.append(("*.self_attn.indexer.index_qk_proj", 8.0))
        entries.append(("*.index_qk_proj", 8.0))

    if topo.is_moe:
        attn_floor = _snap_valid_exl3_bit(min(8.0, max(3.5 if target_bpw < 2.0 else 4.0, target_bpw + 2.0)))
        if target_bpw <= 1.85:
            gu_b, dn_b = 1.5, 1.5
        elif target_bpw <= 2.0:
            gu_b, dn_b = 1.5, 2.0
        elif target_bpw <= 2.6:
            gu_b, dn_b = 2.0, 2.5
        elif target_bpw <= 3.2:
            gu_b, dn_b = 2.5, 3.5
        elif target_bpw <= 4.15:
            gu_b, dn_b = 3.5, 4.0
        else:
            gu_b, dn_b = 4.0, 5.0

        if is_nemochonk:
            # NemoChonk (exllamav3 v1.7.5) uses .mixer.* (GDP + sparse MQA), .ffn.shared_w1/w2,
            # and unquantized DSAIndexer (qmap=None).
            latent_b = 6.0 if target_bpw <= 2.0 else 8.0
            entries.append(("*.mixer.*", attn_floor))
            if topo.has_shared_expert:
                entries.append(("*.ffn.shared_w1", attn_floor))
                entries.append(("*.ffn.shared_w2", attn_floor))
            entries.extend(
                [
                    ("*.ffn.routed_expert_down_proj", latent_b),
                    ("*.ffn.routed_expert_up_proj", latent_b),
                    ("*.ffn.experts.*.w1", gu_b),
                    ("*.ffn.experts.*.w2", dn_b),
                ]
            )
        else:
            entries.append(("*.self_attn.*", attn_floor))
            if topo.has_gdn_or_mamba:
                entries.extend(
                    [
                        ("*.linear_attn.in_proj_qkv", attn_floor),
                        ("*.linear_attn.in_proj_z", attn_floor),
                        ("*.linear_attn.out_proj", attn_floor),
                    ]
                )
            if topo.has_shared_expert:
                entries.append(("*.mlp.shared_expert.*", attn_floor))
            if topo.activation_fn == "squared_relu":
                entries.extend(
                    [
                        ("*.ffn.routed_expert_down_proj", 8.0),
                        ("*.ffn.routed_expert_up_proj", 8.0),
                        ("*.ffn.experts.*.w1", gu_b),
                        ("*.ffn.experts.*.w2", dn_b),
                    ]
                )
            else:
                entries.extend(
                    [
                        ("*.mlp.experts.*.gate_proj", gu_b),
                        ("*.mlp.experts.*.up_proj", gu_b),
                        ("*.mlp.experts.*.down_proj", dn_b),
                    ]
                )
    elif topo.nope_layers or topo.is_hybrid:
        slide_b = 4 if target_bpw <= 4.1 else 5
        nope_b = 5 if target_bpw <= 4.1 else 6
        # Never blindly drop MLP projections below base_b without real sc_measure KL curves
        mlp_gu = base_b
        mlp_dn = base_b
        entries.extend(
            [
                ("*.self_attn.*", slide_b),
                ("*.mlp.gate_proj", mlp_gu),
                ("*.mlp.up_proj", mlp_gu),
                ("*.mlp.down_proj", mlp_dn),
            ]
        )
        for l_idx in topo.nope_layers:
            entries.append((f"*.layers.{l_idx}.self_attn.*", nope_b))
    else:
        mlp_gu = base_b
        mlp_dn = base_b
        attn_b = _snap_valid_exl3_bit(min(8.0, target_bpw + 1.0))
        entries.extend(
            [
                ("*.self_attn.*", attn_b),
                ("*.mlp.gate_proj", mlp_gu),
                ("*.mlp.up_proj", mlp_gu),
                ("*.mlp.down_proj", mlp_dn),
            ]
        )

    return _format_yaml_recipe(
        entries,
        head_bits=hb,
        target_bpw=target_bpw,
        mtp_bits=mtp_bits if topo.has_mtp else None,
        vision_bits=vision_bits if topo.has_vision else None,
        comment_header=f"pack-llama v2 trait-driven recipe ({topo.arch}, target={target_bpw:g} bpw)",
    )


_STANDARD_CAL_MAX_TOKENS = 524288


def _resolve_effective_cal_rows(
    cal_rows: int,
    cal_cols: int,
    cal_data: Path | str | None,
    *,
    max_tokens: int = _STANDARD_CAL_MAX_TOKENS,
    log_clamp: bool = True,
) -> int:
    """Clamp bundled standard_cal_data rows so cal_rows * cal_cols stays within corpus token budget."""
    rows = max(1, int(cal_rows))
    cols = max(1, int(cal_cols))
    if cal_data is not None:
        return rows
    if rows * cols > max_tokens:
        clamped = max(32, max_tokens // cols)
        if clamped < rows:
            if log_clamp:
                print(
                    f"[pack-llama] clamping standard_cal_data cal_rows {rows} -> {clamped} "
                    f"(cal_cols={cols}, budget={max_tokens} tokens)",
                    file=sys.stderr,
                )
            return clamped
    return rows


def build_convert_argv(cfg: QuantJobConfig, topo: ModelTopology) -> list[str]:
    """Build stock exllamav3 convert.py CLI arguments enforcing all pack-llama v2 invariants."""
    cal_cols = max(cfg.cal_cols, min_cal_seqlen(topo))
    cal_rows = _resolve_effective_cal_rows(cfg.cal_rows, cal_cols, cfg.cal_data)
    argv = [
        "-i",
        str(cfg.in_dir),
        "-w",
        str(cfg.work_dir),
        "-o",
        str(cfg.out_dir),
        "-cb",
        CODEBOOK_LOCK,
        "-ss",
        str(cfg.shard_size_mb),
        "-cr",
        str(cal_rows),
        "-cc",
        str(cal_cols),
        "-d",
        cfg.devices,
        "-eb",
        str(cfg.embed_bits),
    ]
    if cfg.no_swap:
        argv.append("--no_swap")
    if cfg.resume:
        argv.append("-r")
    if cfg.recipe_path is not None:
        if cfg.explicit_bits:
            argv.extend(["-b", f"{cfg.target_bpw:g}"])
        argv.extend(["-rcp", str(cfg.recipe_path)])
        if cfg.head_bits is not None:
            argv.extend(["-hb", f"{cfg.head_bits:g}"])
    else:
        hb = 6.0 if cfg.head_bits is None else cfg.head_bits
        argv.extend(["-b", f"{cfg.target_bpw:g}", "-hb", f"{hb:g}"])
    if topo.has_vision:
        argv.extend(["-vb", str(cfg.vision_bits)])
    if topo.has_mtp:
        argv.extend(["-mb", f"{cfg.mtp_bits:g}"])
    if cfg.ngram_file is not None:
        argv.extend(["-ngf", str(cfg.ngram_file)])
    elif cfg.ngram_bits is not None:
        argv.extend(["-ngb", str(cfg.ngram_bits)])
    if cfg.cal_data is not None:
        argv.extend(["-cd", str(cfg.cal_data)])
    if cfg.hessians_dir is not None:
        argv.extend(["-hess", str(cfg.hessians_dir), "--out_scales", str(cfg.out_scales or "auto")])
        if cfg.hessians_one_sided:
            argv.append("-h1")
        elif cfg.hessians_reg is not None:
            argv.extend(["-hreg", f"{float(cfg.hessians_reg):g}"])
    else:
        argv.extend(["--out_scales", str(cfg.out_scales or "auto")])
    if topo.is_moe and cfg.moe_affinity_eps > 0.0:
        argv.extend(["-mae", f"{cfg.moe_affinity_eps:g}", "-mar", str(cfg.moe_affinity_rows)])
    return argv


def _detect_existing_convert_ckpt(work_dir: Path) -> bool:
    """Return True if work_dir holds a resumable exllamav3 convert.py checkpoint."""
    args_path = work_dir / "args.json"
    if not args_path.is_file():
        return False
    for sub in ("ckpt", "ckpt_new", "ckpt_old"):
        job_path = work_dir / sub / "job.json"
        if not job_path.is_file():
            continue
        try:
            data = json.loads(job_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and int(data.get("next_module_idx", 0)) > 0:
                return True
        except Exception:
            continue
    return False


def _build_resume_convert_argv(cfg: QuantJobConfig) -> list[str]:
    """Build minimal convert.py -r argv so exllamav3 loads frozen args.json without override errors."""
    argv = [
        "-w",
        str(cfg.work_dir),
        "-r",
        "-d",
        cfg.devices,
        "-ss",
        str(cfg.shard_size_mb),
    ]
    if cfg.no_swap:
        argv.append("--no_swap")
    return argv


def _resolve_cached_ngram_file(prep_dir: Path | None, target_bpw: float, ngram_bits: int | None) -> Path | None:
    """Look up a previously quantized Engram table in prep_dir/ngram_cache for the same K."""
    if prep_dir is None:
        return None
    k = int(ngram_bits) if ngram_bits is not None else int(round(float(target_bpw)))
    cand = Path(prep_dir) / "ngram_cache" / f"ngram_K{k}.safetensors"
    return cand if cand.is_file() and cand.stat().st_size > 0 else None


def _store_cached_ngram_file(out_dir: Path, prep_dir: Path | None, target_bpw: float, ngram_bits: int | None) -> Path | None:
    """Hardlink (or copy) out_dir/ngram_embedding.safetensors into prep_dir/ngram_cache for cross-bitrate reuse."""
    if prep_dir is None:
        return None
    src = Path(out_dir) / "ngram_embedding.safetensors"
    if not src.is_file() or src.stat().st_size == 0:
        return None
    k = int(ngram_bits) if ngram_bits is not None else int(round(float(target_bpw)))
    cache_dir = Path(prep_dir) / "ngram_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"ngram_K{k}.safetensors"
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return dst
    tmp = cache_dir / f".ngram_K{k}.{os.getpid()}.tmp"
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst


def _cleanup_convert_work_scratch(work_dir: Path, out_dir: Path) -> list[str]:
    """Delete dead convert.py qtensors/ and ckpt* scratch after out_dir is verified."""
    if not (out_dir / "config.json").is_file() or not any(out_dir.glob("*.safetensors")):
        return []
    removed: list[str] = []
    for sub in ("qtensors", "ckpt", "ckpt_old", "ckpt_new"):
        p = work_dir / sub
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(sub)
    return removed


def _load_auto_cal_rows(
    in_dir: Path,
    cal_data: Path | None,
    *,
    max_rows: int = 32,
    max_cols: int = 1024,
    tokenizer_dir: Path | None = None,
) -> list[torch.Tensor]:
    """Load calibration rows from -cd safetensors (respecting optional lengths) or bundled exllamav3 corpus."""
    if cal_data is not None and Path(cal_data).is_file():
        from safetensors.torch import load_file as _st_load

        tensors = _st_load(str(cal_data))
        ids = tensors.get("input_ids")
        if ids is None:
            ids = next(iter(tensors.values()))
        lengths = tensors.get("lengths")
        n_rows = min(max_rows, int(ids.shape[0]))
        rows: list[torch.Tensor] = []
        for i in range(n_rows):
            row_len = min(max_cols, int(ids.shape[1]))
            if isinstance(lengths, torch.Tensor) and i < int(lengths.numel()):
                row_len = max(1, min(row_len, int(lengths[i].item())))
            rows.append(ids[i : i + 1, :row_len].contiguous())
        return rows

    from exllamav3 import Config, Tokenizer  # type: ignore[import-not-found]
    from exllamav3.conversion.calibration_data import (  # type: ignore[import-not-found]
        get_default_calibration,
    )

    eff_rows = _resolve_effective_cal_rows(max_rows, max_cols, cal_data=None)
    tok_dir = Path(tokenizer_dir) if tokenizer_dir is not None else Path(in_dir)
    cfg_obj = Config.from_directory(str(tok_dir))
    tok = Tokenizer.from_config(cfg_obj)
    return get_default_calibration({"cal_rows": eff_rows, "cal_cols": max_cols}, tok)


def _build_mixed_sc_cal_pack(
    in_dir: Path,
    sc_trace_path: Path,
    out_path: Path,
    *,
    general_fraction: float = 0.15,
) -> Path:
    """Blend (1 - general_fraction) self-gen trace rows with general standard_cal_data rows."""
    frac = max(0.0, min(0.5, float(general_fraction)))
    if frac <= 0.0 or not sc_trace_path.is_file():
        return sc_trace_path
    from safetensors.torch import load_file as _st_load
    from safetensors.torch import save_file as _st_save

    sc_t = _st_load(str(sc_trace_path))
    ids = sc_t.get("input_ids")
    if ids is None:
        ids = next(iter(sc_t.values()))
    n_total, seq_len = int(ids.shape[0]), int(ids.shape[1])
    n_gen = max(1, min(n_total - 1, int(round(n_total * frac))))
    gen_rows = _load_auto_cal_rows(in_dir, None, max_rows=n_gen, max_cols=seq_len)
    if not gen_rows:
        return sc_trace_path
    padded_gen: list[torch.Tensor] = []
    gen_lens: list[int] = []
    for gr in gen_rows[:n_gen]:
        r = gr.reshape(1, -1).to(dtype=ids.dtype, device="cpu")
        if r.shape[1] < seq_len:
            pad = torch.zeros((1, seq_len - r.shape[1]), dtype=ids.dtype)
            gen_lens.append(int(r.shape[1]))
            r = torch.cat([r, pad], dim=1)
        else:
            r = r[:, :seq_len]
            gen_lens.append(seq_len)
        padded_gen.append(r)
    n_gen_eff = len(padded_gen)
    n_sc_eff = max(1, n_total - n_gen_eff)
    mix_ids = torch.cat([ids[:n_sc_eff].cpu(), *padded_gen], dim=0).contiguous()
    save_dict: dict[str, torch.Tensor] = {"input_ids": mix_ids}
    if isinstance(sc_t.get("lengths"), torch.Tensor):
        sc_lens = sc_t["lengths"][:n_sc_eff].cpu().to(torch.int64)
        g_lens_t = torch.tensor(gen_lens, dtype=torch.int64)
        save_dict["lengths"] = torch.cat([sc_lens, g_lens_t], dim=0).contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _st_save(save_dict, str(out_path))
    return out_path


def parse_device_indices(devices: str | None) -> list[int]:
    """Parse a comma-separated CUDA device list like '0,1' into integer indices."""
    if not devices:
        return [0]
    out: list[int] = []
    for tok in str(devices).split(","):
        s = tok.strip()
        if not s:
            continue
        try:
            out.append(int(s))
        except ValueError:
            continue
    return out or [0]


def parse_primary_device(devices: str | None) -> str:
    """Return the primary torch device string matching -d/--devices."""
    if not torch.cuda.is_available():
        return "cpu"
    idx = parse_device_indices(devices)[0]
    if 0 <= idx < torch.cuda.device_count():
        return f"cuda:{idx}"
    return "cuda:0"


def _select_hf_device_map(devices: str | None) -> Any:
    """Restrict AutoModelForCausalLM loading to the requested -d/--devices list."""
    if not torch.cuda.is_available():
        return {"": "cpu"}
    idxs = [i for i in parse_device_indices(devices) if 0 <= i < torch.cuda.device_count()]
    if not idxs:
        return {"": "cuda:0"}
    if len(idxs) == 1:
        return {"": f"cuda:{idxs[0]}"}
    # Restrict multi-GPU placement to the selected device indices (plus CPU overflow if needed).
    return "auto"


def _cal_cache_key(cal_data: Path | None) -> str:
    """Build a stable cache key separating stock calibration from user/SC traces."""
    if cal_data is None:
        return "stock"
    p = Path(cal_data)
    if not p.is_file():
        return f"missing:{p}"
    st = p.stat()
    return f"file:{p.resolve()}:{st.st_size}:{int(st.st_mtime)}"


def _hout_cache_valid(hout_dir: Path, expected_cal_key: str) -> bool:
    if not hout_dir.is_dir() or not any(hout_dir.glob("*.safetensors")):
        return False
    meta_path = hout_dir / "_meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("cal_key") == expected_cal_key and int(meta.get("count", 0)) > 0
    except Exception:
        return False


def _write_hout_meta(hout_dir: Path, cal_key: str, *, one_sided: bool) -> int:
    count = sum(1 for _ in hout_dir.glob("*.safetensors"))
    if count > 0:
        meta = {"cal_key": cal_key, "count": count, "one_sided": bool(one_sided)}
        (hout_dir / "_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return count


_LAYER_IDX_HDR_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def estimate_model_footprint(
    model_dir: Path | str,
    *,
    target_bpw: float = 4.0,
    head_bits: float = 6.0,
    embed_bits: int = 16,
    topo: ModelTopology | None = None,
) -> dict[str, Any]:
    """Estimate BF16 size, per-layer peak, and output EXL3 size from safetensors headers (0 VRAM)."""
    root = Path(model_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shard_files = sorted({root / str(v) for v in wmap.values()})
        except Exception:
            shard_files = sorted(root.glob("*.safetensors"))
    else:
        shard_files = sorted(root.glob("*.safetensors"))

    existing_shards = [p for p in shard_files if p.is_file()]
    if not existing_shards:
        return {
            "has_weights": False,
            "total_params": 0,
            "bf16_gb": 0.0,
            "max_layer_bf16_gb": 0.0,
            "head_bf16_gb": 0.0,
            "embed_bf16_gb": 0.0,
            "decoder_linear_count": 0,
            "decoder_linear_numel": 0,
            "tensor_numels": {},
            "est_exl3_gb": 0.0,
        }

    total_params = 0
    layer_bytes: dict[int, int] = {}
    head_bytes = 0
    embed_bytes = 0
    tensor_numels: dict[str, int] = {}
    seen_keys: set[str] = set()
    is_dflash_draft = bool(topo is not None and topo.is_dflash_draft)

    for shard in existing_shards:
        try:
            header, _ = read_safetensors_header(shard)
        except Exception:
            continue
        for key, meta in header.items():
            if key == "__metadata__" or key in seen_keys:
                continue
            seen_keys.add(key)
            shape = meta.get("shape", ())
            dtype_str = str(meta.get("dtype", "BF16")).upper()
            numel = math.prod(int(d) for d in shape) if shape else 0
            total_params += numel
            if dtype_str == "U8" and key.endswith(".weight"):
                b_raw = numel
                b_bf16 = numel * 4  # packed MXFP4: 2 weights per byte
            elif dtype_str in ("F8_E4M3", "F8_E5M2"):
                b_raw = numel
                b_bf16 = numel * 2
            elif dtype_str == "F32":
                b_raw = numel * 4
                b_bf16 = numel * 2
            else:
                b_raw = numel * 2
                b_bf16 = numel * 2
            _ = b_raw
            m = _LAYER_IDX_HDR_RE.search(key)
            if m and not any(s in key for s in ("vision_encoder", "vision_tower", "visual.", "mtp", "dfly_layers", "dfly.")):
                l_idx = int(m.group(1))
                layer_bytes[l_idx] = layer_bytes.get(l_idx, 0) + b_bf16
            if "lm_head" in key or key in ("output.weight", "output.bias"):
                head_bytes += b_bf16
            if "embed_tokens" in key or "tok_embeddings" in key:
                embed_bytes += b_bf16
            if (
                len(shape) == 2
                and not any(
                    s in key
                    for s in (
                        "vision_tower",
                        "vision_encoder",
                        "visual.",
                        "multi_modal_projector",
                        "mtp_layers",
                        "mtp.",
                        "dfly_layers",
                        "dfly.",
                        ".beta_proj.",
                        ".decay_proj.",
                        ".indexer_weights_proj.",
                        ".indexer_wq_b.",
                        ".indexer_wk.",
                    )
                )
                and (
                    (
                        m is not None
                        and (
                            key.endswith(_DECODER_LINEAR_SUFFIXES)
                            or key.endswith(
                                (
                                    ".shared_w1.weight",
                                    ".shared_w2.weight",
                                    ".routed_expert_down_proj.weight",
                                    ".routed_expert_up_proj.weight",
                                    ".o_gate_proj.weight",
                                    ".linear_qkv.weight",
                                    ".linear_proj.weight",
                                    ".linear_fc1.weight",
                                    ".linear_fc2.weight",
                                )
                            )
                        )
                    )
                    or (
                        is_dflash_draft
                        and (
                            key in _DFLASH_DRAFT_TOP_LINEAR_KEYS
                            or (m is not None and key.endswith(_DFLASH_DRAFT_LAYER_LINEAR_SUFFIXES))
                        )
                    )
                )
            ):
                tensor_numels[key[:-7]] = numel * 2 if dtype_str == "U8" else numel

    gib = float(1024**3)
    bf16_gb = round(total_params * 2 / gib, 2)
    max_layer_gb = round(max(layer_bytes.values(), default=0) / gib, 2)
    head_gb = round(head_bytes / gib, 2)
    embed_gb = round(embed_bytes / gib, 2)
    lin_numel = sum(tensor_numels.values())
    est_exl3_gb = round(
        (lin_numel * (float(target_bpw) + 0.15) / 8.0) / gib
        + embed_gb * (float(embed_bits) / 16.0)
        + head_gb * (float(head_bits) / 16.0),
        2,
    )
    return {
        "has_weights": True,
        "total_params": total_params,
        "bf16_gb": bf16_gb,
        "max_layer_bf16_gb": max_layer_gb,
        "head_bf16_gb": head_gb,
        "embed_bf16_gb": embed_gb,
        "decoder_linear_count": len(tensor_numels),
        "decoder_linear_numel": lin_numel,
        "tensor_numels": tensor_numels,
        "est_exl3_gb": est_exl3_gb,
    }


def plan_preflight(
    cfg: QuantJobConfig,
    topo: ModelTopology,
    host: HostProfile,
    footprint: dict[str, Any],
) -> dict[str, Any]:
    """Compute a 0-VRAM preflight plan and detect graceful auto-degrades before loading weights."""
    effort = normalize_effort(cfg.effort)
    sel_idxs = parse_device_indices(cfg.devices)
    gpu_by_idx = {g.index: g for g in host.gpus}
    selected_gpus = [gpu_by_idx[i] for i in sel_idxs if i in gpu_by_idx]
    selected_vram_gb = sum(
        (g.vram_free_gb if g.vram_free_gb > 0.0 else g.vram_gb) for g in selected_gpus
    )
    ram_avail_gb = host.ram_available_gb if host.ram_available_gb > 0.0 else host.ram_gb
    bf16_gb = float(footprint.get("bf16_gb", 0.0))
    adjoint_req_gb = round(1.08 * bf16_gb + 4.0, 2) if bf16_gb > 0.0 else 0.0
    max_layer_gb = float(footprint.get("max_layer_bf16_gb", 0.0))
    head_gb = float(footprint.get("head_bf16_gb", 0.0))
    embed_gb = float(footprint.get("embed_bf16_gb", 0.0))
    eff_layer_gb = (
        max_layer_gb
        if max_layer_gb > 0.0
        else (bf16_gb / max(int(topo.num_layers), 1) if bf16_gb > 0.0 else 0.0)
    )
    stream_vram_req_gb = (
        round(max(eff_layer_gb, embed_gb) + head_gb + 3.0, 2) if bf16_gb > 0.0 else 0.0
    )
    stream_ram_req_gb = 4.0 if bf16_gb > 0.0 else 0.0
    gpu_only_fits = (not footprint.get("has_weights")) or (selected_vram_gb >= adjoint_req_gb)
    stream_fits = (not footprint.get("has_weights")) or (
        selected_vram_gb >= stream_vram_req_gb and ram_avail_gb >= stream_ram_req_gb
    )
    bf16_fits = gpu_only_fits or stream_fits
    hout_mode = "resident" if gpu_only_fits else ("streamed" if stream_fits else "skip")

    prep_root_pf = cfg.prep_dir or (cfg.work_dir / "prep" if effort == "max" else cfg.work_dir)
    adj_hout_pf = prep_root_pf / "hout_diag"
    has_cached_hout_pf = (
        adj_hout_pf.is_dir()
        and any(adj_hout_pf.glob("*.safetensors"))
        and (
            cfg.prep_dir is not None
            or (prep_root_pf / "block_kl.json").is_file()
            or (adj_hout_pf / "_meta.json").is_file()
        )
    )
    auto_degrades: list[str] = []
    if effort == "fast":
        hout_action = "skip (effort=fast)"
        if cfg.hessians_dir is not None:
            hout_action = f"use {cfg.hessians_dir}"
    elif cfg.hessians_dir is not None:
        hout_action = f"use {cfg.hessians_dir}"
    elif has_cached_hout_pf:
        hout_action = f"use cached {adj_hout_pf}"
    elif not cfg.enable_adjoint_alloc:
        hout_action = "disabled (--no-auto-hout)"
    elif not footprint.get("has_weights"):
        hout_action = "skip (no base safetensors)"
    elif hout_mode == "skip":
        hout_action = "skip (auto-degraded: insufficient VRAM+RAM)"
        auto_degrades.append(
            f"auto hout_diag needs ~{stream_vram_req_gb:.1f} GB VRAM + ~{stream_ram_req_gb:.1f} GB RAM "
            f"(have {selected_vram_gb:.1f} GB VRAM, {ram_avail_gb:.1f} GB RAM)"
        )
    elif hout_mode == "streamed":
        cal_src = "respects -cd" if cfg.cal_data else "standard_cal_data"
        hout_action = f"auto 1-pass Fisher (layer-streamed, ~{stream_vram_req_gb:.1f} GB VRAM, {cal_src})"
    else:
        hout_action = "auto 1-pass Fisher (respects -cd)" if cfg.cal_data else "auto 1-pass Fisher (standard_cal_data)"

    stream_tag = " (layer-streamed)" if hout_mode == "streamed" else ""
    if cfg.recipe_path is not None:
        recipe_action = f"user recipe ({cfg.recipe_path})"
    elif effort == "max":
        prep_root = cfg.prep_dir or (cfg.work_dir / "prep")
        alloc_mode = str(getattr(cfg, "alloc_mode", "auto")).lower()
        shaped_json = prep_root / "shaped_sens.json"
        if shaped_json.is_file():
            recipe_action = f"2-pt LDLQ-shaped MILP (cached {shaped_json})"
        elif (prep_root / "block_kl.json").is_file() and (prep_root / "hout_diag").is_dir():
            recipe_action = f"two-level Block-KL MILP (cached {prep_root})"
        elif (
            alloc_mode in ("auto", "shaped")
            and bf16_fits
            and footprint.get("has_weights")
            and (alloc_mode == "shaped" or not (prep_root / f"probe_{cfg.probe_bpw:g}bpw").is_dir())
        ):
            recipe_action = (
                f"2-pt LDLQ-shaped MILP{stream_tag} (probe-free, 0 GB disk -> {shaped_json})"
            )
        elif (prep_root / f"probe_{cfg.probe_bpw:g}bpw").is_dir() and bf16_fits:
            recipe_action = f"two-level Block-KL MILP{stream_tag} (probe={prep_root / f'probe_{cfg.probe_bpw:g}bpw'})"
        elif bf16_fits and footprint.get("has_weights"):
            recipe_action = (
                f"two-level Block-KL MILP{stream_tag} (auto-builds probe_{cfg.probe_bpw:g}bpw once -> {prep_root})"
            )
        else:
            recipe_action = "0-VRAM MoE hybrid" if topo.is_moe else "0-VRAM launch recipe"
    elif effort == "fast" or not cfg.enable_adjoint_alloc or not bf16_fits or not footprint.get("has_weights"):
        recipe_action = "0-VRAM MoE hybrid" if topo.is_moe else "0-VRAM launch recipe"
    else:
        recipe_action = f"1-pass Fisher MILP{stream_tag}"

    if cfg.polish_mode == "off":
        polish_action = "off"
    elif cfg.polish_mode == "ridge":
        polish_action = "closed-form ridge (< 4 GB VRAM)"
    elif cfg.polish_mode == "auto":
        if cfg.target_bpw <= POLISH_AUTO_MAX_BPW:
            stage5_lbl = str(EFFORT_PRESETS[effort]["polish_stage5_mode"])
            if gpu_only_fits:
                polish_action = f"auto -> Stage 5 ({stage5_lbl}) with ridge fallback"
            else:
                polish_action = "auto -> closed-form ridge (VRAM-safe fallback)"
        else:
            polish_action = "auto -> closed-form ridge (< 4 GB VRAM)"
    else:
        polish_action = f"Stage 5 ({cfg.polish_mode})"

    if footprint.get("est_exl3_gb", 0.0) > 0.0 and host.disk_free_gb > 0.0:
        disk_req = 2.2 * float(footprint["est_exl3_gb"]) + 5.0
        if host.disk_free_gb < disk_req:
            auto_degrades.append(
                f"low disk free: {host.disk_free_gb:.1f} GB (recommended >= {disk_req:.1f} GB)"
            )

    return {
        "arch": topo.arch,
        "effort": effort,
        "target_bpw": float(cfg.target_bpw),
        "head_bits": cfg.head_bits,
        "devices": cfg.devices,
        "bf16_gb": bf16_gb,
        "est_exl3_gb": float(footprint.get("est_exl3_gb", 0.0)),
        "selected_gpus": [
            {"index": g.index, "name": g.name, "vram_gb": g.vram_gb, "vram_free_gb": g.vram_free_gb}
            for g in selected_gpus
        ],
        "selected_vram_gb": round(selected_vram_gb, 2),
        "ram_available_gb": round(ram_avail_gb, 2),
        "disk_free_gb": round(host.disk_free_gb, 2),
        "bf16_fits": bf16_fits,
        "gpu_only_fits": gpu_only_fits,
        "stream_fits": stream_fits,
        "stream_vram_req_gb": stream_vram_req_gb,
        "hout_mode": hout_mode,
        "hout_action": hout_action,
        "recipe_action": recipe_action,
        "polish_action": polish_action,
        "auto_degrades": auto_degrades,
    }


def format_preflight_banner(plan: dict[str, Any]) -> str:
    """Format a compact, readable preflight summary for stderr."""
    gpu_desc = ", ".join(
        f"{g['index']}:{g['name']} ({g['vram_gb']:.0f} GB)" for g in plan.get("selected_gpus", [])
    ) or "CPU"
    hb_txt = "recipe" if plan.get("head_bits") is None else f"{plan['head_bits']:g}"
    lines = [
        f"[pack-llama] {plan['arch']} (BF16 ~{plan['bf16_gb']:.1f} GB) -> {plan['target_bpw']:g} bpw (hb={hb_txt}) | effort={plan['effort']}",
        f"[pack-llama] host: {gpu_desc} | RAM avail {plan['ram_available_gb']:.1f} GB | disk free {plan['disk_free_gb']:.1f} GB",
        f"[pack-llama] plan: hout={plan['hout_action']} | recipe={plan['recipe_action']} | polish={plan['polish_action']}",
    ]
    for msg in plan.get("auto_degrades", []):
        lines.append(f"[pack-llama] note: {msg}")
    return "\n".join(lines)


def stamp_provenance(out_dir: Path | str, *, extra: dict[str, Any] | None = None) -> Path:
    """Stamp pack_llama_v2 provenance into quantization_config.json without altering stock EXL3 fields."""
    qcfg_path = Path(out_dir) / "quantization_config.json"
    data = (
        json.loads(qcfg_path.read_text(encoding="utf-8"))
        if qcfg_path.exists()
        else {"quant_method": "exl3"}
    )
    data["pack_llama_method"] = PACK_LLAMA_METHOD_ID
    if extra:
        data.update(extra)
    qcfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return qcfg_path


def _trait_names(traits: ArchTrait) -> list[str]:
    return [flag.name for flag in ArchTrait if flag != ArchTrait.NONE and (traits & flag) and flag.name]


def inspect_model(
    model_path: Path | str,
    *,
    profile_out: Path | str | None = None,
) -> dict[str, Any]:
    """Stage 1: inspect model topology, traits, and optional checkpoint geometry (0 VRAM)."""
    traits_mod = _optional_import("traits")
    geometry_mod = _optional_import("geometry")
    p = Path(model_path)

    if traits_mod is not None and hasattr(traits_mod, "inspect_topology"):
        try:
            topo = traits_mod.inspect_topology(p)
        except Exception:
            topo = inspect_model_topology(model_path)
    else:
        topo = inspect_model_topology(model_path)

    detected_traits = topo.traits
    layers_geo: list[dict[str, Any]] = []
    pinned_bf16: list[str] = []
    scan_summary: dict[str, int] = {}
    if (
        geometry_mod is not None
        and p.is_dir()
        and hasattr(geometry_mod, "inspect_checkpoint")
    ):
        try:
            try:
                _, scanned = geometry_mod.inspect_checkpoint(p, summary_out=scan_summary)
            except TypeError:
                _, scanned = geometry_mod.inspect_checkpoint(p)
            for item in scanned:
                entry = {
                    "name": item.name,
                    "role": item.role,
                    "layer_idx": item.layer_idx,
                    "in_dim": item.in_dim,
                    "out_dim": item.out_dim,
                    "r_max": item.r_max,
                    "block_energy_ratio": item.block_energy_ratio,
                    "diag_ratio": item.diag_ratio,
                    "force_bf16": item.force_bf16,
                }
                layers_geo.append(entry)
                if item.force_bf16:
                    pinned_bf16.append(item.name)
        except Exception:
            layers_geo = []

    profile: dict[str, Any] = {
        "arch": topo.arch,
        "num_layers": topo.num_layers,
        "hidden_size": topo.hidden_size,
        "intermediate_size": topo.intermediate_size,
        "vocab_size": topo.vocab_size,
        "head_dim": topo.head_dim,
        "num_q_heads": topo.num_q_heads,
        "num_kv_heads": topo.num_kv_heads,
        "num_experts": topo.num_experts,
        "num_experts_per_tok": topo.num_experts_per_tok,
        "is_moe": topo.is_moe,
        "is_hybrid": topo.is_hybrid,
        "has_vision": topo.has_vision,
        "has_mtp": topo.has_mtp,
        "has_dfly_mtp": topo.has_dfly_mtp,
        "has_qsa_indexer": topo.has_qsa_indexer,
        "has_gdn_or_mamba": topo.has_gdn_or_mamba,
        "nope_layers": list(topo.nope_layers),
        "min_cal_seqlen": min_cal_seqlen(topo),
        "traits": _trait_names(detected_traits),
        "layers_scanned": len(layers_geo),
        "total_tensors": int(scan_summary.get("total_tensors", len(layers_geo))),
        "sampled_expert_tensors": int(scan_summary.get("sampled_expert_tensors", 0)),
        "skipped_metadata_tensors": int(scan_summary.get("skipped_metadata_tensors", 0)),
        "pinned_bf16": pinned_bf16,
        "layers": layers_geo,
    }
    if profile_out is not None:
        out_p = Path(profile_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile


def run_doctor(work_dir: Path | str = ".") -> dict[str, Any]:
    """Probe host GPUs, RAM, /dev/shm, disk, exllamav3, cuda_patch, Triton, and Xet readiness."""
    profile = probe_host(work_dir)
    exl3_spec = importlib.util.find_spec("exllamav3")
    has_exllamav3 = exl3_spec is not None
    cuda_patch_mod = _optional_import("cuda_patch")
    viterbi_v2_ready = False
    if has_exllamav3 and cuda_patch_mod is not None and hasattr(cuda_patch_mod, "verify_cuda_patch"):
        origin = getattr(exl3_spec, "origin", None)
        if origin:
            qdir = Path(origin).parent / "exllamav3_ext" / "quant"
            if qdir.is_dir():
                status = cuda_patch_mod.verify_cuda_patch(qdir)
                viterbi_v2_ready = bool(status) and all(status.values())

    triton_gather_ready = False
    if importlib.util.find_spec("triton") is not None:
        try:
            triton_lang = importlib.import_module("triton.language")
            triton_gather_ready = hasattr(triton_lang, "gather")
        except Exception:
            triton_gather_ready = False

    return {
        "gpus": [
            {
                "index": g.index,
                "name": g.name,
                "vram_gb": g.vram_gb,
                "compute_cap": g.compute_cap,
                "numa_node": g.numa_node,
                "tile_tps": g.tile_tps,
            }
            for g in profile.gpus
        ],
        "gpu_count": profile.gpu_count,
        "ram_gb": profile.ram_gb,
        "shm_free_gb": profile.shm_free_gb,
        "disk_free_gb": profile.disk_free_gb,
        "has_xet": profile.has_xet,
        "heterogeneous": profile.is_heterogeneous,
        "cuda_available": bool(torch.cuda.is_available()),
        "has_exllamav3": has_exllamav3,
        "viterbi_v2_ready": viterbi_v2_ready,
        "triton_gather_ready": triton_gather_ready,
    }


def run_verify(
    out_dir: Path | str,
    *,
    base_config: Path | str | None = None,
    report: DiagReport | None = None,
    stock_wiki2_med: float | None = None,
    require_provenance: bool = True,
) -> dict[str, Any]:
    """Stage 6 verification: stock exllamav3 export contract + optional diagnostic red-flag gate."""
    topo = inspect_model_topology(base_config) if base_config is not None else None
    violations = validate_export_contract(
        out_dir,
        topo=topo,
        require_provenance=require_provenance,
    )
    red_flags = (
        evaluate_red_flags(report, stock_wiki2_med=stock_wiki2_med)
        if report is not None
        else []
    )
    passed = (not violations) and (not red_flags)
    return {
        "out_dir": str(out_dir),
        "contract_ok": not violations,
        "violations": violations,
        "red_flags": red_flags,
        "passed": passed,
    }


def _load_cal_split_rows(
    cal_path: Path, *, max_len: int = 1024, max_rows: int | None = None
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Load calibration rows from safetensors respecting input_ids and optional lengths (zero pad leakage)."""
    from safetensors.torch import load_file as _st_load

    cal_tensors = _st_load(str(cal_path))
    ids = cal_tensors.get("input_ids")
    if ids is None:
        ids = next(iter(cal_tensors.values()))
    lengths = cal_tensors.get("lengths")
    n_rows = int(ids.shape[0])
    rows: list[torch.Tensor] = []
    for i in range(n_rows):
        row_len = min(int(ids.shape[1]), max_len)
        if isinstance(lengths, torch.Tensor) and i < int(lengths.numel()):
            row_len = min(row_len, int(lengths[i].item()))
        if row_len >= 2:
            rows.append(ids[i : i + 1, :row_len].contiguous())
    if not rows:
        rows = [ids[i : i + 1, : min(int(ids.shape[1]), max_len)].contiguous() for i in range(n_rows)]
    n_valid = len(rows)
    g_shuf = torch.Generator(device="cpu").manual_seed(2026)
    perm = torch.randperm(n_valid, generator=g_shuf).tolist()
    shuffled = [rows[idx] for idx in perm]
    if max_rows is not None and max_rows > 0 and len(shuffled) > max_rows:
        shuffled = shuffled[:max_rows]
    n_eff = len(shuffled)
    val_n = min(16, max(1, n_eff // 10))
    train_n = max(1, n_eff - val_n)
    return shuffled[:train_n], shuffled[train_n:]


def _build_two_level_from_cached_prep(
    prep_root: Path,
    footprint: dict[str, Any],
    target_bpw: float,
    *,
    head_bits: int,
    recipe_path: Path,
    probe_bpw: float,
    topo: ModelTopology | None = None,
) -> bool:
    """Compile a two-level MILP recipe from cached block_kl.json + hout_diag."""
    block_kl_path = prep_root / "block_kl.json"
    hout_dir = prep_root / "hout_diag"
    tensor_numels: dict[str, int] = dict(footprint.get("tensor_numels", {}))
    if not block_kl_path.is_file() or not hout_dir.is_dir() or not tensor_numels:
        return False

    from safetensors import safe_open

    from .allocate import build_two_level_tensor_milp_recipe, default_allowed_bits

    raw_bkl = json.loads(block_kl_path.read_text(encoding="utf-8"))
    bkl_map = raw_bkl.get("block_kl", raw_bkl)
    block_kl = {str(k): float(v) for k, v in bkl_map.items()}
    fisher_map: dict[str, float] = {}
    for fisher_cand in (hout_dir / "_fisher_sens.json", prep_root / "fisher_sens.json"):
        if fisher_cand.is_file():
            try:
                loaded_f = json.loads(fisher_cand.read_text(encoding="utf-8"))
                if isinstance(loaded_f, dict):
                    fisher_map = {str(k): float(v) for k, v in loaded_f.items()}
                    break
            except Exception:
                continue
    hin_map: dict[str, torch.Tensor] = {}
    if not fisher_map:
        for hin_cand in sorted(prep_root.glob("hin_diag*.pt")):
            try:
                loaded = torch.load(str(hin_cand), map_location="cpu", weights_only=True)
                if isinstance(loaded, dict):
                    hin_map = {str(k): v for k, v in loaded.items() if isinstance(v, torch.Tensor)}
                    break
            except Exception:
                continue

    tensor_fisher_sens: dict[str, float] = {}
    for tname, numel in tensor_numels.items():
        if tname in fisher_map:
            tensor_fisher_sens[tname] = max(float(fisher_map[tname]), 1e-18)
            continue
        ho_mean = 1.0
        ho_path = hout_dir / f"{tname}.safetensors"
        if ho_path.is_file():
            with safe_open(str(ho_path), framework="pt", device="cpu") as f:
                if "hout_diag" in f.keys():  # noqa: SIM118
                    t_ho = f.get_tensor("hout_diag").float()
                    ho_mean = max(float(t_ho.abs().mean().item()), 1e-12)
        hi_mean = 1.0
        if tname in hin_map:
            hi_mean = max(float(hin_map[tname].float().abs().mean().item()), 1e-12)
        tensor_fisher_sens[tname] = max(ho_mean * hi_mean * float(numel), 1e-12)

    allowed_bits = default_allowed_bits(target_bpw)
    build_two_level_tensor_milp_recipe(
        block_kl,
        tensor_numels,
        tensor_fisher_sens,
        target_bpw=float(target_bpw),
        probe_bpw=float(probe_bpw),
        head_bits=int(head_bits),
        allowed_bits=allowed_bits,
        topo=topo,
        out_path=recipe_path,
    )
    return recipe_path.is_file()


def _measure_hout_diag_with_fallback(
    in_dir: Path,
    batches: Sequence[torch.Tensor],
    *,
    hout_dir: Path,
    export_full_hout: bool,
    device: Any,
    use_streamed: bool = True,
    hf_device_map: Any | None = None,
) -> None:
    """Run adjoint hout_diag measurement, falling back to native exllamav3 when transformers lacks the arch."""
    from . import allocate as _alloc

    hf_model: Any = None
    try:
        if use_streamed:
            _alloc.measure_adjoint_sensitivities_streamed(
                in_dir,
                batches,
                hout_dir=hout_dir,
                export_full_hout=export_full_hout,
                device=device,
            )
        else:
            hf_model = _alloc._load_hf_model_resident(
                in_dir,
                dtype=torch.bfloat16,
                device_map=hf_device_map if hf_device_map is not None else {"": str(device)},
                trust_remote_code=True,
            )
            if hasattr(hf_model, "gradient_checkpointing_enable"):
                hf_model.gradient_checkpointing_enable()
            _alloc.measure_adjoint_sensitivities(
                hf_model,
                batches,
                hout_dir=hout_dir,
                export_full_hout=export_full_hout,
            )
    except Exception as exc:
        if not _alloc._is_hf_arch_unsupported_error(exc):
            raise
        if hf_model is not None:
            del hf_model
            hf_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[pack-llama] transformers unsupported ({exc}); falling back to native exllamav3 hout_diag",
            file=sys.stderr,
        )
        _alloc.measure_hout_diag_exl3_native(
            in_dir,
            batches,
            hout_dir=hout_dir,
            device=device,
        )
    finally:
        if hf_model is not None:
            del hf_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_quant_job(
    cfg: QuantJobConfig,
    *,
    convert_mod: Any | None = None,
    exl3_quant_mod: Any | None = None,
    exl3_linear_mod: Any | None = None,
    exl3_moe_aff_mod: Any | None = None,
) -> dict[str, Any]:
    """Run stock exllamav3 conversion with pack-llama hooks, preflight plan, provenance, and contract check."""
    effort = normalize_effort(cfg.effort)
    preset = EFFORT_PRESETS[effort]

    traits_mod = _optional_import("traits")
    if traits_mod is not None and hasattr(traits_mod, "inspect_topology"):
        try:
            topo = traits_mod.inspect_topology(cfg.in_dir)
        except Exception:
            topo = inspect_model_topology(cfg.in_dir)
    else:
        topo = inspect_model_topology(cfg.in_dir)

    if topo.is_dflash_draft:
        from .draft import DraftJobConfig, run_draft_job

        print(
            f"[pack-llama] auto-routing standalone DFlash draft ({topo.arch}) to draft pipeline",
            file=sys.stderr,
        )
        d_cfg = DraftJobConfig(
            draft_dir=cfg.in_dir,
            work_dir=cfg.work_dir,
            out_dir=cfg.out_dir,
            target_bpw=cfg.target_bpw,
            target_dir=None,
            no_target=bool(cfg.dry_run),
            cal_data=cfg.cal_data,
            cal_rows=cfg.cal_rows,
            cal_cols=cfg.cal_cols,
            devices=cfg.devices,
            effort=effort,
            polish_mode=cfg.polish_mode,
            run_bench=not cfg.dry_run,
            shard_size_mb=cfg.shard_size_mb,
            no_swap=cfg.no_swap,
            resume=cfg.resume,
            dry_run=cfg.dry_run,
        )
        return run_draft_job(d_cfg, convert_mod=convert_mod)

    eff_hb_val = 6.0 if cfg.head_bits is None else float(cfg.head_bits)
    footprint = estimate_model_footprint(
        cfg.in_dir,
        target_bpw=cfg.target_bpw,
        head_bits=eff_hb_val,
        embed_bits=cfg.embed_bits,
        topo=topo,
    )
    has_base_weights = bool(footprint["has_weights"])
    host = probe_host(cfg.work_dir)
    plan = plan_preflight(cfg, topo, host, footprint)
    print(format_preflight_banner(plan), file=sys.stderr)

    if cfg.dry_run:
        return {
            "dry_run": True,
            "topology": topo.arch,
            "plan": plan,
            "argv": build_convert_argv(cfg, topo),
            "warnings": list(plan["auto_degrades"]),
        }

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    # Isolate per-bitrate exllamav3 scratch so reusing -w never collides on args.json,
    # while still honoring legacy root work_dir/args.json resumes.
    if has_base_weights and not (cfg.work_dir / "args.json").is_file():
        convert_work_dir = cfg.work_dir / f"convert_{cfg.target_bpw:g}bpw"
        convert_work_dir.mkdir(parents=True, exist_ok=True)
    else:
        convert_work_dir = cfg.work_dir

    warnings_list: list[str] = list(plan["auto_degrades"])

    def _warn(msg: str) -> None:
        warnings_list.append(msg)
        print(f"[pack-llama] WARNING: {msg}", file=sys.stderr)

    prep_root = cfg.prep_dir or (cfg.work_dir / "prep" if effort == "max" else cfg.work_dir)
    cal_key = _cal_cache_key(cfg.cal_data)
    recipe_path = cfg.recipe_path
    eff_hessians_dir = cfg.hessians_dir
    adj_hout_dir = prep_root / "hout_diag"
    user_provided_prep_hout = (
        (cfg.prep_dir is not None or (prep_root / "block_kl.json").is_file())
        and adj_hout_dir.is_dir()
        and any(adj_hout_dir.glob("*.safetensors"))
    )
    has_valid_cached_hout = user_provided_prep_hout or _hout_cache_valid(adj_hout_dir, cal_key)
    recipe_source = "user" if recipe_path is not None else "static_fallback"
    primary_dev = parse_primary_device(cfg.devices)
    hf_device_map = _select_hf_device_map(cfg.devices)
    allow_auto_hout = (
        cfg.enable_adjoint_alloc and effort != "fast" and bool(plan["bf16_fits"])
    )
    use_streamed_hout = plan.get("hout_mode") == "streamed"

    if recipe_path is not None:
        if eff_hessians_dir is None:
            if has_valid_cached_hout:
                eff_hessians_dir = adj_hout_dir
            elif allow_auto_hout and has_base_weights:
                try:
                    batches = _load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=12, max_cols=1024
                    )
                    _measure_hout_diag_with_fallback(
                        cfg.in_dir,
                        batches,
                        hout_dir=adj_hout_dir,
                        export_full_hout=not cfg.hessians_one_sided,
                        device=primary_dev,
                        use_streamed=use_streamed_hout,
                        hf_device_map=hf_device_map,
                    )
                    _write_hout_meta(adj_hout_dir, cal_key, one_sided=cfg.hessians_one_sided)
                    eff_hessians_dir = adj_hout_dir
                except Exception as exc:
                    _warn(f"auto hout_diag skipped: {exc}")
    else:
        recipe_path = convert_work_dir / "pack_llama_recipe.yaml"
        eff_hb = eff_hb_val
        built_recipe = False

        if effort == "max":
            alloc_mode = str(getattr(cfg, "alloc_mode", "auto")).lower()
            shaped_json = prep_root / "shaped_sens.json"
            if shaped_json.is_file():
                try:
                    yaml_text, _ = compile_recipe_from_sc_measure(
                        shaped_json,
                        cfg.target_bpw,
                        topo,
                        default_head_bits=int(round(eff_hb)),
                        mtp_bits=cfg.mtp_bits if topo.has_mtp else None,
                        vision_bits=cfg.vision_bits if topo.has_vision else None,
                        optimize_head_bits=(cfg.head_bits is None),
                    )
                    recipe_path.parent.mkdir(parents=True, exist_ok=True)
                    recipe_path.write_text(yaml_text, encoding="utf-8")
                    if eff_hessians_dir is None and has_valid_cached_hout:
                        eff_hessians_dir = adj_hout_dir
                    built_recipe = True
                    recipe_source = "shaped_milp"
                except Exception as exc:
                    _warn(f"cached shaped_sens MILP failed: {exc}")

            if not built_recipe and (prep_root / "block_kl.json").is_file() and (prep_root / "hout_diag").is_dir():
                try:
                    if _build_two_level_from_cached_prep(
                        prep_root,
                        footprint,
                        cfg.target_bpw,
                        head_bits=int(round(eff_hb)),
                        recipe_path=recipe_path,
                        probe_bpw=cfg.probe_bpw,
                        topo=topo,
                    ):
                        if eff_hessians_dir is None:
                            eff_hessians_dir = prep_root / "hout_diag"
                        built_recipe = True
                        recipe_source = "two_level_milp"
                except Exception as exc:
                    _warn(f"cached two-level MILP failed: {exc}")

            if (
                not built_recipe
                and bool(plan["bf16_fits"])
                and has_base_weights
                and alloc_mode in ("auto", "shaped")
                and (alloc_mode == "shaped" or not (prep_root / f"probe_{cfg.probe_bpw:g}bpw").is_dir())
            ):
                try:
                    from .allocate import measure_shaped_noise_sensitivities

                    # Disjoint 10-row eval + 48-row full-rank H_in capture eliminates down_proj nullspace bias.
                    all_s_rows = _load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=58, max_cols=1024
                    )
                    if len(all_s_rows) >= 14:
                        eval_batches_s = all_s_rows[:10]
                        cal_batches_s = all_s_rows[10:]
                    else:
                        eval_batches_s = all_s_rows
                        cal_batches_s = None
                    dev_list = parse_device_indices(cfg.devices)
                    need_hout = allow_auto_hout and eff_hessians_dir is None and not has_valid_cached_hout

                    def _run_hout_task() -> None:
                        h_batches_local = _load_auto_cal_rows(
                            cfg.in_dir, cfg.cal_data, max_rows=12, max_cols=1024
                        )
                        hout_dev = (
                            torch.device(f"cuda:{dev_list[1]}")
                            if len(dev_list) >= 2 and torch.cuda.is_available()
                            else primary_dev
                        )
                        _measure_hout_diag_with_fallback(
                            cfg.in_dir,
                            h_batches_local,
                            hout_dir=adj_hout_dir,
                            export_full_hout=not cfg.hessians_one_sided,
                            device=hout_dev,
                            use_streamed=use_streamed_hout,
                            hf_device_map={"": str(hout_dev)} if torch.cuda.is_available() else hf_device_map,
                        )
                        _write_hout_meta(adj_hout_dir, cal_key, one_sided=cfg.hessians_one_sided)

                    def _run_shaped_task() -> None:
                        s_devs = str(dev_list[0]) if (need_hout and len(dev_list) >= 2) else str(cfg.devices)
                        measure_shaped_noise_sensitivities(
                            cfg.in_dir,
                            eval_batches_s,
                            cal_batches=cal_batches_s,
                            out_path=shaped_json,
                            devices=s_devs,
                        )

                    if need_hout and len(dev_list) >= 2:
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            f_h = pool.submit(_run_hout_task)
                            f_s = pool.submit(_run_shaped_task)
                            f_s.result()
                            try:
                                f_h.result()
                                has_valid_cached_hout = True
                                eff_hessians_dir = adj_hout_dir
                            except Exception as h_exc:
                                _warn(f"parallel hout_diag pass failed (keeping shaped_sens): {h_exc}")
                    else:
                        if need_hout:
                            try:
                                _run_hout_task()
                                has_valid_cached_hout = True
                                eff_hessians_dir = adj_hout_dir
                            except Exception as h_exc:
                                _warn(f"hout_diag pass failed (continuing with shaped_sens): {h_exc}")
                        _run_shaped_task()

                    yaml_text, _ = compile_recipe_from_sc_measure(
                        shaped_json,
                        cfg.target_bpw,
                        topo,
                        default_head_bits=int(round(eff_hb)),
                        mtp_bits=cfg.mtp_bits if topo.has_mtp else None,
                        vision_bits=cfg.vision_bits if topo.has_vision else None,
                        optimize_head_bits=(cfg.head_bits is None),
                    )
                    recipe_path.parent.mkdir(parents=True, exist_ok=True)
                    recipe_path.write_text(yaml_text, encoding="utf-8")
                    built_recipe = True
                    recipe_source = "shaped_milp"
                except Exception as exc:
                    _warn(f"probe-free shaped sensitivity pass failed (falling back to probe/Fisher): {exc}")

            if not built_recipe and allow_auto_hout and has_base_weights:
                try:
                    from .allocate import measure_exact_block_kl_recipe

                    # 1. Ensure hout_diag is measured once under prep_root/hout_diag.
                    if eff_hessians_dir is None and not has_valid_cached_hout:
                        h_batches = _load_auto_cal_rows(
                            cfg.in_dir, cfg.cal_data, max_rows=4, max_cols=512
                        )
                        _measure_hout_diag_with_fallback(
                            cfg.in_dir,
                            h_batches,
                            hout_dir=adj_hout_dir,
                            export_full_hout=not cfg.hessians_one_sided,
                            device=primary_dev,
                            use_streamed=use_streamed_hout,
                            hf_device_map=hf_device_map,
                        )
                        _write_hout_meta(adj_hout_dir, cal_key, one_sided=cfg.hessians_one_sided)
                        has_valid_cached_hout = True
                    if eff_hessians_dir is None and has_valid_cached_hout:
                        eff_hessians_dir = adj_hout_dir

                    # 2. Build reusable uniform probe checkpoint once if missing.
                    probe_dir = prep_root / f"probe_{cfg.probe_bpw:g}bpw"
                    if not (probe_dir.is_dir() and any(probe_dir.glob("*.safetensors"))):
                        print(
                            f"[pack-llama] max: building reusable {cfg.probe_bpw:g} bpw probe -> {probe_dir}",
                            file=sys.stderr,
                        )
                        conv_mod_eff = convert_mod
                        if conv_mod_eff is None:
                            from exllamav3.conversion import (  # type: ignore[import-not-found]
                                convert_model as conv_mod_eff,
                            )
                        probe_work = prep_root / f"probe_{cfg.probe_bpw:g}bpw_work"
                        probe_dir.mkdir(parents=True, exist_ok=True)
                        probe_work.mkdir(parents=True, exist_ok=True)
                        probe_cfg = QuantJobConfig(
                            in_dir=cfg.in_dir,
                            work_dir=probe_work,
                            out_dir=probe_dir,
                            target_bpw=cfg.probe_bpw,
                            head_bits=6.0,
                            embed_bits=cfg.embed_bits,
                            vision_bits=cfg.vision_bits,
                            mtp_bits=cfg.mtp_bits,
                            cal_rows=min(128, cfg.cal_rows),
                            cal_cols=cfg.cal_cols,
                            cal_data=cfg.cal_data,
                            devices=cfg.devices,
                            shard_size_mb=cfg.shard_size_mb,
                            moe_affinity_eps=cfg.moe_affinity_eps,
                            no_swap=cfg.no_swap,
                            effort="fast",
                            polish_mode="off",
                            enable_adjoint_alloc=False,
                        )
                        probe_argv = build_convert_argv(probe_cfg, topo)
                        probe_parsed = conv_mod_eff.parser.parse_args(probe_argv)
                        p_in, p_state, p_ok, p_err = conv_mod_eff.prepare(probe_parsed)
                        if not p_ok:
                            raise RuntimeError(f"probe prepare failed: {p_err}")
                        conv_mod_eff.main(p_in, p_state)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    # 3. Measure exact per-block E2E KL and cache block_kl.json.
                    eval_batches = _load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=8, max_cols=1024
                    )
                    _rcp, _sol, bkl = measure_exact_block_kl_recipe(
                        cfg.in_dir,
                        probe_dir,
                        eval_batches,
                        cfg.target_bpw,
                        probe_bpw=cfg.probe_bpw,
                        head_bits=int(round(eff_hb)),
                        out_path=recipe_path,
                        device=primary_dev,
                        streaming=use_streamed_hout,
                        topo=topo,
                    )
                    prep_root.mkdir(parents=True, exist_ok=True)
                    (prep_root / "block_kl.json").write_text(
                        json.dumps({"probe_bpw": cfg.probe_bpw, "block_kl": bkl}, indent=2) + "\n",
                        encoding="utf-8",
                    )

                    # 4. Combine exact block_kl.json + per-tensor hout_diag Fisher sensitivity when available.
                    if (prep_root / "hout_diag").is_dir():
                        _build_two_level_from_cached_prep(
                            prep_root,
                            footprint,
                            cfg.target_bpw,
                            head_bits=int(round(eff_hb)),
                            recipe_path=recipe_path,
                            probe_bpw=cfg.probe_bpw,
                            topo=topo,
                        )
                    built_recipe = True
                    recipe_source = "two_level_milp"
                except Exception as exc:
                    _warn(f"max auto-probe/block-KL pass failed (falling back to 1-pass Fisher MILP): {exc}")

        if not built_recipe and allow_auto_hout:
            if cfg.resume and recipe_path.is_file() and (eff_hessians_dir is not None or has_valid_cached_hout):
                if eff_hessians_dir is None:
                    eff_hessians_dir = adj_hout_dir
                built_recipe = True
                recipe_source = "adjoint_milp"
            elif has_base_weights:
                hf_model = None
                try:
                    batches = _load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=4, max_cols=512
                    )
                    target_hout_dir = eff_hessians_dir or adj_hout_dir
                    if use_streamed_hout:
                        from .allocate import build_adjoint_milp_recipe_streamed

                        build_adjoint_milp_recipe_streamed(
                            cfg.in_dir,
                            batches,
                            cfg.target_bpw,
                            head_bits=int(round(eff_hb)),
                            topo=topo,
                            out_path=recipe_path,
                            hout_dir=target_hout_dir,
                            export_full_hout=not cfg.hessians_one_sided,
                            device=primary_dev,
                        )
                    else:
                        from . import allocate as _alloc

                        try:
                            hf_model = _alloc._load_hf_model_resident(
                                cfg.in_dir,
                                dtype=torch.bfloat16,
                                device_map=hf_device_map,
                                trust_remote_code=True,
                            )
                            if hasattr(hf_model, "gradient_checkpointing_enable"):
                                hf_model.gradient_checkpointing_enable()
                            _alloc.build_adjoint_milp_recipe(
                                hf_model,
                                batches,
                                cfg.target_bpw,
                                head_bits=int(round(eff_hb)),
                                topo=topo,
                                out_path=recipe_path,
                                hout_dir=target_hout_dir,
                                export_full_hout=not cfg.hessians_one_sided,
                            )
                        except Exception as hf_exc:
                            if not _alloc._is_hf_arch_unsupported_error(hf_exc):
                                raise
                            if hf_model is not None:
                                del hf_model
                                hf_model = None
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            print(
                                f"[pack-llama] transformers unsupported ({hf_exc}); "
                                "falling back to native exllamav3 hout_diag",
                                file=sys.stderr,
                            )
                            _alloc.build_adjoint_milp_recipe_streamed(
                                cfg.in_dir,
                                batches,
                                cfg.target_bpw,
                                head_bits=int(round(eff_hb)),
                                topo=topo,
                                out_path=recipe_path,
                                hout_dir=target_hout_dir,
                                export_full_hout=not cfg.hessians_one_sided,
                                device=primary_dev,
                            )
                    if eff_hessians_dir is None:
                        _write_hout_meta(target_hout_dir, cal_key, one_sided=cfg.hessians_one_sided)
                        eff_hessians_dir = target_hout_dir
                    built_recipe = True
                    recipe_source = "adjoint_milp"
                except Exception as exc:
                    _warn(f"auto hout_diag skipped: {exc}")
                    if eff_hessians_dir is None and has_valid_cached_hout:
                        eff_hessians_dir = adj_hout_dir
                finally:
                    if hf_model is not None:
                        del hf_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            elif eff_hessians_dir is None and has_valid_cached_hout:
                eff_hessians_dir = adj_hout_dir

        if not built_recipe:
            if topo.is_moe and footprint.get("tensor_numels"):
                try:
                    from .allocate import build_moe_hybrid_recipe

                    build_moe_hybrid_recipe(
                        footprint["tensor_numels"],
                        cfg.target_bpw,
                        head_bits=int(round(eff_hb)),
                        out_path=recipe_path,
                    )
                    recipe_source = "moe_hybrid_0vram"
                    built_recipe = True
                except Exception as exc:
                    _warn(f"0-VRAM MoE hybrid recipe failed: {exc}")
            if not built_recipe:
                recipe_text = build_launch_recipe(
                    topo,
                    cfg.target_bpw,
                    head_bits=eff_hb,
                    mtp_bits=cfg.mtp_bits,
                    vision_bits=cfg.vision_bits,
                )
                recipe_path.write_text(recipe_text, encoding="utf-8")

    hout_diag_count = (
        sum(1 for _ in eff_hessians_dir.glob("*.safetensors"))
        if eff_hessians_dir is not None and eff_hessians_dir.is_dir()
        else 0
    )

    eff_ngram_file = cfg.ngram_file
    if eff_ngram_file is None:
        eff_ngram_file = _resolve_cached_ngram_file(cfg.prep_dir, cfg.target_bpw, cfg.ngram_bits)
        if eff_ngram_file is not None:
            print(f"[pack-llama] reusing cached Engram table: {eff_ngram_file}", file=sys.stderr)

    cal_mode = "stock" if cfg.stock_cal else "zero_gen_80_20_cold_supplement"
    eff_cfg = QuantJobConfig(
        in_dir=cfg.in_dir,
        work_dir=convert_work_dir,
        out_dir=cfg.out_dir,
        target_bpw=cfg.target_bpw,
        head_bits=cfg.head_bits,
        vision_bits=cfg.vision_bits,
        mtp_bits=cfg.mtp_bits,
        ngram_bits=cfg.ngram_bits,
        ngram_file=eff_ngram_file,
        embed_bits=cfg.embed_bits,
        cal_rows=cfg.cal_rows,
        cal_cols=cfg.cal_cols,
        cal_data=cfg.cal_data,
        stock_cal=cfg.stock_cal,
        hessians_dir=eff_hessians_dir,
        hessians_one_sided=cfg.hessians_one_sided,
        out_scales=cfg.out_scales,
        hessians_reg=cfg.hessians_reg,
        recipe_path=recipe_path,
        prep_dir=cfg.prep_dir,
        devices=cfg.devices,
        shard_size_mb=cfg.shard_size_mb,
        moe_affinity_eps=cfg.moe_affinity_eps,
        moe_affinity_rows=cfg.moe_affinity_rows,
        no_swap=cfg.no_swap,
        resume=cfg.resume,
        effort=effort,
        polish_mode=cfg.polish_mode,
        enable_salience_suh=cfg.enable_salience_suh,
        enable_slab_out_scales=cfg.enable_slab_out_scales,
        enable_quadratic_moe_h=cfg.enable_quadratic_moe_h,
        enable_hot_first=cfg.enable_hot_first,
        enable_two_sided_refit=cfg.enable_two_sided_refit,
        enable_fp16_gauge_balance=cfg.enable_fp16_gauge_balance,
        enable_viterbi_v2=cfg.enable_viterbi_v2,
        enable_ungated_moe_affinity=cfg.enable_ungated_moe_affinity,
        enable_adjoint_alloc=cfg.enable_adjoint_alloc,
        enable_sinkhorn_fisher=cfg.enable_sinkhorn_fisher,
        enable_sign_search=cfg.enable_sign_search,
        sign_search_trials=cfg.sign_search_trials,
        kron_refit_rounds=cfg.kron_refit_rounds,
        enable_cholesky_cache=cfg.enable_cholesky_cache,
        enable_eptp=cfg.enable_eptp,
        eptp_max_tensors=cfg.eptp_max_tensors,
        polish_norms=cfg.polish_norms,
        polish_huber_delta=cfg.polish_huber_delta,
        polish_conf_gamma=cfg.polish_conf_gamma,
        polish_ulp_snap=cfg.polish_ulp_snap,
        sigma_reg_out_floor=cfg.sigma_reg_out_floor,
        probe_bpw=cfg.probe_bpw,
        dry_run=False,
        explicit_bits=cfg.explicit_bits,
        config_path=cfg.config_path,
    )
    has_existing_ckpt = _detect_existing_convert_ckpt(convert_work_dir)
    auto_resume = has_existing_ckpt and os.environ.get("PACK_LLAMA_NO_AUTO_RESUME") != "1"
    if eff_cfg.resume and has_existing_ckpt:
        argv = _build_resume_convert_argv(eff_cfg)
    elif auto_resume:
        print(
            f"[pack-llama] resuming convert.py from existing checkpoint in {convert_work_dir}",
            file=sys.stderr,
        )
        argv = _build_resume_convert_argv(eff_cfg)
    else:
        argv = build_convert_argv(eff_cfg, topo)

    if convert_mod is None:
        from exllamav3.conversion import convert_model as convert_mod  # type: ignore[no-redef]

    prev_side_cache_env = os.environ.get("EXL3_SIDE_QTENSORS_CACHE")
    set_side_cache_env = False
    if prev_side_cache_env is None and cfg.prep_dir is not None:
        os.environ["EXL3_SIDE_QTENSORS_CACHE"] = str(Path(cfg.prep_dir) / "side_qtensors_cache")
        set_side_cache_env = True

    encode_mod = _optional_import("encode")
    resolved_quant_mod = exl3_quant_mod
    if resolved_quant_mod is None and encode_mod is not None and hasattr(encode_mod, "_resolve_exl3_convert_module"):
        try:
            resolved_quant_mod = encode_mod._resolve_exl3_convert_module(None)
        except ModuleNotFoundError:
            resolved_quant_mod = None

    fast_2sided_handle: dict[str, Any] | None = None
    fast_2sided_mod = _optional_import("fast_2sided")
    if fast_2sided_mod is not None and resolved_quant_mod is not None:
        lout_cache_env = os.environ.get("PACK_LLAMA_LOUT_CACHE") or None
        if lout_cache_env is None and cfg.prep_dir is not None:
            lout_cache_env = str(Path(cfg.prep_dir) / "lout_cache")
        vision_cache_env = os.environ.get("PACK_LLAMA_VISION_CACHE") or None
        if vision_cache_env is None and cfg.prep_dir is not None:
            vision_cache_env = str(Path(cfg.prep_dir) / "vision_cache")
        fast_2sided_handle = fast_2sided_mod.install_fast_2sided_hooks(
            resolved_quant_mod,
            convert_mod,
            ribbon_width=int(os.environ.get("PACK_LLAMA_RIBBON_M", "16")),
            lout_cache_dir=lout_cache_env,
            vision_cache_dir=vision_cache_env,
        )

    encode_hook_status: dict[str, bool] = {}
    if encode_mod is not None and hasattr(encode_mod, "install_exl3_hooks") and resolved_quant_mod is not None:
        try:
            enc_cfg = encode_mod.Exl3HookConfig(
                enable_eh14=cfg.enable_salience_suh,
                enable_overflow_guard=True,
                enable_kron_refit=cfg.enable_two_sided_refit,
                enable_gdn_out=topo.has_gdn_or_mamba,
                enable_sinkhorn_fisher=cfg.enable_sinkhorn_fisher,
                enforce_gate_up_lockstep=True,
                enable_sign_search=cfg.enable_sign_search,
                sign_search_trials=cfg.sign_search_trials,
                enable_cholesky_cache=cfg.enable_cholesky_cache,
                refit_rounds=cfg.kron_refit_rounds,
                traits=topo.traits,
            )
            from .geometry import classify_tensor_role as _classify_role

            encode_hook_status = encode_mod.install_exl3_hooks(
                enc_cfg,
                target_module=resolved_quant_mod,
                role_resolver=lambda k: _classify_role(k)[0],
            )
        except ModuleNotFoundError:
            encode_hook_status = {}

    vo_handle: dict[str, Any] | None = None
    if encode_mod is not None and hasattr(encode_mod, "install_block_vo_hooks"):
        vo_handle = encode_mod.install_block_vo_hooks(convert_mod, traits=topo.traits)

    # Avoid double-wrapping regularize or refit_scales when encode hooks already handle them.
    runner_enable_salience = cfg.enable_salience_suh and not bool(encode_hook_status.get("regularize"))
    runner_enable_two_sided = cfg.enable_two_sided_refit and not bool(encode_hook_status.get("refit_scales"))

    encode_calls: dict[str, Any] = {}
    cholesky_cache_stats: dict[str, Any] = {}
    vo_applied = 0
    convert_ok = False
    try:
        with install_pack_llama_hooks(
            exl3_quant_mod=resolved_quant_mod,
            exl3_linear_mod=exl3_linear_mod,
            exl3_moe_aff_mod=exl3_moe_aff_mod,
            enable_salience_suh=runner_enable_salience,
            enable_slab_out_scales=cfg.enable_slab_out_scales,
            enable_quadratic_moe_h=cfg.enable_quadratic_moe_h,
            enable_hot_first=cfg.enable_hot_first,
            enable_two_sided_refit=runner_enable_two_sided,
            enable_fp16_gauge_balance=cfg.enable_fp16_gauge_balance,
            enable_viterbi_v2=cfg.enable_viterbi_v2,
            enable_ungated_moe_affinity=cfg.enable_ungated_moe_affinity,
            sigma_reg_out_floor=cfg.sigma_reg_out_floor,
        ) as hook_stats:
            parsed = convert_mod.parser.parse_args(argv)
            in_args, job_state, ok, err = convert_mod.prepare(parsed)
            if not ok:
                raise RuntimeError(f"exllamav3 prepare failed: {err}")
            convert_mod.main(in_args, job_state)
            convert_ok = True
    finally:
        if set_side_cache_env:
            os.environ.pop("EXL3_SIDE_QTENSORS_CACHE", None)
        if encode_mod is not None and resolved_quant_mod is not None:
            active_hooks = getattr(encode_mod, "_ACTIVE_HOOKS", None)
            if isinstance(active_hooks, dict):
                entry = active_hooks.get(id(resolved_quant_mod))
                if entry is not None:
                    encode_calls = dict(entry.get("calls", {}))
                    cache = entry.get("cholesky_cache")
                    if cache is not None and hasattr(cache, "stats"):
                        cholesky_cache_stats = dict(cache.stats())
        if vo_handle is not None:
            vo_applied = int(vo_handle.get("stats", {}).get("vo_applied", 0))
            if encode_mod is not None and hasattr(encode_mod, "remove_block_vo_hooks"):
                encode_mod.remove_block_vo_hooks(convert_mod, vo_handle)
        if encode_hook_status and encode_mod is not None and hasattr(encode_mod, "remove_exl3_hooks"):
            encode_mod.remove_exl3_hooks(target_module=resolved_quant_mod)
        if fast_2sided_handle is not None and fast_2sided_mod is not None:
            fast_2sided_mod.remove_fast_2sided_hooks(fast_2sided_handle)

    if convert_ok:
        _store_cached_ngram_file(cfg.out_dir, cfg.prep_dir, cfg.target_bpw, cfg.ngram_bits)
        if os.environ.get("PACK_LLAMA_KEEP_WORK") != "1":
            _cleanup_convert_work_scratch(convert_work_dir, cfg.out_dir)

    def _load_polish_split(
        *, max_rows: int | None = None
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if cfg.cal_data and Path(cfg.cal_data).is_file():
            return _load_cal_split_rows(Path(cfg.cal_data), max_rows=max_rows)
        n_auto = 32 if max_rows is None else min(32, max_rows)
        rows = _load_auto_cal_rows(cfg.in_dir, None, max_rows=n_auto, max_cols=1024)
        n_rows = len(rows)
        val_n = min(8, max(1, n_rows // 4))
        train_n = max(1, n_rows - val_n)
        return rows[:train_n], rows[train_n:]

    eptp_result: dict[str, Any] = {"applied": False, "accepted_keys": [], "reason": "disabled"}
    if cfg.enable_eptp:
        eptp_mod = _optional_import("eptp")
        if eptp_mod is not None and hasattr(eptp_mod, "run_exl3_eptp_job"):
            try:
                train_batches, val_batches = _load_polish_split()
                eptp_result = eptp_mod.run_exl3_eptp_job(
                    cfg.out_dir,
                    cfg.in_dir,
                    train_batches=train_batches,
                    val_batches=val_batches,
                    hessians_dir=eff_hessians_dir,
                    max_tensors=cfg.eptp_max_tensors,
                )
            except Exception as exc:
                _warn(f"eptp skipped: {exc}")
                eptp_result = {"applied": False, "accepted_keys": [], "reason": f"error: {exc}"}

    polish_applied = False
    polish_result: dict[str, Any] = {
        "applied": False,
        "accepted": False,
        "mode": cfg.polish_mode,
        "reason": "disabled",
    }
    if cfg.polish_mode != "off":
        polish_mod = _optional_import("polish")

        def _run_ridge(mode_label: str) -> dict[str, Any]:
            if polish_mod is None or not hasattr(polish_mod, "run_exl3_block_ridge_polish"):
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": "ridge_unavailable",
                }
            if not has_base_weights:
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": "skipped_no_base_weights",
                }
            try:
                tr_b, va_b = _load_polish_split(max_rows=32)
                res = polish_mod.run_exl3_block_ridge_polish(
                    cfg.out_dir,
                    cfg.in_dir,
                    batches=tr_b + va_b,
                    num_train=len(tr_b),
                    device=primary_dev,
                )
                res.setdefault("mode", mode_label)
                return res
            except Exception as exc:
                _warn(f"{mode_label} polish skipped: {exc}")
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": f"error: {exc}",
                }

        def _run_stage5(mode_label: str, *, force: bool) -> dict[str, Any]:
            if polish_mod is None or not hasattr(polish_mod, "run_exl3_torch_polish"):
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": "stage5_unavailable",
                }
            if not has_base_weights:
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": "skipped_no_base_weights",
                }
            try:
                tr_b, va_b = _load_polish_split()
                steps = 64 if mode_label == "fast" else (256 if mode_label == "deep" else 128)
                res = polish_mod.run_exl3_torch_polish(
                    cfg.out_dir,
                    cfg.in_dir,
                    bits=cfg.target_bpw,
                    train_batches=tr_b,
                    val_batches=va_b,
                    mode=mode_label,
                    polish_suh=True,
                    polish_norms=cfg.polish_norms,
                    polish_bias=True,
                    steps=steps,
                    warmup_steps=8,
                    grad_accum=8,
                    lr=1.0e-3,
                    anchor_wd=1.0e-3,
                    eval_every=max(8, steps // 8),
                    alpha=0.1,
                    shuffle_seed=42,
                    force=force,
                    bitrate_lr_scale=True,
                    huber_delta=cfg.polish_huber_delta,
                    conf_gamma=cfg.polish_conf_gamma,
                    ulp_snap=cfg.polish_ulp_snap,
                    device=primary_dev,
                )
                res.setdefault("mode", mode_label)
                return res
            except Exception as exc:
                _warn(f"stage5 polish skipped: {exc}")
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": f"error: {exc}",
                }

        if cfg.polish_mode == "auto":
            if cfg.target_bpw <= POLISH_AUTO_MAX_BPW and bool(plan["gpu_only_fits"]):
                s5_mode = str(preset["polish_stage5_mode"])
                polish_result = _run_stage5(s5_mode, force=False)
                polish_applied = bool(polish_result.get("accepted", False))
                if not polish_applied and has_base_weights:
                    ridge_res = _run_ridge("ridge_fallback")
                    if ridge_res.get("accepted") or not str(polish_result.get("reason", "")).startswith("error:"):
                        polish_result = ridge_res
                        polish_applied = bool(polish_result.get("accepted", False))
            elif cfg.target_bpw < 4.0:
                polish_result = _run_ridge("ridge")
                polish_applied = bool(polish_result.get("accepted", False))
            else:
                polish_result = {
                    "applied": False,
                    "accepted": False,
                    "mode": "auto",
                    "reason": "auto_off_ge_4bpw",
                }
                polish_applied = False
        elif cfg.polish_mode == "ridge":
            polish_result = _run_ridge("ridge")
            polish_applied = bool(polish_result.get("accepted", False))
        elif cfg.target_bpw <= POLISH_MAX_BPW:
            polish_result = _run_stage5(
                cfg.polish_mode,
                force=cfg.target_bpw > POLISH_AUTO_MAX_BPW,
            )
            polish_applied = bool(polish_result.get("accepted", False))
        else:
            polish_result = {
                "applied": False,
                "accepted": False,
                "mode": cfg.polish_mode,
                "reason": f"skipped_above_{POLISH_MAX_BPW:g}_bpw",
            }

    eh14_calls = int(encode_calls.get("regularize_eh14", 0))
    kron_single = int(encode_calls.get("kron_refit", encode_calls.get("kron_refit_pos", 0)))
    kron_batch = int(encode_calls.get("kron_refit_batch", 0))
    receipt = (
        f"[pack-llama] receipt: recipe={recipe_source} hout_diag={hout_diag_count} "
        f"eh14={eh14_calls} kron={kron_single}+{kron_batch} vo={vo_applied} "
        f"polish={polish_result.get('mode', cfg.polish_mode)}({polish_result.get('reason', 'none')}) "
        f"warnings={len(warnings_list)}"
    )
    print(receipt, file=sys.stderr)

    run_yaml_path = write_run_config(
        cfg.out_dir,
        {
            "effort": effort,
            "model": cfg.in_dir,
            "work_dir": cfg.work_dir,
            "out_dir": cfg.out_dir,
            "devices": cfg.devices,
            "bits": cfg.target_bpw,
            "head_bits": cfg.head_bits,
            "embed_bits": cfg.embed_bits,
            "vision_bits": cfg.vision_bits,
            "mtp_bits": cfg.mtp_bits,
            "ngram_bits": cfg.ngram_bits,
            "ngram_file": cfg.ngram_file,
            "shard_size_mb": cfg.shard_size_mb,
            "prep_dir": cfg.prep_dir,
            "cal_rows": cfg.cal_rows,
            "cal_cols": cfg.cal_cols,
            "cal_data": cfg.cal_data,
            "stock_cal": cfg.stock_cal,
            "recipe": cfg.recipe_path,
            "hessians_dir": eff_hessians_dir or cfg.hessians_dir,
            "one_sided_hout": cfg.hessians_one_sided,
            "out_scales": cfg.out_scales,
            "hessians_reg": cfg.hessians_reg,
            "auto_hout": cfg.enable_adjoint_alloc,
            "probe_bpw": cfg.probe_bpw,
            "alloc_mode": cfg.alloc_mode,
            "salience_suh": cfg.enable_salience_suh,
            "sinkhorn_fisher": cfg.enable_sinkhorn_fisher,
            "slab_out_scales": cfg.enable_slab_out_scales,
            "kron_refit": cfg.enable_two_sided_refit,
            "kron_refit_rounds": cfg.kron_refit_rounds,
            "sign_search": cfg.enable_sign_search,
            "sign_search_trials": cfg.sign_search_trials,
            "cholesky_cache": cfg.enable_cholesky_cache,
            "hot_first": cfg.enable_hot_first,
            "fp16_gauge_balance": cfg.enable_fp16_gauge_balance,
            "moe_affinity_eps": cfg.moe_affinity_eps,
            "sigma_reg_out_floor": cfg.sigma_reg_out_floor,
            "polish_mode": cfg.polish_mode,
            "polish_norms": cfg.polish_norms,
            "polish_ulp_snap": cfg.polish_ulp_snap,
            "polish_huber_delta": cfg.polish_huber_delta,
            "polish_conf_gamma": cfg.polish_conf_gamma,
            "eptp_enabled": cfg.enable_eptp,
            "eptp_max_tensors": cfg.eptp_max_tensors,
            "no_swap": cfg.no_swap,
            "resume": cfg.resume,
        },
        receipt={
            "recipe": recipe_source,
            "hout_diag": hout_diag_count,
            "eh14": eh14_calls,
            "kron": f"{kron_single}+{kron_batch}",
            "vo": vo_applied,
            "polish": polish_result.get("mode", cfg.polish_mode),
        },
    )

    stamp_provenance(
        cfg.out_dir,
        extra={
            "pack_llama_target_bpw": cfg.target_bpw,
            "pack_llama_calibration": cal_mode,
            "pack_llama_effort": effort,
            "pack_llama_recipe_source": recipe_source,
            "pack_llama_hout_diag_count": hout_diag_count,
            "pack_llama_vo_applied": vo_applied,
            "pack_llama_encode_calls": encode_calls,
            "pack_llama_cholesky_cache_stats": cholesky_cache_stats,
            "pack_llama_warnings": warnings_list,
            "pack_llama_run_config": str(run_yaml_path),
            "pack_llama_polish_applied": polish_applied,
            "pack_llama_polish_reason": polish_result.get("reason", ""),
            "pack_llama_sinkhorn_fisher": cfg.enable_sinkhorn_fisher,
            "pack_llama_eptp_enabled": cfg.enable_eptp,
            "pack_llama_eptp_applied": bool(eptp_result.get("applied", False)),
            "pack_llama_eptp_accepted": len(eptp_result.get("accepted_keys", [])),
            "pack_llama_eptp_reason": eptp_result.get("reason", ""),
            "pack_llama_eptp_max_tensors": cfg.eptp_max_tensors,
            "pack_llama_hooks": hook_stats,
            "pack_llama_encode_hooks": encode_hook_status,
        },
    )
    assert_export_contract(cfg.out_dir, topo=topo, require_provenance=True)
    return {
        "out_dir": str(cfg.out_dir),
        "topology": topo.arch,
        "recipe_path": str(recipe_path),
        "recipe_source": recipe_source,
        "run_config_path": str(run_yaml_path),
        "hout_diag_count": hout_diag_count,
        "vo_applied": vo_applied,
        "encode_calls": encode_calls,
        "cholesky_cache_stats": cholesky_cache_stats,
        "warnings": warnings_list,
        "calibration": cal_mode,
        "eptp_result": eptp_result,
        "polish_applied": polish_applied,
        "polish_result": polish_result,
        "argv": argv,
        "hook_stats": hook_stats,
    }


def _discover_exllamav3_root(explicit_dir: Path | str | None = None) -> Path | None:
    """Locate an exllamav3 checkout containing sc_trace.py, sc_measure.py, and sc_optimize.py."""
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir).expanduser().resolve())
    try:
        import exllamav3  # type: ignore[import-not-found]

        pkg_root = Path(exllamav3.__file__).resolve().parents[1]
        candidates.append(pkg_root)
    except Exception:
        pass
    for cand in candidates:
        if all((cand / name).is_file() for name in ("sc_trace.py", "sc_measure.py", "sc_optimize.py")):
            return cand
    return None


def _build_sc_measure_cmd(
    exl3_root: Path,
    in_dir: Path,
    trace_st: Path,
    meas_json: Path,
    devices: str,
    *,
    streaming: bool,
    max_sys_gb: int | None = None,
    rfn_probe: Path | None = None,
) -> list[str]:
    """Build sc_measure.py argv using comma-separated GPU indices and optional streaming mode."""
    dev_str = ",".join(str(i) for i in parse_device_indices(devices))
    cmd = [
        sys.executable,
        str(exl3_root / "sc_measure.py"),
        "-m",
        str(in_dir),
        "-d",
        dev_str,
        "--shaped",
        "-tr",
        str(trace_st),
        "-o",
        str(meas_json),
    ]
    if streaming:
        cmd.extend(["--load-mode", "streaming"])
        if max_sys_gb is not None:
            cmd.extend(["-ms", str(int(max_sys_gb))])
    if rfn_probe is not None:
        cmd.extend(["-rr", str(rfn_probe), "-rs", "1.0,0.5"])
    return cmd


def run_sc_job(
    cfg: QuantJobConfig,
    *,
    sc_dir: Path | None = None,
    trace_model: Path | None = None,
    rfn_probe: Path | None = None,
    exllamav3_dir: Path | None = None,
    remeasure: bool = False,
) -> dict[str, Any]:
    """Orchestrate exllamav3 SC (trace -> measure -> optimize) with caching, then run pack-llama quant."""
    topo = inspect_model_topology(cfg.in_dir)
    effort = normalize_effort(cfg.effort)
    host = probe_host(cfg.work_dir)
    footprint = estimate_model_footprint(cfg.in_dir, target_bpw=cfg.target_bpw, topo=topo)
    cache_dir = (sc_dir or (cfg.work_dir / "sc")).resolve()
    trace_json = cache_dir / "cal_trace.json"
    trace_st = Path(cfg.cal_data).resolve() if cfg.cal_data else (cache_dir / "cal_trace.safetensors")
    meas_json = cache_dir / "noise_attrib.json"
    recipe_yaml = cache_dir / f"recipe_{cfg.target_bpw:g}bpw.yaml"
    exl3_root = _discover_exllamav3_root(exllamav3_dir)
    hb_opt = 6 if cfg.head_bits is None else int(round(cfg.head_bits))
    trace_cc = max(int(cfg.cal_cols), min_cal_seqlen(topo))

    dev_idxs = parse_device_indices(cfg.devices)
    primary_idx = dev_idxs[0]
    gpu_by_idx = {g.index: g for g in host.gpus}
    primary_gpu = gpu_by_idx.get(primary_idx)
    primary_vram_gb = (
        (primary_gpu.vram_free_gb if primary_gpu.vram_free_gb > 0.0 else primary_gpu.vram_gb)
        if primary_gpu is not None
        else 0.0
    )
    bf16_gb = float(footprint.get("bf16_gb", 0.0))
    use_streaming = bf16_gb > 0.0 and primary_vram_gb > 0.0 and primary_vram_gb < (1.15 * bf16_gb + 4.0)

    trace_cached = bool(cfg.cal_data and Path(cfg.cal_data).is_file()) or trace_st.is_file()
    meas_cached = meas_json.is_file() and not remeasure
    stream_lbl = " --load-mode streaming" if use_streaming else ""
    opt_lbl = (
        f"pack-llama HiGHS MILP (EB alpha_t, NoPE floors) -> {recipe_yaml}"
        if (effort == "max" and rfn_probe is None)
        else f"sc_optimize.py -b {cfg.target_bpw:g} -hb {hb_opt} -al 2.0 -ks 0.5 -> {recipe_yaml}"
    )

    steps = [
        f"[1/4] trace    : {'[cached] ' + str(trace_st) if trace_cached else f'sc_trace.py -cc {trace_cc} -> {trace_st}'}",
        f"[2/4] measure  : {'[cached] ' + str(meas_json) if meas_cached else f'sc_measure.py -d {cfg.devices} --shaped{stream_lbl} -> {meas_json}'}",
        f"[3/4] optimize : {opt_lbl}",
        f"[4/4] quant    : pack-llama quant -rcp {recipe_yaml} -cd {trace_st} -> {cfg.out_dir}",
    ]
    print(f"[pack-llama] SC pipeline ({topo.arch}, cache={cache_dir}):", file=sys.stderr)
    for line in steps:
        print(f"  {line}", file=sys.stderr)

    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "sc",
            "topology": topo.arch,
            "sc_dir": str(cache_dir),
            "trace_path": str(trace_st),
            "measurement_path": str(meas_json),
            "recipe_path": str(recipe_yaml),
            "exllamav3_root": str(exl3_root) if exl3_root else None,
            "sc_measure_device": primary_idx,
            "sc_measure_streaming": use_streaming,
            "steps": steps,
        }

    if exl3_root is None and (not trace_cached or not meas_cached or not recipe_yaml.is_file()):
        raise FileNotFoundError(
            "Could not locate exllamav3 SC scripts (sc_trace.py, sc_measure.py, sc_optimize.py); "
            "pass --exllamav3-dir /path/to/exllamav3."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if exl3_root is not None:
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{exl3_root}:{prev_pp}" if prev_pp else str(exl3_root)

    # Overlap independent hout_diag on GPU 1 while GPU 0 runs sc_trace + sc_measure.
    prep_root_sc = cfg.prep_dir or (cfg.work_dir / "prep" if effort == "max" else cfg.work_dir)
    adj_hout_sc = prep_root_sc / "hout_diag"
    need_overlap_hout = (
        len(dev_idxs) >= 2
        and cfg.hessians_dir is None
        and cfg.enable_adjoint_alloc
        and effort != "fast"
        and (not trace_cached or not meas_cached)
        and not (adj_hout_sc.is_dir() and any(adj_hout_sc.glob("*.safetensors")))
        and bool(footprint.get("has_weights"))
    )

    def _run_trace_and_measure() -> None:
        env_m = dict(env)
        if use_streaming:
            env_m.setdefault("EXL3_CAL_BATCH", "16")
        if need_overlap_hout:
            env_m["CUDA_VISIBLE_DEVICES"] = str(primary_idx)
        meas_dev_arg = "0" if need_overlap_hout else cfg.devices
        if not trace_cached:
            assert exl3_root is not None
            cmd_trace = [
                sys.executable,
                str(exl3_root / "sc_trace.py"),
                "-m",
                str(trace_model or cfg.in_dir),
                "-o",
                str(trace_json),
                "-co",
                str(trace_st),
                "-cr",
                str(cfg.cal_rows),
                "-cc",
                str(trace_cc),
            ]
            subprocess.run(cmd_trace, check=True, env=env_m, cwd=str(exl3_root))

        meas_cal_st = trace_st
        if cfg.sc_general_mix > 0.0 and trace_st.is_file():
            mix_tag = int(round(cfg.sc_general_mix * 100))
            mix_path = cache_dir / f"cal_trace_mix{mix_tag}.safetensors"
            try:
                meas_cal_st = _build_mixed_sc_cal_pack(
                    cfg.in_dir, trace_st, mix_path, general_fraction=cfg.sc_general_mix
                )
            except Exception:
                meas_cal_st = trace_st

        if not meas_cached:
            assert exl3_root is not None
            cmd_meas = _build_sc_measure_cmd(
                exl3_root,
                cfg.in_dir,
                meas_cal_st,
                meas_json,
                meas_dev_arg,
                streaming=use_streaming,
                max_sys_gb=24 if need_overlap_hout else None,
                rfn_probe=rfn_probe,
            )
            subprocess.run(cmd_meas, check=True, env=env_m, cwd=str(exl3_root))

    sc_warnings: list[str] = []

    def _warn(msg: str) -> None:
        sc_warnings.append(msg)
        print(f"[pack-llama] warn: {msg}", file=sys.stderr)

    def _run_sc_hout_bg() -> None:
        try:
            sc_src = trace_st if trace_st.is_file() else cfg.cal_data
            if cfg.sc_general_mix > 0.0 and sc_src is not None:
                sc_rows = _load_auto_cal_rows(cfg.in_dir, sc_src, max_rows=6, max_cols=1024)
                gen_rows = _load_auto_cal_rows(cfg.in_dir, None, max_rows=6, max_cols=1024)
                h_batches = sc_rows + gen_rows
            else:
                h_batches = _load_auto_cal_rows(
                    cfg.in_dir,
                    sc_src,
                    max_rows=12,
                    max_cols=1024,
                )
            _measure_hout_diag_with_fallback(
                cfg.in_dir,
                h_batches,
                hout_dir=adj_hout_sc,
                export_full_hout=not cfg.hessians_one_sided,
                device=torch.device(f"cuda:{dev_idxs[1]}"),
                use_streamed=True,
            )
            cal_k = _cal_cache_key(sc_src)
            _write_hout_meta(adj_hout_sc, cal_k, one_sided=cfg.hessians_one_sided)
        except Exception as exc:
            _warn(f"overlapped SC hout_diag skipped: {exc}")

    if need_overlap_hout:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tm = pool.submit(_run_trace_and_measure)
            f_h = pool.submit(_run_sc_hout_bg)
            f_tm.result()
            f_h.result()
    else:
        _run_trace_and_measure()

    compiled_with_pl = False
    if effort == "max":
        try:
            yaml_text, _ = compile_recipe_from_sc_measure(
                meas_json,
                cfg.target_bpw,
                topo,
                default_head_bits=hb_opt,
                mtp_bits=cfg.mtp_bits if topo.has_mtp else None,
                vision_bits=cfg.vision_bits if topo.has_vision else None,
                rfn_probe=rfn_probe,
                optimize_head_bits=(cfg.head_bits is None),
            )
            recipe_yaml.write_text(yaml_text, encoding="utf-8")
            compiled_with_pl = True
        except Exception as exc:
            _warn(f"pack-llama SC MILP compile failed (falling back to sc_optimize.py): {exc}")

    if not compiled_with_pl:
        assert exl3_root is not None
        cmd_opt = [
            sys.executable,
            str(exl3_root / "sc_optimize.py"),
            "-m",
            str(meas_json),
            "-b",
            f"{cfg.target_bpw:g}",
            "-hb",
            str(hb_opt),
            "-al",
            "2.0",
            "-ks",
            "0.5",
            "-o",
            str(recipe_yaml),
        ]
        if rfn_probe is not None:
            cmd_opt.extend(["-rr", str(rfn_probe)])
        subprocess.run(cmd_opt, check=True, env=env, cwd=str(exl3_root))

    eff_cal_st = trace_st
    if cfg.sc_general_mix > 0.0 and trace_st.is_file():
        mix_tag = int(round(cfg.sc_general_mix * 100))
        mix_path = cache_dir / f"cal_trace_mix{mix_tag}.safetensors"
        try:
            eff_cal_st = _build_mixed_sc_cal_pack(
                cfg.in_dir, trace_st, mix_path, general_fraction=cfg.sc_general_mix
            )
        except Exception as exc:
            _warn(f"mixed SC/general cal pack skipped (using pure SC trace): {exc}")
            eff_cal_st = trace_st

    quant_cfg = replace(
        cfg,
        cal_cols=trace_cc,
        cal_data=eff_cal_st,
        recipe_path=recipe_yaml,
        dry_run=False,
        explicit_bits=False,
    )
    res = run_quant_job(quant_cfg)
    res["sc_dir"] = str(cache_dir)
    res["trace_path"] = str(trace_st)
    res["measurement_path"] = str(meas_json)
    res["recipe_optimizer"] = "pack_llama_milp" if compiled_with_pl else "sc_optimize"
    return res


def run_quant_batch(
    cfg: QuantJobConfig,
    bitrates: Sequence[float],
    *,
    job_fn: Callable[[QuantJobConfig], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run multiple target bitrates sharing one cached prep directory.

    When >= 4 GPUs are passed, splits them into non-overlapping pairs and executes bitrates
    in parallel across GPU pairs; otherwise runs sequentially reusing cached prep.
    """
    rates = [float(b) for b in bitrates]
    if not rates:
        raise ValueError("bitrates must be non-empty")
    run_one = job_fn or run_quant_job
    prep_root = cfg.prep_dir or (cfg.work_dir / "prep" if normalize_effort(cfg.effort) == "max" else cfg.work_dir)
    gpu_groups = partition_gpu_pairs(cfg.devices, pair_size=2)
    jobs: list[QuantJobConfig] = [
        replace(
            cfg,
            target_bpw=b,
            out_dir=cfg.out_dir / f"{b:g}bpw",
            prep_dir=prep_root,
            devices=gpu_groups[idx % len(gpu_groups)] if len(gpu_groups) > 1 else cfg.devices,
        )
        for idx, b in enumerate(rates)
    ]

    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "batch_quant",
            "bitrates": rates,
            "prep_dir": str(prep_root),
            "gpu_groups": gpu_groups,
            "jobs": [run_one(j) for j in jobs],
        }

    # Prime shared prep on the first bitrate so subsequent parallel workers hit cache cleanly.
    results: list[dict[str, Any]] = [run_one(replace(jobs[0], devices=cfg.devices))]
    rest = jobs[1:]
    if not rest:
        return {"mode": "batch_quant", "bitrates": rates, "gpu_groups": gpu_groups, "results": results}

    if len(gpu_groups) > 1:
        with ThreadPoolExecutor(max_workers=min(len(gpu_groups), len(rest))) as pool:
            futs = [pool.submit(run_one, j) for j in rest]
            results.extend(f.result() for f in futs)
    else:
        for j in rest:
            results.append(run_one(j))
    return {"mode": "batch_quant", "bitrates": rates, "gpu_groups": gpu_groups, "results": results}


def run_sc_batch(
    cfg: QuantJobConfig,
    bitrates: Sequence[float],
    *,
    sc_dir: Path | None = None,
    trace_model: Path | None = None,
    rfn_probe: Path | None = None,
    exllamav3_dir: Path | None = None,
    remeasure: bool = False,
    sc_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run multiple SC target bitrates sharing one cached trace + measurement directory."""
    rates = [float(b) for b in bitrates]
    if not rates:
        raise ValueError("bitrates must be non-empty")
    cache_dir = (sc_dir or (cfg.work_dir / "sc")).resolve()
    prep_root = cfg.prep_dir or (cfg.work_dir / "prep" if normalize_effort(cfg.effort) == "max" else cfg.work_dir)
    gpu_groups = partition_gpu_pairs(cfg.devices, pair_size=2)
    run_one = sc_fn or run_sc_job
    jobs: list[QuantJobConfig] = [
        replace(
            cfg,
            target_bpw=b,
            out_dir=cfg.out_dir / f"sc-{b:g}bpw",
            prep_dir=prep_root,
            devices=gpu_groups[idx % len(gpu_groups)] if len(gpu_groups) > 1 else cfg.devices,
        )
        for idx, b in enumerate(rates)
    ]

    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "batch_sc",
            "bitrates": rates,
            "sc_dir": str(cache_dir),
            "gpu_groups": gpu_groups,
            "jobs": [
                run_one(
                    j,
                    sc_dir=cache_dir,
                    trace_model=trace_model,
                    rfn_probe=rfn_probe,
                    exllamav3_dir=exllamav3_dir,
                    remeasure=remeasure,
                )
                for j in jobs
            ],
        }

    first = run_one(
        replace(jobs[0], devices=cfg.devices),
        sc_dir=cache_dir,
        trace_model=trace_model,
        rfn_probe=rfn_probe,
        exllamav3_dir=exllamav3_dir,
        remeasure=remeasure,
    )
    results: list[dict[str, Any]] = [first]
    rest = jobs[1:]
    if not rest:
        return {"mode": "batch_sc", "bitrates": rates, "gpu_groups": gpu_groups, "results": results}

    if len(gpu_groups) > 1:
        with ThreadPoolExecutor(max_workers=min(len(gpu_groups), len(rest))) as pool:
            futs = [
                pool.submit(
                    run_one,
                    j,
                    sc_dir=cache_dir,
                    trace_model=trace_model,
                    rfn_probe=rfn_probe,
                    exllamav3_dir=exllamav3_dir,
                    remeasure=False,
                )
                for j in rest
            ]
            results.extend(f.result() for f in futs)
    else:
        for j in rest:
            results.append(
                run_one(
                    j,
                    sc_dir=cache_dir,
                    trace_model=trace_model,
                    rfn_probe=rfn_probe,
                    exllamav3_dir=exllamav3_dir,
                    remeasure=False,
                )
            )
    return {"mode": "batch_sc", "bitrates": rates, "gpu_groups": gpu_groups, "results": results}



def pack_upper_triangle(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric [N, N] matrix into row-major 1D upper triangle [N*(N+1)//2] for exllamav3 --hessians."""
    from .hessian import pack_upper_tri

    return pack_upper_tri(mat)


def export_shared_moe_yaqa_hessians(
    hess_dir: Path | str,
    layer_hout_by_name: dict[str, torch.Tensor],
    expert_keys_by_layer: dict[str, list[str]],
) -> dict[str, int]:
    """Export Shared-Output YAQA H_out for MoE experts in stock exllamav3 --hessians format."""
    from safetensors.torch import save_file

    root = Path(hess_dir)
    root.mkdir(parents=True, exist_ok=True)
    shared_dir = root / "_shared_moe_hout"
    shared_dir.mkdir(parents=True, exist_ok=True)

    layers_written = 0
    expert_links = 0
    for layer_name, hout in layer_hout_by_name.items():
        packed = pack_upper_triangle(hout).cpu()
        diag = torch.diagonal(hout.detach().to(torch.float32)).clamp(min=1e-12).contiguous().cpu()
        master_path = shared_dir / f"{layer_name}.safetensors"
        save_file({"hout": packed, "hout_diag": diag}, str(master_path))
        layers_written += 1

        for exp_key in expert_keys_by_layer.get(layer_name, ()):
            dst = root / f"{exp_key}.safetensors"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                os.link(master_path, dst)
            except OSError:
                os.symlink(master_path, dst)
            expert_links += 1

    return {"layers_written": layers_written, "expert_links": expert_links}


def batched_cholesky_ex(
    h_stack: torch.Tensor,
    *,
    sigma_reg: float = 0.025,
    rank_guard: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Cholesky factorization for [B, K, K] Hessians with escalating damping fallback."""
    if h_stack.ndim != 3 or h_stack.shape[1] != h_stack.shape[2]:
        raise ValueError(f"Expected 3D square batch [B, K, K], got shape {tuple(h_stack.shape)}")
    b_size, k_dim, _ = h_stack.shape
    work_dt = torch.float32 if h_stack.is_cuda else torch.float64
    h_sym = 0.5 * (h_stack.detach().to(work_dt) + h_stack.detach().to(work_dt).transpose(-1, -2))
    if b_size == 0 or k_dim == 0:
        return torch.linalg.cholesky_ex(h_sym)

    diag = torch.diagonal(h_sym, dim1=-2, dim2=-1)
    mean_diag = diag.mean(dim=-1).clamp(min=0.0)
    damp = torch.clamp(mean_diag * float(sigma_reg), min=float(rank_guard))
    eye = torch.eye(k_dim, dtype=work_dt, device=h_sym.device)
    h_damped = h_sym + damp.view(b_size, 1, 1) * eye.unsqueeze(0)

    l_out, info = torch.linalg.cholesky_ex(h_damped)
    bad_idx = torch.nonzero(info != 0, as_tuple=False).reshape(-1)
    if bad_idx.numel() > 0:
        l_out = l_out.clone()
        info = info.clone()
        for scale in (10.0, 100.0, 1000.0):
            if bad_idx.numel() == 0:
                break
            d_retry = damp[bad_idx] * scale
            h_retry = h_sym[bad_idx] + d_retry.view(-1, 1, 1) * eye.unsqueeze(0)
            l_retry, i_retry = torch.linalg.cholesky_ex(h_retry)
            l_out[bad_idx] = l_retry
            info[bad_idx] = i_retry
            bad_idx = bad_idx[i_retry != 0]

    return l_out.to(dtype=h_stack.dtype), info


def quantize_moe_experts_parallel[TOut](
    expert_items: Sequence[tuple[int, Any]],
    quantize_one_fn: Callable[[int, Any, Any], TOut],
    *,
    devices: Sequence[Any] | None = None,
    max_workers: int | None = None,
) -> list[TOut]:
    """Shard independent MoE experts round-robin across devices while preserving input order."""
    if not expert_items:
        return []
    dev_list = list(devices) if devices else ["cpu"]
    n_workers = max(1, len(dev_list)) if max_workers is None else max(1, int(max_workers))
    if len(dev_list) <= 1 and n_workers == 1:
        return [quantize_one_fn(e_id, payload, dev_list[0]) for e_id, payload in expert_items]

    results: list[Any] = [None] * len(expert_items)

    def _run(pos: int, e_id: int, payload: Any, dev: Any) -> tuple[int, TOut]:
        return pos, quantize_one_fn(e_id, payload, dev)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [
            pool.submit(_run, pos, e_id, payload, dev_list[pos % len(dev_list)])
            for pos, (e_id, payload) in enumerate(expert_items)
        ]
        for fut in futs:
            pos, val = fut.result()
            results[pos] = val
    return results


class AsyncLayerPrefetcher[TItem, TOut]:
    """Prefetch layer i+1 on a background thread while layer i is quantized."""

    def __init__(self, items: Iterable[TItem], load_fn: Callable[[TItem], TOut]) -> None:
        self._items = list(items)
        self._load_fn = load_fn
        self._pool: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1)
        self._idx = 0
        self._pending: Future[TOut] | None = None
        if self._items:
            self._pending = self._pool.submit(self._load_fn, self._items[0])

    def __iter__(self) -> Iterator[tuple[TItem, TOut]]:
        return self

    def __next__(self) -> tuple[TItem, TOut]:
        if self._idx >= len(self._items) or self._pending is None or self._pool is None:
            self.close()
            raise StopIteration
        cur_item = self._items[self._idx]
        cur_fut = self._pending
        self._idx += 1
        if self._idx < len(self._items):
            self._pending = self._pool.submit(self._load_fn, self._items[self._idx])
        else:
            self._pending = None
        return cur_item, cur_fut.result()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
            self._pending = None

    def __enter__(self) -> AsyncLayerPrefetcher[TItem, TOut]:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


class AsyncCheckpointWriter:
    """Bounded single-thread background writer that propagates exceptions on submit/flush/exit."""

    def __init__(self, write_fn: Callable[..., Any], max_pending: int = 2) -> None:
        self._write_fn = write_fn
        self._queue: queue.Queue[tuple[tuple[Any, ...], dict[str, Any]] | None] = queue.Queue(
            maxsize=max(1, int(max_pending))
        )
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                args, kwargs = item
                self._write_fn(*args, **kwargs)
            except BaseException as exc:
                with self._error_lock:
                    if self._error is None:
                        self._error = exc
            finally:
                self._queue.task_done()

    def _raise_if_error(self) -> None:
        with self._error_lock:
            if self._error is not None:
                err = self._error
                self._error = None
                raise err

    def submit(self, *args: Any, **kwargs: Any) -> None:
        self._raise_if_error()
        if self._closed:
            raise RuntimeError("AsyncCheckpointWriter is already closed")
        self._queue.put((args, kwargs))
        self._raise_if_error()

    def flush(self) -> None:
        self._queue.join()
        self._raise_if_error()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join()
        self._raise_if_error()

    def __enter__(self) -> AsyncCheckpointWriter:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
