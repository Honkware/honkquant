"""Tier 4 orchestrator: stock exllamav3 conversion hooks, model inspection, recipe compilation, and verification."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import queue
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .allocate import TensorGroupSens, solve_joint_milp
from .contract import (
    CODEBOOK_LOCK,
    METHOD_ID,
    assert_export_contract,
    inspect_model_topology,
    min_cal_seqlen,
    validate_export_contract,
)
from .pool import probe_host
from .specs import ArchTrait, DiagReport, ModelTopology
from .verify import evaluate_red_flags

PACK_LLAMA_METHOD_ID = "pack_llama_v2"
POLISH_MAX_BPW = 3.5
POLISH_AUTO_MAX_BPW = 3.0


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
    hessians_one_sided: bool = True
    recipe_path: Path | None = None
    devices: str = "0"
    shard_size_mb: int = 8192
    moe_affinity_eps: float = 0.01
    moe_affinity_rows: int = 262144
    no_swap: bool = False
    resume: bool = False
    effort: str = "standard"
    polish_mode: str = "auto"
    enable_salience_suh: bool = True
    enable_slab_out_scales: bool = True
    enable_quadratic_moe_h: bool = True
    enable_hot_first: bool = True
    enable_two_sided_refit: bool = True
    enable_fp16_gauge_balance: bool = True
    enable_viterbi_v2: bool = True
    enable_ungated_moe_affinity: bool = True
    enable_adjoint_alloc: bool = True
    enable_sinkhorn_fisher: bool = True
    enable_eptp: bool = False
    eptp_max_tensors: int = 48
    polish_norms: bool = True
    polish_huber_delta: float = -1.0
    polish_conf_gamma: float = 0.5
    polish_ulp_snap: bool = True
    sigma_reg_out_floor: float = 0.05


ConvertConfig = QuantJobConfig


def _clamp_slab_scales(scales: torch.Tensor, slab_size: int = 128) -> torch.Tensor:
    """Per-128-column-slab RMS normalization preventing mul1 Zipf overload clipping."""
    flat = scales.detach().to(torch.float32).reshape(-1)
    n = flat.numel()
    if n == 0:
        return scales.clone()
    out = torch.empty_like(flat)
    n_full = (n // slab_size) * slab_size
    if n_full > 0:
        blocks = flat[:n_full].view(-1, slab_size)
        rms = torch.sqrt((blocks * blocks).mean(dim=1, keepdim=True)).clamp(min=1e-12)
        out[:n_full] = torch.clamp(blocks / rms, min=0.25, max=4.0).reshape(-1)
    if n_full < n:
        tail = flat[n_full:]
        rms_t = torch.sqrt((tail * tail).mean()).clamp(min=1e-12)
        out[n_full:] = torch.clamp(tail / rms_t, min=0.25, max=4.0)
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
            if enable_fp16_gauge_balance and isinstance(res, tuple) and len(res) >= 3:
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
                for b0 in range(0, len(experts), exp_batch):
                    batch = experts[b0 : b0 + exp_batch]
                    local: dict[str, Any] = {}
                    sub: list[Any] = []
                    saved_q: list[tuple[Any, Any]] = []
                    for e_id, proj_list in batch:
                        hit = s_cat == e_id
                        rw = (w_cat.float() * hit.float()).sum(dim=1)
                        res_eb = eb_shared_fn(x_cat, rw, h_shared)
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


def compile_recipe_from_sc_measure(
    sc_measure_path: Path | str,
    target_bpw: float,
    topo: ModelTopology,
    *,
    default_head_bits: int = 8,
    mtp_bits: float | None = None,
    vision_bits: int | None = None,
    bit_ratio: float = 0.5,
) -> tuple[str, dict[str, float]]:
    """Compile stock exllamav3 YAML recipe from sc_measure JSON via pack-llama HiGHS MILP.

    Enforces QSA/DSA index_qk_proj pinned to K=8 and MultiLinear gate/up lockstep (K_gate == K_up)
    while allowing asymmetric K_down != K_gate_up.
    """
    raw = json.loads(Path(sc_measure_path).read_text(encoding="utf-8"))
    results = raw.get("results", [])
    if not results:
        raise ValueError(f"no measurement results found in {sc_measure_path}")

    alphas: list[float] = []
    for r in results:
        lvls = r.get("levels", [])
        if len(lvls) >= 2:
            l0, l1 = lvls[0], lvls[-1]
            if l0["kld"] > 0 and l1["kld"] > 0 and l0["rfn_actual"] != l1["rfn_actual"]:
                alphas.append(
                    math.log(l0["kld"] / l1["kld"]) / math.log(l0["rfn_actual"] / l1["rfn_actual"])
                )
    alpha = sorted(alphas)[len(alphas) // 2] if alphas else 2.0

    groups: list[TensorGroupSens] = []
    for r in results:
        key = str(r["key"])
        numel = int(r["numel"])
        lvls = r.get("levels", [])
        log_s = [
            math.log(lv["kld"] / (lv["rfn_actual"] ** alpha))
            for lv in lvls
            if lv["kld"] > 0 and lv["rfn_actual"] > 0
        ]
        sens = math.exp(sum(log_s) / len(log_s)) if log_s else 1e-9
        ref_k = float(r.get("anchor_k", 3.0))
        ref_rfn = float(r.get("anchor_rfn", 0.145))

        is_head = r.get("qbits_key") == "head_bits" or key.endswith("lm_head")
        is_idx = "index_qk_proj" in key or "indexer" in key
        pinned = 8.0 if (topo.has_qsa_indexer and is_idx) else None

        allowed = (
            (4.0, 5.0, 6.0, 8.0)
            if is_head
            else (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
        )
        if pinned is not None:
            allowed = (pinned,)
        kl_map = {b: sens * ((ref_rfn * (bit_ratio ** (b - ref_k))) ** alpha) for b in allowed}

        coupled: str | None = None
        if ".experts" in key and (key.endswith(".gate_proj") or key.endswith(".up_proj")):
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
    entries = [(g.name, sol.bits_by_group[g.name]) for g in groups if not g.is_head]
    yaml_text = _format_yaml_recipe(
        entries,
        head_bits=float(sol.head_bits),
        mtp_bits=mtp_bits,
        vision_bits=vision_bits,
        comment_header=(
            f"pack-llama v2 HiGHS MILP recipe ({topo.arch}, target={target_bpw:g} bpw, alpha={alpha:.3f})"
        ),
    )
    return yaml_text, sol.bits_by_group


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
    entries: list[tuple[str, float]] = [("*", base_b)]

    if topo.has_qsa_indexer:
        entries.append(("*.self_attn.indexer.index_qk_proj", 8.0))
        entries.append(("*.index_qk_proj", 8.0))

    if topo.is_moe:
        attn_floor = _snap_valid_exl3_bit(min(8.0, max(4.0, target_bpw + 2.0)))
        if target_bpw <= 2.0:
            gu_b, dn_b = 1.5, 2.0
        elif target_bpw <= 2.6:
            gu_b, dn_b = 2.0, 2.5
        elif target_bpw <= 3.2:
            gu_b, dn_b = 2.5, 3.5
        elif target_bpw <= 4.1:
            gu_b, dn_b = 3.5, 4.0
        else:
            gu_b, dn_b = 4.0, 5.0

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


def build_convert_argv(cfg: QuantJobConfig, topo: ModelTopology) -> list[str]:
    """Build stock exllamav3 convert.py CLI arguments enforcing all pack-llama v2 invariants."""
    cal_cols = max(cfg.cal_cols, min_cal_seqlen(topo))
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
        str(cfg.cal_rows),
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
        argv.extend(["-b", f"{cfg.target_bpw:g}", "-rcp", str(cfg.recipe_path)])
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
        argv.extend(["-hess", str(cfg.hessians_dir), "--out_scales", "yaqa"])
        if cfg.hessians_one_sided:
            argv.append("-h1")
    else:
        argv.extend(["--out_scales", "auto"])
    if topo.is_moe and cfg.moe_affinity_eps > 0.0:
        argv.extend(["-mae", f"{cfg.moe_affinity_eps:g}", "-mar", str(cfg.moe_affinity_rows)])
    return argv


def _load_auto_cal_rows(
    in_dir: Path,
    cal_data: Path | None,
    *,
    max_rows: int = 32,
    max_cols: int = 1024,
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

    cfg_obj = Config.from_directory(str(in_dir))
    tok = Tokenizer.from_config(cfg_obj)
    return get_default_calibration({"cal_rows": max_rows, "cal_cols": max_cols}, tok)


def stamp_provenance(out_dir: Path | str, *, extra: dict[str, Any] | None = None) -> Path:
    """Stamp pack_llama_v2 provenance into quantization_config.json without altering stock EXL3 fields."""
    qcfg_path = Path(out_dir) / "quantization_config.json"
    data = (
        json.loads(qcfg_path.read_text(encoding="utf-8"))
        if qcfg_path.exists()
        else {"quant_method": "exl3"}
    )
    data["pack_llama_method"] = PACK_LLAMA_METHOD_ID
    if METHOD_ID == "honkquant_v1":
        data.setdefault("honkquant_method", METHOD_ID)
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
    if (
        geometry_mod is not None
        and p.is_dir()
        and hasattr(geometry_mod, "inspect_checkpoint")
    ):
        try:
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
        "has_qsa_indexer": topo.has_qsa_indexer,
        "has_gdn_or_mamba": topo.has_gdn_or_mamba,
        "nope_layers": list(topo.nope_layers),
        "min_cal_seqlen": min_cal_seqlen(topo),
        "traits": _trait_names(detected_traits),
        "layers_scanned": len(layers_geo),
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


def run_quant_job(
    cfg: QuantJobConfig,
    *,
    convert_mod: Any | None = None,
    exl3_quant_mod: Any | None = None,
    exl3_linear_mod: Any | None = None,
    exl3_moe_aff_mod: Any | None = None,
) -> dict[str, Any]:
    """Run stock exllamav3 conversion with pack-llama v2 hooks, provenance stamp, and contract gate."""
    traits_mod = _optional_import("traits")
    if traits_mod is not None and hasattr(traits_mod, "inspect_topology"):
        try:
            topo = traits_mod.inspect_topology(cfg.in_dir)
        except Exception:
            topo = inspect_model_topology(cfg.in_dir)
    else:
        topo = inspect_model_topology(cfg.in_dir)
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    has_base_weights = any(cfg.in_dir.glob("*.safetensors"))
    warnings_list: list[str] = []

    def _warn(msg: str) -> None:
        warnings_list.append(msg)
        print(f"[pack-llama] WARNING: {msg}", file=sys.stderr)

    recipe_path = cfg.recipe_path
    eff_hessians_dir = cfg.hessians_dir
    adj_hout_dir = cfg.work_dir / "hout_diag"
    has_cached_hout = adj_hout_dir.is_dir() and any(adj_hout_dir.glob("*.safetensors"))
    recipe_source = "user" if recipe_path is not None else "static_fallback"

    if recipe_path is not None:
        if cfg.enable_adjoint_alloc and eff_hessians_dir is None:
            if has_cached_hout:
                eff_hessians_dir = adj_hout_dir
            elif has_base_weights:
                hf_model: Any = None
                try:
                    from transformers import AutoModelForCausalLM

                    from .allocate import measure_adjoint_sensitivities

                    batches = _load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=4, max_cols=512
                    )
                    hf_model = AutoModelForCausalLM.from_pretrained(
                        str(cfg.in_dir),
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                    if hasattr(hf_model, "gradient_checkpointing_enable"):
                        hf_model.gradient_checkpointing_enable()
                    measure_adjoint_sensitivities(
                        hf_model,
                        batches,
                        hout_dir=adj_hout_dir,
                        export_full_hout=not cfg.hessians_one_sided,
                    )
                    eff_hessians_dir = adj_hout_dir
                except Exception as exc:
                    _warn(f"auto hout_diag skipped: {exc}")
                finally:
                    if hf_model is not None:
                        del hf_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    else:
        recipe_path = cfg.work_dir / "pack_llama_recipe.yaml"
        eff_hb = 6.0 if cfg.head_bits is None else float(cfg.head_bits)
        built_adjoint = False
        if cfg.enable_adjoint_alloc:
            if cfg.resume and recipe_path.is_file() and (eff_hessians_dir is not None or has_cached_hout):
                if eff_hessians_dir is None:
                    eff_hessians_dir = adj_hout_dir
                built_adjoint = True
                recipe_source = "adjoint_milp"
            elif has_base_weights:
                hf_model = None
                try:
                    from transformers import AutoModelForCausalLM

                    from .allocate import build_adjoint_milp_recipe

                    batches = _load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=4, max_cols=512
                    )
                    hf_model = AutoModelForCausalLM.from_pretrained(
                        str(cfg.in_dir),
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                    if hasattr(hf_model, "gradient_checkpointing_enable"):
                        hf_model.gradient_checkpointing_enable()
                    target_hout_dir = eff_hessians_dir or adj_hout_dir
                    build_adjoint_milp_recipe(
                        hf_model,
                        batches,
                        cfg.target_bpw,
                        head_bits=int(round(eff_hb)),
                        topo=topo,
                        out_path=recipe_path,
                        hout_dir=target_hout_dir,
                        export_full_hout=not cfg.hessians_one_sided,
                    )
                    if eff_hessians_dir is None:
                        eff_hessians_dir = target_hout_dir
                    built_adjoint = True
                    recipe_source = "adjoint_milp"
                except Exception as exc:
                    _warn(f"auto hout_diag skipped: {exc}")
                    if eff_hessians_dir is None and has_cached_hout:
                        eff_hessians_dir = adj_hout_dir
                finally:
                    if hf_model is not None:
                        del hf_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            elif eff_hessians_dir is None and has_cached_hout:
                eff_hessians_dir = adj_hout_dir
        if not built_adjoint:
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

    cal_mode = "stock" if cfg.stock_cal else "zero_gen_80_20_cold_supplement"
    eff_cfg = QuantJobConfig(
        in_dir=cfg.in_dir,
        work_dir=cfg.work_dir,
        out_dir=cfg.out_dir,
        target_bpw=cfg.target_bpw,
        head_bits=cfg.head_bits,
        vision_bits=cfg.vision_bits,
        mtp_bits=cfg.mtp_bits,
        ngram_bits=cfg.ngram_bits,
        ngram_file=cfg.ngram_file,
        embed_bits=cfg.embed_bits,
        cal_rows=cfg.cal_rows,
        cal_cols=cfg.cal_cols,
        cal_data=cfg.cal_data,
        stock_cal=cfg.stock_cal,
        hessians_dir=eff_hessians_dir,
        hessians_one_sided=cfg.hessians_one_sided,
        recipe_path=recipe_path,
        devices=cfg.devices,
        shard_size_mb=cfg.shard_size_mb,
        moe_affinity_eps=cfg.moe_affinity_eps,
        moe_affinity_rows=cfg.moe_affinity_rows,
        no_swap=cfg.no_swap,
        resume=cfg.resume,
        effort=cfg.effort,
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
        enable_eptp=cfg.enable_eptp,
        eptp_max_tensors=cfg.eptp_max_tensors,
        polish_norms=cfg.polish_norms,
        polish_huber_delta=cfg.polish_huber_delta,
        polish_conf_gamma=cfg.polish_conf_gamma,
        polish_ulp_snap=cfg.polish_ulp_snap,
        sigma_reg_out_floor=cfg.sigma_reg_out_floor,
    )
    argv = build_convert_argv(eff_cfg, topo)

    if convert_mod is None:
        from exllamav3.conversion import convert_model as convert_mod  # type: ignore[no-redef]

    encode_mod = _optional_import("encode")
    encode_hook_status: dict[str, bool] = {}
    if encode_mod is not None and hasattr(encode_mod, "install_exl3_hooks"):
        try:
            enc_cfg = encode_mod.Exl3HookConfig(
                enable_eh14=cfg.enable_salience_suh,
                enable_overflow_guard=True,
                enable_kron_refit=cfg.enable_two_sided_refit,
                enable_gdn_out=topo.has_gdn_or_mamba,
                enable_sinkhorn_fisher=cfg.enable_sinkhorn_fisher,
                enforce_gate_up_lockstep=True,
                traits=topo.traits,
            )
            encode_hook_status = encode_mod.install_exl3_hooks(
                enc_cfg,
                target_module=exl3_quant_mod,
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
    try:
        with install_pack_llama_hooks(
            exl3_quant_mod=exl3_quant_mod,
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
    finally:
        if encode_mod is not None:
            active_hooks = getattr(encode_mod, "_ACTIVE_HOOKS", None)
            if isinstance(active_hooks, dict):
                entry = active_hooks.get(id(exl3_quant_mod))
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
            encode_mod.remove_exl3_hooks(target_module=exl3_quant_mod)

    def _load_cal_split(cal_path: Path) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        from safetensors.torch import load_file as _st_load

        cal_tensors = _st_load(str(cal_path))
        ids = next(iter(cal_tensors.values()))
        seq_len = min(int(ids.shape[1]), 1024)
        n_rows = int(ids.shape[0])
        g_shuf = torch.Generator(device="cpu").manual_seed(2026)
        perm = torch.randperm(n_rows, generator=g_shuf)
        ids_shuf = ids[perm, :seq_len]
        val_n = min(16, max(1, n_rows // 10))
        train_n = max(1, n_rows - val_n)
        return (
            [ids_shuf[i : i + 1] for i in range(train_n)],
            [ids_shuf[train_n + i : train_n + i + 1] for i in range(val_n)],
        )

    def _load_polish_split() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if cfg.cal_data and Path(cfg.cal_data).is_file():
            return _load_cal_split(Path(cfg.cal_data))
        rows = _load_auto_cal_rows(cfg.in_dir, None, max_rows=32, max_cols=1024)
        n_rows = len(rows)
        val_n = min(8, max(1, n_rows // 4))
        train_n = max(1, n_rows - val_n)
        return rows[:train_n], rows[train_n:]

    eptp_result: dict[str, Any] = {"applied": False, "accepted_keys": [], "reason": "disabled"}
    if cfg.enable_eptp and cfg.cal_data and Path(cfg.cal_data).is_file():
        eptp_mod = _optional_import("eptp")
        if eptp_mod is not None and hasattr(eptp_mod, "run_exl3_eptp_job"):
            try:
                train_batches, val_batches = _load_cal_split(Path(cfg.cal_data))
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
                tr_b, va_b = _load_polish_split()
                res = polish_mod.run_exl3_block_ridge_polish(
                    cfg.out_dir,
                    cfg.in_dir,
                    batches=tr_b + va_b,
                    num_train=len(tr_b),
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
                steps = 64 if mode_label == "fast" else 128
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
            if cfg.target_bpw <= POLISH_AUTO_MAX_BPW:
                polish_result = _run_stage5("fast", force=False)
                polish_applied = bool(polish_result.get("accepted", False))
                if not polish_applied and has_base_weights:
                    ridge_res = _run_ridge("ridge_fallback")
                    if ridge_res.get("accepted") or not str(polish_result.get("reason", "")).startswith("error:"):
                        polish_result = ridge_res
                        polish_applied = bool(polish_result.get("accepted", False))
            else:
                polish_result = _run_ridge("ridge")
                polish_applied = bool(polish_result.get("accepted", False))
        elif cfg.polish_mode == "ridge":
            polish_result = _run_ridge("ridge")
            polish_applied = bool(polish_result.get("accepted", False))
        elif cfg.target_bpw <= POLISH_MAX_BPW:
            if has_base_weights and polish_mod is not None and hasattr(polish_mod, "run_exl3_torch_polish"):
                polish_result = _run_stage5(
                    cfg.polish_mode,
                    force=cfg.target_bpw > POLISH_AUTO_MAX_BPW,
                )
                polish_applied = bool(polish_result.get("accepted", False))
            elif polish_mod is not None and hasattr(polish_mod, "run_polish_job"):
                polish_result = polish_mod.run_polish_job(
                    cfg.out_dir, bits=cfg.target_bpw, mode=cfg.polish_mode
                )
                polish_result.setdefault("mode", cfg.polish_mode)
                polish_applied = bool(polish_result.get("accepted", False))
        else:
            polish_result = {
                "applied": False,
                "accepted": False,
                "mode": cfg.polish_mode,
                "reason": f"skipped_above_{POLISH_MAX_BPW:g}_bpw",
            }

    receipt = (
        f"[pack-llama] receipt: recipe={recipe_source} hout_diag={hout_diag_count} "
        f"eh14={encode_calls.get('eh14', 0)} kron={encode_calls.get('kron_refit', 0)}+"
        f"{encode_calls.get('kron_refit_batch', 0)} vo={vo_applied} "
        f"polish={polish_result.get('mode', cfg.polish_mode)}({polish_result.get('reason', 'none')}) "
        f"warnings={len(warnings_list)}"
    )
    print(receipt, file=sys.stderr)

    stamp_provenance(
        cfg.out_dir,
        extra={
            "pack_llama_target_bpw": cfg.target_bpw,
            "pack_llama_calibration": cal_mode,
            "pack_llama_effort": cfg.effort,
            "pack_llama_recipe_source": recipe_source,
            "pack_llama_hout_diag_count": hout_diag_count,
            "pack_llama_vo_applied": vo_applied,
            "pack_llama_encode_calls": encode_calls,
            "pack_llama_cholesky_cache_stats": cholesky_cache_stats,
            "pack_llama_warnings": warnings_list,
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


def pack_upper_triangle(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric [N, N] matrix into row-major 1D upper triangle [N*(N+1)//2] for exllamav3 --hessians."""
    m32 = (0.5 * (mat.detach().to(torch.float32) + mat.detach().to(torch.float32).T)).contiguous()
    n = m32.shape[0]
    idx = torch.triu_indices(n, n, device=m32.device)
    return m32[idx[0], idx[1]].contiguous()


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
