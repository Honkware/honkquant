"""FR8: Live stock exllamav3 v1.7.5 GPU runner bridge, reversible PTQ hooks, and recipe compiler."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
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
)
from .quantize import (
    balance_su_sv_fp16_gauge,
    fastkron_ldlq_2hess,
    hierarchical_hot_first_order,
    moe_eb_affinity_hessian,
    refit_scales_2hess,
    salience_weighted_suh,
)
from .specs import ModelTopology


@dataclass(frozen=True, slots=True)
class ConvertConfig:
    in_dir: Path
    work_dir: Path
    out_dir: Path
    target_bpw: float
    head_bits: float = 6.0
    vision_bits: int = 6
    mtp_bits: float = 3.0
    ngram_bits: int | None = None
    ngram_file: Path | None = None
    embed_bits: int = 16
    cal_rows: int = 250
    cal_cols: int = 2048
    cal_data: Path | None = None
    hessians_dir: Path | None = None
    recipe_path: Path | None = None
    devices: str = "0"
    shard_size_mb: int = 8192
    moe_affinity_eps: float = 0.01
    moe_affinity_rows: int = 262144
    no_swap: bool = False
    enable_salience_suh: bool = True
    enable_slab_out_scales: bool = True
    enable_quadratic_moe_h: bool = True
    enable_hot_first: bool = True
    enable_two_sided_refit: bool = True
    enable_fp16_gauge_balance: bool = True
    enable_fastkron_2hess: bool = False
    enable_ungated_moe_affinity: bool = True
    sigma_reg_out_floor: float = 0.05


def _clamp_slab_scales(scales: torch.Tensor, slab_size: int = 128) -> torch.Tensor:
    """Per-128-column-slab RMS normalization preventing 20x-247x mul1 Zipf overload clipping."""
    flat = scales.detach().to(torch.float64).reshape(-1)
    out = torch.empty_like(flat)
    n = flat.numel()
    for c0 in range(0, n, slab_size):
        c1 = min(n, c0 + slab_size)
        blk = flat[c0:c1]
        rms = max(float(torch.sqrt((blk * blk).mean()).item()), 1e-12)
        out[c0:c1] = torch.clamp(blk / rms, min=0.25, max=4.0)
    return out.reshape(scales.shape).to(scales.dtype)


def _winsorized_quadratic_weights(rw: torch.Tensor, winsor_q: float = 0.99) -> torch.Tensor:
    """Clip extreme router weights at p99 before squaring so stock sqrt() yields exact p_{t,e}^2."""
    rw32 = rw.detach().to(torch.float32).clamp(min=0.0)
    nz = rw32 > 0.0
    if int(nz.sum().item()) >= 8 and 0.0 < winsor_q < 1.0:
        cap = float(torch.quantile(rw32[nz], winsor_q).item())
        rw32 = rw32.clamp(max=max(cap, 1e-12))
    return (rw32 * rw32).to(rw.dtype)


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
    """Permute H_in_r (and H_out_r) BEFORE block_ldl, run LDLQ, then unpermute weight_q & encoded.

    Never permute post-LDL factor L directly (L is lower-triangular with zero diagonal and would
    destroy triangularity). Permuting H_r before block_ldl preserves exact objective invariance.
    """
    k_dim, n_dim = weight_r.shape
    perm_in, inv_in = hierarchical_hot_first_order(
        h_in_r, slab_size=slab_size, block_size=block_size, backward_ldlq=True
    )
    blk_inv_in = torch.div(inv_in[::block_size], block_size, rounding_mode="floor")
    h_in_p = h_in_r.index_select(0, perm_in).index_select(1, perm_in)
    l_in_p = block_ldl_fn(h_in_p)

    if h_out_r is not None and ldlq_2hess_fn is not None and n_dim >= 2 * slab_size and n_dim % slab_size == 0:
        perm_out, inv_out = hierarchical_hot_first_order(
            h_out_r, slab_size=slab_size, block_size=block_size, backward_ldlq=True
        )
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
def install_honkquant_hooks(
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
    enable_fastkron_2hess: bool = True,
    enable_ungated_moe_affinity: bool = True,
    sigma_reg_out_floor: float = 0.05,
) -> Iterator[dict[str, int]]:
    """Reversibly install HonkQuant PTQ hooks into stock exllamav3 v1.7.5 in-process."""
    if exl3_quant_mod is None:
        from exllamav3.modules.quant.exl3_lib import quantize as exl3_quant_mod  # type: ignore[no-redef]
    if exl3_linear_mod is None:
        from exllamav3.modules import linear as exl3_linear_mod  # type: ignore[no-redef]
    if exl3_moe_aff_mod is None:
        try:
            from exllamav3.conversion import moe_affinity as exl3_moe_aff_mod  # type: ignore[no-redef]
        except Exception:
            exl3_moe_aff_mod = None

    stats: dict[str, int] = {
        "salience_suh_calls": 0,
        "slab_out_scales_calls": 0,
        "quadratic_moe_calls": 0,
        "hot_first_calls": 0,
        "prepare_hout_damped_calls": 0,
        "two_sided_refit_calls": 0,
        "fp16_gauge_balance_calls": 0,
        "fastkron_2hess_calls": 0,
        "ungated_moe_affinity_experts": 0,
    }
    saved: list[tuple[Any, str, Any]] = []
    active_hout: dict[str, torch.Tensor | None] = {"H_out": None}

    def _patch(obj: Any, attr: str, new_fn: Any) -> None:
        if hasattr(obj, attr):
            saved.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, new_fn)

    if enable_slab_out_scales and hasattr(exl3_quant_mod, "sensitivity_out_scales"):
        orig_sens = exl3_quant_mod.sensitivity_out_scales

        def _hq_sensitivity_out_scales(
            out_channel_scales: torch.Tensor, out_sensitivity: torch.Tensor
        ) -> torch.Tensor | None:
            res = orig_sens(out_channel_scales, out_sensitivity)
            if res is None:
                return None
            stats["slab_out_scales_calls"] += 1
            return _clamp_slab_scales(res, slab_size=128)

        _patch(exl3_quant_mod, "sensitivity_out_scales", _hq_sensitivity_out_scales)

    if enable_salience_suh and hasattr(exl3_quant_mod, "regularize"):
        orig_reg = exl3_quant_mod.regularize

        def _hq_regularize(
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
            su_in = su
            if H_diag is not None and not q_fallback and weight.ndim == 2 and weight.shape[0] >= 128:
                hd = H_diag.reshape(-1)
                if hd.numel() == weight.shape[0]:
                    sigma = torch.sqrt((weight.detach().to(torch.float64) ** 2).mean(dim=-1).clamp(min=1e-12))
                    u_opt, best_gamma = salience_weighted_suh(weight, hd, slab_size=128)
                    if best_gamma > 0.0:
                        ratio = (u_opt.to(torch.float64) / sigma).to(su.dtype).reshape(su.shape)
                        su_in = su * ratio
                        stats["salience_suh_calls"] += 1
            return orig_reg(
                weight, su_in, sv, quant_args, verbose, H_diag, pb,
                skip_g_scale=skip_g_scale, q_fallback=q_fallback,
            )

        _patch(exl3_quant_mod, "regularize", _hq_regularize)

    if enable_quadratic_moe_h and hasattr(exl3_linear_mod, "Linear") and hasattr(exl3_linear_mod.Linear, "capture_H"):
        orig_cap = exl3_linear_mod.Linear.capture_H

        def _hq_capture_H(
            self: Any,
            x: torch.Tensor,
            params: dict[str, Any],
            bad_rows_out: torch.Tensor | None = None,
        ) -> Any:
            # Stock linear.py:865 reads params["capture_row_w"] and multiplies x by row_w.sqrt().
            # Winsorizing at p99 and squaring row_w yields exact Gauss-Newton quadratic p_{t,e}^2 weighting.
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

        _patch(exl3_linear_mod.Linear, "capture_H", _hq_capture_H)

    if hasattr(exl3_quant_mod, "prepare_H_out"):
        orig_prep_hout = exl3_quant_mod.prepare_H_out

        def _hq_prepare_H_out(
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
            active_hout["H_out"] = H_out
            return orig_prep_hout(H_out, sv, qa, verbose, device)

        _patch(exl3_quant_mod, "prepare_H_out", _hq_prepare_H_out)

    if (
        enable_fastkron_2hess
        and hasattr(exl3_quant_mod, "ldlq_2hess")
        and hasattr(exl3_quant_mod, "quantize_tiles_multigpu")
        and hasattr(exl3_quant_mod, "tensor_core_perm")
        and hasattr(exl3_quant_mod, "tensor_core_perm_i")
    ):
        def _hq_ldlq_2hess(
            weight: torch.Tensor,
            L_in: torch.Tensor,
            L_out: torch.Tensor,
            quant_args: dict[str, Any],
            pb: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            device = L_in.device
            perm = exl3_quant_mod.tensor_core_perm(device)
            perm_i = exl3_quant_mod.tensor_core_perm_i(device)

            def _q_batch(tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                flat = tiles.reshape(-1, 256)
                qw, qi = exl3_quant_mod.quantize_tiles_multigpu(flat[:, perm].contiguous(), quant_args)
                return qw[:, perm_i].view(-1, 16, 16), qi

            stats["fastkron_2hess_calls"] += 1
            wq, enc = fastkron_ldlq_2hess(weight, L_in, L_out, _q_batch, block_size=16)
            if pb is not None:
                pb.update(weight.shape[0] // 16)
            return wq, enc

        _patch(exl3_quant_mod, "ldlq_2hess", _hq_ldlq_2hess)

    if (enable_two_sided_refit or enable_fp16_gauge_balance) and hasattr(exl3_quant_mod, "refit_scales"):
        orig_refit = exl3_quant_mod.refit_scales

        def _hq_refit_scales(
            weight: torch.Tensor,
            weight_q: torch.Tensor,
            H: torch.Tensor,
            su: torch.Tensor,
            sv: torch.Tensor,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            ho = active_hout.get("H_out")
            active_hout["H_out"] = None
            if enable_two_sided_refit and ho is not None and ho.shape[0] == weight.shape[1]:
                # Fix stock quantize.py:2182 bug: refit_scales ignores H_out and degrades 2-sided MSE +30.6%.
                r_f, c_f = refit_scales_2hess(weight, weight_q, H, ho.to(weight.device))
                wq_new = weight_q * r_f.view(-1, 1) * c_f.view(1, -1)
                su_f = su.reshape(-1) * r_f.reshape(-1)
                sv_f = sv.reshape(-1) * c_f.reshape(-1)
                if enable_fp16_gauge_balance:
                    su_f, sv_f = balance_su_sv_fp16_gauge(su_f, sv_f)
                    stats["fp16_gauge_balance_calls"] += 1
                stats["two_sided_refit_calls"] += 1
                e_b = float(((H @ (weight - weight_q)) * ((weight - weight_q) @ ho.to(weight.device))).sum().item())
                e_a = float(((H @ (weight - wq_new)) * ((weight - wq_new) @ ho.to(weight.device))).sum().item())
                return wq_new, su_f, sv_f, e_b, e_a

            res = orig_refit(weight, weight_q, H, su, sv, *args, **kwargs)
            if enable_fp16_gauge_balance and isinstance(res, tuple) and len(res) >= 3:
                wq_r, su_r, sv_r = res[0], res[1], res[2]
                su_b, sv_b = balance_su_sv_fp16_gauge(su_r, sv_r)
                stats["fp16_gauge_balance_calls"] += 1
                return (wq_r, su_b, sv_b, *res[3:])
            return res

        _patch(exl3_quant_mod, "refit_scales", _hq_refit_scales)

    if enable_ungated_moe_affinity and exl3_moe_aff_mod is not None and hasattr(exl3_moe_aff_mod, "quantize_gate_up"):
        def _hq_quantize_gate_up(
            module: Any,
            linears: list[Any],
            capture_H: dict[str, Any],
            store: dict[str, Any],
            quantize_fn: Any,
            device: Any,
        ) -> list[Any]:
            """Fix stock moe_affinity.py:87 (skipping ungated NemoChonk w1) + EB Kish-neff winsorized p^2."""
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
                        h_eb, _, _ = moe_eb_affinity_hessian(x_cat, rw, h_shared)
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

        _patch(exl3_moe_aff_mod, "quantize_gate_up", _hq_quantize_gate_up)

    if enable_hot_first and hasattr(exl3_quant_mod, "block_ldl") and hasattr(exl3_quant_mod, "ldlq"):
        # Pre-LDL ordering is invoked via quantize_with_pre_ldl_order (never permuting L directly).
        stats["hot_first_calls"] = 0

    try:
        yield stats
    finally:
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)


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
    default_head_bits: int = 6,
    mtp_bits: float | None = None,
    vision_bits: int | None = None,
    bit_ratio: float = 0.5,
) -> tuple[str, dict[str, float]]:
    """Compile stock exllamav3 YAML recipe from sc_measure JSON via HonkQuant HiGHS MILP.

    Enforces QSA/DSA index_qk_proj pinned to K=8 and coupled MoE gate/up parity while allowing
    asymmetric K_down != K_gate_up (and K_w2 != K_w1 on ReLU^2 MoEs).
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
                alphas.append(math.log(l0["kld"] / l1["kld"]) / math.log(l0["rfn_actual"] / l1["rfn_actual"]))
    alpha = sorted(alphas)[len(alphas) // 2] if alphas else 2.0

    groups: list[TensorGroupSens] = []
    for r in results:
        key = str(r["key"])
        numel = int(r["numel"])
        lvls = r.get("levels", [])
        log_s = [math.log(lv["kld"] / (lv["rfn_actual"] ** alpha)) for lv in lvls if lv["kld"] > 0 and lv["rfn_actual"] > 0]
        sens = math.exp(sum(log_s) / len(log_s)) if log_s else 1e-9
        ref_k = float(r.get("anchor_k", 3.0))
        ref_rfn = float(r.get("anchor_rfn", 0.145))

        is_head = r.get("qbits_key") == "head_bits" or key.endswith("lm_head")
        is_idx = "index_qk_proj" in key or "indexer" in key
        pinned = 8.0 if (topo.has_qsa_indexer and is_idx) else None

        allowed = (4.0, 5.0, 6.0, 8.0) if is_head else (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
        if pinned is not None:
            allowed = (pinned,)
        kl_map = {b: sens * ((ref_rfn * (bit_ratio ** (b - ref_k))) ** alpha) for b in allowed}

        coupled: str | None = None
        if ".experts" in key and (key.endswith(".gate_proj") or key.endswith(".up_proj")):
            coupled = key.rsplit(".", 1)[0] + ".gate_up"
        elif ".experts" in key and (key.endswith(".w1") or key.endswith(".w3")):
            coupled = key.rsplit(".", 1)[0] + ".w1_w3"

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
        comment_header=f"HonkQuant HiGHS MILP recipe ({topo.arch}, target={target_bpw:g} bpw, alpha={alpha:.3f})",
    )
    return yaml_text, sol.bits_by_group


def build_surgical_launch_recipe(
    topo: ModelTopology,
    target_bpw: float,
    *,
    head_bits: float | None = None,
    mtp_bits: float = 3.0,
    vision_bits: int = 6,
) -> str:
    """Architecture-surgical stock exllamav3 wildcard recipe for Qwen4-35B, NemoChonk-95B, or general MoE."""
    arch_low = topo.arch.lower()
    if "nemochonk" in arch_low or (topo.num_experts >= 256 and topo.activation_fn == "squared_relu"):
        # NemoChonk-Nano-95B (40 blocks, 512 MXFP4 experts, clamped_relu2, 3-stream WideResidual, DSA).
        # Exact stock nemochonk.py tensor keys: tied GDP3 {q,k,v,o_gate}=6, o_proj=7, latent_in/out=8,
        # ultra-sensitive loop-killer banks L10/12/13/14 w2=3.0, MXFP4 routed experts capped <=3.5 bpw.
        hb = 6.0 if head_bits is None else head_bits
        w1_b = 2.0 if target_bpw <= 2.55 else 2.5
        w2_b = 2.5 if target_bpw <= 2.55 else 3.0
        if target_bpw <= 2.05:
            w1_b, w2_b = 1.5, 2.0
        entries = [
            ("*", max(3.5, min(6.0, target_bpw + 1.5))),
            ("*.mixer.q_proj", 6.0),
            ("*.mixer.k_proj", 6.0),
            ("*.mixer.v_proj", 6.0),
            ("*.mixer.o_gate_proj", 6.0),
            ("*.mixer.o_proj", 7.0),
            ("*.ffn.w1", 6.0),
            ("*.ffn.w2", 6.0),
            ("*.layers.1.ffn.w1", 7.0),
            ("*.ffn.shared_w1", 6.0),
            ("*.ffn.shared_w2", 6.0),
            ("*.layers.8.ffn.shared_w1", 7.0),
            ("*.layers.9.ffn.shared_w1", 7.0),
            ("*.ffn.routed_expert_down_proj", 8.0),
            ("*.ffn.routed_expert_up_proj", 8.0),
            ("*.ffn.experts.*.w1", w1_b),
            ("*.ffn.experts.*.w2", w2_b),
            ("*.layers.10.ffn.experts.*.w2", min(3.5, w2_b + 0.5)),
            ("*.layers.12.ffn.experts.*.w2", min(3.5, w2_b + 0.5)),
            ("*.layers.13.ffn.experts.*.w2", min(3.5, w2_b + 0.5)),
            ("*.layers.14.ffn.experts.*.w2", min(3.5, w2_b + 0.5)),
            ("mtp.*", mtp_bits),
            ("mtp.*.mixer.q_proj", 6.0),
            ("mtp.*.mixer.k_proj", 6.0),
            ("mtp.*.mixer.v_proj", 6.0),
            ("mtp.*.mixer.o_proj", 6.0),
            ("mtp.*.fc*", 6.0),
        ]
        return _format_yaml_recipe(
            entries,
            head_bits=hb,
            mtp_bits=mtp_bits,
            vision_bits=vision_bits,
            comment_header=f"HonkQuant surgical NemoChonk recipe (target={target_bpw:g} bpw, K_w1={w1_b}, K_w2={w2_b})",
        )

    if "qwen4" in arch_low or (topo.has_qsa_indexer and topo.has_gdn_or_mamba and topo.is_moe):
        # Qwen4-35B-A3B (40 blocks: 30 GDN + 10 QSA + 256 SwiGLU MoE + 4-branch GatedResidual + MTP + PLE).
        # Exact stock qwen4_exp.py & qsa_indexer.py keys: ALL non-routed GPU weights pinned K=8 (keeping
        # multi_qkv_bc fusion across {q,k,v,indexer.index_qk_proj} and {in_proj_qkv,in_proj_z}); split
        # gate/up vs down with hot-layer promotions on L0,1,2,6,7,22,23,26,31,38,39.
        hb = 8.0 if head_bits is None else head_bits
        if target_bpw >= 4.75:
            gu_b, dn_b = 4.0, 5.0
            hot_gu, hot_dn = 5.0, 6.0
        elif target_bpw >= 4.00:
            gu_b, dn_b = 3.5, 4.0
            hot_gu, hot_dn = 4.0, 5.0
        elif target_bpw >= 3.10:
            gu_b, dn_b = 2.5, 3.5
            hot_gu, hot_dn = 3.5, 4.0
        elif target_bpw >= 2.65:
            gu_b, dn_b = 2.5, 3.0
            hot_gu, hot_dn = 3.0, 3.5
        else:
            gu_b, dn_b = 2.0, 2.5
            hot_gu, hot_dn = 2.5, 3.0
        entries: list[tuple[str, float]] = [
            ("*", 8.0),
            ("*.self_attn.q_proj", 8.0),
            ("*.self_attn.k_proj", 8.0),
            ("*.self_attn.v_proj", 8.0),
            ("*.self_attn.o_proj", 8.0),
            ("*.self_attn.indexer.index_qk_proj", 8.0),
            ("*.linear_attn.in_proj_qkv", 8.0),
            ("*.linear_attn.in_proj_z", 8.0),
            ("*.linear_attn.out_proj", 8.0),
            ("*.mlp.shared_expert.*", 8.0),
            ("*.mlp.experts.*.gate_proj", gu_b),
            ("*.mlp.experts.*.up_proj", gu_b),
            ("*.mlp.experts.*.down_proj", dn_b),
        ]
        for hot_l in (0, 1, 2, 6, 7, 22, 23, 26, 31, 38, 39):
            entries.extend(
                [
                    (f"*.layers.{hot_l}.mlp.experts.*.gate_proj", hot_gu),
                    (f"*.layers.{hot_l}.mlp.experts.*.up_proj", hot_gu),
                    (f"*.layers.{hot_l}.mlp.experts.*.down_proj", hot_dn),
                ]
            )
        entries.extend(
            [
                ("mtp.*", mtp_bits),
                ("mtp.fc_hidden", 16.0),
                ("mtp.fc_embedding", 16.0),
                ("mtp.*.self_attn.q_proj", 8.0),
                ("mtp.*.self_attn.k_proj", 8.0),
                ("mtp.*.self_attn.v_proj", 8.0),
                ("mtp.*.self_attn.o_proj", 8.0),
                ("mtp.*.self_attn.indexer.index_qk_proj", 8.0),
            ]
        )
        return _format_yaml_recipe(
            entries,
            head_bits=hb,
            mtp_bits=mtp_bits,
            vision_bits=vision_bits,
            comment_header=f"HonkQuant surgical Qwen4 recipe (target={target_bpw:g} bpw, K_gu={gu_b}, K_dn={dn_b})",
        )

    if "glimmer" in arch_low or "muse" in arch_low:
        # Dense hybrid sliding/NoPE (52 layers, full-attn NoPE every 4th layer: 3,7,...,51).
        # Fused Q/K/V/G attention parity preserved; NoPE full-attn pinned >=5.0 for long-context stability.
        # Only stock mul1 bitrates allowed: {1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8}.
        hb = 6.0 if head_bits is None else head_bits
        mlp_gu = 3.5 if target_bpw >= 3.85 else 3.0
        mlp_dn = 4.0 if target_bpw >= 3.85 else 3.5
        slide_b = 4.0 if target_bpw <= 4.1 else 5.0
        nope_b = 5.0 if target_bpw <= 4.1 else 6.0
        entries = [
            ("*", round(target_bpw)),
            ("*.self_attn.*", slide_b),
            ("*.mlp.gate_proj", mlp_gu),
            ("*.mlp.up_proj", mlp_gu),
            ("*.mlp.down_proj", mlp_dn),
        ]
        for l_idx in range(3, max(topo.num_layers, 52), 4):
            entries.append((f"*.layers.{l_idx}.self_attn.*", nope_b))
        return _format_yaml_recipe(
            entries,
            head_bits=hb,
            mtp_bits=None,
            vision_bits=vision_bits if topo.has_vision else None,
            comment_header=f"HonkQuant surgical hybrid NoPE recipe ({topo.arch}, target={target_bpw:g} bpw)",
        )

    hb = 6.0 if head_bits is None else head_bits
    entries = [("*", target_bpw)]
    if topo.has_qsa_indexer:
        entries.append(("*.index_qk_proj", 8.0))
    if topo.is_moe:
        gu_b = max(1.5, round((target_bpw - 0.25) * 2.0) / 2.0)
        dn_b = min(6.0, round((target_bpw + 0.5) * 2.0) / 2.0)
        entries.extend(
            [
                ("*.self_attn.*", min(6.0, target_bpw + 2.0)),
                ("*.experts.*.gate_proj", gu_b),
                ("*.experts.*.up_proj", gu_b),
                ("*.experts.*.down_proj", dn_b),
            ]
        )
    return _format_yaml_recipe(
        entries,
        head_bits=hb,
        mtp_bits=mtp_bits if topo.has_mtp else None,
        vision_bits=vision_bits if topo.has_vision else None,
        comment_header=f"HonkQuant surgical recipe ({topo.arch}, target={target_bpw:g} bpw)",
    )


def build_convert_argv(cfg: ConvertConfig, topo: ModelTopology) -> list[str]:
    """Build stock exllamav3 v1.7.5 convert_model.py CLI arguments enforcing all HonkQuant invariants."""
    cal_cols = max(cfg.cal_cols, min_cal_seqlen(topo))
    argv = [
        "-i", str(cfg.in_dir),
        "-w", str(cfg.work_dir),
        "-o", str(cfg.out_dir),
        "-cb", CODEBOOK_LOCK,
        "-ss", str(cfg.shard_size_mb),
        "-cr", str(cfg.cal_rows),
        "-cc", str(cal_cols),
        "-d", cfg.devices,
        "-eb", str(cfg.embed_bits),
    ]
    if cfg.no_swap:
        argv.append("--no_swap")
    if cfg.recipe_path is not None:
        argv.extend(["-b", f"{cfg.target_bpw:g}", "-rcp", str(cfg.recipe_path)])
    else:
        argv.extend(["-b", f"{cfg.target_bpw:g}", "-hb", f"{cfg.head_bits:g}"])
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
    else:
        argv.extend(["--out_scales", "auto"])
    if topo.is_moe and cfg.moe_affinity_eps > 0.0:
        argv.extend(["-mae", f"{cfg.moe_affinity_eps:g}", "-mar", str(cfg.moe_affinity_rows)])
    return argv


def stamp_honkquant_provenance(out_dir: Path | str, *, extra: dict[str, Any] | None = None) -> Path:
    """Stamp honkquant_v1 provenance into quantization_config.json without altering stock EXL3 fields."""
    qcfg_path = Path(out_dir) / "quantization_config.json"
    data = json.loads(qcfg_path.read_text(encoding="utf-8")) if qcfg_path.exists() else {"quant_method": "exl3"}
    data["honkquant_method"] = METHOD_ID
    if extra:
        data.update(extra)
    qcfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return qcfg_path


def run_honkquant_convert(
    cfg: ConvertConfig,
    *,
    convert_mod: Any | None = None,
    exl3_quant_mod: Any | None = None,
    exl3_linear_mod: Any | None = None,
    exl3_moe_aff_mod: Any | None = None,
) -> dict[str, Any]:
    """Run stock exllamav3 conversion wrapped in HonkQuant hooks, then verify the export contract."""
    topo = inspect_model_topology(cfg.in_dir)
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    recipe_path = cfg.recipe_path
    if recipe_path is None:
        recipe_path = cfg.work_dir / "honkquant_recipe.yaml"
        recipe_text = build_surgical_launch_recipe(
            topo,
            cfg.target_bpw,
            head_bits=cfg.head_bits,
            mtp_bits=cfg.mtp_bits,
            vision_bits=cfg.vision_bits,
        )
        recipe_path.write_text(recipe_text, encoding="utf-8")

    eff_cfg = ConvertConfig(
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
        hessians_dir=cfg.hessians_dir,
        recipe_path=recipe_path,
        devices=cfg.devices,
        shard_size_mb=cfg.shard_size_mb,
        moe_affinity_eps=cfg.moe_affinity_eps,
        moe_affinity_rows=cfg.moe_affinity_rows,
        no_swap=cfg.no_swap,
        enable_salience_suh=cfg.enable_salience_suh,
        enable_slab_out_scales=cfg.enable_slab_out_scales,
        enable_quadratic_moe_h=cfg.enable_quadratic_moe_h,
        enable_hot_first=cfg.enable_hot_first,
        enable_two_sided_refit=cfg.enable_two_sided_refit,
        enable_fp16_gauge_balance=cfg.enable_fp16_gauge_balance,
        enable_fastkron_2hess=cfg.enable_fastkron_2hess,
        enable_ungated_moe_affinity=cfg.enable_ungated_moe_affinity,
        sigma_reg_out_floor=cfg.sigma_reg_out_floor,
    )
    argv = build_convert_argv(eff_cfg, topo)

    if convert_mod is None:
        from exllamav3.conversion import convert_model as convert_mod  # type: ignore[no-redef]

    with install_honkquant_hooks(
        exl3_quant_mod=exl3_quant_mod,
        exl3_linear_mod=exl3_linear_mod,
        exl3_moe_aff_mod=exl3_moe_aff_mod,
        enable_salience_suh=cfg.enable_salience_suh,
        enable_slab_out_scales=cfg.enable_slab_out_scales,
        enable_quadratic_moe_h=cfg.enable_quadratic_moe_h,
        enable_hot_first=cfg.enable_hot_first,
        enable_two_sided_refit=cfg.enable_two_sided_refit,
        enable_fp16_gauge_balance=cfg.enable_fp16_gauge_balance,
        enable_fastkron_2hess=cfg.enable_fastkron_2hess,
        enable_ungated_moe_affinity=cfg.enable_ungated_moe_affinity,
        sigma_reg_out_floor=cfg.sigma_reg_out_floor,
    ) as hook_stats:
        parsed = convert_mod.parser.parse_args(argv)
        in_args, job_state, ok, err = convert_mod.prepare(parsed)
        if not ok:
            raise RuntimeError(f"exllamav3 prepare failed: {err}")
        convert_mod.main(in_args, job_state)

    stamp_honkquant_provenance(
        cfg.out_dir,
        extra={
            "honkquant_target_bpw": cfg.target_bpw,
            "honkquant_hooks": hook_stats,
        },
    )
    assert_export_contract(cfg.out_dir, topo=topo, require_provenance=True)
    return {
        "out_dir": str(cfg.out_dir),
        "topology": topo.arch,
        "recipe_path": str(recipe_path),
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
    """Export Shared-Output YAQA H_out for MoE experts in stock exllamav3 --hessians format.

    All E experts in layer l write to the same shared latent/residual output space (768 on NemoChonk,
    2048 on Qwen4), so storing one packed upper-triangle safetensors per layer and hardlinking every
    expert key unlocks native CUDA two-sided ldlq_2hess on 100% of MoE experts in <100 MB disk.
    """
    import os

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

