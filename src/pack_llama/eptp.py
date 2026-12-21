"""Stage 4.5 / EPTP: Selective E2E-Proximal Trellis Re-Packing (100% stock exllamav3 mul1 compatible).

Tier 2 module: imports only `hessian` and stdlib/torch.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from .hessian import shrink_lw_qis


def select_top_kl_tensors(
    tensor_kl: dict[str, float],
    *,
    max_tensors: int = 48,
    min_kl_share: float = 0.75,
) -> list[str]:
    """Select the highest-KL tensors covering at least `min_kl_share` of total KL, capped at `max_tensors`."""
    if not tensor_kl or max_tensors <= 0:
        return []
    ranked = sorted(
        ((name, max(0.0, float(kl))) for name, kl in tensor_kl.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    total = sum(v for _, v in ranked)
    if total <= 0.0:
        return []

    selected: list[str] = []
    cum = 0.0
    target = max(0.0, min(1.0, float(min_kl_share))) * total
    for name, kl in ranked:
        if kl <= 0.0:
            break
        selected.append(name)
        cum += kl
        if len(selected) >= int(max_tensors) or cum >= target:
            break
    return selected


def _left_mul_h(h: torch.Tensor | None, mat: torch.Tensor) -> torch.Tensor:
    if h is None:
        return mat
    if h.ndim == 1:
        return h.unsqueeze(1) * mat
    return h @ mat


def _right_mul_h(mat: torch.Tensor, h: torch.Tensor | None) -> torch.Tensor:
    if h is None:
        return mat
    if h.ndim == 1:
        return mat * h.unsqueeze(0)
    return mat @ h


def _left_solve_h(h_reg: torch.Tensor | None, mat: torch.Tensor) -> torch.Tensor:
    if h_reg is None:
        return mat
    if h_reg.ndim == 1:
        return mat / h_reg.clamp(min=1e-12).unsqueeze(1)
    return torch.linalg.solve(h_reg, mat)


def _right_solve_h(mat: torch.Tensor, h_reg: torch.Tensor | None) -> torch.Tensor:
    if h_reg is None:
        return mat
    if h_reg.ndim == 1:
        return mat / h_reg.clamp(min=1e-12).unsqueeze(0)
    # Solve X @ H_reg = mat  <=>  H_reg^T @ X^T = mat^T
    return torch.linalg.solve(h_reg.T, mat.T).T


def _damped_h(h: torch.Tensor | None, lam: float, dim: int, device: torch.device) -> torch.Tensor | None:
    if h is None:
        return None
    if h.ndim == 1:
        h_pos = h.clamp(min=0.0)
        mean_d = float(h_pos.mean().item())
        ridge = max(float(lam) * max(mean_d, 1e-12), 1e-12)
        return h_pos + ridge
    h_sym = 0.5 * (h + h.T)
    mean_d = float(torch.diagonal(h_sym).mean().item())
    ridge = max(float(lam) * max(mean_d, 1e-12), 1e-12)
    return h_sym + ridge * torch.eye(dim, dtype=torch.float64, device=device)


def _kron_norm(mat: torch.Tensor, h_in: torch.Tensor | None, h_out: torch.Tensor | None) -> float:
    hm = _right_mul_h(_left_mul_h(h_in, mat), h_out)
    val = float((mat * hm).sum().item())
    return math.sqrt(max(val, 0.0))


def compute_eptp_target_weight(
    w_orig: torch.Tensor,
    w_hat: torch.Tensor,
    grad_e2e: torch.Tensor,
    h_in: torch.Tensor | None,
    h_out: torch.Tensor | None = None,
    *,
    eta: float = 1.0,
    lambda_in: float = 0.05,
    lambda_out: float = 0.05,
    trust_ratio: float = 0.35,
    n_eff_in: float | None = None,
    n_eff_out: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute Kronecker-preconditioned proximal target weight W* for selective trellis re-packing.

    Subtracts the local quadratic PTQ gradient G_loc = H_in (W_hat - W_orig) H_out from grad_e2e
    so well-fit layers receive zero drift, then applies a trust-region-bounded Newton step:
        W* = W_orig - eta * (H_in + lam_in I)^-1 G_res (H_out + lam_out I)^-1.
    """
    if w_orig.ndim != 2 or w_hat.shape != w_orig.shape or grad_e2e.shape != w_orig.shape:
        raise ValueError(
            f"Expected matching 2D tensors; got w_orig={tuple(w_orig.shape)}, "
            f"w_hat={tuple(w_hat.shape)}, grad_e2e={tuple(grad_e2e.shape)}"
        )

    device = w_orig.device
    d_in, d_out = w_orig.shape
    w0 = w_orig.detach().to(torch.float64)
    wh = w_hat.detach().to(device=device, dtype=torch.float64)
    g_e2e = grad_e2e.detach().to(device=device, dtype=torch.float64)

    hi64: torch.Tensor | None = None
    if h_in is not None:
        hi64 = h_in.detach().to(device=device, dtype=torch.float64)
        if hi64.ndim == 2:
            if hi64.shape != (d_in, d_in):
                raise ValueError(f"h_in shape {tuple(hi64.shape)} != ({d_in}, {d_in})")
            if n_eff_in is not None:
                hi64 = shrink_lw_qis(hi64, float(n_eff_in), rank_guard=1e-4)
            else:
                hi64 = 0.5 * (hi64 + hi64.T)
        elif hi64.ndim == 1 and hi64.shape[0] != d_in:
            raise ValueError(f"1D h_in length {hi64.shape[0]} != {d_in}")

    ho64: torch.Tensor | None = None
    if h_out is not None:
        ho64 = h_out.detach().to(device=device, dtype=torch.float64)
        if ho64.ndim == 2:
            if ho64.shape != (d_out, d_out):
                raise ValueError(f"h_out shape {tuple(ho64.shape)} != ({d_out}, {d_out})")
            if n_eff_out is not None:
                ho64 = shrink_lw_qis(ho64, float(n_eff_out), rank_guard=1e-4)
            else:
                ho64 = 0.5 * (ho64 + ho64.T)
        elif ho64.ndim == 1 and ho64.shape[0] != d_out:
            raise ValueError(f"1D h_out length {ho64.shape[0]} != {d_out}")

    err = wh - w0
    g_loc = _right_mul_h(_left_mul_h(hi64, err), ho64)
    g_res = g_e2e - g_loc
    res_grad_norm = float(torch.linalg.norm(g_res).item())

    err_norm_h = _kron_norm(err, hi64, ho64)
    if res_grad_norm <= 1e-15 or float(eta) == 0.0:
        return w_orig.detach().clone(), {
            "clipped": False,
            "step_norm_h": 0.0,
            "err_norm_h": err_norm_h,
            "res_grad_norm": res_grad_norm,
        }

    hi_reg = _damped_h(hi64, lambda_in, d_in, device)
    ho_reg = _damped_h(ho64, lambda_out, d_out, device)
    delta_w = -float(eta) * _right_solve_h(_left_solve_h(hi_reg, g_res), ho_reg)
    step_norm_h = _kron_norm(delta_w, hi64, ho64)

    clipped = False
    if err_norm_h > 1e-12 and float(trust_ratio) > 0.0:
        cap = float(trust_ratio) * err_norm_h
        if step_norm_h > cap:
            delta_w = delta_w * (cap / max(step_norm_h, 1e-18))
            step_norm_h = cap
            clipped = True

    w_star = (w0 + delta_w).to(w_orig.dtype)
    return w_star, {
        "clipped": clipped,
        "step_norm_h": step_norm_h,
        "err_norm_h": err_norm_h,
        "res_grad_norm": res_grad_norm,
    }


def run_selective_eptp_repack(
    selected_keys: list[str],
    *,
    get_state_fn: Callable[[str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]],
    repack_fn: Callable[[str, torch.Tensor], Any],
    eval_val_kld_fn: Callable[[], float],
    eta: float = 1.0,
    lambda_in: float = 0.05,
    lambda_out: float = 0.05,
    trust_ratio: float = 0.35,
) -> dict[str, Any]:
    """Selectively re-pack `selected_keys` against EPTP proximal targets with strict monotonic val rollback."""
    best_kld = float(eval_val_kld_fn())
    initial_kld = best_kld
    accepted_keys: list[str] = []
    rejected_keys: list[str] = []
    meta_by_key: dict[str, dict[str, Any]] = {}

    for key in selected_keys:
        w_orig, w_hat, grad_e2e, h_in, h_out = get_state_fn(key)
        w_star, meta = compute_eptp_target_weight(
            w_orig,
            w_hat,
            grad_e2e,
            h_in,
            h_out,
            eta=eta,
            lambda_in=lambda_in,
            lambda_out=lambda_out,
            trust_ratio=trust_ratio,
        )
        meta_by_key[key] = meta
        if meta["step_norm_h"] <= 1e-15:
            rejected_keys.append(key)
            continue

        backup = repack_fn(key, w_star)
        cand_kld = float(eval_val_kld_fn())
        if cand_kld < best_kld:
            best_kld = cand_kld
            accepted_keys.append(key)
        else:
            # Roll back via optional restore callable returned by repack_fn.
            if callable(backup):
                backup()
            rejected_keys.append(key)

    return {
        "initial_kld": initial_kld,
        "final_kld": best_kld,
        "accepted_keys": accepted_keys,
        "rejected_keys": rejected_keys,
        "meta_by_key": meta_by_key,
    }


def _atomic_update_shard(shard_path: Any, updates: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Atomically replace selected tensors in a safetensors shard, returning backups for rollback."""
    import os
    import tempfile
    from pathlib import Path

    from safetensors import safe_open
    from safetensors.torch import save_file

    path = Path(shard_path)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        for k in f.keys():  # noqa: SIM118
            tensors[k] = f.get_tensor(k)
    backup = {k: tensors[k].clone() for k in updates if k in tensors}
    for k, v in updates.items():
        tensors[k] = v.detach().cpu().contiguous()

    fd, tmp_name = tempfile.mkstemp(prefix=".eptp_", suffix=".safetensors", dir=str(path.parent))
    os.close(fd)
    try:
        save_file(tensors, tmp_name, metadata=metadata if metadata else None)
        os.replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return backup


def _load_hout_for_key(hessians_dir: Any, key: str) -> torch.Tensor | None:
    """Load optional hout_diag (preferred) or unpacked hout matrix for a tensor key."""
    from pathlib import Path

    if hessians_dir is None:
        return None
    hpath = Path(hessians_dir) / f"{key}.safetensors"
    if not hpath.is_file():
        return None
    try:
        from safetensors import safe_open

        with safe_open(str(hpath), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if "hout_diag" in keys:
                return f.get_tensor("hout_diag").float()
            if "hout" in keys:
                from .hessian import unpack_upper_tri

                packed = f.get_tensor("hout").float()
                n = int(round((math.sqrt(1.0 + 8.0 * packed.numel()) - 1.0) / 2.0))
                if n * (n + 1) // 2 == packed.numel():
                    return unpack_upper_tri(packed, n)
    except Exception:
        return None
    return None


def run_exl3_eptp_job(
    out_dir: Any,
    ref_dir: Any,
    *,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    hessians_dir: Any = None,
    max_tensors: int = 48,
    min_kl_share: float = 0.75,
    eta: float = 1.0,
    trust_ratio: float = 0.35,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    """Run selective Stage 4.5 EPTP re-packing on a stock EXL3 checkpoint with strict val rollback."""
    import gc
    from pathlib import Path

    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    from .polish import (
        _chunked_kl_per_token,
        _extract_logit_scaling,
        _reconstruct_exl3_unit_weight,
        chunked_skewed_fkl,
        load_shard_map,
    )

    if not train_batches or not val_batches:
        return {"applied": False, "accepted_keys": [], "rejected_keys": [], "reason": "empty_batches"}

    from exllamav3.modules.quant.exl3_lib import quantize as exl3_q  # type: ignore[import-not-found]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    root = Path(out_dir)
    shard_map = load_shard_map(root)
    shard_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _load_key(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_cache:
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                shard_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        return shard_cache[rel].get(key)

    model = AutoModelForCausalLM.from_pretrained(
        str(ref_dir),
        torch_dtype=torch.float16,
        device_map={"": dev},
        trust_remote_code=True,
    )
    model.eval()
    eff_out_mult, eff_softcap = _extract_logit_scaling(getattr(model, "config", None))
    lm_head_w = model.get_output_embeddings().weight.detach().to(torch.float16).to(dev).clone()

    def _get_pre_head(batch: torch.Tensor) -> torch.Tensor:
        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
        base = getattr(model, "model", getattr(model, "transformer", None))
        if base is not None:
            out = base(input_ids=ids, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        return out.hidden_states[-1]

    with torch.no_grad():
        teacher_train_h = [_get_pre_head(b).detach().to(torch.float16).cpu() for b in train_batches]
        teacher_val_h = [_get_pre_head(b).detach().to(torch.float16).cpu() for b in val_batches]

    # Swap quantized EXL3 weights into the reference model, saving BF16/FP16 originals on CPU.
    orig_w_cpu: dict[str, torch.Tensor] = {}
    q_meta: dict[str, tuple[float, bool, bool]] = {}
    linears: dict[str, torch.nn.Linear] = {}
    for name, mod in model.named_modules():
        if not name or "lm_head" in name or "embed_tokens" in name:
            continue
        if not isinstance(mod, torch.nn.Linear) or f"{name}.trellis" not in shard_map:
            continue
        trellis = _load_key(f"{name}.trellis")
        suh = _load_key(f"{name}.suh")
        svh = _load_key(f"{name}.svh")
        if trellis is None or suh is None or svh is None:
            continue
        k_bits = float(trellis.shape[2]) / 16.0
        mcg = _load_key(f"{name}.mcg") is not None
        mul1 = (_load_key(f"{name}.mul1") is not None) or (not mcg)
        orig_w_cpu[name] = mod.weight.detach().to(torch.float16).cpu().clone()
        q_meta[name] = (k_bits, mcg, mul1)
        linears[name] = mod
        with torch.no_grad():
            w_unit = _reconstruct_exl3_unit_weight(
                trellis.to(dev),
                suh.to(dev),
                k_bits=k_bits,
                mcg=mcg,
                mul1=mul1,
            )
            w_q = (w_unit * svh.to(device=dev, dtype=torch.float16).unsqueeze(1)).to(mod.weight.dtype)
            mod.weight.data.copy_(w_q)

    if not linears:
        shard_cache.clear()
        gc.collect()
        return {"applied": False, "accepted_keys": [], "rejected_keys": [], "reason": "no_exl3_linears"}

    # Capture E2E FKL gradients and input second-moment diagonals H_in_diag across train_batches.
    x_sq_acc: dict[str, torch.Tensor] = {}
    x_obs: dict[str, int] = {}
    grad_acc: dict[str, torch.Tensor] = {}
    hooks: list[Any] = []
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in linears.items():
        mod.weight.requires_grad_(True)

        def _make_in_hook(lname: str):
            def _hook(_m: Any, inputs: tuple[Any, ...], _out: Any) -> None:
                if inputs and isinstance(inputs[0], torch.Tensor):
                    x = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
                    sq = (x * x).mean(dim=0).cpu()
                    x_sq_acc[lname] = sq if lname not in x_sq_acc else (x_sq_acc[lname] + sq)
                    x_obs[lname] = x_obs.get(lname, 0) + 1

            return _hook

        hooks.append(mod.register_forward_hook(_make_in_hook(name)))

    try:
        n_train = max(1, len(train_batches))
        for idx, b in enumerate(train_batches):
            model.zero_grad(set_to_none=True)
            h_s = _get_pre_head(b)
            h_t = teacher_train_h[idx].to(dev)
            loss = chunked_skewed_fkl(
                h_s,
                h_t,
                lm_head_w,
                alpha=0.1,
                chunk_size=chunk_size,
                output_multiplier=eff_out_mult,
                final_logit_softcapping=eff_softcap,
            )
            loss.backward()
            for name, mod in linears.items():
                if mod.weight.grad is not None:
                    g = mod.weight.grad.detach().to(torch.float32).cpu() / float(n_train)
                    grad_acc[name] = g if name not in grad_acc else (grad_acc[name] + g)
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        for mod in linears.values():
            mod.weight.requires_grad_(False)

    # Estimate per-tensor KL contribution |<grad_e2e, W_hat - W_orig>| and rank.
    tensor_kl: dict[str, float] = {}
    for name, mod in linears.items():
        if name not in grad_acc:
            continue
        w_hat_cpu = mod.weight.detach().to(torch.float32).cpu()
        w_orig_cpu = orig_w_cpu[name].to(torch.float32)
        tensor_kl[name] = float((grad_acc[name] * (w_hat_cpu - w_orig_cpu)).sum().abs().item())

    selected = select_top_kl_tensors(tensor_kl, max_tensors=max_tensors, min_kl_share=min_kl_share)

    def _eval_val_kld() -> float:
        vals: list[float] = []
        with torch.no_grad():
            for idx, b in enumerate(val_batches):
                h_s = _get_pre_head(b)
                h_t = teacher_val_h[idx].to(dev)
                vals.append(
                    _chunked_kl_per_token(
                        h_s,
                        h_t,
                        lm_head_w,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    ).mean().item()
                )
        return float(sum(vals) / max(1, len(vals)))

    def _get_state(key: str):
        mod = linears[key]
        w_orig = orig_w_cpu[key].T.contiguous().float()
        w_hat = mod.weight.detach().to(torch.float32).cpu().T.contiguous()
        g_e2e = grad_acc[key].T.contiguous().float()
        h_in_d = (x_sq_acc[key] / float(max(1, x_obs.get(key, 1)))).clamp(min=1e-12) if key in x_sq_acc else None
        h_out = _load_hout_for_key(hessians_dir, key)
        return w_orig, w_hat, g_e2e, h_in_d, h_out

    def _repack(key: str, w_star: torch.Tensor):
        mod = linears[key]
        prev_w = mod.weight.data.detach().clone()
        k_bits, mcg, mul1 = q_meta[key]
        d_in = int(w_star.shape[0])
        h_in_d = (x_sq_acc[key] / float(max(1, x_obs.get(key, 1)))).clamp(min=1e-12) if key in x_sq_acc else torch.ones((d_in,), dtype=torch.float32)
        h_mat = torch.diag(h_in_d).to(device=dev, dtype=torch.float32)
        h_data = {"H": h_mat, "count": 1, "finalized": False, "device": dev}
        quant_args: dict[str, Any] = {
            "K": int(round(k_bits)) if abs(k_bits - round(k_bits)) < 1e-6 else float(k_bits),
            "devices": [dev.index if dev.index is not None else 0],
            "codebook": "mul1" if mul1 else "mcg",
            "sigma_reg": 0.025,
            "apply_out_scales": True,
            "mcg": mcg,
            "mul1": mul1,
        }
        h_out = _load_hout_for_key(hessians_dir, key)
        if h_out is not None and h_out.ndim == 1:
            quant_args["out_hessian_diag"] = h_out.to(dev)
        elif h_out is not None and h_out.ndim == 2:
            quant_args["H_out"] = h_out.to(dev)
            quant_args["out_hessian_diag"] = torch.diagonal(h_out).to(dev)

        w_q_kn, _proxy, q_tensors = exl3_q.quantize_exl3(
            w_star.to(device=dev, dtype=torch.float32).contiguous(),
            h_data,
            quant_args,
            return_weight_q=True,
        )
        with torch.no_grad():
            mod.weight.data.copy_(w_q_kn.T.to(device=dev, dtype=mod.weight.dtype))

        rel = shard_map[f"{key}.trellis"]
        shard_path = root / rel
        updates: dict[str, torch.Tensor] = {}
        for suffix in ("trellis", "suh", "svh"):
            if suffix in q_tensors:
                updates[f"{key}.{suffix}"] = q_tensors[suffix]
        backup = _atomic_update_shard(shard_path, updates)

        def _restore() -> None:
            with torch.no_grad():
                mod.weight.data.copy_(prev_w)
            _atomic_update_shard(shard_path, backup)

        return _restore

    try:
        res = run_selective_eptp_repack(
            selected,
            get_state_fn=_get_state,
            repack_fn=_repack,
            eval_val_kld_fn=_eval_val_kld,
            eta=eta,
            trust_ratio=trust_ratio,
        )
    finally:
        shard_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "applied": bool(res["accepted_keys"]),
        "reason": "improved" if res["accepted_keys"] else "no_improvement",
        "selected_count": len(selected),
        **res,
    }


__all__ = [
    "compute_eptp_target_weight",
    "run_exl3_eptp_job",
    "run_selective_eptp_repack",
    "select_top_kl_tensors",
]
