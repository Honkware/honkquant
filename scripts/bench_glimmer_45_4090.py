#!/usr/bin/env python3
"""Self-contained RTX 4090 (24 GB) A/B benchmark for Muse-Glimmer-1.5-30B at 4.5 bpw.

Stages:
  A. Recipe: Two-level MILP recipe from prep bundle (block_kl.json + hout_diag),
     or stock uniform fallback when --prep-dir is omitted.
  B. Stage 4 EXL3 convert: pack-llama P0/P1 + Phase 1 hooks (eh14, overflow guard,
     Kronecker refit, Sinkhorn-Fisher, low-kurtosis sign search, CholeskyCache,
     packed-H_o V<->O diagonal balancing, salience suh, slab out scales, hot-first).
  C. Phase 2 Closed-Form Block Ridge Polish (< 4 GB VRAM): module-streamed BF16 vs
     EXL3 comparison on 32 FineWeb-Edu sequences (24 train / 8 val), solving
     solve_diagonal_ridge_fp16 on o_proj.svh and down_proj.svh into a copy
     (stage4_ridge_45) without mutating stage4_45.
  D. Eval: Unload GPU memory, run stock exllamav3 eval/qbench.py (wiki2 32x2048 +
     optional --trace-json), run 64-token greedy generation sanity check, print
     side-by-side table vs published Pub-45 baseline, and write summary_45_4090.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

# Allow running directly from a repo checkout without editable install.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pack_llama.allocate import build_two_level_tensor_milp_recipe  # noqa: E402
from pack_llama.contract import patch_tensors_in_place_batched, read_safetensors_header  # noqa: E402
from pack_llama.encode import (  # noqa: E402
    _ACTIVE_HOOKS,
    Exl3HookConfig,
    install_block_vo_hooks,
    install_exl3_hooks,
    remove_block_vo_hooks,
    remove_exl3_hooks,
)
from pack_llama.polish import load_shard_map, solve_diagonal_ridge_fp16  # noqa: E402
from pack_llama.runner import install_pack_llama_hooks  # noqa: E402
from pack_llama.specs import ArchTrait  # noqa: E402
from pack_llama.verify import detect_reasoning_loop  # noqa: E402

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# Published stock exllamav3 1.7.4 baseline (qb_pub_45.json, wiki2 32x2048 vs BF16 6.56361).
PUB_45_BASELINE: dict[str, float] = {
    "kld": 0.007955741137266159,
    "kld_median": 0.0025878651067614555,
    "kld_p99": 0.09243311733007431,
    "ppl": 6.594539262950648,
    "bpw_layer": 4.503623226740249,
    "vram_gb": 14.13314950838685,
}

_DECODER_LINEAR_RE = re.compile(
    r"^(model\.language_model\.layers\.\d+\.(?:self_attn|mlp)\.[a-z0-9_]+_proj)\.weight$"
)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_prep_dir(prep_dir: Path | None) -> Path | None:
    if prep_dir is None:
        return None
    if (prep_dir / "block_kl.json").is_file():
        return prep_dir
    nested = prep_dir / "work" / "glimmer_25_blockkl"
    if (nested / "block_kl.json").is_file():
        return nested
    return None


def _resolve_qbench_py(exllamav3_dir: Path | None) -> Path:
    candidates: list[Path] = []
    if exllamav3_dir is not None:
        candidates.append(exllamav3_dir / "eval" / "qbench.py")
    try:
        import exllamav3  # type: ignore[import-not-found]

        pkg_root = Path(exllamav3.__file__).resolve().parents[1]
        candidates.append(pkg_root / "eval" / "qbench.py")
    except Exception:
        pass
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not locate exllamav3/eval/qbench.py; pass --exllamav3-dir explicitly."
    )


def _inspect_decoder_tensor_numels(ref_dir: Path) -> dict[str, int]:
    """Read safetensors headers only (zero weight loading) to collect decoder linear numels."""
    idx_path = ref_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        shard_files = sorted(set(str(v) for v in wmap.values()))
    else:
        shard_files = ["model.safetensors"]

    tensor_numels: dict[str, int] = {}
    for rel in shard_files:
        header, _ = read_safetensors_header(ref_dir / rel)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            m = _DECODER_LINEAR_RE.match(key)
            if not m:
                continue
            shape = meta.get("shape", [])
            if len(shape) == 2:
                tensor_numels[m.group(1)] = int(shape[0]) * int(shape[1])
    return tensor_numels


def _stage_a_build_recipe(
    ref_dir: Path,
    prep_root: Path | None,
    recipe_path: Path,
    *,
    bpw: float,
    head_bits: int,
) -> tuple[Path | None, Path | None, dict[str, Any]]:
    """Build two-level MILP recipe from prep bundle, or return (None, None, meta) for uniform."""
    if prep_root is None:
        return None, None, {"mode": "uniform_fallback", "reason": "no --prep-dir with block_kl.json"}

    block_kl_path = prep_root / "block_kl.json"
    hout_dir = prep_root / "hout_diag"
    if not block_kl_path.is_file() or not hout_dir.is_dir():
        return None, None, {
            "mode": "uniform_fallback",
            "reason": f"missing block_kl.json or hout_diag under {prep_root}",
        }

    from safetensors import safe_open

    raw_bkl = json.loads(block_kl_path.read_text(encoding="utf-8"))
    block_kl: dict[str, float] = {str(k): float(v) for k, v in raw_bkl["block_kl"].items()}
    tensor_numels = _inspect_decoder_tensor_numels(ref_dir)
    if not tensor_numels:
        return None, None, {
            "mode": "uniform_fallback",
            "reason": f"no decoder linear weights matched in {ref_dir}",
        }

    hin_diag_path = prep_root / "hin_diag_416.pt"
    hin_map: dict[str, torch.Tensor] = {}
    if hin_diag_path.is_file():
        loaded_hin = torch.load(str(hin_diag_path), map_location="cpu", weights_only=True)
        if isinstance(loaded_hin, dict):
            hin_map = {str(k): v for k, v in loaded_hin.items() if isinstance(v, torch.Tensor)}

    tensor_fisher_sens: dict[str, float] = {}
    for tname, numel in tensor_numels.items():
        ho_path = hout_dir / f"{tname}.safetensors"
        ho_mean = 1.0
        if ho_path.is_file():
            with safe_open(str(ho_path), framework="pt", device="cpu") as f:
                if "hout_diag" in f.keys():  # noqa: SIM118
                    t_ho = f.get_tensor("hout_diag").float()
                    ho_mean = max(float(t_ho.abs().mean().item()), 1e-12)
        hi_mean = 1.0
        if tname in hin_map:
            hi_mean = max(float(hin_map[tname].float().abs().mean().item()), 1e-12)
        tensor_fisher_sens[tname] = max(ho_mean * hi_mean * float(numel), 1e-12)

    allowed_bits = (3.5, 4.0, 4.5, 5.0, 6.0)
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    _recipe, sol, _ = build_two_level_tensor_milp_recipe(
        block_kl,
        tensor_numels,
        tensor_fisher_sens,
        target_bpw=float(bpw),
        probe_bpw=2.5,
        head_bits=int(head_bits),
        allowed_bits=allowed_bits,
        out_path=recipe_path,
    )
    hist: dict[str, int] = {}
    for bval in sol.bits_by_group.values():
        k_str = f"{float(bval):.1f}"
        hist[k_str] = hist.get(k_str, 0) + 1
    meta = {
        "mode": "two_level_milp",
        "recipe_path": str(recipe_path),
        "hout_diag_dir": str(hout_dir),
        "num_tensors": len(tensor_numels),
        "used_hin_diag": len(hin_map),
        "total_bits": float(sol.total_bits),
        "head_bits": int(sol.head_bits),
        "rel_gain": float(sol.rel_gain),
        "bit_hist": dict(sorted(hist.items())),
    }
    return recipe_path, hout_dir, meta


def _stage_b_convert_exl3(
    ref_dir: Path,
    work_dir: Path,
    out_dir: Path,
    *,
    bpw: float,
    head_bits: int,
    devices: str,
    recipe_path: Path | None,
    hout_diag_dir: Path | None,
) -> dict[str, Any]:
    """Run Stage 4 stock exllamav3 conversion with all pack-llama Phase 1 + P0/P1 hooks."""
    from exllamav3.conversion import convert_model  # type: ignore[import-not-found]
    from exllamav3.modules.quant import exl3 as exl3_linear_mod  # type: ignore[import-not-found]
    from exllamav3.modules.quant.exl3_lib import quantize as exl3_quantize  # type: ignore[import-not-found]

    stage4_work = work_dir / "stage4_work"
    stage4_work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = [
        "-i", str(ref_dir),
        "-w", str(stage4_work),
        "-o", str(out_dir),
        "-hb", str(head_bits),
        "-cb", "mul1",
        "-d", str(devices),
    ]
    if recipe_path is not None and hout_diag_dir is not None:
        argv += ["-rcp", str(recipe_path), "-hess", str(hout_diag_dir), "-h1", "--out_scales", "yaqa"]
    else:
        argv += ["-b", str(bpw), "--out_scales", "auto"]

    c_args = convert_model.parser.parse_args(argv)
    in_args, job_state, ok, err = convert_model.prepare(c_args)
    if not ok:
        raise RuntimeError(f"exllamav3 convert_model.prepare failed: {err}")

    hook_cfg = Exl3HookConfig(
        enable_eh14=True,
        enable_overflow_guard=True,
        enable_kron_refit=True,
        enable_sinkhorn_fisher=True,
        enable_sign_search=True,
        sign_search_trials=6,
        enable_cholesky_cache=True,
        traits=ArchTrait.HAS_ATTN_GATE,
    )
    t0 = time.perf_counter()
    exl3_hooked = install_exl3_hooks(hook_cfg, target_module=exl3_quantize)
    vo_handle = install_block_vo_hooks(convert_model, traits=ArchTrait.HAS_ATTN_GATE)
    pl_handle = install_pack_llama_hooks(
        exl3_quantize,
        exl3_linear_mod,
        enable_salience_suh=True,
        enable_slab_out_scales=True,
        enable_hot_first=True,
        enable_two_sided_refit=True,
        enable_fp16_gauge_balance=True,
    )
    hook_stats: dict[str, Any] = {}
    chol_stats: dict[str, Any] = {}
    try:
        convert_model.main(in_args, job_state)
    finally:
        entry = _ACTIVE_HOOKS.get(id(exl3_quantize))
        if entry is not None:
            hook_stats = dict(entry.get("calls", {}))
            cache = entry.get("cholesky_cache")
            if cache is not None and hasattr(cache, "stats"):
                chol_stats = dict(cache.stats())
        if callable(pl_handle.get("remove")):
            pl_handle["remove"]()
        remove_block_vo_hooks(convert_model, vo_handle)
        remove_exl3_hooks(target_module=exl3_quantize)
        _clear_cuda()

    elapsed_s = time.perf_counter() - t0
    return {
        "elapsed_s": elapsed_s,
        "argv": argv,
        "exl3_hooked": exl3_hooked,
        "hook_stats": hook_stats,
        "cholesky_cache_stats": chol_stats,
        "vo_stats": dict(vo_handle.get("stats", {})),
        "pl_stats": dict(pl_handle.get("stats", {})),
    }


def _load_or_build_ridge_calib(
    ref_dir: Path,
    work_dir: Path,
    num_seqs: int,
    seq_len: int,
) -> list[torch.Tensor]:
    """Load cached FineWeb-Edu sequences or stream them once with the model tokenizer."""
    cache_path = work_dir / f"calib_ridge_{num_seqs}x{seq_len}.pt"
    if cache_path.is_file():
        loaded = torch.load(str(cache_path), map_location="cpu", weights_only=True)
        if isinstance(loaded, list) and len(loaded) >= num_seqs:
            return [t.clone() for t in loaded[:num_seqs]]

    from datasets import load_dataset
    from exllamav3 import Config, Tokenizer  # type: ignore[import-not-found]

    ref_cfg = Config.from_directory(str(ref_dir))
    tok = Tokenizer.from_config(ref_cfg)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf: list[int] = []
    seqs: list[torch.Tensor] = []
    for row in ds:
        text = str(row.get("text", ""))
        if len(text) < 400:
            continue
        ids = tok.encode(text, encode_special_tokens=False)
        if isinstance(ids, torch.Tensor):
            ids = ids.view(-1).tolist()
        if len(ids) < 64:
            continue
        buf.extend(ids)
        while len(buf) >= seq_len and len(seqs) < num_seqs:
            seqs.append(torch.tensor(buf[:seq_len], dtype=torch.long).unsqueeze(0))
            buf = buf[seq_len:]
        if len(seqs) >= num_seqs:
            break

    if len(seqs) < num_seqs:
        raise RuntimeError(f"Only collected {len(seqs)}/{num_seqs} calibration sequences of len {seq_len}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(seqs, str(cache_path))
    return seqs


def _find_target_linears(module: Any) -> dict[str, Any]:
    from exllamav3.modules import Linear  # type: ignore[import-not-found]

    targets: dict[str, Any] = {}
    stack = [module]
    while stack:
        m = stack.pop()
        if isinstance(m, Linear):
            key = str(getattr(m, "key", ""))
            if key.endswith(".o_proj") or key.endswith(".down_proj"):
                targets[key] = m
        stack.extend(getattr(m, "modules", []))
    return targets


def _run_module_rows(
    module: Any,
    states: list[Any],
    params_rows: list[dict[str, Any]],
    rows: list[torch.Tensor],
    instance: Any,
    *,
    capture_keys: set[str] | None = None,
) -> tuple[list[Any], dict[str, list[torch.Tensor]]]:
    """Run one loaded exllamav3 module over all CPU-staged rows, optionally capturing linear outputs."""
    captured: dict[str, list[torch.Tensor]] = {k: [] for k in capture_keys} if capture_keys else {}
    orig_fwds: list[tuple[Any, Any]] = []
    if capture_keys:
        tmap = _find_target_linears(module)
        for key in capture_keys:
            lin = tmap.get(key)
            if lin is None:
                continue
            orig_fwd = lin.forward
            orig_fwds.append((lin, orig_fwd))

            def _make_wrap(fn: Any, k_name: str):
                def _wrap(x: torch.Tensor, params: dict[str, Any], out_dtype: torch.dtype | None = None):
                    y = fn(x, params, out_dtype) if out_dtype is not None else fn(x, params)
                    captured[k_name].append(y.detach().to(torch.float16).cpu())
                    return y

                return _wrap

            lin.forward = _make_wrap(orig_fwd, key)

    next_states: list[Any] = []
    try:
        for r in range(len(states)):
            params = params_rows[r]
            params.setdefault("input_ids", rows[r])
            params["layer_instance"] = instance
            x = module.prepare_for_device(states[r], params)
            y = module.forward(x, params)
            if torch.is_tensor(y):
                y = y.detach().to("cpu").clone()
            next_states.append(y)
            del x
    finally:
        for lin, orig_fwd in orig_fwds:
            lin.forward = orig_fwd
    return next_states, captured


def _stage_c_block_ridge_polish(
    ref_dir: Path,
    work_dir: Path,
    stage4_dir: Path,
    ridge_dir: Path,
    *,
    num_seqs: int,
    num_train: int,
    seq_len: int,
    ridge_lambda: float,
    max_rel_step: float,
) -> dict[str, Any]:
    """Phase 2 Closed-Form Block Ridge Polish (< 4 GB VRAM), writing to ridge_dir copy."""
    from exllamav3 import Config, Model  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seqs = _load_or_build_ridge_calib(ref_dir, work_dir, num_seqs=num_seqs, seq_len=seq_len)
    n_train = max(1, min(int(num_train), len(seqs) - 1))

    shard_map = load_shard_map(stage4_dir)
    ref_cfg = Config.from_directory(str(ref_dir))
    ref_model = Model.from_config(ref_cfg)
    q_cfg = Config.from_directory(str(stage4_dir))
    q_model = Model.from_config(q_cfg)

    ref_steps = ref_model.fwd_modules
    q_steps = q_model.fwd_modules
    n_steps = min(len(ref_steps), len(q_steps))

    ref_params = [{} for _ in seqs]
    q_params = [{} for _ in seqs]
    ref_states = [ref_model.prepare_inputs(r, p) for r, p in zip(seqs, ref_params, strict=True)]
    q_states = [q_model.prepare_inputs(r, p) for r, p in zip(seqs, q_params, strict=True)]

    accepted_updates: dict[str, torch.Tensor] = {}
    per_tensor: list[dict[str, Any]] = []
    accepted_count = 0
    rejected_count = 0

    with torch.inference_mode():
        for idx in range(n_steps):
            ref_mod, ref_inst, _ = ref_steps[idx]
            q_mod, q_inst, _ = q_steps[idx]

            # Skip lm_head (last module).
            if idx == n_steps - 1:
                break

            ref_targets = _find_target_linears(ref_mod)
            q_targets = _find_target_linears(q_mod)
            common_keys = sorted(
                k for k in ref_targets if k in q_targets and f"{k}.svh" in shard_map
            )
            cap_set = set(common_keys) if common_keys else None

            ref_cfg.stc.begin_deferred_load()
            ref_mod.load(device if not ref_mod.caps.get("prefer_cpu") else "cpu")
            ref_cfg.stc.end_deferred_load()
            ref_states, ref_cap = _run_module_rows(
                ref_mod, ref_states, ref_params, seqs, ref_inst, capture_keys=cap_set
            )
            ref_mod.unload()
            ref_cfg.stc.close()
            _clear_cuda()

            q_cfg.stc.begin_deferred_load()
            q_mod.load(device if not q_mod.caps.get("prefer_cpu") else "cpu")
            q_cfg.stc.end_deferred_load()
            new_q_states, q_cap = _run_module_rows(
                q_mod, q_states, q_params, seqs, q_inst, capture_keys=cap_set
            )

            layer_changed = False
            for key in common_keys:
                q_lin = q_targets[key]
                inner = getattr(q_lin, "inner", q_lin)
                svh = getattr(inner, "svh", None)
                if svh is None or len(ref_cap.get(key, [])) < len(seqs) or len(q_cap.get(key, [])) < len(seqs):
                    continue
                yr_tr = torch.cat(ref_cap[key][:n_train], dim=0).reshape(-1, svh.numel())
                yq_tr = torch.cat(q_cap[key][:n_train], dim=0).reshape(-1, svh.numel())
                yr_va = torch.cat(ref_cap[key][n_train:], dim=0).reshape(-1, svh.numel())
                yq_va = torch.cat(q_cap[key][n_train:], dim=0).reshape(-1, svh.numel())

                new_svh, meta = solve_diagonal_ridge_fp16(
                    yq_tr.to(device),
                    yr_tr.to(device),
                    base_scale=svh,
                    ridge_lambda=ridge_lambda,
                    max_rel_step=max_rel_step,
                    eval_y_quant=yq_va.to(device),
                    eval_y_ref=yr_va.to(device),
                )
                ok = bool(meta["accepted"] > 0.5)
                if ok:
                    accepted_count += 1
                    layer_changed = True
                    svh_16 = new_svh.detach().to(torch.float16).cpu()
                    accepted_updates[f"{key}.svh"] = svh_16
                    svh.copy_(svh_16.to(device=svh.device, dtype=svh.dtype))
                else:
                    rejected_count += 1
                per_tensor.append({"key": key, "accepted": ok, **meta})

            if layer_changed:
                # Re-run q_mod once with accepted svh updates so downstream layers see exact drift.
                new_q_states, _ = _run_module_rows(
                    q_mod, q_states, q_params, seqs, q_inst, capture_keys=None
                )
            q_states = new_q_states
            ref_cap.clear()
            q_cap.clear()
            q_mod.unload()
            q_cfg.stc.close()
            _clear_cuda()

    ref_model.unload()
    q_model.unload()
    del ref_model, q_model, ref_cfg, q_cfg, ref_states, q_states
    _clear_cuda()

    # Materialize stage4_ridge_45 via hardlinks for untouched files + copies for patched shards.
    by_shard: dict[str, dict[str, torch.Tensor]] = {}
    for tkey, tensor in accepted_updates.items():
        rel = shard_map[tkey]
        by_shard.setdefault(rel, {})[tkey] = tensor

    if ridge_dir.exists():
        shutil.rmtree(ridge_dir)
    ridge_dir.mkdir(parents=True, exist_ok=True)
    for src in stage4_dir.rglob("*"):
        rel = src.relative_to(stage4_dir)
        dst = ridge_dir / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if str(rel) in by_shard:
            shutil.copy2(src, dst)
        else:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    header_cache: dict[Path, tuple[dict[str, Any], int]] = {}
    for rel, updates in by_shard.items():
        patch_tensors_in_place_batched(ridge_dir / rel, updates, header_cache=header_cache)

    return {
        "elapsed_s": time.perf_counter() - t0,
        "num_seqs": len(seqs),
        "num_train": n_train,
        "num_val": len(seqs) - n_train,
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "patched_shards": sorted(by_shard.keys()),
        "per_tensor": per_tensor,
    }


def _run_qbench_suite(
    qbench_py: Path,
    yaml_path: Path,
    results_json: Path,
    payload: dict[str, Any],
    primary_dev: str,
) -> list[dict[str, Any]]:
    import yaml

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(qbench_py), str(yaml_path), "-d", str(primary_dev)],
        check=True,
    )
    if results_json.is_file():
        return json.loads(results_json.read_text(encoding="utf-8"))
    return []


def _run_gen_sanity(model_dir: Path, max_new_tokens: int = 64) -> dict[str, Any]:
    """Quick greedy 64-token generation check for finite logits and loop absence."""
    from exllamav3 import Config, Model, Tokenizer  # type: ignore[import-not-found]
    from exllamav3.cache import Cache  # type: ignore[import-not-found]

    prompt = "Explain why diagonal Hessian scaling helps low-bit LLM quantization in two sentences:"
    cfg = Config.from_directory(str(model_dir))
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens=256)
    model.load(progressbar=False)
    tok = Tokenizer.from_config(cfg)
    try:
        ids = tok.encode(prompt, encode_special_tokens=False)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        gen_ids: list[int] = []
        non_finite = False
        with torch.inference_mode():
            logits = model.forward(ids, params={"cache": cache})
            for _ in range(max_new_tokens):
                last = logits[:, -1, :]
                if not bool(torch.isfinite(last).all().item()):
                    non_finite = True
                    break
                nxt = int(torch.argmax(last, dim=-1).item())
                gen_ids.append(nxt)
                nxt_t = torch.tensor([[nxt]], dtype=torch.long)
                logits = model.forward(nxt_t, params={"cache": cache})
        text = tok.decode(torch.tensor(gen_ids, dtype=torch.long))
        if isinstance(text, list):
            text = text[0]
        looped = detect_reasoning_loop(gen_ids, ngram=8, min_repeats=3)
        return {
            "ok": (not non_finite) and (not looped) and len(gen_ids) > 0,
            "non_finite": non_finite,
            "looped": looped,
            "num_tokens": len(gen_ids),
            "preview": str(text)[:300],
        }
    finally:
        model.unload()
        del model, cache, cfg
        _clear_cuda()


def _print_comparison_table(title: str, results: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    header = f"{'Model':<20} {'BPW':>6} {'VRAM(GB)':>9} {'Mean KL':>10} {'Med KL':>10} {'p99 KL':>10} {'PPL':>8}"
    print(header)
    print("-" * len(header))
    print(
        f"{'Pub-45 (stock)':<20} "
        f"{PUB_45_BASELINE['bpw_layer']:>6.3f} "
        f"{PUB_45_BASELINE['vram_gb']:>9.3f} "
        f"{PUB_45_BASELINE['kld']:>10.6f} "
        f"{PUB_45_BASELINE['kld_median']:>10.6f} "
        f"{PUB_45_BASELINE['kld_p99']:>10.6f} "
        f"{PUB_45_BASELINE['ppl']:>8.4f}"
    )
    for row in results:
        lbl = str(row.get("label", ""))
        bpw = float(row.get("bpw_layer", 0.0))
        vram = float(row.get("vram_gb", 0.0))
        ppl = float(row.get("ppl", 0.0))
        kld = row.get("kld")
        if kld is None:
            print(f"{lbl:<20} {bpw:>6.3f} {vram:>9.3f} {'-':>10} {'-':>10} {'-':>10} {ppl:>8.4f}")
        else:
            k_med = float(row.get("kld_median", 0.0))
            k_p99 = float(row.get("kld_p99", 0.0))
            print(
                f"{lbl:<20} {bpw:>6.3f} {vram:>9.3f} {float(kld):>10.6f} "
                f"{k_med:>10.6f} {k_p99:>10.6f} {ppl:>8.4f}"
            )


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RTX 4090 4.5 bpw benchmark for Muse-Glimmer-1.5-30B")
    p.add_argument("--ref-dir", type=Path, required=True, help="BF16 Muse-Glimmer-1.5-30B directory")
    p.add_argument("--work-dir", type=Path, required=True, help="Working directory for caches/intermediates")
    p.add_argument("--out-dir", type=Path, required=True, help="Parent output directory")
    p.add_argument("--prep-dir", type=Path, default=None, help="Extracted glimmer_prep_bundle directory")
    p.add_argument("--bpw", type=float, default=4.5, help="Target bits per weight (default: 4.5)")
    p.add_argument("--head-bits", type=int, default=6, help="lm_head bits (default: 6)")
    p.add_argument("--devices", type=str, default="0", help="CUDA device list (default: 0)")
    p.add_argument("--exllamav3-dir", type=Path, default=None, help="Path to exllamav3 repo containing eval/qbench.py")
    p.add_argument("--trace-json", type=Path, default=None, help="Optional glimmer_trace.json for self-gen qbench")
    p.add_argument("--ridge-seqs", type=int, default=32)
    p.add_argument("--ridge-train", type=int, default=24)
    p.add_argument("--ridge-seq-len", type=int, default=1024)
    p.add_argument("--ridge-lambda", type=float, default=1e-2)
    p.add_argument("--ridge-max-step", type=float, default=0.05)
    p.add_argument("--skip-convert", action="store_true")
    p.add_argument("--skip-ridge", action="store_true")
    p.add_argument("--skip-qbench", action="store_true")
    p.add_argument("--skip-gen", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ref_dir = args.ref_dir.resolve()
    work_dir = args.work_dir.resolve()
    out_dir = args.out_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage4_dir = out_dir / "stage4_45"
    ridge_dir = out_dir / "stage4_ridge_45"
    summary_path = out_dir / "summary_45_4090.json"
    summary: dict[str, Any] = {
        "bpw": float(args.bpw),
        "head_bits": int(args.head_bits),
        "ref_dir": str(ref_dir),
        "pub_45_baseline": PUB_45_BASELINE,
    }

    # Stage A: Recipe
    prep_root = _resolve_prep_dir(args.prep_dir.resolve() if args.prep_dir else None)
    recipe_path, hout_diag_dir, recipe_meta = _stage_a_build_recipe(
        ref_dir,
        prep_root,
        work_dir / "recipe_45.yaml",
        bpw=args.bpw,
        head_bits=args.head_bits,
    )
    summary["recipe"] = recipe_meta
    print(f"[Stage A] mode={recipe_meta['mode']}")

    # Stage B: EXL3 Convert with hooks
    if not args.skip_convert:
        print("[Stage B] Running Stage 4 EXL3 conversion...")
        convert_meta = _stage_b_convert_exl3(
            ref_dir,
            work_dir,
            stage4_dir,
            bpw=args.bpw,
            head_bits=args.head_bits,
            devices=args.devices,
            recipe_path=recipe_path,
            hout_diag_dir=hout_diag_dir,
        )
        summary["stage4"] = convert_meta
        print(
            f"[Stage B] Done in {convert_meta['elapsed_s']:.1f}s | "
            f"vo_applied={convert_meta['vo_stats'].get('vo_applied', 0)} | "
            f"hooks={convert_meta['hook_stats']}"
        )
    else:
        print("[Stage B] Skipped (--skip-convert)")

    # Stage C: Closed-Form Block Ridge Polish
    ridge_ready = False
    if not args.skip_ridge:
        print("[Stage C] Running Phase 2 Closed-Form Block Ridge Polish...")
        ridge_meta = _stage_c_block_ridge_polish(
            ref_dir,
            work_dir,
            stage4_dir,
            ridge_dir,
            num_seqs=args.ridge_seqs,
            num_train=args.ridge_train,
            seq_len=args.ridge_seq_len,
            ridge_lambda=args.ridge_lambda,
            max_rel_step=args.ridge_max_step,
        )
        summary["ridge"] = ridge_meta
        ridge_ready = ridge_dir.is_dir()
        print(
            f"[Stage C] Done in {ridge_meta['elapsed_s']:.1f}s | "
            f"accepted={ridge_meta['accepted_count']} rejected={ridge_meta['rejected_count']}"
        )
    else:
        ridge_ready = ridge_dir.is_dir()
        print("[Stage C] Skipped (--skip-ridge)")

    # Stage D: Unload + qbench + Gen sanity
    _clear_cuda()
    primary_dev = str(args.devices).split(",")[0].strip() or "0"
    if not args.skip_qbench:
        qbench_py = _resolve_qbench_py(args.exllamav3_dir.resolve() if args.exllamav3_dir else None)
        models_spec: list[dict[str, Any]] = [
            {
                "label": "BF16 Ref",
                "group": "reference",
                "engine": "transformers",
                "source": str(ref_dir),
                "options": {"streaming": True},
            },
            {
                "label": "Stage4-45",
                "group": "stage4_45",
                "engine": "exllamav3",
                "source": str(stage4_dir),
            },
        ]
        if ridge_ready:
            models_spec.append(
                {
                    "label": "Stage4+Ridge-45",
                    "group": "stage4_ridge_45",
                    "engine": "exllamav3",
                    "source": str(ridge_dir),
                }
            )

        wiki2_json = out_dir / "qb_wiki2_45_4090.json"
        wiki2_payload = {
            "title": "Muse-Glimmer-1.5-30B 4.5bpw (4090 A/B)",
            "test_data": {"source": "wiki2", "rows": 32, "length": 2048, "stride": 2048},
            "tokenizer": {"source": str(ref_dir), "template": False},
            "logit_cache": {"dir": str(work_dir / "qb_cache_wiki2"), "max_size_gb": 50},
            "models": models_spec,
            "output": {"results": str(wiki2_json)},
        }
        wiki2_res = _run_qbench_suite(
            qbench_py, work_dir / "qbench_wiki2.yaml", wiki2_json, wiki2_payload, primary_dev
        )
        summary["qbench_wiki2"] = wiki2_res
        _print_comparison_table("WikiText-2 (32x2048) vs Pub-45", wiki2_res)

        if args.trace_json is not None and args.trace_json.is_file():
            trace_json = out_dir / "qb_trace_45_4090.json"
            trace_payload = {
                "title": "Muse-Glimmer-1.5-30B 4.5bpw Self-Gen Trace",
                "test_trace": str(args.trace_json.resolve()),
                "logit_cache": {"dir": str(work_dir / "qb_cache_trace"), "max_size_gb": 50},
                "models": models_spec,
                "output": {"results": str(trace_json)},
            }
            trace_res = _run_qbench_suite(
                qbench_py, work_dir / "qbench_trace.yaml", trace_json, trace_payload, primary_dev
            )
            summary["qbench_trace"] = trace_res
            _print_comparison_table("Self-Gen Trace", trace_res)
    else:
        print("[Stage D] Skipped qbench (--skip-qbench)")

    if not args.skip_gen:
        target_gen = ridge_dir if ridge_ready else stage4_dir
        print(f"[Stage D] Running 64-token greedy generation sanity on {target_gen.name}...")
        gen_meta = _run_gen_sanity(target_gen, max_new_tokens=64)
        summary["gen_sanity"] = gen_meta
        print(f"[Stage D] Gen ok={gen_meta['ok']} tokens={gen_meta['num_tokens']} looped={gen_meta['looped']}")

    summary_path.write_text(json.dumps(_sanitize_for_json(summary), indent=2), encoding="utf-8")
    print(f"\nSaved summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
