"""Calibrated, sensitivity-aware, .svh-polished DFly2 / DFly2-LC MTP optimizer.

Requires exllamav3 >= 1.7.6 for native DFly2-LC support (PR #846) and the MTP
draft cache_seqlens upload race fix. Reuses pack_llama.draft_opt OAS shrinkage
and hreg recommendation primitives.
"""

from __future__ import annotations

import contextlib
import gc
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from .draft_opt import optimal_shrink_hessian, recommend_hreg
from .traits import inspect_topology

# Held-out multi-domain calibration prompts (disjoint from exllamav3 eval/spec_decode.py).
DEFAULT_MTP_CAL_PROMPTS: tuple[tuple[str, bool, str], ...] = (
    # Coding (Python, Rust, TS, SQL, C++)
    ("code", False, "Write a Python function implementing an LRU cache with O(1) get and put using collections.OrderedDict, plus brief unit tests."),
    ("code", False, "Implement a lock-free single-producer single-consumer ring buffer in Rust with atomic Acquire/Release ordering."),
    ("code", False, "Write a TypeScript async retry helper with exponential backoff, jitter, and AbortSignal cancellation support."),
    ("code", False, "Write a PostgreSQL query using window functions and CTEs to compute 7-day rolling revenue retention per cohort."),
    ("code", False, "Write a C++20 coroutine generator yielding prime numbers lazily via a segmented sieve."),
    # Agentic / JSON / shell / debugging
    ("agentic", True, "You are debugging a Kubernetes pod stuck in CrashLoopBackOff with exit code 137. Outline the exact kubectl commands and JSON patch to diagnose and fix memory limits."),
    ("agentic", True, "Convert this incident timeline into a structured JSON report with fields: summary, root_cause, affected_services, timeline_events, remediation_steps. Service auth-api spiked to 99% p99 latency at 14:02 UTC after deploy v2.14.0 enabled a synchronous Redis scan."),
    ("agentic", False, "Write a safe bash script using jq and curl that paginates a REST API using Link headers and writes deduplicated records to NDJSON."),
    ("agentic", False, "Given a systemd unit failing with status=203/EXEC on /opt/app/run.sh, list the exact checks for permissions, shebang, SELinux/AppArmor, and EnvironmentFile syntax."),
    # Math and technical reasoning
    ("math", True, "Prove that the eigenvalues of a real symmetric positive-definite matrix are strictly positive, and explain why Cholesky factorization requires it."),
    ("math", True, "Derive the optimal ridge regression shrinkage scalar minimizing expected MSE when estimating a high-dimensional covariance matrix from limited samples."),
    ("math", True, "Solve the recurrence T(n) = 2T(n/2) + n log n using a recursion tree and verify with the Master Theorem generalization."),
    ("math", True, "Explain why rotary position embeddings (RoPE) preserve relative token distances in attention dot products, including the 2x2 rotation block algebra."),
    # Systems / ML engineering
    ("tech", False, "Compare flash attention online softmax tiling with standard materialized attention in terms of HBM reads/writes and numerical stability."),
    ("tech", False, "Explain how TCP BBR estimates bottleneck bandwidth and minimum RTT compared to CUBIC packet-loss congestion control."),
    ("tech", False, "Summarize the trade-offs between WAL journaling modes DELETE, TRUNCATE, and WAL in SQLite under concurrent readers."),
    ("tech", False, "How does KV-cache paging avoid external fragmentation during batched LLM decoding with variable-length sequences?"),
    # Creative / prose
    ("creative", False, "Write a vivid two-paragraph opening scene about a lighthouse keeper noticing that the foghorn echo arrives two seconds too early."),
    ("creative", True, "Draft a concise, grounded short story excerpt set inside an orbital salvage dock where two mechanics argue over an obsolete star chart."),
    # Translation / multilingual
    ("translate", False, "Translate the following technical note into crisp, natural Spanish and French: 'Quantization shrinks memory footprint by storing weights in low-bit trellis blocks while keeping sensitive scaling vectors in full precision.'"),
    ("translate", False, "Translate into natural Japanese and German: 'The speculative drafter predicts seven tokens per step and shares the target model key-value cache without extra memory overhead.'"),
    ("translate", True, "Explain the nuance between the German terms 'Genauigkeit' and 'Praezision' in statistical modeling, with English examples."),
    # Structured repetition / diff / config editing
    ("struct", False, "Generate a clean GitHub Actions YAML workflow that runs ruff, mypy, and pytest on Python 3.11 and 3.12 with pip caching."),
    ("struct", False, "Write an OpenAPI 3.1 YAML snippet describing POST /v1/embeddings with bearer auth, request schema, 200 response, and 429 rate-limit response."),
)


@dataclass(frozen=True)
class MtpQuantConfig:
    model_dir: Path
    work_dir: Path
    out_file: Path
    target_bpw: float = 4.0
    min_k: int = 3
    max_k: int = 8
    max_new_tokens: int = 96
    polish_svh: bool = True
    svh_ridge_alpha: float = 0.05
    svh_clamp: tuple[float, float] = (0.90, 1.10)
    dry_run: bool = False


def solve_mtp_mixed_recipe(
    tensor_stats: dict[str, dict[str, Any]],
    *,
    target_bpw: float,
    min_k: int = 3,
    max_k: int = 8,
    critical_boost: float = 1.15,
    critical_patterns: tuple[str, ...] = ("eh_proj", "logit_correction.down_proj"),
) -> dict[str, Any]:
    """Greedy marginal-KL-per-bit integer knapsack minimizing sum_i sens_i * 4^(-K_i)."""
    if min_k > max_k:
        raise ValueError(f"min_k ({min_k}) must be <= max_k ({max_k})")
    if not tensor_stats:
        raise ValueError("tensor_stats must be non-empty")

    keys = list(tensor_stats.keys())
    total_params = sum(int(tensor_stats[k]["params"]) for k in keys)
    if total_params <= 0:
        raise ValueError("total quantizable params must be > 0")
    budget_bits = float(target_bpw) * total_params

    # Start every tensor at min_k and upgrade +1 integer bit maximizing (-dD / dBytes).
    # ExLlamaV3 trellis distortion drops roughly 4x per +1 bit.
    ks = {k: int(min_k) for k in keys}
    used_bits = sum(ks[k] * int(tensor_stats[k]["params"]) for k in keys)

    def _eff_sens(k: str) -> float:
        base = max(0.0, float(tensor_stats[k]["kl_rfn010"]))
        if any(pat in k for pat in critical_patterns):
            return base * float(critical_boost)
        return base

    while True:
        best_k: str | None = None
        best_gain = -1.0
        for k in keys:
            cur = ks[k]
            if cur >= max_k:
                continue
            p = int(tensor_stats[k]["params"])
            if p <= 0:
                continue
            if used_bits + p > budget_bits + 0.005 * total_params:
                continue
            gain = (_eff_sens(k) * (4.0 ** (-cur) - 4.0 ** (-(cur + 1)))) / float(p)
            if gain > best_gain:
                best_gain = gain
                best_k = k
        if best_k is None:
            break
        ks[best_k] += 1
        used_bits += int(tensor_stats[best_k]["params"])

    avg_bpw = used_bits / max(1, total_params)
    return {
        "schema_version": 1,
        "component": "mtp",
        "target_bpw": float(target_bpw),
        "achieved_linear_bpw": round(avg_bpw, 4),
        "min_k": int(min_k),
        "max_k": int(max_k),
        "total_quantizable_params": int(total_params),
        "tensors": {k: int(ks[k]) for k in sorted(keys)},
    }


def solve_gated_svh_ridge(
    yq_tr: torch.Tensor,
    y_tr: torch.Tensor,
    yq_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    ridge_alpha: float = 0.05,
    clamp_range: tuple[float, float] = (0.90, 1.10),
    min_rel_gain: float = 1e-4,
) -> tuple[torch.Tensor | None, float, float]:
    """Solve per-output-channel ridge scale on train snaps and gate strictly on validation MSE."""
    yq_tr_f = yq_tr.detach().float()
    y_tr_f = y_tr.detach().float()
    yq_va_f = yq_va.detach().float()
    y_va_f = y_va.detach().float()

    out_u = y_tr_f.shape[-1]
    yq_tr_u = yq_tr_f[..., :out_u]
    yq_va_u = yq_va_f[..., :out_u]

    reduce_dims = tuple(range(y_tr_f.ndim - 1))
    mse_before = float((yq_va_u - y_va_f).square().mean().item())
    num = (yq_tr_u * y_tr_f).sum(dim=reduce_dims)
    den = yq_tr_u.square().sum(dim=reduce_dims)
    lam = float(den.mean().item()) * float(ridge_alpha) + 1e-8
    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    s_u = ((num + lam) / (den + lam)).clamp(lo, hi)

    shape = (1,) * (y_va_f.ndim - 1) + (out_u,)
    mse_after = float((yq_va_u * s_u.view(shape) - y_va_f).square().mean().item())
    if mse_after < mse_before * (1.0 - float(min_rel_gain)):
        return s_u, mse_before, mse_after
    return None, mse_before, mse_before


def apply_svh_scale_inplace(lin_inner: Any, s_u: torch.Tensor) -> None:
    """Apply unpadded output-channel scale to lin_inner.svh, keeping padded tail at 1.0."""
    orig_svh = lin_inner.svh
    if orig_svh is None:
        raise ValueError("lin_inner.svh is None")
    out_u = int(s_u.numel())
    if out_u > int(orig_svh.numel()):
        raise ValueError(f"scale length ({out_u}) exceeds svh length ({orig_svh.numel()})")
    s_full = torch.ones_like(orig_svh, dtype=torch.float32)
    s_full[:out_u] = s_u.to(device=orig_svh.device, dtype=torch.float32)
    lin_inner.svh = (orig_svh.float() * s_full).to(orig_svh.dtype).contiguous()
    # Prevent get_tensors() from emitting conflicting sv + svh tensors.
    lin_inner.sv = None


def build_mtp_h_data(
    h_in: torch.Tensor,
    *,
    key: str,
    in_features: int,
    num_total: int,
    device: torch.device | str,
) -> dict[str, Any]:
    """Wrap an already-normalized mean-covariance Hessian into exllamav3 h_data format."""
    if tuple(h_in.shape) != (in_features, in_features):
        raise ValueError(f"{key}: expected H_in shape ({in_features}, {in_features}), got {tuple(h_in.shape)}")
    dev = torch.device(device)
    return {
        "H": h_in.to(dev, dtype=torch.float32).contiguous(),
        "packed": False,
        "n": int(in_features),
        "first_key": str(key),
        "count": 1,  # H_in is already normalized to mean covariance
        "finalized": False,
        "num_total": int(max(16, num_total)),
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }


def _list_quantizable_linears(mtp_model: Any, linear_cls: type) -> list[Any]:
    linears: list[Any] = []
    for module in mtp_model.modules:
        for m in module:
            if isinstance(m, linear_cls) and getattr(m, "qmap", None) and getattr(m, "device", None) is not None:
                linears.append(m)
    return linears


def _load_target_and_mtp(model_dir: Path, *, max_num_tokens: int = 16384, max_seq_len: int = 4096):
    from exllamav3 import Cache, Config, Model, Tokenizer

    cfg = Config.from_directory(str(model_dir))
    cfg.max_input_len = max_seq_len
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens=max_num_tokens, max_history=8)
    mtp_model = Model.from_config(cfg, component="mtp")
    mtp_model.attach_to(model)
    draft_cache = Cache(mtp_model, max_num_tokens=max_num_tokens, max_history=8)
    tok = Tokenizer.from_config(cfg)
    model.load(progressbar=False, draft_model=mtp_model)
    if not mtp_model.caps.get("load_with_target"):
        mtp_model.load(progressbar=False)
    return cfg, model, cache, mtp_model, draft_cache, tok


def _unload_all(cfg: Any, model: Any, cache: Any, mtp_model: Any, draft_cache: Any = None) -> None:
    for obj in (mtp_model, model):
        with contextlib.suppress(Exception):
            obj.unload()
    with contextlib.suppress(Exception):
        cfg.stc.close()
    del draft_cache, cache, mtp_model, model, cfg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def calibrate_dfly_mtp(
    model_dir: Path,
    work_dir: Path,
    *,
    prompts: Sequence[tuple[str, bool, str]] = DEFAULT_MTP_CAL_PROMPTS,
    max_new_tokens: int = 96,
    max_snaps_per_linear: int = 512,
    max_probe_rounds: int = 6,
    probe_noise_scale: float = 0.10,
    num_draft_tokens: int = 7,
    log_fn=print,
) -> dict[str, Any]:
    """Capture live DFly2-LC H_in, (x, y) snaps, logit_correction H_out, and KL probe."""
    from exllamav3 import Generator, GreedySampler, Job
    from exllamav3.modules import Linear

    work_dir.mkdir(parents=True, exist_ok=True)
    calib_pt = work_dir / "calib_state.pt"
    probe_json = work_dir / "sensitivity_probe.json"
    if calib_pt.is_file() and probe_json.is_file():
        log_fn(f"[mtp_opt] reusing cached calibration at {calib_pt}")
        return json.loads(probe_json.read_text(encoding="utf-8"))

    cfg, model, cache, mtp_model, draft_cache, tok = _load_target_and_mtp(model_dir)
    linears = _list_quantizable_linears(mtp_model, Linear)
    h_in_dev = torch.device("cuda", max(0, torch.cuda.device_count() - 1))

    h_in_acc: dict[str, torch.Tensor] = {}
    n_tok: dict[str, int] = {}
    snap_x: dict[str, list[torch.Tensor]] = {}
    snap_y: dict[str, list[torch.Tensor]] = {}
    snap_cnt: dict[str, int] = {}
    params_count: dict[str, int] = {}
    shapes: dict[str, tuple[int, int]] = {}
    qmaps: dict[str, str] = {}
    hq_bits: dict[str, int] = {}

    for lin in linears:
        k = lin.key
        h_in_acc[k] = torch.zeros((lin.in_features, lin.in_features), dtype=torch.float32, device=h_in_dev)
        n_tok[k] = 0
        snap_x[k] = []
        snap_y[k] = []
        snap_cnt[k] = 0
        params_count[k] = int(lin.in_features * lin.out_features)
        shapes[k] = (int(lin.in_features), int(lin.out_features))
        qmaps[k] = str(lin.qmap)
        hq_bits[k] = int(lin.select_hq_bits or 0)

    orig_forwards: dict[str, Any] = {}
    capture_enabled = True
    probe_state: dict[str, Any] = {"active_key": None, "noise_scale": 0.0, "seed": 0}
    round_counter = 0
    probe_results: dict[str, list[float]] = {lin.key: [] for lin in linears}
    probe_idempotency_checked = False
    probe_rounds_done = 0
    in_probe = False

    def make_wrapped(lin: Any, orig_fn: Any):
        k = lin.key

        def wrapped(x: torch.Tensor, params: dict[str, Any], out_dtype: torch.dtype | None = None):
            y = orig_fn(x, params, out_dtype=out_dtype)
            if capture_enabled:
                xf = x.detach().reshape(-1, x.shape[-1]).float()
                if xf.shape[0] > 0:
                    xf_acc = xf.to(h_in_dev) if xf.device != h_in_dev else xf
                    h_in_acc[k].addmm_(xf_acc.T, xf_acc)
                    n_tok[k] += int(xf.shape[0])
                    if snap_cnt[k] < max_snaps_per_linear:
                        need = max_snaps_per_linear - snap_cnt[k]
                        if xf.shape[0] <= need:
                            idx = torch.arange(xf.shape[0], device=xf.device)
                        else:
                            idx = torch.linspace(0, xf.shape[0] - 1, need, device=xf.device).long()
                        xs = x.detach().reshape(-1, x.shape[-1])[idx].to(torch.bfloat16).cpu()
                        ys = y.detach().reshape(-1, y.shape[-1])[idx].to(torch.bfloat16).cpu()
                        snap_x[k].append(xs)
                        snap_y[k].append(ys)
                        snap_cnt[k] += int(xs.shape[0])
            if probe_state["active_key"] == k and probe_state["noise_scale"] > 0.0:
                g = torch.Generator(device=y.device).manual_seed(probe_state["seed"])
                rms = y.float().square().mean().sqrt().clamp_min(1e-6)
                noise = torch.randn(y.shape, generator=g, device=y.device, dtype=torch.float32)
                y = (y.float() + noise * (rms * probe_state["noise_scale"])).to(y.dtype)
            return y

        return wrapped

    for lin in linears:
        orig_forwards[lin.key] = lin.forward
        lin.forward = make_wrapped(lin, orig_forwards[lin.key])

    orig_mtp_fwd = mtp_model.forward

    def run_live_round_probe(inp: torch.Tensor, prms: dict[str, Any], st_ref: torch.Tensor) -> None:
        nonlocal capture_enabled, probe_idempotency_checked, probe_rounds_done, in_probe
        in_probe = True
        capture_enabled = False
        try:
            with torch.inference_mode():
                lm = model.modules[model.logit_layer_idx]
                lc_head = mtp_model.head
                te = mtp_model.input_layer.target_embedding()
                target_vlim = getattr(model.config, "unpadded_vocab_size", model.config.vocab_size)
                slot_off = 0 if mtp_model.sample_from_anchor else 1
                win = min(num_draft_tokens, st_ref.shape[1] - slot_off)

                def state_to_logits(st: torch.Tensor) -> torch.Tensor:
                    step_st = st[:, slot_off : slot_off + win]
                    bl = lm.forward(lm.prepare_for_device(step_st, prms), prms).float()
                    bl = bl[..., :target_vlim].to(lc_head.device)
                    if mtp_model.use_logit_correction and "dfly_seed_emb" in prms:
                        prev_emb = prms["dfly_seed_emb"].to(lc_head.device)
                        corrected = []
                        for s in range(win):
                            sl, _ = lc_head.correct_logits(
                                bl[:, s : s + 1],
                                step_st[:, s : s + 1].to(lc_head.device),
                                prev_emb,
                                s,
                                prms,
                            )
                            corrected.append(sl)
                            if s + 1 < win:
                                tok_s = sl.argmax(dim=-1)
                                te_dev = te.device if getattr(te, "device", None) is not None else torch.device("cpu")
                                prev_emb = te.forward(tok_s.to(te_dev), {}, out_dtype=torch.half).to(lc_head.device)
                        return torch.cat(corrected, dim=1)
                    return bl

                if not probe_idempotency_checked:
                    probe_state["active_key"] = None
                    probe_state["noise_scale"] = 0.0
                    st_rep = orig_mtp_fwd(inp, prms)
                    max_diff = (st_rep.float() - st_ref.float()).abs().max().item()
                    log_fn(f"[mtp_opt] DFly replay idempotency max_diff={max_diff:.6e}")
                    probe_idempotency_checked = True

                ref_logits = state_to_logits(st_ref)
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                ref_p = ref_logp.exp()

                for idx_l, lin in enumerate(linears):
                    probe_state["active_key"] = lin.key
                    probe_state["noise_scale"] = float(probe_noise_scale)
                    probe_state["seed"] = 1000 + probe_rounds_done * 100 + idx_l
                    if "logit_correction." in lin.key:
                        q_logits = state_to_logits(st_ref)
                    else:
                        st_q = orig_mtp_fwd(inp, prms)
                        q_logits = state_to_logits(st_q)
                    q_logp = F.log_softmax(q_logits, dim=-1)
                    kl = (ref_p * (ref_logp - q_logp)).sum(dim=-1).mean().item()
                    probe_results[lin.key].append(max(0.0, float(kl)))

                probe_state["active_key"] = None
                probe_state["noise_scale"] = 0.0
                orig_mtp_fwd(inp, prms)
            probe_rounds_done += 1
        finally:
            probe_state["active_key"] = None
            probe_state["noise_scale"] = 0.0
            capture_enabled = True
            in_probe = False

    def wrapped_mtp_fwd(input_ids: torch.Tensor, params: dict[str, Any], **kwargs: Any):
        nonlocal round_counter
        out = orig_mtp_fwd(input_ids, params, **kwargs)
        if not in_probe:
            round_counter += 1
            if capture_enabled and probe_rounds_done < max_probe_rounds and (round_counter % 25 == 1):
                run_live_round_probe(input_ids, params, out)
        return out

    mtp_model.forward = wrapped_mtp_fwd

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        draft_model=mtp_model,
        draft_cache=draft_cache,
        num_draft_tokens=num_draft_tokens,
    )

    t0 = time.time()
    for p_idx, (dom, think, prompt_text) in enumerate(prompts):
        msgs = [{"role": "user", "content": prompt_text}]
        ids = tok.hf_chat_template(messages=msgs, add_generation_prompt=True, enable_thinking=think)
        job = Job(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            stop_conditions=model.config.eos_token_id_list,
            sampler=GreedySampler(),
        )
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            for res in gen.iterate():
                if res["stage"] == "error":
                    raise res["error"]
        if (p_idx + 1) % 6 == 0 or (p_idx + 1) == len(prompts):
            avg_n = sum(n_tok.values()) / max(1, len(n_tok))
            log_fn(f"[mtp_opt] calib {p_idx + 1}/{len(prompts)} ({dom}): avg_tok={avg_n:.0f}, probes={probe_rounds_done}")

    mtp_model.forward = orig_mtp_fwd
    for lin in linears:
        lin.forward = orig_forwards[lin.key]

    # Exact analytical H_out for logit_correction.down_proj from out_proj @ out_proj.T.
    h_out_map: dict[str, torch.Tensor] = {}
    if getattr(mtp_model, "use_logit_correction", False):
        lc = mtp_model.head
        lc_out_w = lc.out_proj.inner.get_weight_tensor().float().to(lc.device)
        slot_w = float(lc.slot_scale.float().square().mean().item()) if lc.slot_scale is not None else 1.0
        r_dim = int(lc.down_proj.out_features)
        if lc_out_w.shape == (r_dim, lc_out_w.shape[1]):
            ho = (lc_out_w @ lc_out_w.T) * slot_w
        elif lc_out_w.shape == (lc_out_w.shape[0], r_dim):
            ho = (lc_out_w.T @ lc_out_w) * slot_w
        else:
            raise RuntimeError(f"Unexpected lc.out_proj shape {tuple(lc_out_w.shape)} for rank={r_dim}")
        ho = 0.5 * (ho + ho.T)
        ho = ho / ho.diagonal().mean().clamp_min(1e-30)
        h_out_map[lc.down_proj.key] = ho.cpu().contiguous()

    h_in_shrunk: dict[str, torch.Tensor] = {}
    hess_meta_all: dict[str, Any] = {}
    sens_map: dict[str, float] = {}
    for lin in linears:
        k = lin.key
        n = max(1, n_tok[k])
        h_raw = h_in_acc[k].cpu() / float(n)
        del h_in_acc[k]
        h_raw = 0.5 * (h_raw + h_raw.T)
        if n_tok[k] >= 16:
            h_shr, shrink_info = optimal_shrink_hessian(h_raw, int(n_tok[k]))
            hess_meta_all[k] = shrink_info
        else:
            h_shr = torch.eye(lin.in_features, dtype=torch.float32)
            hess_meta_all[k] = {"dim": lin.in_features, "n_tokens": int(n_tok[k]), "condition_number": 1.0}
        h_in_shrunk[k] = h_shr.float().contiguous()
        pvals = probe_results[k]
        raw_sens = float(sum(pvals) / len(pvals)) if pvals else 1e-4
        sens_map[k] = max(raw_sens, 1e-9)

    global_hreg = float(recommend_hreg(hess_meta_all, base_hreg=0.025, min_hreg=0.015, max_hreg=0.15))
    hreg_rec: dict[str, float] = {}
    for lin in linears:
        k = lin.key
        local_hreg = float(recommend_hreg({k: hess_meta_all[k]}, base_hreg=0.025, min_hreg=0.015, max_hreg=0.15))
        hreg_rec[k] = round(0.5 * (global_hreg + local_hreg), 4)

    snaps_out: dict[str, dict[str, torch.Tensor]] = {}
    for lin in linears:
        k = lin.key
        if snap_x[k]:
            snaps_out[k] = {
                "x": torch.cat(snap_x[k], dim=0).contiguous(),
                "y": torch.cat(snap_y[k], dim=0).contiguous(),
            }

    torch.save(
        {
            "H_in": h_in_shrunk,
            "H_out": h_out_map,
            "N_tok": n_tok,
            "hreg": hreg_rec,
            "snaps": snaps_out,
        },
        calib_pt,
    )

    probe_summary = {
        "tensors": {
            lin.key: {
                "in_features": shapes[lin.key][0],
                "out_features": shapes[lin.key][1],
                "params": params_count[lin.key],
                "qmap": qmaps[lin.key],
                "select_hq_bits": hq_bits[lin.key],
                "n_tok": n_tok[lin.key],
                "hreg": hreg_rec[lin.key],
                "kl_rfn010": round(sens_map[lin.key], 8),
                "has_hout": lin.key in h_out_map,
            }
            for lin in linears
        },
        "probe_rounds": probe_rounds_done,
        "elapsed_s": round(time.time() - t0, 1),
    }
    probe_json.write_text(json.dumps(probe_summary, indent=2) + "\n", encoding="utf-8")
    _unload_all(cfg, model, cache, mtp_model, draft_cache)
    return probe_summary


def quantize_dfly_mtp(
    model_dir: Path,
    calib_pt: Path,
    recipe: dict[str, Any],
    out_file: Path,
    *,
    polish_svh: bool = True,
    svh_ridge_alpha: float = 0.05,
    svh_clamp: tuple[float, float] = (0.90, 1.10),
    log_fn=print,
) -> dict[str, Any]:
    """Quantize DFly2-LC MTP using OAS-shrunk H_in, analytical H_out, and gated .svh ridge polish."""
    from exllamav3 import Config, Model
    from exllamav3.loader.safetensors_alt import save_file as exl3_save_file
    from exllamav3.modules import Linear
    from exllamav3.modules.quant import LinearEXL3

    calib = torch.load(calib_pt, map_location="cpu", weights_only=False)
    h_in_map: dict[str, torch.Tensor] = calib["H_in"]
    h_out_map: dict[str, torch.Tensor] = calib["H_out"]
    n_tok_map: dict[str, int] = calib["N_tok"]
    hreg_map: dict[str, float] = calib["hreg"]
    snaps: dict[str, dict[str, torch.Tensor]] = calib["snaps"]

    cfg = Config.from_directory(str(model_dir))
    mtp_model = Model.from_config(cfg, component="mtp")
    if not mtp_model.caps.get("load_with_target"):
        mtp_model.load(progressbar=False)

    dev = torch.device("cuda:0")
    q_tensors: dict[str, torch.Tensor] = {}
    polish_stats = {"polished": 0, "reverted": 0, "mse_before_sum": 0.0, "mse_after_sum": 0.0}
    recipe_ks = recipe["tensors"]

    for module in mtp_model.modules:
        module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else dev, keep_source_weights=True)
        module.config.stc.close()
        linears = [m for m in module if isinstance(m, Linear) and m.qmap and m.device is not None]
        for lin in linears:
            lin.inner.swap_cpu()

        for lin in linears:
            k = lin.key
            bit_k = int(recipe_ks[k])
            h_in = h_in_map.get(k)
            if h_in is not None and tuple(h_in.shape) == (lin.in_features, lin.in_features):
                h_data = build_mtp_h_data(
                    h_in,
                    key=k,
                    in_features=int(lin.in_features),
                    num_total=int(n_tok_map.get(k, 0)),
                    device=dev,
                )
            else:
                h_data = lin.init_H_data(False)

            hreg = float(hreg_map.get(k, 0.05))
            quant_args: dict[str, Any] = {
                "seed": 0,
                "mul1": True,
                "K": bit_k,
                "devices": [dev],
                "device_ratios": None,
                "apply_out_scales": True,
                "sigma_reg": hreg,
                "sigma_reg_out": hreg,
                "key": k,
            }
            if k in h_out_map and tuple(h_out_map[k].shape) == (lin.out_features, lin.out_features):
                quant_args["H_out"] = h_out_map[k].to(dev, dtype=torch.float32).contiguous()

            lin.convert_exl3(h_data, quant_args=quant_args, verbose=False)
            assert isinstance(lin.inner, LinearEXL3)

            if polish_svh and k in snaps and snaps[k]["x"].shape[0] >= 64 and getattr(lin.inner, "svh", None) is not None:
                sx = snaps[k]["x"]
                sy = snaps[k]["y"]
                n_tr = max(32, int(sx.shape[0] * 0.75))
                x_tr, y_tr = sx[:n_tr].to(dev, dtype=torch.half), sy[:n_tr].to(dev, dtype=torch.float32)
                x_va, y_va = sx[n_tr:].to(dev, dtype=torch.half), sy[n_tr:].to(dev, dtype=torch.float32)
                with torch.inference_mode():
                    yq_tr = lin.inner.forward(x_tr, {})
                    yq_va = lin.inner.forward(x_va, {})
                    s_u, mse_before, mse_after = solve_gated_svh_ridge(
                        yq_tr,
                        y_tr,
                        yq_va,
                        y_va,
                        ridge_alpha=svh_ridge_alpha,
                        clamp_range=svh_clamp,
                    )
                    if s_u is not None:
                        apply_svh_scale_inplace(lin.inner, s_u)
                        polish_stats["polished"] += 1
                        polish_stats["mse_before_sum"] += mse_before
                        polish_stats["mse_after_sum"] += mse_after
                    else:
                        polish_stats["reverted"] += 1

            lin.inner.swap_cpu()

        for m in module:
            q_tensors.update(m.get_tensors())
        module.unload()
        cfg.stc.close()

    out_file.parent.mkdir(parents=True, exist_ok=True)
    exl3_save_file(q_tensors, out_file)
    size_mb = round(out_file.stat().st_size / 1e6, 2)
    log_fn(f"[mtp_opt] saved {out_file.name}: {size_mb:.2f} MB (polish={polish_stats['polished']} improved, {polish_stats['reverted']} skipped)")
    return {"file": str(out_file), "size_mb": size_mb, "polish": polish_stats}


def run_mtp_job(cfg: MtpQuantConfig, *, log_fn=print) -> dict[str, Any]:
    """Run end-to-end DFly2-LC MTP calibration, recipe solve, and quantization."""
    model_dir = Path(cfg.model_dir)
    work_dir = Path(cfg.work_dir)
    out_file = Path(cfg.out_file)
    topo = inspect_topology(model_dir)

    if cfg.dry_run:
        return {
            "dry_run": True,
            "model_dir": str(model_dir),
            "work_dir": str(work_dir),
            "out_file": str(out_file),
            "arch": topo.arch,
            "has_mtp": topo.has_mtp,
            "has_dfly_mtp": topo.has_dfly_mtp,
            "target_bpw": float(cfg.target_bpw),
            "min_k": int(cfg.min_k),
            "max_k": int(cfg.max_k),
            "polish_svh": bool(cfg.polish_svh),
            "max_new_tokens": int(cfg.max_new_tokens),
            "min_exl3_version": "1.7.6",
        }

    if not topo.has_dfly_mtp:
        raise ValueError(f"{model_dir} does not have an active DFly MTP head (has_dfly_mtp=False)")

    probe_summary = calibrate_dfly_mtp(
        model_dir,
        work_dir,
        max_new_tokens=cfg.max_new_tokens,
        log_fn=log_fn,
    )
    recipe = solve_mtp_mixed_recipe(
        probe_summary["tensors"],
        target_bpw=cfg.target_bpw,
        min_k=cfg.min_k,
        max_k=cfg.max_k,
    )
    recipe_path = work_dir / "mtp_recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")

    quant_res = quantize_dfly_mtp(
        model_dir,
        work_dir / "calib_state.pt",
        recipe,
        out_file,
        polish_svh=cfg.polish_svh,
        svh_ridge_alpha=cfg.svh_ridge_alpha,
        svh_clamp=cfg.svh_clamp,
        log_fn=log_fn,
    )
    return {
        "dry_run": False,
        "recipe_path": str(recipe_path),
        "achieved_linear_bpw": recipe["achieved_linear_bpw"],
        "quant": quant_res,
    }


__all__ = [
    "DEFAULT_MTP_CAL_PROMPTS",
    "MtpQuantConfig",
    "apply_svh_scale_inplace",
    "build_mtp_h_data",
    "calibrate_dfly_mtp",
    "quantize_dfly_mtp",
    "run_mtp_job",
    "solve_gated_svh_ridge",
    "solve_mtp_mixed_recipe",
]
