"""Clean stdlib argparse CLI for pack-llama."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import EFFORT_CHOICES, load_run_config, merge_config_and_cli
from .publish import DEFAULT_HF_ORG, configure_xet_env, default_repo_id, publish_checkpoint
from .runner import (
    POLISH_AUTO_MAX_BPW,
    QuantJobConfig,
    _load_cal_split_rows,
    inspect_model,
    parse_bits_spec,
    parse_primary_device,
    run_doctor,
    run_quant_batch,
    run_quant_job,
    run_sc_batch,
    run_sc_job,
    run_verify,
)
from .specs import DiagReport


def _cmd_doctor(args: argparse.Namespace) -> int:
    configure_xet_env()
    payload = run_doctor(args.work_dir)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    profile = inspect_model(args.model, profile_out=args.out)
    print(json.dumps(profile, indent=2))
    return 0


def _resolve_recipe_target_bpw(recipe_path: str | Path, fallback: float = 4.0) -> float:
    import yaml

    try:
        data = yaml.safe_load(Path(recipe_path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if data.get("target_bpw") is not None:
                return float(data["target_bpw"])
            if data.get("achieved_bpw") is not None:
                return float(data["achieved_bpw"])
    except Exception:
        pass
    return float(fallback)


def _build_quant_config_from_args(args: argparse.Namespace, *, require_bits_or_recipe: bool) -> QuantJobConfig | int:
    yaml_cfg: dict[str, Any] = {}
    if getattr(args, "config", None):
        try:
            yaml_cfg = load_run_config(args.config)
        except Exception as exc:
            print(f"FAIL: invalid config {args.config}: {exc}", file=sys.stderr)
            return 2

    cli_overrides: dict[str, Any] = {
        "model": args.model,
        "work_dir": args.work_dir,
        "out_dir": args.out_dir,
        "bits": args.bits,
        "head_bits": args.head_bits,
        "vision_bits": args.vision_bits,
        "mtp_bits": args.mtp_bits,
        "ngram_bits": args.ngram_bits,
        "ngram_file": args.ngram_file,
        "embed_bits": args.embed_bits,
        "shard_size_mb": args.shard_size,
        "cal_rows": args.cal_rows,
        "cal_cols": args.cal_cols,
        "cal_data": args.cal_data,
        "recipe": getattr(args, "recipe", None),
        "hessians_dir": args.hessians,
        "out_scales": args.out_scales,
        "hessians_reg": args.hessians_reg,
        "prep_dir": args.prep_dir,
        "devices": args.devices,
        "effort": args.effort,
        "alloc_mode": args.alloc_mode,
        "polish_mode": args.polish,
        "moe_affinity_eps": args.moe_affinity_eps,
        "eptp_max_tensors": args.eptp_max_tensors,
    }
    if args.stock_cal:
        cli_overrides["stock_cal"] = True
    if args.two_sided_hout:
        cli_overrides["one_sided_hout"] = False
    if args.one_sided_hout:
        cli_overrides["one_sided_hout"] = True
    if args.no_auto_hout:
        cli_overrides["auto_hout"] = False
    elif args.adjoint_alloc:
        cli_overrides["auto_hout"] = True
    if args.eptp:
        cli_overrides["eptp_enabled"] = True
    if args.no_ulp_snap:
        cli_overrides["polish_ulp_snap"] = False
    if args.no_swap:
        cli_overrides["no_swap"] = True
    if args.resume:
        cli_overrides["resume"] = True

    resolved = merge_config_and_cli(yaml_cfg, cli_overrides)

    model_val = resolved.get("model")
    work_val = resolved.get("work_dir")
    out_val = resolved.get("out_dir")
    if not model_val or not work_val or not out_val:
        print("FAIL: provide -i/--model, -w/--work-dir, and -o/--out-dir (CLI or --config)", file=sys.stderr)
        return 2

    bits_val = resolved.get("bits")
    recipe_val = resolved.get("recipe")
    if require_bits_or_recipe and bits_val is None and recipe_val is None:
        print("FAIL: provide --bits/-b or --recipe/-rcp", file=sys.stderr)
        return 2
    if not require_bits_or_recipe and bits_val is None:
        print("FAIL: provide --bits/-b", file=sys.stderr)
        return 2

    explicit_bits = bits_val is not None
    if bits_val is not None:
        try:
            parsed_bits = parse_bits_spec(bits_val)
        except ValueError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 2
        target_bpw = parsed_bits[0]
    else:
        target_bpw = _resolve_recipe_target_bpw(recipe_val, fallback=4.0)

    return QuantJobConfig(
        in_dir=Path(model_val),
        work_dir=Path(work_val),
        out_dir=Path(out_val),
        target_bpw=target_bpw,
        head_bits=float(resolved["head_bits"]) if resolved.get("head_bits") is not None else None,
        vision_bits=int(resolved["vision_bits"]),
        mtp_bits=float(resolved["mtp_bits"]),
        ngram_bits=int(resolved["ngram_bits"]) if resolved.get("ngram_bits") is not None else None,
        ngram_file=Path(resolved["ngram_file"]) if resolved.get("ngram_file") else None,
        embed_bits=int(resolved["embed_bits"]),
        cal_rows=int(resolved["cal_rows"]),
        cal_cols=int(resolved["cal_cols"]),
        cal_data=Path(resolved["cal_data"]) if resolved.get("cal_data") else None,
        stock_cal=bool(resolved["stock_cal"]),
        hessians_dir=Path(resolved["hessians_dir"]) if resolved.get("hessians_dir") else None,
        hessians_one_sided=bool(resolved["one_sided_hout"]),
        out_scales=str(resolved.get("out_scales", "auto")),
        hessians_reg=(
            float(resolved["hessians_reg"]) if resolved.get("hessians_reg") is not None else None
        ),
        recipe_path=Path(recipe_val) if recipe_val else None,
        prep_dir=Path(resolved["prep_dir"]) if resolved.get("prep_dir") else None,
        devices=str(resolved["devices"]),
        shard_size_mb=int(resolved["shard_size_mb"]),
        moe_affinity_eps=float(resolved["moe_affinity_eps"]),
        no_swap=bool(resolved["no_swap"]),
        resume=bool(resolved["resume"]),
        effort=str(resolved["effort"]),
        polish_mode=str(resolved["polish_mode"]),
        enable_salience_suh=bool(resolved["salience_suh"]),
        enable_slab_out_scales=bool(resolved["slab_out_scales"]),
        enable_two_sided_refit=bool(resolved["kron_refit"]),
        enable_fp16_gauge_balance=bool(resolved["fp16_gauge_balance"]),
        enable_hot_first=bool(resolved["hot_first"]),
        enable_adjoint_alloc=bool(resolved["auto_hout"]),
        enable_sinkhorn_fisher=bool(resolved["sinkhorn_fisher"]),
        enable_sign_search=bool(resolved["sign_search"]),
        sign_search_trials=int(resolved["sign_search_trials"]),
        kron_refit_rounds=int(resolved["kron_refit_rounds"]),
        enable_cholesky_cache=bool(resolved["cholesky_cache"]),
        enable_eptp=bool(resolved["eptp_enabled"]),
        eptp_max_tensors=int(resolved["eptp_max_tensors"]),
        polish_norms=bool(resolved["polish_norms"]),
        polish_huber_delta=float(resolved["polish_huber_delta"]),
        polish_conf_gamma=float(resolved["polish_conf_gamma"]),
        polish_ulp_snap=bool(resolved["polish_ulp_snap"]),
        sigma_reg_out_floor=float(resolved["sigma_reg_out_floor"]),
        probe_bpw=float(resolved["probe_bpw"]),
        alloc_mode=str(resolved["alloc_mode"]),
        dry_run=bool(args.dry_run),
        explicit_bits=explicit_bits,
        sc_general_mix=0.0 if bool(getattr(args, "pure_sc", False)) else float(getattr(args, "sc_general_mix", 0.15)),
        config_path=Path(args.config) if args.config else None,
    )


def _cmd_quant(args: argparse.Namespace) -> int:
    configure_xet_env()
    cfg = _build_quant_config_from_args(args, require_bits_or_recipe=True)
    if isinstance(cfg, int):
        return cfg
    if args.bits is not None:
        rates = parse_bits_spec(args.bits)
        if len(rates) > 1:
            summary = run_quant_batch(cfg, rates)
            print(json.dumps(summary, indent=2))
            return 0
    summary = run_quant_job(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_sc(args: argparse.Namespace) -> int:
    configure_xet_env()
    cfg = _build_quant_config_from_args(args, require_bits_or_recipe=False)
    if isinstance(cfg, int):
        return cfg
    rates = parse_bits_spec(args.bits) if args.bits is not None else [cfg.target_bpw]
    if len(rates) > 1:
        summary = run_sc_batch(
            cfg,
            rates,
            sc_dir=Path(args.sc_dir) if args.sc_dir else None,
            trace_model=Path(args.trace_model) if args.trace_model else None,
            rfn_probe=Path(args.rfn_probe) if args.rfn_probe else None,
            exllamav3_dir=Path(args.exllamav3_dir) if args.exllamav3_dir else None,
            remeasure=bool(args.remeasure),
        )
    else:
        summary = run_sc_job(
            cfg,
            sc_dir=Path(args.sc_dir) if args.sc_dir else None,
            trace_model=Path(args.trace_model) if args.trace_model else None,
            rfn_probe=Path(args.rfn_probe) if args.rfn_probe else None,
            exllamav3_dir=Path(args.exllamav3_dir) if args.exllamav3_dir else None,
            remeasure=bool(args.remeasure),
        )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_draft(args: argparse.Namespace) -> int:
    configure_xet_env()
    from .draft import DraftJobConfig, run_draft_batch, run_draft_job

    try:
        rates = parse_bits_spec(args.bits)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2

    cfg = DraftJobConfig(
        draft_dir=Path(args.model),
        work_dir=Path(args.work_dir),
        out_dir=Path(args.out_dir),
        target_bpw=rates[0],
        target_dir=Path(args.target) if args.target else None,
        no_target=bool(args.no_target),
        cal_data=Path(args.cal_data) if args.cal_data else None,
        cal_rows=int(args.cal_rows),
        cal_cols=int(args.cal_cols),
        devices=str(args.devices),
        effort=str(args.effort),
        polish_mode=str(args.polish),
        run_bench=not bool(args.no_bench),
        compare_draft=Path(args.compare_draft) if args.compare_draft else None,
        hess_dir=Path(args.hessians) if args.hessians else None,
        eval_suite=str(args.eval_suite),
        skip_fc_hin=not bool(args.include_fc_hin),
        out_scales=str(args.out_scales),
        h1=bool(args.h1),
        hreg=float(args.hreg) if args.hreg is not None else None,
        shard_size_mb=int(args.shard_size),
        no_swap=bool(args.no_swap),
        resume=bool(args.resume),
        dry_run=bool(args.dry_run),
    )
    try:
        summary = run_draft_batch(cfg, rates) if len(rates) > 1 else run_draft_job(cfg)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_mtp(args: argparse.Namespace) -> int:
    from .mtp_opt import MtpQuantConfig, run_mtp_job

    cfg = MtpQuantConfig(
        model_dir=Path(args.model),
        work_dir=Path(args.work_dir),
        out_file=Path(args.out_file),
        target_bpw=float(args.bits),
        min_k=int(args.min_k),
        max_k=int(args.max_k),
        max_new_tokens=int(args.max_new_tokens),
        polish_svh=not bool(args.no_polish),
        dry_run=bool(args.dry_run),
    )
    try:
        summary = run_mtp_job(cfg)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_yaqa(args: argparse.Namespace) -> int:
    from .yaqa_fast import collect_yaqa_1pass, mix_hessians

    if args.yaqa_cmd == "collect":
        devs = [int(x) for x in str(args.devices).split(",")]
        rv_str = str(args.reserve_vram).strip().lower()
        rvs = None if rv_str in ("", "auto") else [float(x) for x in rv_str.split(",")]
        count = collect_yaqa_1pass(
            args.model,
            args.cal_data,
            args.out_dir,
            devices=devs,
            reserve_vram=rvs,
            rows=args.rows,
            cols=args.cols,
            flush_rows=args.flush_rows,
            samples=args.samples,
            temperature=args.temperature,
            seed=args.seed,
            grad_ckpt=not bool(args.no_grad_ckpt),
            logit_chunk_tokens=int(args.logit_chunk_tokens),
            max_ram_gb=args.max_ram_gb,
            resume=not bool(args.no_resume),
        )
        print(json.dumps({"cmd": "collect", "out_dir": str(args.out_dir), "files": count}, indent=2))
        return 0
    if args.yaqa_cmd == "mix":
        count = mix_hessians(args.a, args.wa, args.b, args.wb, args.out_dir, workers=args.workers)
        print(json.dumps({"cmd": "mix", "out_dir": str(args.out_dir), "files": count}, indent=2))
        return 0
    print(f"FAIL: unknown yaqa subcommand {args.yaqa_cmd!r}", file=sys.stderr)
    return 2


def _cmd_polish(args: argparse.Namespace) -> int:
    mode = str(args.mode)
    bits = float(args.bits)
    if mode == "auto":
        mode = "fast" if bits <= POLISH_AUTO_MAX_BPW else "ridge"

    if mode != "ridge" and bits >= 4.0:
        payload = {
            "out_dir": str(args.out_dir),
            "bits": bits,
            "mode": mode,
            "status": "skipped",
            "reason": "gradient polish is hard-disabled at bpw >= 4.0 (use --mode ridge)",
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not args.base_model:
        payload = {
            "out_dir": str(args.out_dir),
            "bits": bits,
            "mode": mode,
            "status": "skipped",
            "reason": "provide -i/--base-model (BF16 reference) to run polish",
        }
        print(json.dumps(payload, indent=2))
        return 0

    try:
        polish_mod = importlib.import_module(".polish", package=__package__)
    except Exception as exc:
        print(f"FAIL: polish module unavailable: {exc}", file=sys.stderr)
        return 1

    dev = parse_primary_device(args.devices)
    out_path = Path(args.out_dir)
    ref_path = Path(args.base_model)
    if args.cal_data and Path(args.cal_data).is_file():
        tr_b, va_b = _load_cal_split_rows(Path(args.cal_data))
    else:
        from .runner import _load_auto_cal_rows

        rows = _load_auto_cal_rows(ref_path, None, max_rows=32, max_cols=1024)
        val_n = min(8, max(1, len(rows) // 4))
        train_n = max(1, len(rows) - val_n)
        tr_b, va_b = rows[:train_n], rows[train_n:]

    if mode == "ridge":
        result = polish_mod.run_exl3_block_ridge_polish(
            out_path,
            ref_path,
            batches=tr_b + va_b,
            num_train=len(tr_b),
            device=dev,
        )
    else:
        steps = 64 if mode == "fast" else (256 if mode == "deep" else 128)
        result = polish_mod.run_exl3_torch_polish(
            out_path,
            ref_path,
            bits=bits,
            train_batches=tr_b,
            val_batches=va_b,
            mode=mode,
            steps=steps,
            force=bits > POLISH_AUTO_MAX_BPW,
            device=dev,
        )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    report: DiagReport | None = None
    if args.report_json:
        raw = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
        raw["layer_rfn_spikes"] = tuple(raw.get("layer_rfn_spikes", ()))
        raw["q_fallback_tensors"] = tuple(raw.get("q_fallback_tensors", ()))
        report = DiagReport(**raw)
    result = run_verify(
        args.out_dir,
        base_config=args.base_config,
        report=report,
        require_provenance=not args.skip_provenance,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def _cmd_publish(args: argparse.Namespace) -> int:
    repo_id = args.repo_id
    if not repo_id:
        if not args.model_name or args.bits is None:
            print(
                "FAIL: provide --repo-id or both --model-name and --bits",
                file=sys.stderr,
            )
            return 2
        repo_id = default_repo_id(args.model_name, args.bits, org=args.org)
    result = publish_checkpoint(
        args.out_dir,
        repo_id=repo_id,
        org=args.org,
        collection=args.collection,
        namespace=args.namespace,
        note=args.note,
        message=args.message,
    )
    print(json.dumps(result, indent=2))
    return 0


def _add_shared_quant_args(p: argparse.ArgumentParser, *, include_recipe: bool) -> None:
    p.add_argument("-i", "--model", "--in-dir", dest="model", default=None, help="Base BF16/FP16 model directory")
    p.add_argument("-w", "--work-dir", dest="work_dir", default=None, help="Scratch and reusable cache directory")
    p.add_argument("-o", "--out-dir", dest="out_dir", default=None, help="Output EXL3 checkpoint directory")
    p.add_argument("--config", default=None, help="Optional YAML preset/run config (CLI flags override)")
    p.add_argument("--prep-dir", default=None, help="Optional shared prep directory (block_kl.json + hout_diag/)")
    p.add_argument("-b", "--bits", dest="bits", type=str, default=None, help="Target bitrate in bpw, or comma-separated batch list (e.g. 2.5,3.0,3.5,4.0)")
    p.add_argument("--alloc-mode", choices=("auto", "shaped", "probe"), default=None, help="Max-effort allocation mode: auto (probe-free shaped), shaped, or probe")
    p.add_argument("-hb", "--head-bits", "--head_bits", dest="head_bits", type=float, default=None, help="lm_head bitrate (default: keep recipe, else 6)")
    p.add_argument("-vb", "--vision-bits", "--vision_bits", dest="vision_bits", type=int, default=None, help="Vision tower bitrate (default: 6)")
    p.add_argument("-mb", "--mtp-bits", "--mtp_bits", dest="mtp_bits", type=float, default=None, help="MTP head bitrate (default: 3.0)")
    p.add_argument("-ngb", "--ngram-bits", dest="ngram_bits", type=int, default=None, help="N-gram table bitrate")
    p.add_argument("-ngf", "--ngram-file", dest="ngram_file", default=None, help="Precomputed n-gram table path")
    p.add_argument("-eb", "--embed-bits", "--embed_bits", dest="embed_bits", type=int, default=None, help="Embedding bitrate (default: 16)")
    p.add_argument("-ss", "--shard-size", dest="shard_size", type=int, default=None, help="Output shard size in MB (default: 8192)")
    p.add_argument("-cr", "--cal-rows", dest="cal_rows", type=int, default=None, help="Calibration row count (default: profile)")
    p.add_argument("-cc", "--cal-cols", dest="cal_cols", type=int, default=None, help="Calibration sequence width (default: 2048)")
    p.add_argument("-cd", "--cal-data", dest="cal_data", default=None, help="Calibration safetensors file (e.g. cal_trace.safetensors)")
    p.add_argument("--stock-cal", action="store_true", help="Record stock calibration mode in provenance metadata")
    p.add_argument("-hess", "--hessians", dest="hessians", default=None, help="Precomputed exllamav3 --hessians directory (e.g. from util/yaqa_hessians.py)")
    p.add_argument("--two-sided-hout", action="store_true", help="Use full two-sided H_out LDLQ (default when -hess is provided)")
    p.add_argument("--one-sided-hout", action="store_true", help="Pass -h1 to keep one-sided LDLQ with -hess")
    p.add_argument("--out-scales", "--out_scales", dest="out_scales", choices=("auto", "yaqa", "always", "never"), default=None, help="exllamav3 --out_scales mode (default: auto)")
    p.add_argument("-hreg", "--hessians-reg", dest="hessians_reg", type=float, default=None, help="Two-sided output Hessian regularization (default: 0.10)")
    p.add_argument("--adjoint-alloc", action="store_true", help="Opt-in auto heuristic hout_diag measurement")
    p.add_argument("--no-auto-hout", action="store_true", help="Disable auto hout_diag measurement")
    p.add_argument("--eptp", action="store_true", help="Enable selective EPTP trellis re-packing after conversion")
    p.add_argument("--eptp-max-tensors", type=int, default=None, help="Max tensors for selective EPTP re-packing (default: 48)")
    p.add_argument("--no-ulp-snap", action="store_true", help="Disable FP16 ULP snapping after gradient polish")
    if include_recipe:
        p.add_argument("-rcp", "--recipe", dest="recipe", default=None, help="Existing EXL3/SC YAML recipe (preserves recipe head_bits)")
    p.add_argument("-d", "--devices", dest="devices", default=None, help="CUDA device index list, e.g. 0 or 0,1 (default: 0)")
    p.add_argument("--effort", choices=EFFORT_CHOICES, default=None, help="Quality/memory preset: fast, standard, max (alias: high)")
    p.add_argument("--polish", choices=("auto", "off", "ridge", "fast", "full", "deep"), default=None, help="Post-quant polish mode (default: profile)")
    p.add_argument("-mae", "--moe-affinity-eps", dest="moe_affinity_eps", type=float, default=None, help="MoE affinity epsilon (default: 0.01)")
    p.add_argument("--no-swap", action="store_true", help="Keep Hessians on GPU instead of swapping to CPU RAM")
    p.add_argument("-r", "--resume", dest="resume", action="store_true", help="Resume an interrupted conversion job")
    p.add_argument("--dry-run", action="store_true", help="Print preflight plan and exit without touching the GPU")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pack-llama",
        description="pack-llama: stock-compatible EXL3 quantization, bit allocation, scale polish, and verification",
    )
    p.add_argument("-V", "--version", action="version", version=f"pack-llama {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    doc = sub.add_parser("doctor", help="Inspect GPUs, RAM, /dev/shm, disk, and exllamav3 readiness")
    doc.add_argument("-w", "--work-dir", dest="work_dir", default=".", help="Directory to check free disk space")
    doc.set_defaults(fn=_cmd_doctor)

    ins = sub.add_parser("inspect", help="Inspect model traits and weight geometry (0 VRAM)")
    ins.add_argument("-i", "--model", "--in-dir", dest="model", required=True, help="Local model directory or config.json")
    ins.add_argument("-o", "--out", dest="out", default=None, help="Optional profile.json output path")
    ins.set_defaults(fn=_cmd_inspect)

    qnt = sub.add_parser(
        "quant",
        help="Run stock exllamav3 conversion with pack-llama hooks and contract check",
    )
    _add_shared_quant_args(qnt, include_recipe=True)
    qnt.set_defaults(fn=_cmd_quant)

    sc_p = sub.add_parser(
        "sc",
        help="Run cached exllamav3 SC (trace -> measure -> optimize) then pack-llama quant",
    )
    _add_shared_quant_args(sc_p, include_recipe=False)
    sc_p.add_argument("--sc-dir", default=None, help="Cache directory for SC trace, measurements, and recipes (default: <work-dir>/sc)")
    sc_p.add_argument("--trace-model", default=None, help="Optional faster quant (e.g. 6 bpw) to generate the self-calibration trace")
    sc_p.add_argument("--rfn-probe", default=None, help="Optional rfn.json from sc_rfn_probe.py")
    sc_p.add_argument("--exllamav3-dir", default=None, help="Path to exllamav3 repo containing sc_trace.py/sc_measure.py/sc_optimize.py")
    sc_p.add_argument("--remeasure", action="store_true", help="Re-run sc_measure.py even if noise_attrib.json is cached")
    sc_p.add_argument("--sc-general-mix", type=float, default=0.15, help="Fraction of general standard_cal_data blended into SC calibration (default: 0.15)")
    sc_p.add_argument("--pure-sc", action="store_true", help="Disable general corpus blending in SC calibration (equivalent to --sc-general-mix 0.0)")
    sc_p.set_defaults(fn=_cmd_sc)

    drf = sub.add_parser(
        "draft",
        help="Quantize a standalone DFlash-2 drafter with target-coupled cache, 16-bit glue, polish, and tau bench",
    )
    drf.add_argument("-i", "--model", "--in-dir", dest="model", required=True, help="BF16/FP16 DFlash draft model directory")
    drf.add_argument("-w", "--work-dir", dest="work_dir", required=True, help="Scratch and reusable draft_cache directory")
    drf.add_argument("-o", "--out-dir", dest="out_dir", required=True, help="Output EXL3 draft checkpoint directory")
    drf.add_argument("--target", dest="target", default=None, help="Target BF16 or EXL3 model directory for aux hidden states and tau bench")
    drf.add_argument("--no-target", action="store_true", help="Allow uncalibrated draft quantization without --target (lower low-bit tau)")
    drf.add_argument("-b", "--bits", dest="bits", type=str, default="6.0", help="Target draft bitrate or batch list (default: 6.0; e.g. 3.0,4.0,6.0,8.0)")
    drf.add_argument("-cd", "--cal-data", dest="cal_data", default=None, help="Optional calibration safetensors file")
    drf.add_argument("-cr", "--cal-rows", dest="cal_rows", type=int, default=32, help="Calibration row count (default: 32)")
    drf.add_argument("-cc", "--cal-cols", dest="cal_cols", type=int, default=1024, help="Calibration sequence width (default: 1024)")
    drf.add_argument("-ss", "--shard-size", dest="shard_size", type=int, default=8192, help="Output shard size in MB (default: 8192)")
    drf.add_argument("-d", "--devices", dest="devices", default="0", help="CUDA device index list (default: 0)")
    drf.add_argument("--effort", choices=EFFORT_CHOICES, default="max", help="Quality/memory preset (default: max)")
    drf.add_argument("--polish", choices=("off", "ridge"), default="ridge", help="Draft polish mode (default: ridge)")
    drf.add_argument("-hess", "--hessians", dest="hessians", default=None, help="Precomputed draft Hessian directory (<key>.safetensors with hin and/or hout_diag)")
    drf.add_argument("--eval-suite", choices=("quick", "50"), default="quick", help="Tau benchmark suite: quick (8 prompts) or 50 (disjoint 50-prompt gate)")
    fc_grp = drf.add_mutually_exclusive_group()
    fc_grp.add_argument("--skip-fc-hin", action="store_true", default=True, help="Skip H_in for wide fc projection (default: on)")
    fc_grp.add_argument("--include-fc-hin", action="store_true", default=False, help="Include OAS-shrunk H_in for wide fc projection")
    drf.add_argument("--out-scales", choices=("auto", "yaqa"), default="auto", help="Output channel scales (auto switches to yaqa when hout_diag is present)")
    drf.add_argument("--h1", action="store_true", help="Pass -h1 (--hessians_one_sided) to exllamav3 convert_model")
    drf.add_argument("-hreg", "--hreg", dest="hreg", type=float, default=None, help="Override exllamav3 -hreg (defaults to _draft_hess_meta.json recommended_hreg)")
    drf.add_argument("--no-bench", action="store_true", help="Skip the built-in speculative tau/tok/s benchmark")
    drf.add_argument("--compare-draft", default=None, help="Optional baseline EXL3 drafter to compare tau/tok/s against")
    drf.add_argument("--no-swap", action="store_true", help="Keep Hessians on GPU instead of swapping to CPU RAM")
    drf.add_argument("-r", "--resume", dest="resume", action="store_true", help="Resume an interrupted draft conversion job")
    drf.add_argument("--dry-run", action="store_true", help="Print draft preflight plan and exit without touching the GPU")
    drf.set_defaults(fn=_cmd_draft)

    mtp = sub.add_parser(
        "mtp",
        help="Calibrate, allocate, and .svh-polish an embedded DFly2/DFly2-LC MTP drafter (exllamav3 >= 1.7.6)",
    )
    mtp.add_argument("-i", "--model", "--in-dir", dest="model", required=True, help="Model directory containing DFly MTP weights")
    mtp.add_argument("-w", "--work-dir", dest="work_dir", required=True, help="Scratch directory for calib_state.pt and mtp_recipe.yaml")
    mtp.add_argument("-o", "--out-file", dest="out_file", required=True, help="Output quantized mtp.safetensors path")
    mtp.add_argument("-b", "--bits", dest="bits", type=float, default=4.0, help="Target linear average bitrate (default: 4.0)")
    mtp.add_argument("--min-k", dest="min_k", type=int, default=3, help="Minimum integer bitrate per tensor (default: 3)")
    mtp.add_argument("--max-k", dest="max_k", type=int, default=8, help="Maximum integer bitrate per tensor (default: 8)")
    mtp.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=96, help="Max generated tokens per calibration prompt (default: 96)")
    mtp.add_argument("--no-polish", action="store_true", help="Skip held-out zero-regression .svh ridge polish")
    mtp.add_argument("--dry-run", action="store_true", help="Print MTP preflight plan and exit without touching the GPU")
    mtp.set_defaults(fn=_cmd_mtp)

    yqa = sub.add_parser(
        "yaqa",
        help="Collect RAM-auto-batched 2-sided YAQA Hout Hessians or blend two Hessian directories",
    )
    yqa_sub = yqa.add_subparsers(dest="yaqa_cmd", required=True)
    ycol = yqa_sub.add_parser("collect", help="Collect unweighted Hout Hessians with host-RAM auto-batching")
    ycol.add_argument("-i", "-m", "--model", "--model-dir", dest="model", required=True, help="BF16/FP16 model directory")
    ycol.add_argument("-cd", "-c", "--cal-data", dest="cal_data", required=True, help="Calibration safetensors file")
    ycol.add_argument("-o", "--out-dir", dest="out_dir", required=True, help="Output Hessian directory")
    ycol.add_argument("-d", "--devices", dest="devices", default="0", help="CUDA device index list (default: 0)")
    ycol.add_argument("-rv", "--reserve-vram", dest="reserve_vram", default="auto", help="Reserve VRAM per GPU or 'auto'")
    ycol.add_argument("-r", "--rows", dest="rows", type=int, default=128, help="Calibration row count (default: 128)")
    ycol.add_argument("-cc", "--cols", dest="cols", type=int, default=2048, help="Calibration sequence width (default: 2048)")
    ycol.add_argument("--flush-rows", dest="flush_rows", type=int, default=16, help="Preferred rows per GPU flush (default: 16)")
    ycol.add_argument("--max-ram-gb", dest="max_ram_gb", type=float, default=None, help="Override available host RAM budget in GiB")
    ycol.add_argument("--no-resume", dest="no_resume", action="store_true", help="Recompute existing Hessian files")
    ycol.add_argument("-n", "--samples", dest="samples", type=int, default=1, help="Samples per row (default: 1)")
    ycol.add_argument("-t", "--temperature", dest="temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0)")
    ycol.add_argument("--seed", dest="seed", type=int, default=0, help="RNG seed (default: 0)")
    ycol.add_argument("--no-grad-ckpt", dest="no_grad_ckpt", action="store_true", help="Disable gradient checkpointing")
    ycol.add_argument("--logit-chunk-tokens", dest="logit_chunk_tokens", type=int, default=256, help="Token chunk width for softmax/grad (default: 256)")
    ycol.set_defaults(fn=_cmd_yaqa)

    ymix = yqa_sub.add_parser("mix", help="Linearly blend two unweighted YAQA Hessian directories")
    ymix.add_argument("--a", required=True, help="First Hessian directory")
    ymix.add_argument("--wa", type=float, default=0.85, help="Weight for directory A (default: 0.85)")
    ymix.add_argument("--b", required=True, help="Second Hessian directory")
    ymix.add_argument("--wb", type=float, default=0.15, help="Weight for directory B (default: 0.15)")
    ymix.add_argument("-o", "--out-dir", dest="out_dir", required=True, help="Output blended Hessian directory")
    ymix.add_argument("--workers", type=int, default=8, help="Parallel CPU workers (default: 8)")
    ymix.set_defaults(fn=_cmd_yaqa)

    pol = sub.add_parser("polish", help="Polish an existing stock EXL3 checkpoint against its BF16 teacher")
    pol.add_argument("-o", "--out-dir", dest="out_dir", required=True, help="Quantized EXL3 checkpoint directory")
    pol.add_argument("-b", "--bits", dest="bits", type=float, required=True, help="Checkpoint bitrate in bpw")
    pol.add_argument("--mode", choices=("auto", "ridge", "fast", "full", "deep"), default="auto", help="Polish mode (auto: fast <= 3.0, ridge > 3.0)")
    pol.add_argument("-i", "--base-model", dest="base_model", default=None, help="BF16/FP16 reference model directory")
    pol.add_argument("-cd", "--cal-data", dest="cal_data", default=None, help="Optional calibration safetensors file")
    pol.add_argument("-d", "--devices", dest="devices", default="0", help="CUDA device index (default: 0)")
    pol.set_defaults(fn=_cmd_polish)

    evl = sub.add_parser("eval", help="Verify stock exllamav3 export contract and optional diagnostic gates")
    evl.add_argument("out_dir", help="Exported EXL3 checkpoint directory")
    evl.add_argument("--base-config", default=None, help="Optional base model config.json")
    evl.add_argument("--report-json", default=None, help="Optional DiagReport JSON file")
    evl.add_argument("--skip-provenance", action="store_true", help="Skip pack_llama provenance check")
    evl.set_defaults(fn=_cmd_eval)

    pub = sub.add_parser("publish", help="Upload a verified EXL3 checkpoint via Xet to Hugging Face")
    pub.add_argument("-o", "--out-dir", dest="out_dir", required=True, help="Verified EXL3 checkpoint directory")
    pub.add_argument("--repo-id", default=None, help="Target HF repo ID (overrides --org/--model-name/--bits)")
    pub.add_argument("--org", default=DEFAULT_HF_ORG, help=f"Target HF org (default: {DEFAULT_HF_ORG})")
    pub.add_argument("--model-name", default=None, help="Base model name for default repo ID")
    pub.add_argument("-b", "--bits", dest="bits", type=float, default=None, help="Target bpw for default repo ID")
    pub.add_argument("--collection", default=None, help="Optional HF collection title")
    pub.add_argument("--namespace", default=None, help="Optional HF collection namespace")
    pub.add_argument("--note", default=None, help="Optional HF collection item note")
    pub.add_argument("-m", "--message", dest="message", default="Upload pack-llama EXL3 checkpoint", help="Commit message for HF upload")
    pub.set_defaults(fn=_cmd_publish)

    cm = sub.add_parser(
        "convert-mistral",
        help="Losslessly convert Mistral consolidated NemoChonk checkpoint to HF format preserving MXFP4/FP8 packing",
    )
    cm.add_argument("-i", "--in-dir", dest="in_dir", required=True, help="Mistral consolidated source directory")
    cm.add_argument("-o", "--out-dir", dest="out_dir", required=True, help="Output HF NemoChonkForConditionalGeneration directory")
    cm.add_argument("--dry-run", action="store_true", help="Validate key mapping without writing shards")
    cm.set_defaults(fn=_cmd_convert_mistral)

    return p


def _cmd_convert_mistral(args: argparse.Namespace) -> int:
    from .mistral_convert import convert_mistral_nemochonk_to_hf

    res = convert_mistral_nemochonk_to_hf(
        args.in_dir,
        args.out_dir,
        dry_run=bool(args.dry_run),
        log=lambda msg: print(f"[pack-llama] {msg}", file=sys.stderr, flush=True),
    )
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
