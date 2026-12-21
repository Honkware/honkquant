"""Tier 6: Clean stdlib argparse CLI for pack-llama v2."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from .publish import DEFAULT_HF_ORG, configure_xet_env, default_repo_id, publish_checkpoint
from .runner import (
    POLISH_MAX_BPW,
    QuantJobConfig,
    inspect_model,
    run_doctor,
    run_quant_job,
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


def _cmd_quant(args: argparse.Namespace) -> int:
    configure_xet_env()
    cfg = QuantJobConfig(
        in_dir=Path(args.model),
        work_dir=Path(args.work_dir),
        out_dir=Path(args.out_dir),
        target_bpw=args.bits,
        head_bits=args.head_bits,
        vision_bits=args.vision_bits,
        mtp_bits=args.mtp_bits,
        ngram_bits=args.ngram_bits,
        cal_rows=args.cal_rows,
        cal_cols=args.cal_cols,
        cal_data=Path(args.cal_data) if args.cal_data else None,
        stock_cal=bool(args.stock_cal),
        hessians_dir=Path(args.hessians) if args.hessians else None,
        hessians_one_sided=not bool(args.two_sided_hout),
        recipe_path=Path(args.recipe) if args.recipe else None,
        devices=args.devices,
        effort=args.effort,
        polish_mode=args.polish,
        enable_adjoint_alloc=bool(args.adjoint_alloc),
        enable_eptp=bool(args.eptp),
        eptp_max_tensors=int(args.eptp_max_tensors),
        polish_ulp_snap=not bool(args.no_ulp_snap),
        moe_affinity_eps=args.moe_affinity_eps,
        no_swap=bool(args.no_swap),
        resume=bool(args.resume),
    )
    summary = run_quant_job(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_polish(args: argparse.Namespace) -> int:
    if args.bits >= POLISH_MAX_BPW:
        payload = {
            "out_dir": str(args.out_dir),
            "bits": args.bits,
            "mode": args.mode,
            "status": "skipped",
            "reason": f"polish is hard-disabled at bpw >= {POLISH_MAX_BPW:g}",
        }
        print(json.dumps(payload, indent=2))
        return 0
    try:
        polish_mod = importlib.import_module(".polish", package=__package__)
    except Exception as exc:
        print(f"FAIL: polish module unavailable: {exc}", file=sys.stderr)
        return 1
    run_fn = getattr(polish_mod, "run_polish_job", None)
    if run_fn is None:
        payload = {
            "out_dir": str(args.out_dir),
            "bits": args.bits,
            "mode": args.mode,
            "status": "ready",
            "reason": "polish runtime entrypoint requires GPU exllamav3 build",
        }
        print(json.dumps(payload, indent=2))
        return 0
    result = run_fn(
        Path(args.out_dir),
        bits=args.bits,
        mode=args.mode,
        base_model=Path(args.base_model) if args.base_model else None,
        devices=args.devices,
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pack-llama",
        description="pack-llama v2: stock-compatible EXL3 quantization, optimal bit allocation, and verification",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    doc = sub.add_parser("doctor", help="Inspect GPUs, RAM, /dev/shm, exllamav3, and Xet readiness")
    doc.add_argument("--work-dir", default=".")
    doc.set_defaults(fn=_cmd_doctor)

    ins = sub.add_parser("inspect", help="Stage 1: inspect model traits and weight geometry (0 VRAM)")
    ins.add_argument("--model", required=True, help="Local model directory or config.json")
    ins.add_argument("--out", default=None, help="Optional profile.json output path")
    ins.set_defaults(fn=_cmd_inspect)

    qnt = sub.add_parser(
        "quant",
        help="Run stock exllamav3 conversion with pack-llama v2 hooks and contract verification",
    )
    qnt.add_argument("--model", required=True, help="Base model directory")
    qnt.add_argument("--work-dir", required=True)
    qnt.add_argument("--out-dir", required=True)
    qnt.add_argument("--bits", type=float, required=True)
    qnt.add_argument("--head-bits", type=float, default=8.0)
    qnt.add_argument("--vision-bits", type=int, default=6)
    qnt.add_argument("--mtp-bits", type=float, default=3.0)
    qnt.add_argument("--ngram-bits", type=int, default=None)
    qnt.add_argument("--cal-rows", type=int, default=250)
    qnt.add_argument("--cal-cols", type=int, default=2048)
    qnt.add_argument("--cal-data", default=None)
    qnt.add_argument(
        "--stock-cal",
        action="store_true",
        help="Force pure stock calibration (default: pack-llama Zero-Gen 80/20 + cold-expert supplemental pass)",
    )
    qnt.add_argument("--hessians", default=None)
    qnt.add_argument(
        "--two-sided-hout",
        action="store_true",
        help="Use full LW-QIS two-sided H_out instead of diagonal -h1 hout_diag",
    )
    qnt.add_argument(
        "--adjoint-alloc",
        action="store_true",
        help="Run stratified exact-Fisher sensitivity + HiGHS MILP allocation and auto-export hout_diag",
    )
    qnt.add_argument("--eptp", action="store_true", help="Enable selective E2E-Proximal Trellis Re-Packing")
    qnt.add_argument("--eptp-max-tensors", type=int, default=48, help="Max tensors for selective EPTP re-packing")
    qnt.add_argument("--no-ulp-snap", action="store_true", help="Disable gradient-guided FP16 ULP snapping after polish")
    qnt.add_argument("--recipe", default=None)
    qnt.add_argument("--devices", default="0")
    qnt.add_argument("--effort", choices=("standard", "high"), default="standard")
    qnt.add_argument("--polish", choices=("off", "fast", "full", "deep"), default="off")
    qnt.add_argument("--moe-affinity-eps", type=float, default=0.01)
    qnt.add_argument("--no-swap", action="store_true")
    qnt.add_argument("--resume", action="store_true")
    qnt.set_defaults(fn=_cmd_quant)

    pol = sub.add_parser("polish", help="Stage 5: opt-in post-refit scale polish (strictly bpw < 3.5)")
    pol.add_argument("--out-dir", required=True, help="Quantized EXL3 checkpoint directory")
    pol.add_argument("--bits", type=float, required=True, help="Checkpoint bitrate in bpw")
    pol.add_argument("--mode", choices=("fast", "full", "deep"), default="fast")
    pol.add_argument("--base-model", default=None, help="Optional BF16 teacher model directory")
    pol.add_argument("--devices", default="0")
    pol.set_defaults(fn=_cmd_polish)

    evl = sub.add_parser("eval", help="Stage 6: verify stock exllamav3 contract and diagnostic gates")
    evl.add_argument("out_dir", help="Exported EXL3 checkpoint directory")
    evl.add_argument("--base-config", default=None, help="Optional base model config.json")
    evl.add_argument("--report-json", default=None, help="Optional DiagReport JSON file")
    evl.add_argument("--skip-provenance", action="store_true")
    evl.set_defaults(fn=_cmd_eval)

    pub = sub.add_parser("publish", help="Upload verified EXL3 checkpoint via Xet to Hugging Face")
    pub.add_argument("--out-dir", required=True)
    pub.add_argument("--repo-id", default=None, help="Target HF repo ID (overrides --org/--model-name/--bits)")
    pub.add_argument("--org", default=DEFAULT_HF_ORG, help=f"Target HF org (default: {DEFAULT_HF_ORG})")
    pub.add_argument("--model-name", default=None, help="Base model name for default repo ID")
    pub.add_argument("--bits", type=float, default=None, help="Target bpw for default repo ID")
    pub.add_argument("--collection", default=None, help="Optional HF collection title")
    pub.add_argument("--namespace", default=None)
    pub.add_argument("--note", default=None)
    pub.add_argument("--message", default="Upload pack-llama v2 EXL3 checkpoint")
    pub.set_defaults(fn=_cmd_publish)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
