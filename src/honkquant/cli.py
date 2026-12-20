"""Flat stdlib CLI front door for HonkQuant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .contract import (
    allow_global_r1,
    inspect_model_topology,
    min_cal_seqlen,
    validate_export_contract,
)
from .kernels.dispatch import backend_info
from .pool import PoolEvent, build_ladder_tasks, init_pool, probe_host, step_pool
from .publish import batched_checkpoint_commit, configure_xet_env, ensure_collection_and_add_model
from .runner import (
    ConvertConfig,
    build_surgical_launch_recipe,
    compile_recipe_from_sc_measure,
    run_honkquant_convert,
)


def _parse_bits_list(raw: str) -> list[float]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("bits list must contain at least one bitrate")
    return vals


def _cmd_doctor(args: argparse.Namespace) -> int:
    configure_xet_env()
    profile = probe_host(args.work_dir)
    kinfo = backend_info()
    payload = {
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
        "ram_gb": profile.ram_gb,
        "shm_free_gb": profile.shm_free_gb,
        "disk_free_gb": profile.disk_free_gb,
        "has_mojo": profile.has_mojo,
        "has_xet": profile.has_xet,
        "heterogeneous": profile.is_heterogeneous,
        "kernels": kinfo,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    profile = probe_host(args.work_dir)
    topo = inspect_model_topology(args.model) if Path(args.model).exists() else None
    bits_list = _parse_bits_list(args.bits)
    tasks = build_ladder_tasks(
        bits_list,
        enable_verify=not args.no_verify,
        enable_draft_polish=args.draft_polish,
    )
    gpus = profile.gpus
    if not gpus:
        from .specs import GpuInfo

        gpus = (GpuInfo(index=0, name="virtual-gpu", vram_gb=32.0),)
    state, effects = step_pool(init_pool(gpus, tasks), PoolEvent(kind="tick", now=0.0))
    out = {
        "model": args.model,
        "bits": bits_list,
        "gpu_count": len(gpus),
        "allow_global_r1": allow_global_r1(topo) if topo is not None else None,
        "min_cal_seqlen": min_cal_seqlen(topo) if topo is not None else None,
        "topology": topo.arch if topo is not None else None,
        "total_tasks": len(tasks),
        "initial_launches": [
            {"task": e.task_id, "gpus": list(e.gpus), "kind": e.kind} for e in effects
        ],
        "pending_after_tick0": len(state.pending),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_check_contract(args: argparse.Namespace) -> int:
    topo = inspect_model_topology(args.base_config) if args.base_config else None
    violations = validate_export_contract(
        args.out_dir,
        topo=topo,
        require_provenance=not args.skip_provenance,
    )
    if violations:
        for v in violations:
            print(f"FAIL: {v}", file=sys.stderr)
        return 1
    print(f"OK: {args.out_dir} satisfies stock exllamav3 v1.7.5 contract")
    return 0


def _cmd_recipe(args: argparse.Namespace) -> int:
    topo = inspect_model_topology(args.model)
    if args.sc_measure:
        yaml_text, _ = compile_recipe_from_sc_measure(
            args.sc_measure,
            args.bits,
            topo,
            default_head_bits=int(round(args.head_bits)),
            mtp_bits=args.mtp_bits,
            vision_bits=args.vision_bits,
        )
    else:
        yaml_text = build_surgical_launch_recipe(
            topo,
            args.bits,
            head_bits=args.head_bits,
            mtp_bits=args.mtp_bits,
            vision_bits=args.vision_bits,
        )
    if args.out:
        Path(args.out).write_text(yaml_text, encoding="utf-8")
        print(f"Wrote recipe to {args.out}")
    else:
        print(yaml_text, end="")
    return 0


def _cmd_quant(args: argparse.Namespace) -> int:
    configure_xet_env()
    cfg = ConvertConfig(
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
        hessians_dir=Path(args.hessians) if args.hessians else None,
        recipe_path=Path(args.recipe) if args.recipe else None,
        devices=args.devices,
        moe_affinity_eps=args.moe_affinity_eps,
    )
    summary = run_honkquant_convert(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    configure_xet_env()
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    root = Path(args.out_dir)
    files = [(p, str(p.relative_to(root))) for p in sorted(root.rglob("*")) if p.is_file()]
    batched_checkpoint_commit(api, args.repo_id, files, args.message)
    if args.collection:
        ns = args.namespace or args.repo_id.split("/")[0]
        slug = ensure_collection_and_add_model(
            ns,
            args.collection,
            args.repo_id,
            note=args.note,
        )
        print(f"Published {args.repo_id} and added to collection {slug}")
    else:
        print(f"Published {args.repo_id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="honkquant",
        description="HonkQuant: zero-fork EXL3 quantization, minimax Auto-SC, TVQ-EXL3 polish, and verification",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    doc = sub.add_parser("doctor", help="Inspect GPUs, NUMA, RAM, /dev/shm, Mojo 1.3, and Xet readiness")
    doc.add_argument("--work-dir", default=".")
    doc.set_defaults(fn=_cmd_doctor)

    pln = sub.add_parser("plan", help="Preview All-GPU DAG schedule and topology guards")
    pln.add_argument("--model", required=True, help="Local model dir or config.json")
    pln.add_argument("--bits", default="2.0,2.5,3.0,3.5,4.0,5.0,6.0")
    pln.add_argument("--work-dir", default=".")
    pln.add_argument("--no-verify", action="store_true")
    pln.add_argument("--draft-polish", action="store_true")
    pln.set_defaults(fn=_cmd_plan)

    chk = sub.add_parser("check-contract", help="Verify stock exllamav3 v1.7.5 binary & fast-path contract")
    chk.add_argument("out_dir", help="Exported EXL3 checkpoint directory")
    chk.add_argument("--base-config", default=None, help="Optional base model config.json for DFlash-2/R1 check")
    chk.add_argument("--skip-provenance", action="store_true")
    chk.set_defaults(fn=_cmd_check_contract)

    rcp = sub.add_parser("recipe", help="Compile HonkQuant HiGHS MILP or surgical YAML recipe for stock exllamav3")
    rcp.add_argument("--model", required=True, help="Base model dir or config.json/params.json")
    rcp.add_argument("--bits", type=float, required=True)
    rcp.add_argument("--head-bits", type=float, default=6.0)
    rcp.add_argument("--mtp-bits", type=float, default=3.0)
    rcp.add_argument("--vision-bits", type=int, default=6)
    rcp.add_argument("--sc-measure", default=None, help="Optional sc_measure.py JSON for HiGHS MILP compilation")
    rcp.add_argument("--out", default=None, help="Output YAML path (prints to stdout if omitted)")
    rcp.set_defaults(fn=_cmd_recipe)

    qnt = sub.add_parser("quant", help="Run stock exllamav3 conversion with HonkQuant PTQ hooks and contract check")
    qnt.add_argument("--model", required=True, help="Base model directory")
    qnt.add_argument("--work-dir", required=True)
    qnt.add_argument("--out-dir", required=True)
    qnt.add_argument("--bits", type=float, required=True)
    qnt.add_argument("--head-bits", type=float, default=6.0)
    qnt.add_argument("--vision-bits", type=int, default=6)
    qnt.add_argument("--mtp-bits", type=float, default=3.0)
    qnt.add_argument("--ngram-bits", type=int, default=None)
    qnt.add_argument("--cal-rows", type=int, default=250)
    qnt.add_argument("--cal-cols", type=int, default=2048)
    qnt.add_argument("--cal-data", default=None)
    qnt.add_argument("--hessians", default=None)
    qnt.add_argument("--recipe", default=None)
    qnt.add_argument("--devices", default="0")
    qnt.add_argument("--moe-affinity-eps", type=float, default=0.01)
    qnt.set_defaults(fn=_cmd_quant)

    pub = sub.add_parser("publish", help="Upload verified HonkQuant checkpoint via Xet and add to HF collection")
    pub.add_argument("--out-dir", required=True)
    pub.add_argument("--repo-id", required=True)
    pub.add_argument("--collection", default=None, help="Collection title (e.g. HonkQuant)")
    pub.add_argument("--namespace", default=None)
    pub.add_argument("--note", default=None)
    pub.add_argument("--message", default="Upload HonkQuant EXL3 checkpoint")
    pub.set_defaults(fn=_cmd_publish)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
