"""Fast 1-pass host-RAM d-buffered YAQA Hessian collector and linear Hessian blender.

Eliminates the 9-chunk (~7x wasted forward/backward) bottleneck in stock EXL3
`util/yaqa_hessians.py` on high-RAM multi-GPU nodes by:
1. Buffering BF16 output gradients `d` in host RAM for `flush_rows` rows at a time
   (13.6 GiB/row for 30B vs 178 GiB full FP32 Hout = 13x smaller).
2. Flushing `d^T @ d` on all GPUs in parallel using a single reusable FP32 scratch
   buffer per GPU (~1.6 GB), packing the upper triangle on device, and accumulating
   into packed FP32 upper-triangular host buffers (89 GiB total for 30B).
3. Providing `mix_hessians()` to linearly combine two unweighted YAQA Hessian
   directories (`w_a * H_a + w_b * H_b`) in seconds instead of re-running backward.

Outputs are 100% schema-compatible with `exllamav3/convert.py -hess` (`hout` packed
upper triangle + `hout_diag`, divided by total tokens).
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def pack_sym_gpu(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric `(n, n)` FP32 tensor into 1D row-major upper triangle."""
    n = mat.shape[0]
    if _HAS_TRITON and mat.is_cuda:
        from pack_llama.fast_2sided import _pack_sym_kernel

        out = torch.empty((n * (n + 1) // 2,), dtype=torch.float32, device=mat.device)
        grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
        _pack_sym_kernel[grid](mat.contiguous(), out, n=n, BLOCK=32)
        return out
    # Pure PyTorch row-chunked fallback
    out = torch.empty((n * (n + 1) // 2,), dtype=torch.float32, device=mat.device)
    offset = 0
    row_block = 512
    for i0 in range(0, n, row_block):
        i1 = min(n, i0 + row_block)
        m = i1 - i0
        cnt = m * n - (i0 + i1 - 1) * m // 2
        cols_width = n - i0
        mask = torch.ones((m, cols_width), dtype=torch.bool, device=mat.device).triu_()
        out[offset : offset + cnt] = mat[i0:i1, i0:n][mask]
        offset += cnt
    return out


def syrk_upper_cublas_add_(d_f32: torch.Tensor, mat: torch.Tensor, *, block_cols: int = 2560) -> None:
    """Accumulate upper-triangular blocks of `d_f32.T @ d_f32` into `mat` using cuBLAS TF32.

    Computes only upper-triangular column blocks `j >= i` (~44% fewer FLOPs than full
    `mat.addmm_(d_f32.T, d_f32)` while keeping 100% cuBLAS Tensor Core utilization).
    """
    n = d_f32.shape[1]
    if n <= block_cols:
        mat.addmm_(d_f32.T, d_f32)
        return
    for i0 in range(0, n, block_cols):
        i1 = min(n, i0 + block_cols)
        di_t = d_f32[:, i0:i1].T
        mat[i0:i1, i0:n].addmm_(di_t, d_f32[:, i0:n])


def mix_hessians(
    dir_a: str | Path,
    weight_a: float,
    dir_b: str | Path,
    weight_b: float,
    out_dir: str | Path,
    *,
    workers: int = 8,
) -> int:
    """Linearly combine two unweighted YAQA Hessian directories: `w_a * A + w_b * B`.

    Both directories must contain matching `<key>.safetensors` files with `hout`
    (packed or dense) and optional `hout_diag`. Runs in parallel across CPU workers.
    """
    from safetensors.torch import load_file, save_file

    pa = Path(dir_a)
    pb = Path(dir_b)
    po = Path(out_dir)
    po.mkdir(parents=True, exist_ok=True)

    files_a = sorted(pa.glob("*.safetensors"))
    if not files_a:
        raise FileNotFoundError(f"No .safetensors files found in {pa}")

    def _blend_one(fa: Path) -> str:
        fb = pb / fa.name
        if not fb.is_file():
            raise FileNotFoundError(f"Missing matching Hessian file in dir_b: {fb}")
        ta = load_file(str(fa), device="cpu")
        tb = load_file(str(fb), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        for k in ta:
            if k in tb:
                out_tensors[k] = (ta[k].float() * float(weight_a) + tb[k].float() * float(weight_b)).contiguous()
            else:
                out_tensors[k] = ta[k]
        tmp = po / (fa.name + ".tmp")
        dst = po / fa.name
        save_file(out_tensors, str(tmp))
        os.replace(tmp, dst)
        return fa.name

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        done = list(pool.map(_blend_one, files_a))
    return len(done)


def _detect_available_ram_bytes() -> int:
    """Detect available host RAM in bytes from /proc/meminfo or sysconf."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError:
            pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError):
        pass
    return 64 * 1024**3


def plan_yaqa_ram_batches(
    target_dims: list[tuple[str, int]],
    *,
    seq_len: int,
    avail_ram_bytes: int,
    requested_flush_rows: int = 16,
    min_flush_rows: int = 2,
    ram_utilization: float = 0.65,
) -> tuple[list[list[str]], int]:
    """Plan 1-pass or multi-pass YAQA target batches fitting host RAM."""
    req_flush = max(1, int(requested_flush_rows))
    if not target_dims:
        return [], req_flush

    eff_seq = max(1, int(seq_len))
    budget = max(2 * 1024**3, int(avail_ram_bytes * ram_utilization))

    def _acc_bytes(n: int) -> int:
        return (n * (n + 1) // 2 + n) * 4

    def _grad_bytes(n: int) -> int:
        return n * eff_seq * 2

    tot_acc = sum(_acc_bytes(int(n)) for _, n in target_dims)
    tot_grad = sum(_grad_bytes(int(n)) for _, n in target_dims)

    lo_flush = min(max(1, int(min_flush_rows)), req_flush)
    for f in range(req_flush, lo_flush - 1, -1):
        if tot_acc + f * tot_grad <= budget:
            return [[name for name, _ in target_dims]], f

    eff_flush = lo_flush
    batches: list[list[str]] = []
    cur_names: list[str] = []
    cur_bytes = 0
    for name, n_raw in target_dims:
        n = int(n_raw)
        cost = _acc_bytes(n) + eff_flush * _grad_bytes(n)
        if cur_names and cur_bytes + cost > budget:
            batches.append(cur_names)
            cur_names = []
            cur_bytes = 0
        cur_names.append(name)
        cur_bytes += cost
    if cur_names:
        batches.append(cur_names)
    return batches, eff_flush


def collect_yaqa_1pass(
    model_dir: str | Path,
    cal_data: str | Path,
    out_dir: str | Path,
    *,
    devices: list[int],
    reserve_vram: list[float] | None = None,
    rows: int | None = None,
    cols: int | None = None,
    flush_rows: int = 16,
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    tf32: bool = True,
    save_workers: int = 8,
    grad_ckpt: bool = True,
    logit_chunk_tokens: int = 256,
    max_ram_gb: float | None = None,
    resume: bool = True,
) -> int:
    """Collect full FP32 unweighted `Hout` for decoder layers, auto-batching by host RAM.

    Streams BF16 backward gradients `d` asynchronously to pinned host RAM for
    `flush_rows` rows, then runs Triton BF16 upper-triangular packed SYRK on all GPUs
    in parallel and accumulates into packed upper-tri FP32 host arrays. Automatically
    shrinks `flush_rows` or splits into multiple target passes when RAM is tight, and
    skips already-saved `.safetensors` files when `resume=True`.
    """
    from safetensors.torch import save_file
    from util import yaqa_hessians as yh

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)

    if reserve_vram is None:
        # With gradient checkpointing enabled, peak activation VRAM is ~2-4 GB/GPU,
        # so keeping reserve_vram low (8 GB, 10 GB on last GPU) keeps 30B BF16 100%
        # resident on 2x 48 GB GPUs without accelerate CPU/disk offload.
        if grad_ckpt:
            eff_reserve = [8.0] * len(devices)
            if eff_reserve:
                eff_reserve[-1] = 10.0
        else:
            eff_reserve = [24.0] * len(devices)
    else:
        eff_reserve = list(reserve_vram)

    ns = argparse.Namespace(
        model_dir=str(model_dir),
        cal_data=str(cal_data),
        out_dir=str(out_path),
        device=",".join(str(d) for d in devices),
        hessian_device=None,
        reserve_vram=eff_reserve,
        layers=None,
        head=False,
        rows=rows,
        skip_rows=0,
        cols=cols,
        sides="out",
        passes=None,
        unweighted=True,
        diag=False,
        samples=samples,
        temperature=temperature,
        seed=seed,
        tf32=tf32,
        pattern=".*",
        key_prefix=None,
        dry_run=False,
        log_interval=16,
    )

    t0 = time.time()
    cal_rows = yh.load_rows(ns)
    model = yh.load_model(ns, devices)
    gc_active = False
    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            gc_active = True
        except TypeError:
            try:
                model.gradient_checkpointing_enable()
                gc_active = True
            except Exception:
                gc_active = False
        except Exception:
            gc_active = False
    if gc_active:
        # HuggingFace GradientCheckpointingLayer only checkpoints when module.training is True.
        # Keep any Dropout submodules in eval() so forward/backward remains 100% deterministic.
        model.train()
        for sub_m in model.modules():
            if isinstance(sub_m, torch.nn.Dropout):
                sub_m.eval()
    targets, first, _last, _head = yh.find_targets(ns, model)
    targets = {k: v for k, v in targets.items() if v[0] != "lm_head"}
    if not targets:
        raise RuntimeError("No decoder linear targets found")

    if resume:
        pending_targets = {}
        for name, (key, mod) in targets.items():
            existing = out_path / f"{key}.safetensors"
            if existing.is_file() and existing.stat().st_size > 64:
                continue
            pending_targets[name] = (key, mod)
        skipped_cnt = len(targets) - len(pending_targets)
        if skipped_cnt > 0:
            print(f" -- [yaqa_fast] Resume: skipping {skipped_cnt}/{len(targets)} existing files", flush=True)
        if not pending_targets:
            del model
            torch.cuda.empty_cache()
            return len(targets)
    else:
        pending_targets = dict(targets)

    max_seq_len = max((int(r.numel()) for r in cal_rows), default=int(cols or 2048))
    avail_bytes = (
        int(max_ram_gb * (1024**3))
        if (max_ram_gb is not None and max_ram_gb > 0)
        else _detect_available_ram_bytes()
    )
    pass_batches, eff_flush_rows = plan_yaqa_ram_batches(
        [(name, int(mod.out_features)) for name, (_k, mod) in pending_targets.items()],
        seq_len=max_seq_len,
        avail_ram_bytes=avail_bytes,
        requested_flush_rows=flush_rows,
    )

    in_device = model.get_input_embeddings().weight.device
    d2h_streams: dict[int, torch.cuda.Stream] = {
        d: torch.cuda.Stream(device=torch.device(f"cuda:{d}")) for d in devices
    }

    print(
        f" -- [yaqa_fast] Collection plan: {len(pending_targets)} pending tensors "
        f"({len(pass_batches)} pass(es)), flush_rows={eff_flush_rows}, "
        f"avail_ram={avail_bytes / (1024**3):.1f} GiB, GPUs={devices}, "
        f"{len(cal_rows)} rows, grad_ckpt={gc_active}, reserve_vram={eff_reserve}",
        flush=True,
    )

    saved_total = len(targets) - len(pending_targets)
    chunk_t = max(1, int(logit_chunk_tokens))

    try:
        for pass_idx, batch_names in enumerate(pass_batches, start=1):
            batch_targets = {name: pending_targets[name] for name in batch_names}
            by_dev: dict[int, list[tuple[str, str, torch.nn.Module]]] = {d: [] for d in devices}
            for name, (key, mod) in batch_targets.items():
                dev_idx = mod.weight.device.index if mod.weight.device.type == "cuda" else devices[0]
                by_dev.setdefault(dev_idx, []).append((name, key, mod))

            hout_packed: dict[str, torch.Tensor] = {}
            hout_diag: dict[str, torch.Tensor] = {}
            tok_counts: dict[str, int] = {}
            d_buffers: dict[str, list[torch.Tensor]] = {}
            out_dims: dict[str, int] = {}

            for _name, (key, mod) in batch_targets.items():
                n = int(mod.out_features)
                out_dims[key] = n
                hout_packed[key] = torch.zeros((n * (n + 1) // 2,), dtype=torch.float32)
                hout_diag[key] = torch.zeros((n,), dtype=torch.float32)
                tok_counts[key] = 0
                d_buffers[key] = []

            # Belt-and-suspenders dedup guard so gradient checkpointing recomputation never double-counts.
            cur_step = [0, 0]
            seen_bwd: set[tuple[int, int, str]] = set()

            def _make_fwd_hook(
                key: str,
                _cur_step=cur_step,
                _seen_bwd=seen_bwd,
                _d_buffers=d_buffers,
            ):
                def _fwd(_mod, _inp, mod_out):
                    if mod_out.requires_grad:

                        def _bwd(grad: torch.Tensor):
                            tag = (_cur_step[0], _cur_step[1], key)
                            if tag in _seen_bwd:
                                return
                            _seen_bwd.add(tag)
                            g2 = grad.detach().reshape(-1, grad.shape[-1]).to(torch.bfloat16)
                            if g2.is_cuda:
                                dev_idx = g2.device.index
                                cstream = d2h_streams.get(dev_idx)
                                if cstream is not None:
                                    cstream.wait_stream(torch.cuda.current_stream(g2.device))
                                    with torch.cuda.stream(cstream):
                                        host_buf = torch.empty(g2.shape, dtype=torch.bfloat16, pin_memory=True)
                                        host_buf.copy_(g2, non_blocking=True)
                                    g2.record_stream(cstream)
                                    _d_buffers[key].append(host_buf)
                                    return
                            _d_buffers[key].append(g2.cpu())

                        mod_out.register_hook(_bwd)

                return _fwd

            hooks = []
            for _name, (key, mod) in batch_targets.items():
                hooks.append(mod.register_forward_hook(_make_fwd_hook(key)))

            def _start_graph(_mod, a, kw):
                if len(a):
                    return (a[0].detach().requires_grad_(True),) + tuple(a[1:]), kw
                kw2 = dict(kw)
                kw2["hidden_states"] = kw2["hidden_states"].detach().requires_grad_(True)
                return a, kw2

            hooks.append(first.register_forward_pre_hook(_start_graph, with_kwargs=True))

            def _flush_device(
                dev_idx: int,
                _by_dev=by_dev,
                _out_dims=out_dims,
                _d_buffers=d_buffers,
                _hout_packed=hout_packed,
                _hout_diag=hout_diag,
                _tok_counts=tok_counts,
            ) -> None:
                dev = torch.device(f"cuda:{dev_idx}")
                torch.cuda.set_device(dev)
                d2h_streams[dev_idx].synchronize()
                items = _by_dev.get(dev_idx, [])
                if not items:
                    return
                max_n = max(_out_dims[key] for _, key, _ in items)
                scratch = torch.empty((max_n, max_n), dtype=torch.float32, device=dev)
                for _name, key, _mod in items:
                    bufs = _d_buffers[key]
                    if not bufs:
                        continue
                    n = _out_dims[key]
                    mat = scratch[:n, :n]
                    mat.zero_()
                    n_tok = 0
                    for buf in bufs:
                        sub = buf.to(dev, dtype=torch.bfloat16, non_blocking=True).float()
                        n_tok += int(sub.shape[0])
                        syrk_upper_cublas_add_(sub, mat)
                        del sub
                    # Ensure all async H2D copies from pinned host buffers complete before freeing bufs
                    torch.cuda.current_stream(dev).synchronize()
                    bufs.clear()
                    packed_delta = pack_sym_gpu(mat).cpu()
                    diag_delta = mat.diagonal().contiguous().cpu()
                    _hout_packed[key].add_(packed_delta)
                    _hout_diag[key].add_(diag_delta)
                    _tok_counts[key] += n_tok
                    del packed_delta, diag_delta
                del scratch
                torch.cuda.empty_cache()

            def _flush_all(_flush_dev=_flush_device, _pass_idx=pass_idx) -> None:
                tf = time.time()
                with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                    futs = [pool.submit(_flush_dev, d) for d in devices]
                    for f in futs:
                        f.result()
                print(
                    f" -- [yaqa_fast] Flushed pass {_pass_idx}/{len(pass_batches)} "
                    f"across {len(devices)} GPUs in {time.time() - tf:.1f}s",
                    flush=True,
                )

            try:
                for r, row in enumerate(cal_rows):
                    ids = row.to(in_device).unsqueeze(0)
                    out = model(input_ids=ids, use_cache=False)
                    logits = out.logits
                    gen = torch.Generator(device=logits.device).manual_seed(seed + r)
                    vocab = int(logits.shape[-1])
                    logits_flat = logits.detach().reshape(-1, vocab)
                    n_toks = int(logits_flat.shape[0])
                    for k in range(samples):
                        cur_step[0] = r
                        cur_step[1] = k
                        seen_bwd.clear()
                        grad_flat = torch.empty_like(logits_flat)
                        for t0_idx in range(0, n_toks, chunk_t):
                            t1_idx = min(n_toks, t0_idx + chunk_t)
                            probs_c = torch.softmax(logits_flat[t0_idx:t1_idx].float() / temperature, dim=-1)
                            toks = torch.multinomial(probs_c, 1, generator=gen)
                            probs_c.scatter_add_(-1, toks, torch.full_like(toks, -1.0, dtype=probs_c.dtype))
                            grad_flat[t0_idx:t1_idx] = probs_c.to(logits.dtype)
                            del probs_c, toks
                        logits.backward(grad_flat.reshape(logits.shape), retain_graph=(k < samples - 1))
                        del grad_flat
                    del out, logits, logits_flat

                    if (r + 1) % eff_flush_rows == 0 or (r + 1) == len(cal_rows):
                        dt = time.time() - t0
                        print(
                            f" -- [yaqa_fast] pass {pass_idx}/{len(pass_batches)} row {r + 1}/{len(cal_rows)}, "
                            f"{dt:.0f}s elapsed",
                            flush=True,
                        )
                        _flush_all()
            finally:
                for h in hooks:
                    h.remove()

            ts = time.time()

            def _save_one(
                key: str,
                _hout_packed=hout_packed,
                _hout_diag=hout_diag,
                _tok_counts=tok_counts,
            ) -> str:
                cnt = max(1, _tok_counts[key])
                tensors = {
                    "hout": (_hout_packed[key] / float(cnt)).contiguous(),
                    "hout_diag": (_hout_diag[key] / float(cnt)).contiguous(),
                }
                tmp = out_path / f"{key}.safetensors.tmp"
                dst = out_path / f"{key}.safetensors"
                save_file(tensors, str(tmp))
                os.replace(tmp, dst)
                return key

            with ThreadPoolExecutor(max_workers=max(1, save_workers)) as pool:
                saved = list(pool.map(_save_one, list(hout_packed.keys())))
            saved_total += len(saved)
            print(
                f" -- [yaqa_fast] Pass {pass_idx}/{len(pass_batches)} saved {len(saved)} Hessian files "
                f"in {time.time() - ts:.1f}s",
                flush=True,
            )
            del hout_packed, hout_diag, d_buffers, tok_counts, out_dims
            gc.collect()
    finally:
        del model
        torch.cuda.empty_cache()

    print(
        f" -- [yaqa_fast] Finished {saved_total}/{len(targets)} Hessian files in {time.time() - t0:.1f}s",
        flush=True,
    )
    return saved_total


def _cli() -> None:
    parser = argparse.ArgumentParser(description="RAM-safe YAQA Hessian collector & linear blender")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="RAM-auto-batched host d-buffered Hout collection")
    p_col.add_argument("-m", "--model-dir", required=True)
    p_col.add_argument("-c", "--cal-data", required=True)
    p_col.add_argument("-o", "--out-dir", required=True)
    p_col.add_argument("-d", "--devices", default="0,1,2,3")
    p_col.add_argument("-rv", "--reserve-vram", default="auto")
    p_col.add_argument("-r", "--rows", type=int, default=128)
    p_col.add_argument("-cc", "--cols", type=int, default=2048)
    p_col.add_argument("--flush-rows", type=int, default=16)
    p_col.add_argument("--max-ram-gb", type=float, default=None)
    p_col.add_argument("--no-resume", action="store_true", default=False)
    p_col.add_argument("-n", "--samples", type=int, default=1)
    p_col.add_argument("-t", "--temperature", type=float, default=1.0)
    p_col.add_argument("--seed", type=int, default=0)
    p_col.add_argument("--tf32", action="store_true", default=True)
    p_col.add_argument("--no-grad-ckpt", action="store_true", default=False)
    p_col.add_argument("--logit-chunk-tokens", type=int, default=256)

    p_mix = sub.add_parser("mix", help="Linearly blend two unweighted YAQA Hessian directories")
    p_mix.add_argument("--a", required=True)
    p_mix.add_argument("--wa", type=float, default=0.85)
    p_mix.add_argument("--b", required=True)
    p_mix.add_argument("--wb", type=float, default=0.15)
    p_mix.add_argument("-o", "--out-dir", required=True)
    p_mix.add_argument("--workers", type=int, default=8)

    args = parser.parse_args()
    if args.cmd == "collect":
        devs = [int(x) for x in args.devices.split(",")]
        rv_str = str(args.reserve_vram).strip().lower()
        rvs = None if rv_str in ("", "auto") else [float(x) for x in rv_str.split(",")]
        collect_yaqa_1pass(
            args.model_dir,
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
            tf32=args.tf32,
            grad_ckpt=not bool(args.no_grad_ckpt),
            logit_chunk_tokens=int(args.logit_chunk_tokens),
            max_ram_gb=args.max_ram_gb,
            resume=not bool(args.no_resume),
        )
    elif args.cmd == "mix":
        n = mix_hessians(args.a, args.wa, args.b, args.wb, args.out_dir, workers=args.workers)
        print(f" -- [yaqa_fast] Blended {n} Hessian files into {args.out_dir}", flush=True)


if __name__ == "__main__":
    _cli()
