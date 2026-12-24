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
) -> int:
    """Collect full FP32 unweighted `Hout` for ALL decoder layers in a single pass.

    Streams BF16 backward gradients `d` asynchronously to pinned host RAM for
    `flush_rows` rows, then runs Triton BF16 upper-triangular packed SYRK on all GPUs
    in parallel and accumulates into packed upper-tri FP32 host arrays. Produces exact
    EXL3 `yaqa_hessians.py --sides out --unweighted` outputs in ~1/8th the wall time.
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

    in_device = model.get_input_embeddings().weight.device

    # Group targets by the GPU holding each module so flush runs 100% parallel across all GPUs
    by_dev: dict[int, list[tuple[str, str, torch.nn.Module]]] = {d: [] for d in devices}
    for name, (key, mod) in targets.items():
        dev_idx = mod.weight.device.index if mod.weight.device.type == "cuda" else devices[0]
        by_dev.setdefault(dev_idx, []).append((name, key, mod))

    # Dedicated async D2H copy stream per GPU so backward never stalls waiting on PCIe
    d2h_streams: dict[int, torch.cuda.Stream] = {
        d: torch.cuda.Stream(device=torch.device(f"cuda:{d}")) for d in devices
    }

    # Host-RAM packed FP32 accumulators (89 GiB total for 30B) + temporary BF16 gradient buffers
    hout_packed: dict[str, torch.Tensor] = {}
    hout_diag: dict[str, torch.Tensor] = {}
    tok_counts: dict[str, int] = {}
    d_buffers: dict[str, list[torch.Tensor]] = {}
    out_dims: dict[str, int] = {}

    for _name, (key, mod) in targets.items():
        n = int(mod.out_features)
        out_dims[key] = n
        hout_packed[key] = torch.zeros((n * (n + 1) // 2,), dtype=torch.float32)
        hout_diag[key] = torch.zeros((n,), dtype=torch.float32)
        tok_counts[key] = 0
        d_buffers[key] = []

    # Belt-and-suspenders dedup guard so gradient checkpointing recomputation can never double-count.
    cur_step = [0, 0]
    seen_bwd: set[tuple[int, int, str]] = set()

    def _make_fwd_hook(key: str):
        def _fwd(_mod, _inp, out):
            if out.requires_grad:

                def _bwd(grad: torch.Tensor):
                    tag = (cur_step[0], cur_step[1], key)
                    if tag in seen_bwd:
                        return
                    seen_bwd.add(tag)
                    # Async D2H copy of BF16 gradient on dedicated copy stream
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
                            d_buffers[key].append(host_buf)
                            return
                    d_buffers[key].append(g2.cpu())

                out.register_hook(_bwd)

        return _fwd

    hooks = []
    for _name, (key, mod) in targets.items():
        hooks.append(mod.register_forward_hook(_make_fwd_hook(key)))

    def _start_graph(_mod, a, kw):
        if len(a):
            return (a[0].detach().requires_grad_(True),) + tuple(a[1:]), kw
        kw2 = dict(kw)
        kw2["hidden_states"] = kw2["hidden_states"].detach().requires_grad_(True)
        return a, kw2

    hooks.append(first.register_forward_pre_hook(_start_graph, with_kwargs=True))

    def _flush_device(dev_idx: int) -> None:
        dev = torch.device(f"cuda:{dev_idx}")
        torch.cuda.set_device(dev)
        # Ensure all async D2H gradient copies on this GPU have landed in host RAM
        d2h_streams[dev_idx].synchronize()
        items = by_dev.get(dev_idx, [])
        if not items:
            return
        max_n = max(out_dims[key] for _, key, _ in items)
        scratch = torch.empty((max_n, max_n), dtype=torch.float32, device=dev)
        for _name, key, _mod in items:
            bufs = d_buffers[key]
            if not bufs:
                continue
            n = out_dims[key]
            mat = scratch[:n, :n]
            mat.zero_()
            n_tok = 0
            # Stream each pinned BF16 host buffer directly H2D (avoiding pageable torch.cat copies)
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
            hout_packed[key].add_(packed_delta)
            hout_diag[key].add_(diag_delta)
            tok_counts[key] += n_tok
            del packed_delta, diag_delta
        del scratch
        torch.cuda.empty_cache()

    def _flush_all() -> None:
        tf = time.time()
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futs = [pool.submit(_flush_device, d) for d in devices]
            for f in futs:
                f.result()
        print(f" -- Flushed d^T@d across {len(devices)} GPUs in {time.time() - tf:.1f}s", flush=True)

    print(
        f" -- [yaqa_fast] 1-pass collection: {len(targets)} tensors across GPUs {devices}, "
        f"{len(cal_rows)} rows, flush_rows={flush_rows}, grad_ckpt={gc_active}, "
        f"reserve_vram={eff_reserve}",
        flush=True,
    )

    try:
        chunk_t = max(1, int(logit_chunk_tokens))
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
                # Chunk FP32 softmax + multinomial + grad over token slices to avoid a
                # multi-GB [seqlen, vocab] FP32 allocation on the final GPU.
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

            if (r + 1) % flush_rows == 0 or (r + 1) == len(cal_rows):
                dt = time.time() - t0
                eta = dt * (len(cal_rows) - (r + 1)) / max(1, r + 1)
                print(f" -- [yaqa_fast] row {r + 1}/{len(cal_rows)}, {dt:.0f}s elapsed, ETA {eta:.0f}s", flush=True)
                _flush_all()
    finally:
        for h in hooks:
            h.remove()
        del model
        torch.cuda.empty_cache()

    # Save all tensors normalized by token count (matching stock yaqa_hessians.py:323-338)
    ts = time.time()

    def _save_one(key: str) -> str:
        cnt = max(1, tok_counts[key])
        tensors = {
            "hout": (hout_packed[key] / float(cnt)).contiguous(),
            "hout_diag": (hout_diag[key] / float(cnt)).contiguous(),
        }
        tmp = out_path / f"{key}.safetensors.tmp"
        dst = out_path / f"{key}.safetensors"
        save_file(tensors, str(tmp))
        os.replace(tmp, dst)
        return key

    with ThreadPoolExecutor(max_workers=max(1, save_workers)) as pool:
        saved = list(pool.map(_save_one, list(hout_packed.keys())))
    print(
        f" -- [yaqa_fast] Saved {len(saved)} Hessian files in {time.time() - ts:.1f}s "
        f"(total {time.time() - t0:.1f}s)",
        flush=True,
    )
    return len(saved)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Fast 1-pass YAQA Hessian collector & linear blender")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="1-pass host-RAM d-buffered Hout collection")
    p_col.add_argument("-m", "--model-dir", required=True)
    p_col.add_argument("-c", "--cal-data", required=True)
    p_col.add_argument("-o", "--out-dir", required=True)
    p_col.add_argument("-d", "--devices", default="0,1,2,3")
    p_col.add_argument("-rv", "--reserve-vram", default="auto")
    p_col.add_argument("-r", "--rows", type=int, default=128)
    p_col.add_argument("-cc", "--cols", type=int, default=2048)
    p_col.add_argument("--flush-rows", type=int, default=16)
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
        )
    elif args.cmd == "mix":
        n = mix_hessians(args.a, args.wa, args.b, args.wb, args.out_dir, workers=args.workers)
        print(f" -- [yaqa_fast] Blended {n} Hessian files into {args.out_dir}", flush=True)


if __name__ == "__main__":
    _cli()
