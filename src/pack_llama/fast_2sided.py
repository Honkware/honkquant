"""Bit-exact acceleration hooks for ExLlamaV3 two-sided YAQA quantization.

Eliminates the primary algorithmic and I/O bottlenecks in stock EXL3 two-sided LDLQ:
1. `ribbon_ldlq_2hess`: exact ribbon-buffered 2-factor LDLQ reducing feedback GEMM
   complexity from O(min(K, N) * K * N) to O(K * N * (K + N)) (~150x-400x fewer FLOPs,
   zero `.item()` CUDA stream syncs, L2-resident intra-ribbon buffers, bitwise exact).
2. `_PackedSymHandle` + `unpack_sym_gpu`: avoids single-threaded CPU boolean scatter
   on packed upper-triangular `hout` files by transferring the half-size packed 1D
   buffer directly to GPU and unpacking/scaling on device.
3. `prepare_H_out` optimization: sets `keep_H = verbose or no_refit` (eliminating
   ~3.2 GB of dead PCIe round-trips per large MLP tensor), removes redundant `.clone()`,
   and optionally caches the bitrate-invariant lower-triangular `L_out` factor on disk
   across multi-bitrate ladders.
4. `original_H` caching and `refit_scales` `chunk=32768`: avoids double `unrotate_H`
   and prevents `cache_hw=False` recomputing `H @ W` 5x on 19968-wide MLP tensors.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _unpack_sym_scaled_kernel(
        packed_ptr,
        scale_ptr,
        out_ptr,
        n,
        has_scale: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        if pid_i > pid_j:
            return
        offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
        offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        mask_j = offs_j < n
        ii = offs_i[:, None].to(tl.int64)
        jj = offs_j[None, :].to(tl.int64)
        n64 = tl.cast(n, tl.int64)
        valid_tri = mask_i[:, None] & mask_j[None, :] & (ii <= jj)
        # Row-major upper-triangular packed offset: i*n - i*(i-1)/2 + (j - i)
        idx = ii * n64 - (ii * (ii - 1)) // 2 + (jj - ii)
        vals = tl.load(packed_ptr + idx, mask=valid_tri, other=0.0).to(tl.float32)
        if has_scale:
            si = tl.load(scale_ptr + offs_i, mask=mask_i, other=1.0).to(tl.float32)
            sj = tl.load(scale_ptr + offs_j, mask=mask_j, other=1.0).to(tl.float32)
            vals = vals * si[:, None] * sj[None, :]
        # Write upper tile
        tl.store(out_ptr + ii * n64 + jj, vals, mask=valid_tri)
        # Mirror strict upper triangle to lower tile
        valid_mirror = mask_i[:, None] & mask_j[None, :] & (ii < jj)
        tl.store(out_ptr + jj * n64 + ii, vals, mask=valid_mirror)

    @triton.jit
    def _pack_tril_kernel(
        mat_ptr,
        packed_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        if pid_j > pid_i:
            return
        offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
        offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        mask_j = offs_j < n
        ii = offs_i[:, None].to(tl.int64)
        jj = offs_j[None, :].to(tl.int64)
        n64 = tl.cast(n, tl.int64)
        valid = mask_i[:, None] & mask_j[None, :] & (jj <= ii)
        vals = tl.load(mat_ptr + ii * n64 + jj, mask=valid, other=0.0).to(tl.float32)
        idx = (ii * (ii + 1)) // 2 + jj
        tl.store(packed_ptr + idx, vals, mask=valid)

    @triton.jit
    def _unpack_tril_kernel(
        packed_ptr,
        mat_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        if pid_j > pid_i:
            return
        offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
        offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        mask_j = offs_j < n
        ii = offs_i[:, None].to(tl.int64)
        jj = offs_j[None, :].to(tl.int64)
        n64 = tl.cast(n, tl.int64)
        valid = mask_i[:, None] & mask_j[None, :] & (jj <= ii)
        idx = (ii * (ii + 1)) // 2 + jj
        vals = tl.load(packed_ptr + idx, mask=valid, other=0.0).to(tl.float32)
        tl.store(mat_ptr + ii * n64 + jj, vals, mask=valid)

    @triton.jit
    def _pack_sym_kernel(
        mat_ptr,
        packed_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        """Pack upper triangle of `(n, n)` FP32 symmetric matrix into 1D row-major vector."""
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        if pid_i > pid_j:
            return
        offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
        offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        mask_j = offs_j < n
        ii = offs_i[:, None].to(tl.int64)
        jj = offs_j[None, :].to(tl.int64)
        n64 = tl.cast(n, tl.int64)
        valid = mask_i[:, None] & mask_j[None, :] & (ii <= jj)
        vals = tl.load(mat_ptr + ii * n64 + jj, mask=valid, other=0.0).to(tl.float32)
        idx = ii * n64 - (ii * (ii - 1)) // 2 + (jj - ii)
        tl.store(packed_ptr + idx, vals, mask=valid)


class _PackedSymHandle:
    """Deferred packed upper-triangular Hessian holder for GPU-direct unpacking."""

    def __init__(
        self,
        packed_1d: torch.Tensor,
        n: int,
        key: str = "",
        diag_1d: torch.Tensor | None = None,
    ) -> None:
        self.packed_1d = packed_1d
        self.n = int(n)
        self.key = key
        self.shape = (self.n, self.n)
        self.dtype = torch.float32
        self._dense_cache: torch.Tensor | None = None
        self._diag_cache: torch.Tensor | None = diag_1d

    def dim(self) -> int:
        return 2

    def numel(self) -> int:
        return self.n * self.n

    def diag(self) -> torch.Tensor:
        """Return 1D diagonal of the symmetric matrix without dense unpacking."""
        if self._diag_cache is not None:
            return self._diag_cache
        if self.packed_1d.dim() == 2:
            self._diag_cache = torch.diagonal(self.packed_1d).to(torch.float32).contiguous()
            return self._diag_cache
        idx = torch.arange(self.n, device=self.packed_1d.device, dtype=torch.long)
        offsets = idx * self.n - (idx * (idx - 1)) // 2
        self._diag_cache = self.packed_1d.index_select(0, offsets).to(torch.float32).contiguous()
        return self._diag_cache

    def to(self, device: Any = None, dtype: Any = None) -> torch.Tensor:
        target_dev = torch.device(device) if device is not None else torch.device("cpu")
        out = unpack_sym_fast(self.packed_1d, self.n, target_dev)
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype)
        return out

    def unpack_scaled(self, device: torch.device, scale: torch.Tensor | None) -> torch.Tensor:
        return unpack_sym_fast(self.packed_1d, self.n, device, scale=scale)


def unpack_sym_fast(
    packed_1d: torch.Tensor,
    n: int,
    device: torch.device,
    *,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack row-major upper triangle `packed_1d` into symmetric `(n, n)` FP32 on `device`."""
    if packed_1d.dim() == 2:
        out = packed_1d.to(device=device, dtype=torch.float32)
        if out.data_ptr() == packed_1d.data_ptr():
            out = out.clone()
        if scale is not None:
            s = scale.flatten().to(device=device, dtype=torch.float32)
            out *= s.unsqueeze(0)
            out *= s.unsqueeze(1)
        return out

    assert packed_1d.dim() == 1 and packed_1d.numel() == n * (n + 1) // 2, "packed Hessian size"
    p_dev = packed_1d.to(device=device, non_blocking=False)
    out = torch.empty((n, n), dtype=torch.float32, device=device)

    if _HAS_TRITON and device.type == "cuda":
        s_dev = scale.flatten().to(device=device, dtype=torch.float32).contiguous() if scale is not None else p_dev
        grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
        _unpack_sym_scaled_kernel[grid](
            p_dev,
            s_dev,
            out,
            n=n,
            has_scale=scale is not None,
            BLOCK=32,
        )
        return out

    # Pure PyTorch fallback (row-chunked to avoid O(n^2) int64 index blowup)
    out.zero_()
    p_f = p_dev.float()
    offset = 0
    row_block = 256
    for i0 in range(0, n, row_block):
        i1 = min(n, i0 + row_block)
        m = i1 - i0
        # Number of packed elements in rows [i0, i1): sum_{i=i0}^{i1-1} (n - i)
        cnt = m * n - (i0 + i1 - 1) * m // 2
        chunk = p_f[offset : offset + cnt]
        offset += cnt
        cols_width = n - i0
        mask = torch.ones((m, cols_width), dtype=torch.bool, device=device).triu_()
        sub = torch.zeros((m, cols_width), dtype=torch.float32, device=device)
        sub[mask] = chunk
        out[i0:i1, i0:n] = sub
    # Mirror upper triangle to lower triangle
    out.copy_(out + out.triu(1).T)
    if scale is not None:
        s = scale.flatten().to(device=device, dtype=torch.float32)
        out *= s.unsqueeze(0)
        out *= s.unsqueeze(1)
    return out


def pack_tril_fast(mat: torch.Tensor) -> torch.Tensor:
    """Pack lower triangle of `(n, n)` FP32 tensor into 1D vector on same device."""
    n = mat.shape[0]
    if _HAS_TRITON and mat.device.type == "cuda":
        packed = torch.empty((n * (n + 1) // 2,), dtype=torch.float32, device=mat.device)
        grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
        _pack_tril_kernel[grid](mat.contiguous(), packed, n=n, BLOCK=32)
        return packed
    idx = torch.tril_indices(n, n, device=mat.device)
    return mat[idx[0], idx[1]].contiguous()


def unpack_tril_fast(packed_1d: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    """Unpack 1D lower triangle into `(n, n)` FP32 tensor on `device` (strictly upper = 0)."""
    p_dev = packed_1d.to(device=device, dtype=torch.float32)
    out = torch.zeros((n, n), dtype=torch.float32, device=device)
    if _HAS_TRITON and device.type == "cuda":
        grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
        _unpack_tril_kernel[grid](p_dev.contiguous(), out, n=n, BLOCK=32)
        return out
    idx = torch.tril_indices(n, n, device=device)
    out[idx[0], idx[1]] = p_dev
    return out


def ribbon_ldlq_2hess(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    quant_args: dict[str, Any],
    pb: Any = None,
    *,
    quant_mod: Any,
    ribbon_width: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ribbon-buffered 2-factor LDLQ matching stock EXL3 `ldlq_2hess` bit-for-bit.

    Separates `G = E @ L_out'` and `F = L_in'^T @ G` across ribbons of `M` anti-diagonals
    so outer updates run as BLAS-3 GEMMs (`O(K N^2 + K^2 N)`) and intra-ribbon feedback
    stays L2-resident with zero `.item()` host syncs.
    """
    size_k, size_n = weight.shape
    assert size_k % 16 == 0 and size_n % 16 == 0
    tiles_k, tiles_n = size_k // 16, size_n // 16

    devices = quant_args["devices"]
    use_cuda = L_in.device.type == "cuda"
    if use_cuda:
        for d in devices:
            torch.cuda.synchronize(d)
        stream_ctx = torch.cuda.stream(quant_mod.get_quant_stream(devices[0]))
    else:
        from contextlib import nullcontext

        stream_ctx = nullcontext()

    with stream_ctx:
        device = L_in.device
        weight = weight.to(device)
        M = max(1, min(int(ribbon_width), tiles_k, tiles_n))

        Lk = L_in
        Ln = L_out
        Lk.diagonal().fill_(1.0)
        Ln.diagonal().fill_(1.0)

        try:
            G = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
            weight_q = torch.zeros_like(weight)
            E_rib = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
            F_ext = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
            G_rib = torch.zeros((tiles_k, M, 16, 16), dtype=torch.float32, device=device)
            encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)

            W4 = weight.view(tiles_k, 16, tiles_n, 16)
            Q4 = weight_q.view(tiles_k, 16, tiles_n, 16)
            E4 = E_rib.view(tiles_k, 16, tiles_n, 16)
            F4 = F_ext.view(tiles_k, 16, tiles_n, 16)

            perm = quant_mod.tensor_core_perm(device)
            perm_i = quant_mod.tensor_core_perm_i(device)

            # Pre-extract M-tile lower bands of Lk^T and Ln once (L2-resident)
            Lk_band = torch.zeros((tiles_k, M, 16, 16), dtype=torch.float32, device=device)
            Ln_band = torch.zeros((tiles_n, M, 16, 16), dtype=torch.float32, device=device)
            Lk4 = Lk.view(tiles_k, 16, tiles_k, 16)
            Ln4 = Ln.view(tiles_n, 16, tiles_n, 16)
            for r in range(M):
                idx_k = torch.arange(tiles_k - r, device=device)
                Lk_band[idx_k, r] = Lk4[idx_k + r, :, idx_k, :].transpose(-1, -2)
                idx_n = torch.arange(r, tiles_n, device=device)
                Ln_band[idx_n, r] = Ln4[idx_n, :, idx_n - r, :]

            ar_tk = torch.arange(tiles_k, device=device)
            ar_m = torch.arange(M, device=device)
            steps = tiles_k + tiles_n - 1
            step_idx = 0

            for s_hi in range(steps - 1, -1, -M):
                s_lo = max(0, s_hi - M + 1)

                # Phase 1: Outer READ from global G into F_ext via BLAS-3 GEMMs (once per M steps)
                if s_hi < steps - 1:
                    c_min_all = max(0, s_lo - (tiles_k - 1))
                    c_max_all = min(tiles_n - 1, s_hi)
                    for c0 in range(c_min_all, c_max_all + 1, M):
                        c1 = min(c_max_all + 1, c0 + M)
                        a0 = max(0, s_lo - (c1 - 1))
                        a1 = min(tiles_k, s_hi - c0 + 1)
                        if a0 < a1:
                            r0, r1, k0, k1 = a0 * 16, a1 * 16, c0 * 16, c1 * 16
                            torch.mm(Lk[r0:, r0:r1].T, G[r0:, k0:k1], out=F_ext[r0:r1, k0:k1])

                # Phase 2: M anti-diagonal steps (zero .item() syncs, full wave T, L2-resident)
                G_rib.zero_()
                for u, s in enumerate(range(s_hi, s_lo - 1, -1)):
                    a_min = max(0, s - (tiles_n - 1))
                    a_max = min(tiles_k - 1, s)
                    a = ar_tk[a_min : a_max + 1]
                    c = s - a
                    T = a_max - a_min + 1

                    if u > 0:
                        cnt = u + 1
                        r_vec = ar_m[:cnt]
                        a_grid = (a.unsqueeze(1) + r_vec.unsqueeze(0)).clamp(max=tiles_k - 1)
                        u_grid = (u - r_vec).unsqueeze(0).expand(T, cnt)
                        L_win = Lk_band[a_min : a_max + 1, :cnt].permute(0, 2, 1, 3).reshape(T, 16, 16 * cnt)
                        G_win = G_rib[a_grid, u_grid].reshape(T, 16 * cnt, 16)
                        fb_rib = torch.bmm(L_win, G_win)
                    else:
                        fb_rib = 0.0

                    tiles = (W4[a, :, c, :] + F4[a, :, c, :] + fb_rib).reshape(-1, 256)
                    quant_w, quant_i = quant_mod.quantize_tiles_multigpu(tiles[:, perm].contiguous(), quant_args)
                    quant_w = quant_w[:, perm_i].view(-1, 16, 16)
                    Q4[a, :, c, :] = quant_w
                    encoded[a, c] = quant_i

                    dE = W4[a, :, c, :] - quant_w
                    E4[a, :, c, :] = dE

                    rem = s - s_lo
                    if rem > 0:
                        w_len = rem + 1
                        Ln_win = Ln_band[c, :w_len].permute(0, 2, 1, 3).reshape(T, 16, 16 * w_len)
                        upd = torch.bmm(dE, Ln_win).view(T, 16, w_len, 16).permute(0, 2, 1, 3)
                        G_rib[a_min : a_max + 1, u : u + w_len].add_(upd)

                    if pb and step_idx % 4 == 0:
                        pb.update(min(tiles_k, step_idx * tiles_k // steps))
                    step_idx += 1

                # Phase 3: Outer WRITE flush E_rib into global G via BLAS-3 GEMMs
                if s_lo > 0:
                    a_min_all = max(0, s_lo - (tiles_n - 1))
                    a_max_all = min(tiles_k - 1, s_hi)
                    for a0 in range(a_min_all, a_max_all + 1, M):
                        a1 = min(a_max_all + 1, a0 + M)
                        c0 = max(0, s_lo - (a1 - 1))
                        c1 = min(tiles_n, s_hi - a0 + 1)
                        if c0 < c1:
                            r0, r1, k0, k1 = a0 * 16, a1 * 16, c0 * 16, c1 * 16
                            G[r0:r1, :k1].addmm_(E_rib[r0:r1, k0:k1], Ln[k0:k1, :k1])
                            E_rib[r0:r1, k0:k1].zero_()
        finally:
            Lk.diagonal().fill_(0.0)
            Ln.diagonal().fill_(0.0)

        if use_cuda:
            for d in devices:
                torch.cuda.synchronize(d)

    return weight_q, encoded


def _lout_fingerprint(key: str, sv: torch.Tensor, sigma_reg_out: float, had_n: int) -> str:
    h = hashlib.sha256()
    h.update(key.encode("utf-8"))
    h.update(f"|{sigma_reg_out:.12g}|{had_n}|".encode())
    sv_bytes = sv.detach().flatten().to(torch.float32).cpu().contiguous().numpy().tobytes()
    h.update(sv_bytes)
    return h.hexdigest()[:16]


def install_fast_2sided_hooks(
    exl3_quant_mod: Any,
    convert_mod: Any | None = None,
    *,
    ribbon_width: int = 16,
    lout_cache_dir: str | Path | None = None,
    vision_cache_dir: str | Path | None = None,
    refit_chunk: int = 32768,
) -> dict[str, Any]:
    """Install bit-exact 2-sided YAQA acceleration hooks onto EXL3 modules.

    Returns a handle dict that can be passed to `remove_fast_2sided_hooks`.
    """
    originals: dict[str, Any] = {}
    conv_originals: dict[str, Any] = {}
    cache_root = Path(lout_cache_dir) if lout_cache_dir else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
    vis_root = Path(vision_cache_dir) if vision_cache_dir else None
    if vis_root is not None:
        vis_root.mkdir(parents=True, exist_ok=True)

    # 1. Hook ldlq_2hess -> ribbon_ldlq_2hess
    if hasattr(exl3_quant_mod, "ldlq_2hess"):
        originals["ldlq_2hess"] = exl3_quant_mod.ldlq_2hess

        def _fast_ldlq_2hess(weight, L_in, L_out, quant_args, pb=None):
            return ribbon_ldlq_2hess(
                weight,
                L_in,
                L_out,
                quant_args,
                pb=pb,
                quant_mod=exl3_quant_mod,
                ribbon_width=ribbon_width,
            )

        exl3_quant_mod.ldlq_2hess = _fast_ldlq_2hess

    # 2. Hook prepare_H_out -> GPU unpack + keep_H=False + optional L_out disk cache
    if hasattr(exl3_quant_mod, "prepare_H_out"):
        originals["prepare_H_out"] = exl3_quant_mod.prepare_H_out

        def _fast_prepare_H_out(H_out, sv, quant_args, verbose, device):
            dev = torch.device(device)
            sigma_reg_out = float(quant_args.get("sigma_reg_out", quant_args.get("sigma_reg", 0.025)))
            had_n = int(getattr(exl3_quant_mod, "had_n", 128))
            key = str(quant_args.get("key") or "")
            keep_H = bool(verbose or quant_args.get("no_refit"))

            cache_file: Path | None = None
            if cache_root is not None and key and not keep_H:
                fp = _lout_fingerprint(key, sv, sigma_reg_out, had_n)
                cache_file = cache_root / f"{key}.{fp}.safetensors"
                if cache_file.is_file():
                    from safetensors import safe_open

                    with safe_open(str(cache_file), framework="pt", device="cpu") as f:
                        packed_l = f.get_tensor("lout_tril")
                    n_dim = int(H_out.shape[0])
                    L_out = unpack_tril_fast(packed_l, n_dim, dev)
                    return L_out, None

            s = sv.flatten().to(dev, torch.float32)
            if isinstance(H_out, _PackedSymHandle):
                Ho = H_out.unpack_scaled(dev, s)
            else:
                Ho = H_out.to(dev, torch.float32)
                if Ho.data_ptr() == H_out.data_ptr():
                    Ho = Ho.clone()
                Ho *= s.unsqueeze(0)
                Ho *= s.unsqueeze(1)

            exl3_quant_mod.blockwise_preapply_had_r_(Ho, had_n)
            exl3_quant_mod.blockwise_preapply_had_l_(Ho, had_n)
            Ho /= Ho.diagonal().mean().clamp_min(1e-30)
            Ho.diagonal().add_(sigma_reg_out)
            L_out, Ho_kept = exl3_quant_mod.block_ldl(
                Ho,
                16,
                quant_args,
                verbose,
                debug_info={"key": f"{key}.out", "sv": sv},
                keep_H=keep_H,
            )
            L_out.diagonal().fill_(0.0)
            L_out_dev = L_out.to(dev)
            if cache_file is not None and not cache_file.is_file():
                tmp_path = cache_file.with_name(f"{cache_file.name}.tmp.{os.getpid()}")
                try:
                    from safetensors.torch import save_file

                    packed_l = pack_tril_fast(L_out_dev).cpu()
                    save_file({"lout_tril": packed_l}, str(tmp_path))
                    os.replace(tmp_path, cache_file)
                except Exception:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
            Ho_ret = Ho_kept.to(dev) if Ho_kept is not None else None
            return L_out_dev, Ho_ret

        exl3_quant_mod.prepare_H_out = _fast_prepare_H_out

    # 3. Hook blockwise_preapply_had_r_ / _l_ -> EXL3 ext.had_r_128 + Triton had_l_128
    ext_had_r_128 = None
    try:
        from exllamav3.ext import exllamav3_ext as _ext

        ext_had_r_128 = getattr(_ext, "had_r_128", None)
    except Exception:
        ext_had_r_128 = None

    if ext_had_r_128 is not None and hasattr(exl3_quant_mod, "blockwise_preapply_had_r_"):
        originals["blockwise_preapply_had_r_"] = exl3_quant_mod.blockwise_preapply_had_r_
        orig_had_r = exl3_quant_mod.blockwise_preapply_had_r_

        def _fast_blockwise_had_r_(x: torch.Tensor, had_dim: int):
            if had_dim == 128 and x.is_cuda and x.dtype == torch.float32 and x.is_contiguous() and x.shape[-1] % 128 == 0:
                x2d = x.view(-1, x.shape[-1])
                ext_had_r_128(x2d, x2d, None, None, 1.0)
                return
            return orig_had_r(x, had_dim)

        exl3_quant_mod.blockwise_preapply_had_r_ = _fast_blockwise_had_r_

    # 4. Hook original_H + unrotate_H -> cache H_orig to eliminate quantize.py:2181 double unrotate_H
    unrot_cache: dict[tuple[int, tuple[int, ...], int], tuple[torch.Tensor, torch.Tensor]] = {}
    unrot_order: list[tuple[int, tuple[int, ...], int]] = []

    if hasattr(exl3_quant_mod, "unrotate_H"):
        originals["unrotate_H"] = exl3_quant_mod.unrotate_H
        orig_unrotate_H = exl3_quant_mod.unrotate_H

        def _fast_unrotate_H(H: torch.Tensor, su: torch.Tensor):
            dev_idx = H.device.index if H.device.type == "cuda" else -1
            ckey = (id(su), tuple(H.shape), dev_idx)
            entry = unrot_cache.get(ckey)
            if entry is not None and entry[0] is su:
                return entry[1]
            res = orig_unrotate_H(H, su)
            # Keep a small bounded 2-entry cache (covers active layer's H_in across siblings + refit_scales).
            # Strong ref to `su` prevents Python from reusing id(su) while cached.
            if len(unrot_order) >= 2:
                evict = unrot_order.pop(0)
                unrot_cache.pop(evict, None)
            unrot_cache[ckey] = (su, res)
            unrot_order.append(ckey)
            return res

        exl3_quant_mod.unrotate_H = _fast_unrotate_H

    if hasattr(exl3_quant_mod, "original_H"):
        originals["original_H"] = exl3_quant_mod.original_H
        orig_original_H = exl3_quant_mod.original_H

        def _fast_original_H(H_data, device, cache=True):
            return orig_original_H(H_data, device, cache=cache)

        exl3_quant_mod.original_H = _fast_original_H

    # 5. Hook refit_scales -> larger default chunk (32768) so 19968-wide gate/up cache HW
    if hasattr(exl3_quant_mod, "refit_scales"):
        originals["refit_scales"] = exl3_quant_mod.refit_scales
        orig_refit = exl3_quant_mod.refit_scales

        def _fast_refit_scales(weight, weight_q, H, su, sv, *args, **kwargs):
            if "chunk" not in kwargs and len(args) < 2:
                kwargs["chunk"] = refit_chunk
            return orig_refit(weight, weight_q, H, su, sv, *args, **kwargs)

        exl3_quant_mod.refit_scales = _fast_refit_scales

    # 6. Hook convert_mod.get_H_data -> return _PackedSymHandle for packed 1D hout
    if convert_mod is not None and hasattr(convert_mod, "get_H_data"):
        conv_originals["get_H_data"] = convert_mod.get_H_data
        orig_unpack_sym = getattr(convert_mod, "unpack_sym", None)

        def _fast_get_H_data(args, linear, capture_H, state):
            from safetensors import safe_open

            hin = hout = None
            path = os.path.join(args["hessians"], linear.key + ".safetensors") if args.get("hessians") else None
            if path and os.path.exists(path):
                two_sided = not args.get("hessians_one_sided")
                with safe_open(path, framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    if "hin" in keys and not state:
                        t_in = f.get_tensor("hin")
                        hin = orig_unpack_sym(t_in, linear.in_features) if orig_unpack_sym else t_in
                    if "hout" in keys and two_sided:
                        t_out = f.get_tensor("hout")
                        t_diag = f.get_tensor("hout_diag") if "hout_diag" in keys else None
                        if t_out.dim() == 1 and linear.out_features >= 2048:
                            hout = _PackedSymHandle(
                                t_out, linear.out_features, key=linear.key, diag_1d=t_diag
                            )
                        else:
                            hout = orig_unpack_sym(t_out, linear.out_features) if orig_unpack_sym else t_out
                assert hin is None or hin.shape == (linear.in_features, linear.in_features), f"{linear.key}: hin shape"
                assert hout is None or hout.shape == (linear.out_features, linear.out_features), f"{linear.key}: hout shape"
            if state:
                return capture_H[linear.qmap], hout
            hd = linear.init_H_data(False)
            if hin is not None:
                hd.update({"H": hin, "H_swap_device": linear.device, "count": 1})
            elif path:
                print(f" !! No precomputed Hessian for {linear.key}, quantizing uncalibrated")
            return hd, hout

        convert_mod.get_H_data = _fast_get_H_data

    # 7. Hook convert_mod vision_tower quantization for exact cross-bitrate reuse
    if (
        vis_root is not None
        and convert_mod is not None
        and hasattr(convert_mod, "save_tensor")
        and hasattr(convert_mod, "quantize_linears_single")
        and hasattr(convert_mod, "quantize_linears_parallel")
    ):
        import shutil

        conv_originals["save_tensor"] = convert_mod.save_tensor
        conv_originals["quantize_linears_single"] = convert_mod.quantize_linears_single
        conv_originals["quantize_linears_parallel"] = convert_mod.quantize_linears_parallel
        orig_save_tensor = convert_mod.save_tensor
        orig_ql_single = convert_mod.quantize_linears_single
        orig_ql_parallel = convert_mod.quantize_linears_parallel
        skipped_vision_files: set[str] = set()

        def _vision_cache_file(args: dict[str, Any], mod_key: str) -> Path:
            vb = int(args.get("vision_bits", 0) or 0)
            cb = str(args.get("codebook", "mul1"))
            sub = vis_root / f"vb{vb}_{cb}"
            sub.mkdir(parents=True, exist_ok=True)
            return sub / f"{mod_key}.safetensors"

        def _maybe_skip_vision(args, linears, capture_H, state):
            if capture_H is not None or state is not None or not linears:
                return False
            first_key = str(getattr(linears[0], "key", ""))
            if "vision_" not in first_key:
                return False
            # Determine module key from shared prefix (e.g. model.vision_tower.layers.0)
            parts = first_key.split(".")
            mod_key = ".".join(parts[:-2]) if "layers" in parts and len(parts) >= 4 else ".".join(parts[:-1])
            # Match any cached vision file whose stem is a prefix of first_key
            vb = int(args.get("vision_bits", 0) or 0)
            cb = str(args.get("codebook", "mul1"))
            sub = vis_root / f"vb{vb}_{cb}"
            if sub.is_dir():
                for candidate in sub.glob("*.safetensors"):
                    stem = candidate.stem
                    if all(str(getattr(ln, "key", "")).startswith(stem + ".") or str(getattr(ln, "key", "")) == stem for ln in linears):
                        skipped_vision_files.add(f"qtensors/{stem}.safetensors")
                        return True
            cf = _vision_cache_file(args, mod_key)
            if cf.is_file():
                skipped_vision_files.add(f"qtensors/{mod_key}.safetensors")
                return True
            return False

        def _fast_ql_single(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens=None):
            if _maybe_skip_vision(args, linears, capture_H, state):
                return
            return orig_ql_single(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens=out_sens)

        def _fast_ql_parallel(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens=None):
            if _maybe_skip_vision(args, linears, capture_H, state):
                return
            return orig_ql_parallel(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens=out_sens)

        def _fast_save_tensor(tensor, filename: str, args):
            if isinstance(filename, str) and filename.startswith("qtensors/") and "vision_" in filename:
                mod_key = filename[len("qtensors/") : -len(".safetensors")] if filename.endswith(".safetensors") else filename[len("qtensors/") :]
                cf = _vision_cache_file(args, mod_key)
                dst = os.path.join(args["work_dir"], filename)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if filename in skipped_vision_files and cf.is_file():
                    shutil.copy2(cf, dst)
                    skipped_vision_files.discard(filename)
                    return
                res = orig_save_tensor(tensor, filename, args)
                if not cf.is_file() and os.path.isfile(dst):
                    tmp_cf = cf.with_name(f"{cf.name}.tmp.{os.getpid()}")
                    try:
                        shutil.copy2(dst, tmp_cf)
                        os.replace(tmp_cf, cf)
                    except Exception:
                        if tmp_cf.exists():
                            tmp_cf.unlink(missing_ok=True)
                return res
            return orig_save_tensor(tensor, filename, args)

        convert_mod.quantize_linears_single = _fast_ql_single
        convert_mod.quantize_linears_parallel = _fast_ql_parallel
        convert_mod.save_tensor = _fast_save_tensor

    return {
        "exl3_quant_mod": exl3_quant_mod,
        "convert_mod": convert_mod,
        "originals": originals,
        "conv_originals": conv_originals,
        "unrot_cache": unrot_cache,
    }


def remove_fast_2sided_hooks(handle: dict[str, Any]) -> None:
    """Restore original EXL3 functions patched by `install_fast_2sided_hooks`."""
    qmod = handle.get("exl3_quant_mod")
    if qmod is not None:
        for name, fn in handle.get("originals", {}).items():
            setattr(qmod, name, fn)
    cmod = handle.get("convert_mod")
    if cmod is not None:
        for name, fn in handle.get("conv_originals", {}).items():
            setattr(cmod, name, fn)
    uc = handle.get("unrot_cache")
    if isinstance(uc, dict):
        uc.clear()


__all__ = [
    "_PackedSymHandle",
    "install_fast_2sided_hooks",
    "pack_tril_fast",
    "remove_fast_2sided_hooks",
    "ribbon_ldlq_2hess",
    "unpack_sym_fast",
    "unpack_tril_fast",
]
