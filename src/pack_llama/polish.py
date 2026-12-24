"""Stage 5: Synergy X3 native compressed-EXL3 svh polish, ChunkedSkewedFKL, D-Fisher TR, and RoCo."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import torch

from .contract import VALID_EXL3_BITS, patch_tensors_in_place_batched

try:
    import exllamav3_ext  # type: ignore[import-not-found]

    _HAS_EXLLAMAV3_EXT = hasattr(exllamav3_ext, "reconstruct_had_slice")
    _HAS_HGEMM_RECON = hasattr(exllamav3_ext, "hgemm_recon")
except ImportError:
    exllamav3_ext = None
    _HAS_EXLLAMAV3_EXT = False
    _HAS_HGEMM_RECON = False

POLISH_AUTO_MAX_BPW = 3.0
POLISH_HARD_DISABLE_BPW = 4.0


def should_run_polish(bpw: float, force: bool = False) -> bool:
    """Synergy X3 hard auto-gate for post-refit scale polish.

    - bpw <= 3.0: enabled by default.
    - 3.0 < bpw < 4.0: disabled by default; allowed only with force=True (emits warning).
    - bpw >= 4.0: hard-disabled even when force=True (empirically flat/regressive).
    """
    if bpw >= POLISH_HARD_DISABLE_BPW:
        if force:
            warnings.warn(
                f"Polish is hard-disabled at bpw={bpw:.2f} (>= {POLISH_HARD_DISABLE_BPW:.1f}); ignoring force=True.",
                UserWarning,
                stacklevel=2,
            )
        return False
    if bpw > POLISH_AUTO_MAX_BPW:
        if force:
            warnings.warn(
                f"Forcing polish at bpw={bpw:.2f} (> {POLISH_AUTO_MAX_BPW:.1f}); "
                "ensure held-out rollback gate is active.",
                UserWarning,
                stacklevel=2,
            )
            return True
        return False
    return True


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    """Straight-through FP16 rounding so polish optimizes exact stored FP16 bit patterns."""
    return x.to(torch.float16).to(x.dtype) + (x - x.detach())


def _fwht_128(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Self-contained normalized block Walsh-Hadamard transform along the last dimension."""
    orig_shape = x.shape
    d = orig_shape[-1]
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    if d % block_size != 0:
        raise ValueError(f"last dim {d} must be divisible by block_size={block_size}")
    y = x.reshape(-1, d // block_size, block_size)
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    return y.reshape(orig_shape) * (block_size**-0.5)


def validate_reconstruct_slice_args(
    unpacked: torch.Tensor,
    w_or_trellis: torch.Tensor,
    suh: torch.Tensor,
    svh_slice: torch.Tensor,
    n_offset: int,
    n_slice: int,
    *,
    k_dim: int,
    n_dim: int,
    k_bits: int = 0,
) -> None:
    """Enforce all 8 reconstruct.cu TORCH_CHECK invariants before slice reconstruction."""
    # 1. unpacked is 2D [K, N_slice] kHalf contiguous.
    if unpacked.ndim != 2 or unpacked.shape != (k_dim, n_slice):
        raise ValueError(f"unpacked must have shape ({k_dim}, {n_slice}), got {tuple(unpacked.shape)}")
    if unpacked.dtype != torch.float16 or not unpacked.is_contiguous():
        raise ValueError(f"unpacked must be contiguous float16, got {unpacked.dtype} contiguous={unpacked.is_contiguous()}")

    # 2. K, N, N_slice, and n_offset are multiples of 128.
    if k_dim <= 0 or k_dim % 128 != 0:
        raise ValueError(f"K ({k_dim}) must be a positive multiple of 128")
    if n_dim <= 0 or n_dim % 128 != 0:
        raise ValueError(f"N ({n_dim}) must be a positive multiple of 128")
    if n_slice <= 0 or n_slice % 128 != 0:
        raise ValueError(f"N_slice ({n_slice}) must be a positive multiple of 128")
    if n_offset < 0 or n_offset % 128 != 0 or n_offset + n_slice > n_dim:
        raise ValueError(
            f"n_offset ({n_offset}) must be a multiple of 128 with n_offset + N_slice <= N ({n_dim})"
        )

    # 3. suh is 1D [K] contiguous kHalf.
    if suh.ndim != 1 or suh.shape[0] != k_dim or suh.dtype != torch.float16 or not suh.is_contiguous():
        raise ValueError(
            f"suh must be contiguous 1D float16 of length {k_dim}, "
            f"got shape={tuple(suh.shape)} dtype={suh.dtype} contiguous={suh.is_contiguous()}"
        )

    # 4. svh_slice is 1D [N_slice] contiguous kHalf (sliced in Python before kernel call).
    if (
        svh_slice.ndim != 1
        or svh_slice.shape[0] != n_slice
        or svh_slice.dtype != torch.float16
        or not svh_slice.is_contiguous()
    ):
        raise ValueError(
            f"svh_slice must be contiguous 1D float16 of length {n_slice}, "
            f"got shape={tuple(svh_slice.shape)} dtype={svh_slice.dtype} contiguous={svh_slice.is_contiguous()}"
        )

    # 5. All tensors live on the same device.
    dev = unpacked.device
    if w_or_trellis.device != dev or suh.device != dev or svh_slice.device != dev:
        raise ValueError("unpacked, weight/trellis, suh, and svh_slice must reside on the same device")

    # 6. Weight/trellis layout check.
    if w_or_trellis.ndim == 3:
        if w_or_trellis.dtype != torch.int16 or not w_or_trellis.is_contiguous():
            raise ValueError("trellis must be contiguous 3D int16")
        if w_or_trellis.shape[0] * 16 != k_dim or w_or_trellis.shape[1] * 16 != n_dim:
            raise ValueError(
                f"trellis shape {tuple(w_or_trellis.shape)} does not match K={k_dim}, N={n_dim}"
            )
        inferred_bits = round(w_or_trellis.shape[2] / 16.0, 2)
        if inferred_bits not in VALID_EXL3_BITS:
            raise ValueError(f"unsupported trellis bitrate {inferred_bits}")
        if k_bits and float(k_bits) != inferred_bits:
            raise ValueError(f"k_bits={k_bits} mismatches trellis inferred bitrate {inferred_bits}")
    elif w_or_trellis.ndim == 2:
        if w_or_trellis.shape != (k_dim, n_dim):
            raise ValueError(f"w_rot must have shape ({k_dim}, {n_dim}), got {tuple(w_or_trellis.shape)}")
    else:
        raise ValueError(f"w_or_trellis must be 2D [K, N] or 3D trellis, got ndim={w_or_trellis.ndim}")


class EXL3SvhAutograd(torch.autograd.Function):
    """Native compressed-EXL3 forward/backward with frozen suh and trainable svh.

    Matches all 8 reconstruct.cu TORCH_CHECK invariants:
    - unpacked allocated transposed [K, N_slice] kHalf
    - K, N, N_slice, n_offset all divisible by 128
    - svh sliced in Python as svh[n_offset:n_offset+N_slice].contiguous().half()
    Falls back cleanly to pure-PyTorch FWHT when exllamav3_ext is unavailable (CPU tests).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        svh: torch.Tensor,
        suh: torch.Tensor,
        w_or_trellis: torch.Tensor,
        bias: torch.Tensor | None = None,
        slice_cols: int = 2048,
        k_bits: int = 0,
        exl3_linear: Any = None,
    ) -> torch.Tensor:
        k_dim = x.shape[-1]
        n_dim = svh.shape[0]
        if k_dim % 128 != 0 or n_dim % 128 != 0:
            raise ValueError(f"EXL3SvhAutograd requires K ({k_dim}) and N ({n_dim}) divisible by 128")
        if slice_cols <= 0 or slice_cols % 128 != 0:
            raise ValueError(f"slice_cols ({slice_cols}) must be a positive multiple of 128")
        if suh.ndim != 1 or suh.shape[0] != k_dim:
            raise ValueError(f"suh must be 1D of length {k_dim}, got {tuple(suh.shape)}")
        if svh.ndim != 1 or svh.shape[0] != n_dim:
            raise ValueError(f"svh must be 1D of length {n_dim}, got {tuple(svh.shape)}")

        suh_f16 = suh.detach().contiguous().half()
        svh_f16 = svh.detach().contiguous().half()
        use_ext = (
            _HAS_EXLLAMAV3_EXT
            and exl3_linear is not None
            and w_or_trellis.ndim == 3
            and w_or_trellis.dtype == torch.int16
            and x.is_cuda
        )

        if use_ext:
            # Native stock LinearEXL3 forward with current FP16 svh.
            with torch.no_grad():
                xc = x.contiguous()
                try:
                    y = exl3_linear.forward(xc, {})
                except TypeError:
                    y = exl3_linear.forward(xc)
            u_saved = torch.empty(0, device=x.device, dtype=torch.float32)
        else:
            if w_or_trellis.ndim != 2 or w_or_trellis.shape != (k_dim, n_dim):
                raise ValueError(
                    f"Pure-PyTorch fallback requires 2D w_rot of shape ({k_dim}, {n_dim}), "
                    f"got {tuple(w_or_trellis.shape)}"
                )
            x32 = x.detach().to(torch.float32)
            x_h = _fwht_128(x32 * suh_f16.to(torch.float32))
            u_saved = _fwht_128(x_h @ w_or_trellis.detach().to(torch.float32))
            y = u_saved * svh_f16.to(torch.float32)
            if bias is not None:
                y = y + bias.detach().to(torch.float16).to(torch.float32)
            y = y.to(x.dtype)

        ctx.save_for_backward(x, suh_f16, svh_f16, w_or_trellis, u_saved)
        ctx.slice_cols = slice_cols
        ctx.k_bits = float(k_bits) if k_bits else (
            float(w_or_trellis.shape[2]) / 16.0 if w_or_trellis.ndim == 3 else 0.0
        )
        ctx.mcg = bool(getattr(exl3_linear, "mcg", False)) if exl3_linear is not None else False
        ctx.mul1 = bool(getattr(exl3_linear, "mul1", True)) if exl3_linear is not None else True
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.use_ext = use_ext
        ctx.k_dim = k_dim
        ctx.n_dim = n_dim
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):  # type: ignore[override]
        x, suh_f16, svh_f16, w_or_trellis, u_saved = ctx.saved_tensors
        k_dim: int = ctx.k_dim
        n_dim: int = ctx.n_dim
        slice_cols: int = ctx.slice_cols

        orig_x_shape = x.shape
        x_flat = x.detach().to(torch.float32).reshape(-1, k_dim)
        dy_flat = dy.detach().to(torch.float32).reshape(-1, n_dim)

        dx_flat = torch.zeros_like(x_flat)
        dsvh = torch.zeros((n_dim,), dtype=torch.float32, device=x.device)
        suh32 = None if ctx.use_ext else suh_f16.to(torch.float32)
        max_slice = min(slice_cols, n_dim)
        unpacked_buf = torch.empty((k_dim * max_slice,), dtype=torch.float16, device=x.device)
        ones_buf = torch.ones((max_slice,), dtype=torch.float16, device=x.device) if ctx.use_ext else None

        for n_offset in range(0, n_dim, slice_cols):
            n_slice = min(slice_cols, n_dim - n_offset)
            # Mandatory Python-side slicing before reconstruct_had_slice.
            svh_slice = svh_f16[n_offset : n_offset + n_slice].contiguous().half()
            unpacked = unpacked_buf[: k_dim * n_slice].view(k_dim, n_slice)
            validate_reconstruct_slice_args(
                unpacked,
                w_or_trellis,
                suh_f16,
                svh_slice,
                n_offset,
                n_slice,
                k_dim=k_dim,
                n_dim=n_dim,
                k_bits=ctx.k_bits,
            )

            dy_slice = dy_flat[:, n_offset : n_offset + n_slice]
            if ctx.use_ext:
                # Reconstruct unit-svh slice ONCE into reused buffer for both dx and dsvh.
                assert ones_buf is not None
                ones_slice = ones_buf[:n_slice]
                exllamav3_ext.reconstruct_had_slice(
                    unpacked,
                    w_or_trellis,
                    suh_f16,
                    ones_slice,
                    float(ctx.k_bits),
                    bool(ctx.mcg),
                    bool(ctx.mul1),
                    int(n_offset),
                )
                w_unit32 = unpacked.to(torch.float32)
                svh_slice32 = svh_slice.to(torch.float32)
                dx_flat.add_((dy_slice * svh_slice32) @ w_unit32.T)
                u_slice = x_flat @ w_unit32
                dsvh[n_offset : n_offset + n_slice] = (dy_slice * u_slice).sum(dim=0)
            else:
                assert suh32 is not None
                w_rot_slice = w_or_trellis[:, n_offset : n_offset + n_slice].to(torch.float32)
                # H_128 is block-diagonal with block size 128, so it commutes with 128-aligned column slicing.
                w_had = _fwht_128(_fwht_128(w_rot_slice).T).T
                w_unit_slice = suh32.unsqueeze(1) * w_had
                w_full_slice = w_unit_slice * svh_slice.to(torch.float32).unsqueeze(0)
                unpacked.copy_(w_full_slice.to(torch.float16))
                dx_flat.add_(dy_slice @ w_full_slice.T)
                u_slice = u_saved.reshape(-1, n_dim)[:, n_offset : n_offset + n_slice]
                dsvh[n_offset : n_offset + n_slice] = (dy_slice * u_slice).sum(dim=0)

        dx = dx_flat.reshape(orig_x_shape).to(x.dtype)
        dsvh_out = dsvh.to(svh_f16.dtype if svh_f16.dtype == x.dtype else torch.float32)
        dbias = dy_flat.sum(dim=0).to(ctx.bias_dtype) if ctx.has_bias else None
        # suh is strictly frozen (None gradient).
        return dx, dsvh_out, None, None, dbias, None, None, None


def exl3_svh_linear(
    x: torch.Tensor,
    svh: torch.Tensor,
    suh: torch.Tensor,
    w_or_trellis: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    slice_cols: int = 2048,
    k_bits: int = 0,
    exl3_linear: Any = None,
) -> torch.Tensor:
    """Apply EXL3SvhAutograd with frozen suh and trainable svh."""
    return EXL3SvhAutograd.apply(x, svh, suh, w_or_trellis, bias, slice_cols, k_bits, exl3_linear)


class EXL3BilateralAutograd(torch.autograd.Function):
    """Native compressed-EXL3 forward/backward with trainable suh, svh, and optional bias.

    Forward uses the fused FP16 reconstruct_had_slice + hgemm_recon path (no INT8 prefill
    noise, no mutation of exl3_linear buffers, works for both FP16 suh/svh and packed su/sv).
    Backward performs a single reconstruct_had_slice(ones_k, ones_n) per column slice with
    a reused scratch buffer and BF16 Tensor Core matmuls (FP32 accumulation) when supported.
    Falls back cleanly to pure-PyTorch FWHT on CPU.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        w_or_trellis: torch.Tensor,
        bias: torch.Tensor | None = None,
        slice_cols: int = 2048,
        k_bits: float = 0.0,
        exl3_linear: Any = None,
    ) -> torch.Tensor:
        k_dim = x.shape[-1]
        n_dim = svh.shape[0]
        if k_dim % 128 != 0 or n_dim % 128 != 0:
            raise ValueError(f"EXL3BilateralAutograd requires K ({k_dim}) and N ({n_dim}) divisible by 128")
        if slice_cols <= 0 or slice_cols % 128 != 0:
            raise ValueError(f"slice_cols ({slice_cols}) must be a positive multiple of 128")
        if suh.ndim != 1 or suh.shape[0] != k_dim:
            raise ValueError(f"suh must be 1D of length {k_dim}, got {tuple(suh.shape)}")
        if svh.ndim != 1 or svh.shape[0] != n_dim:
            raise ValueError(f"svh must be 1D of length {n_dim}, got {tuple(svh.shape)}")

        suh_f16 = suh.detach().contiguous().half()
        svh_f16 = svh.detach().contiguous().half()
        eff_k_bits = float(k_bits) if k_bits else (
            float(w_or_trellis.shape[2]) / 16.0 if w_or_trellis.ndim == 3 else 0.0
        )
        mcg = bool(getattr(exl3_linear, "mcg", False)) if exl3_linear is not None else False
        mul1 = bool(getattr(exl3_linear, "mul1", True)) if exl3_linear is not None else True
        use_ext = (
            _HAS_EXLLAMAV3_EXT
            and w_or_trellis.ndim == 3
            and w_or_trellis.dtype == torch.int16
            and x.is_cuda
        )

        if use_ext:
            # Exact fused FP16 path matching LinearEXL3.reconstruct_hgemm (no INT8 prefill noise,
            # no mutation of exl3_linear buffers, works for both FP16 suh/svh and packed su/sv).
            x_2d = x.detach().to(torch.float16).reshape(-1, k_dim).contiguous()
            y_2d = torch.empty((x_2d.shape[0], n_dim), dtype=torch.float16, device=x.device)
            w_buf = torch.empty((k_dim * min(slice_cols, n_dim),), dtype=torch.float16, device=x.device)
            for n_offset in range(0, n_dim, slice_cols):
                n_slice = min(slice_cols, n_dim - n_offset)
                w_slice = w_buf[: k_dim * n_slice].view(k_dim, n_slice)
                svh_slice = svh_f16[n_offset : n_offset + n_slice].contiguous()
                exllamav3_ext.reconstruct_had_slice(
                    w_slice,
                    w_or_trellis,
                    suh_f16,
                    svh_slice,
                    eff_k_bits,
                    mcg,
                    mul1,
                    int(n_offset),
                )
                y_slice = y_2d[:, n_offset : n_offset + n_slice]
                if _HAS_HGEMM_RECON:
                    exllamav3_ext.hgemm_recon(x_2d, w_slice, y_slice)
                else:
                    torch.matmul(x_2d, w_slice, out=y_slice)
            if bias is not None:
                y_2d = y_2d + bias.detach().to(torch.float16)
            y = y_2d.reshape(*x.shape[:-1], n_dim).to(x.dtype)
            u_saved = torch.empty(0, device=x.device, dtype=torch.float32)
        else:
            if w_or_trellis.ndim != 2 or w_or_trellis.shape != (k_dim, n_dim):
                raise ValueError(
                    f"Pure-PyTorch fallback requires 2D w_rot of shape ({k_dim}, {n_dim}), "
                    f"got {tuple(w_or_trellis.shape)}"
                )
            x32 = x.detach().to(torch.float32)
            x_h = _fwht_128(x32 * suh_f16.to(torch.float32))
            u_saved = _fwht_128(x_h @ w_or_trellis.detach().to(torch.float32))
            y = u_saved * svh_f16.to(torch.float32)
            if bias is not None:
                y = y + bias.detach().to(torch.float16).to(torch.float32)
            y = y.to(x.dtype)

        # Keep frozen w_or_trellis outside save_for_backward so inference-mode EXL3 trellis buffers work.
        ctx.save_for_backward(x, suh_f16, svh_f16, u_saved)
        ctx.w_or_trellis = w_or_trellis
        ctx.slice_cols = slice_cols
        ctx.k_bits = eff_k_bits
        ctx.mcg = mcg
        ctx.mul1 = mul1
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.suh_dtype = suh.dtype
        ctx.svh_dtype = svh.dtype
        ctx.use_ext = use_ext
        ctx.k_dim = k_dim
        ctx.n_dim = n_dim
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):  # type: ignore[override]
        x, suh_f16, svh_f16, u_saved = ctx.saved_tensors
        w_or_trellis = ctx.w_or_trellis
        k_dim: int = ctx.k_dim
        n_dim: int = ctx.n_dim
        slice_cols: int = ctx.slice_cols

        orig_x_shape = x.shape
        x_flat = x.detach().to(torch.float32).reshape(-1, k_dim)
        dy_flat = dy.detach().to(torch.float32).reshape(-1, n_dim)

        suh32 = suh_f16.to(torch.float32)
        svh32 = svh_f16.to(torch.float32)
        x_s = x_flat * suh32
        gx_s = torch.zeros_like(x_flat)
        dsvh = torch.zeros((n_dim,), dtype=torch.float32, device=x.device)

        if ctx.use_ext:
            max_slice = min(slice_cols, n_dim)
            ones_k = torch.ones((k_dim,), dtype=torch.float16, device=x.device)
            ones_buf = torch.ones((max_slice,), dtype=torch.float16, device=x.device)
            w_buf = torch.empty((k_dim * max_slice,), dtype=torch.float16, device=x.device)
            use_bf16 = torch.cuda.is_bf16_supported()
            x_s_bf = x_s.to(torch.bfloat16) if use_bf16 else None
            if use_bf16:
                del x_s
            for n_offset in range(0, n_dim, slice_cols):
                n_slice = min(slice_cols, n_dim - n_offset)
                ones_n = ones_buf[:n_slice]
                w_had = w_buf[: k_dim * n_slice].view(k_dim, n_slice)
                exllamav3_ext.reconstruct_had_slice(
                    w_had,
                    w_or_trellis,
                    ones_k,
                    ones_n,
                    float(ctx.k_bits),
                    bool(ctx.mcg),
                    bool(ctx.mul1),
                    int(n_offset),
                )
                dy_slice = dy_flat[:, n_offset : n_offset + n_slice]
                dy_s = dy_slice * svh32[n_offset : n_offset + n_slice]
                if use_bf16 and x_s_bf is not None:
                    w_had_bf = w_had.to(torch.bfloat16)
                    u_slice = (x_s_bf @ w_had_bf).float()
                    dsvh[n_offset : n_offset + n_slice] = (dy_slice * u_slice).sum(dim=0)
                    del u_slice
                    dy_s_bf = dy_s.to(torch.bfloat16)
                    n_rows = dy_s_bf.shape[0]
                    for r0 in range(0, n_rows, 2048):
                        r1 = min(r0 + 2048, n_rows)
                        gx_s[r0:r1].add_((dy_s_bf[r0:r1] @ w_had_bf.T).float())
                    del dy_s_bf, w_had_bf
                else:
                    w_had32 = w_had.to(torch.float32)
                    u_slice = x_s @ w_had32
                    dsvh[n_offset : n_offset + n_slice] = (dy_slice * u_slice).sum(dim=0)
                    gx_s.add_(dy_s @ w_had32.T)
        else:
            u_flat = u_saved.reshape(-1, n_dim)
            for n_offset in range(0, n_dim, slice_cols):
                n_slice = min(slice_cols, n_dim - n_offset)
                w_rot_slice = w_or_trellis[:, n_offset : n_offset + n_slice].to(torch.float32)
                w_had32 = _fwht_128(_fwht_128(w_rot_slice).T).T
                dy_slice = dy_flat[:, n_offset : n_offset + n_slice]
                dy_s = dy_slice * svh32[n_offset : n_offset + n_slice]
                dsvh[n_offset : n_offset + n_slice] = (dy_slice * u_flat[:, n_offset : n_offset + n_slice]).sum(dim=0)
                gx_s = gx_s + dy_s @ w_had32.T

        dsuh = (gx_s * x_flat).sum(dim=0)
        dx = (gx_s * suh32).reshape(orig_x_shape).to(x.dtype)
        dbias = dy_flat.sum(dim=0).to(ctx.bias_dtype) if ctx.has_bias else None
        return (
            dx,
            dsuh.to(ctx.suh_dtype),
            dsvh.to(ctx.svh_dtype),
            None,
            dbias,
            None,
            None,
            None,
        )


def exl3_bilateral_linear(
    x: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    w_or_trellis: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    slice_cols: int = 2048,
    k_bits: float = 0.0,
    exl3_linear: Any = None,
) -> torch.Tensor:
    """Apply EXL3BilateralAutograd with trainable suh, svh, and optional bias."""
    return EXL3BilateralAutograd.apply(x, suh, svh, w_or_trellis, bias, slice_cols, k_bits, exl3_linear)


class _ChunkedSkewedFKLFn(torch.autograd.Function):
    """Exact 2-pass vocab-chunked skewed forward KL with softcap, log-Huber, and confidence weighting."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_student: torch.Tensor,
        h_teacher: torch.Tensor,
        lm_head_weight: torch.Tensor,
        alpha: float,
        temperature: float,
        chunk_size: int,
        output_multiplier: float = 1.0,
        final_logit_softcapping: float = 0.0,
        huber_delta: float = 0.0,
        conf_gamma: float = 0.0,
    ) -> torch.Tensor:
        orig_shape = h_student.shape
        d_model = orig_shape[-1]
        hs = h_student.detach().to(torch.float32).reshape(-1, d_model)
        ht = h_teacher.detach().to(torch.float32).reshape(-1, d_model)
        if hs.shape != ht.shape:
            raise ValueError(f"h_student shape {tuple(hs.shape)} != h_teacher shape {tuple(ht.shape)}")

        w = lm_head_weight.detach().to(device=hs.device)
        if w.ndim != 2:
            raise ValueError(f"lm_head_weight must be 2D, got shape {tuple(w.shape)}")
        # Support standard nn.Linear [V, D] as well as [D, V] when V != D.
        if w.shape[1] == d_model:
            transposed = False
        elif w.shape[0] == d_model:
            transposed = True
        else:
            raise ValueError(f"lm_head_weight shape {tuple(w.shape)} incompatible with hidden dim {d_model}")

        n_tok = hs.shape[0]
        vocab = w.shape[1] if transposed else w.shape[0]
        inv_t = 1.0 / max(temperature, 1e-6)
        out_mult = float(output_multiplier)
        softcap = float(final_logit_softcapping)
        h_delta = float(huber_delta)
        c_gamma = float(conf_gamma)
        a = max(0.0, min(1.0 - 1e-7, float(alpha)))
        csize = max(1, int(chunk_size))
        eps = 1e-12

        def _chunk_logits(h_mat: torch.Tensor, wc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            z = (h_mat @ wc.T) * out_mult
            if softcap > 0.0:
                t = torch.tanh(z / softcap)
                return (softcap * t) * inv_t, (out_mult * inv_t) * (1.0 - t * t)
            return z * inv_t, None

        # Pass 1: exact streaming log-sum-exp (and teacher max logit for confidence weighting).
        lse_s = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
        lse_t = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
        max_lt = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
        for c0 in range(0, vocab, csize):
            c1 = min(vocab, c0 + csize)
            wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)  # [C, D]
            ls_c, _ = _chunk_logits(hs, wc)
            lt_c, _ = _chunk_logits(ht, wc)
            lse_s = torch.logaddexp(lse_s, torch.logsumexp(ls_c, dim=-1))
            lse_t = torch.logaddexp(lse_t, torch.logsumexp(lt_c, dim=-1))
            if c_gamma > 0.0:
                max_lt = torch.maximum(max_lt, lt_c.max(dim=-1).values)

        if c_gamma > 0.0:
            max_p = torch.exp((max_lt - lse_t).clamp(max=0.0))
            c_tok = 1.0 + c_gamma * max_p
        else:
            c_tok = torch.ones((n_tok,), dtype=torch.float32, device=hs.device)

        # Pass 2: exact per-token skewed FKL + softcap-Jacobian-weighted d(D_t)/dh_t in a single pass.
        # For z_j = softcap * tanh(out_mult * (h @ w_j) / softcap) / T,
        # dz_j/dh = jac_j * w_j where jac_j = (out_mult / T) * (1 - tanh^2(z_raw / softcap)).
        # dD_t/ds_j = q_j * (w_dot_q_t - r_j), so
        # dD_t/dh = w_dot_q_t * ((q * jac_s) @ W) - (q * r * jac_s) @ W.
        d_tok = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
        w_dot_q = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
        qw_acc = torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs.device)
        qrw_acc = torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs.device)
        base_jac = out_mult * inv_t

        for c0 in range(0, vocab, csize):
            c1 = min(vocab, c0 + csize)
            wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)  # [C, D]
            ls_c, jac_s = _chunk_logits(hs, wc)
            lt_c, _ = _chunk_logits(ht, wc)
            log_q = ls_c - lse_s.unsqueeze(-1)
            log_p = lt_c - lse_t.unsqueeze(-1)
            q = torch.exp(log_q)
            p = torch.exp(log_p)
            qj = q * jac_s if jac_s is not None else q * base_jac

            if a > 0.0:
                mix = (a * p + (1.0 - a) * q).clamp(min=eps)
                d_tok = d_tok + (p * (log_p - torch.log(mix))).sum(dim=-1)
                r = (1.0 - a) * (p / mix)
                w_dot_q = w_dot_q + (r * q).sum(dim=-1)
                qw_acc = qw_acc + qj @ wc
                qrw_acc = qrw_acc + (qj * r) @ wc
            else:
                d_tok = d_tok + (p * (log_p - log_q)).sum(dim=-1)
                w_dot_q = w_dot_q + p.sum(dim=-1)
                qw_acc = qw_acc + qj @ wc
                pj = p * jac_s if jac_s is not None else p * base_jac
                qrw_acc = qrw_acc + pj @ wc

        d_tok_pos = d_tok.clamp(min=0.0)
        if h_delta > 0.0:
            loss_tok = c_tok * h_delta * torch.log1p(d_tok_pos / h_delta)
            tok_mult = c_tok / (1.0 + d_tok_pos / h_delta)
        else:
            loss_tok = c_tok * d_tok_pos
            tok_mult = c_tok

        denom = float(max(1, n_tok))
        grad_h = (tok_mult.unsqueeze(-1) * (w_dot_q.unsqueeze(-1) * qw_acc - qrw_acc)) / denom
        ctx.save_for_backward(grad_h.reshape(orig_shape).to(h_student.dtype))
        return loss_tok.sum() / denom

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        (grad_h,) = ctx.saved_tensors
        return (
            grad_h * grad_out.to(grad_h.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    alpha: float = 0.1,
    temperature: float = 1.0,
    chunk_size: int = 2048,
    *,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked skewed forward KL D_KL(p || a*p + (1-a)*q) with softcap & B-CDMP weighting."""
    return _ChunkedSkewedFKLFn.apply(
        h_student,
        h_teacher,
        lm_head_weight,
        alpha,
        temperature,
        chunk_size,
        output_multiplier,
        final_logit_softcapping,
        huber_delta,
        conf_gamma,
    )


def topk_cakld_loss(
    logits_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    *,
    topk: int = 1000,
    temperature: float = 1.0,
    mode: str = "cakld",
    target_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Top-k truncated KL or Contextual Asymmetric KL (CAKLD) on teacher top-k support.

    When `mode == "fkl"`, computes exact renormalized forward KL `D_KL(p_top || q_top)`.
    When `mode == "cakld"`, computes `conf * D_KL(q_top || p_top) + (1 - conf) * D_KL(p_top || q_top)`,
    where `conf` is the teacher probability of the gold token (or max teacher prob if `target_ids` is None).
    """
    t_f = logits_teacher.detach().float() / float(temperature)
    s_f = logits_student.float() / float(temperature)
    vocab = int(t_f.shape[-1])
    k = min(vocab, max(1, int(topk)))
    if k < vocab:
        t_vals, idx = torch.topk(t_f, k, dim=-1)
        s_vals = torch.gather(s_f, -1, idx)
    else:
        t_vals = t_f
        s_vals = s_f

    log_p = torch.log_softmax(t_vals, dim=-1)
    log_q = torch.log_softmax(s_vals, dim=-1)
    p = log_p.exp()
    fkl = (p * (log_p - log_q)).sum(dim=-1)
    if mode == "fkl":
        return fkl.mean()
    if mode != "cakld":
        raise ValueError(f"Unsupported mode {mode!r}; expected 'fkl' or 'cakld'")

    q = log_q.exp()
    rkl = (q * (log_q - log_p)).sum(dim=-1)
    if target_ids is not None:
        # Teacher probability on gold token over full vocab (computed cheaply via logsumexp)
        lse = torch.logsumexp(t_f, dim=-1)
        gold_logit = torch.gather(t_f, -1, target_ids.unsqueeze(-1)).squeeze(-1)
        conf = (gold_logit - lse).exp().clamp(0.0, 1.0)
    else:
        conf = p.max(dim=-1).values.clamp(0.0, 1.0)
    return (conf * rkl + (1.0 - conf) * fkl).mean()


class DiagonalFisherTrustRegion(torch.optim.Optimizer):
    """Synergy X3 Diagonal-Fisher Trust-Region optimizer with STE FP16 rounding.

    Uses EMA diagonal Fisher preconditioning with damping (damp=5e-3), L2 trust-region
    radius clipping (tr_radius=0.03), and FP32 master weights projected to exact FP16 bit patterns.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        *,
        damp: float = 5e-3,
        tr_radius: float = 0.03,
        lr: float = 1.0,
        fisher_beta: float = 0.9,
        ste_fp16_round: bool = True,
    ) -> None:
        if damp <= 0.0:
            raise ValueError(f"damp must be > 0, got {damp}")
        if tr_radius <= 0.0:
            raise ValueError(f"tr_radius must be > 0, got {tr_radius}")
        defaults = {
            "damp": damp,
            "tr_radius": tr_radius,
            "lr": lr,
            "fisher_beta": fisher_beta,
            "ste_fp16_round": ste_fp16_round,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            damp: float = group["damp"]
            tr_radius: float = group["tr_radius"]
            lr: float = group["lr"]
            beta: float = group["fisher_beta"]
            ste_round: bool = group["ste_fp16_round"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().to(torch.float32)
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["fisher"] = torch.zeros_like(g)
                    state["master"] = p.detach().to(torch.float32).clone()

                state["step"] += 1
                f_ema: torch.Tensor = state["fisher"]
                master: torch.Tensor = state["master"]

                if beta > 0.0:
                    f_ema.mul_(beta).addcmul_(g, g, value=1.0 - beta)
                    f_hat = f_ema / (1.0 - beta ** state["step"])
                else:
                    f_ema.copy_(g * g)
                    f_hat = f_ema

                delta = -lr * g / (f_hat + damp)
                ref_norm = max(float(torch.linalg.norm(master).item()), 1e-6)
                step_norm = float(torch.linalg.norm(delta).item())
                max_step = tr_radius * ref_norm
                if step_norm > max_step and step_norm > 0.0:
                    delta.mul_(max_step / step_norm)

                master.add_(delta)
                if ste_round:
                    p.copy_(master.to(torch.float16).to(p.dtype))
                else:
                    p.copy_(master.to(p.dtype))

        return loss


def apply_roco_projection(
    grad: torch.Tensor,
    router_jacobian: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project gradient onto the exact null-space of router_jacobian for 0% direct router flips."""
    orig_shape = grad.shape
    orig_dtype = grad.dtype
    g64 = grad.detach().to(torch.float64)
    j64 = router_jacobian.detach().to(torch.float64)

    if j64.ndim == 1:
        j64 = j64.unsqueeze(0)
    if j64.ndim != 2:
        raise ValueError(f"router_jacobian must be 1D or 2D [E, D], got shape {tuple(j64.shape)}")

    d_dim = j64.shape[1]
    if g64.ndim == 1:
        if g64.shape[0] != d_dim:
            raise ValueError(f"grad length {g64.shape[0]} != router_jacobian dim {d_dim}")
        g_mat = g64.unsqueeze(0)
    else:
        if g64.shape[-1] != d_dim:
            raise ValueError(f"grad last dim {g64.shape[-1]} != router_jacobian dim {d_dim}")
        g_mat = g64.reshape(-1, d_dim)

    if j64.shape[0] == 0 or float(j64.abs().max().item()) == 0.0:
        return grad.clone()

    _, s, vh = torch.linalg.svd(j64, full_matrices=False)
    tol = eps * float(s[0].item())
    basis = vh[s > tol]
    if basis.shape[0] == 0:
        return grad.clone()

    proj = g_mat - (g_mat @ basis.T) @ basis
    return proj.reshape(orig_shape).to(orig_dtype)


def _extract_kld_metric(metrics: dict[str, float], aliases: tuple[str, ...], label: str) -> float:
    for key in aliases:
        if key in metrics:
            return float(metrics[key])
    raise KeyError(f"missing required KLD metric {label!r} (tried {aliases})")


def evaluate_polish_rollback(
    before_kld: dict[str, float],
    after_kld: dict[str, float],
    max_p99_regress: float = 0.03,
) -> tuple[bool, str]:
    """Strict held-out Mean + Med + p99 rollback gate for post-refit polish."""
    b_mean = _extract_kld_metric(before_kld, ("mean", "kld_mean", "wiki2_mean_kl"), "mean")
    b_med = _extract_kld_metric(before_kld, ("med", "median", "kld_median", "wiki2_med_kl"), "med")
    b_p99 = _extract_kld_metric(before_kld, ("p99", "kld_p99", "chat_p99_kl"), "p99")

    a_mean = _extract_kld_metric(after_kld, ("mean", "kld_mean", "wiki2_mean_kl"), "mean")
    a_med = _extract_kld_metric(after_kld, ("med", "median", "kld_median", "wiki2_med_kl"), "med")
    a_p99 = _extract_kld_metric(after_kld, ("p99", "kld_p99", "chat_p99_kl"), "p99")

    if not all(math.isfinite(v) for v in (a_mean, a_med, a_p99)):
        return False, "rejected: non-finite post-polish KLD metric"

    p99_limit = b_p99 * (1.0 + max_p99_regress)
    if b_p99 > 0.0 and a_p99 > p99_limit:
        pct = 100.0 * (a_p99 / b_p99 - 1.0)
        return False, f"rejected: p99 regressed +{pct:.2f}% (> {max_p99_regress * 100.0:.1f}% limit)"

    if a_mean > b_mean:
        return False, f"rejected: mean KLD regressed ({b_mean:.5g} -> {a_mean:.5g})"

    if a_med > b_med:
        return False, f"rejected: median KLD regressed ({b_med:.5g} -> {a_med:.5g})"

    return (
        True,
        f"accepted: mean {b_mean:.5g}->{a_mean:.5g}, med {b_med:.5g}->{a_med:.5g}, p99 {b_p99:.5g}->{a_p99:.5g}",
    )


def run_polish_job(
    out_dir: Any,
    *,
    bits: float,
    mode: str = "fast",
    svh_params: list[tuple[str, torch.nn.Parameter]] | None = None,
    step_loss_fn: Any | None = None,
    eval_kld_fn: Any | None = None,
    shard_map: dict[str, Any] | None = None,
    steps: int = 12,
    damp: float = 5e-3,
    tr_radius: float = 0.03,
    max_p99_regress: float = 0.03,
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage 5 post-refit D-Fisher TR svh polish strictly gated to bpw <= 3.0 with rollback.

    When `svh_params`, `step_loss_fn`, and `eval_kld_fn` are provided, runs `steps` iterations of
    `DiagonalFisherTrustRegion`, evaluates held-out Mean/Med/p99 KLD, and commits FP16 `svh`
    updates via `patch_tensor_in_place` only if `evaluate_polish_rollback` accepts.
    """
    from pathlib import Path

    from .contract import patch_tensors_in_place_batched

    if mode == "off" or not should_run_polish(bits, force=force):
        return {
            "applied": False,
            "accepted": False,
            "reason": f"skipped: polish disabled for bpw={bits:.2f} (hard gate bpw <= 3.0)",
        }

    if not svh_params or step_loss_fn is None or eval_kld_fn is None:
        return {
            "applied": False,
            "accepted": False,
            "reason": "skipped: missing svh_params, step_loss_fn, or eval_kld_fn",
        }

    originals = {name: p.detach().clone() for name, p in svh_params}
    before_kld = dict(eval_kld_fn())
    opt = DiagonalFisherTrustRegion(
        [p for _, p in svh_params],
        damp=damp,
        tr_radius=tr_radius,
        ste_fp16_round=True,
    )

    losses: list[float] = []
    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        loss = step_loss_fn()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))

    # Snap to exact FP16 before held-out evaluation so export matches eval identically
    with torch.no_grad():
        for _, p in svh_params:
            p.copy_(p.to(torch.float16).to(p.dtype))

    after_kld = dict(eval_kld_fn())
    accepted, reason = evaluate_polish_rollback(
        before_kld,
        after_kld,
        max_p99_regress=max_p99_regress,
    )

    patched_keys: list[str] = []
    if not accepted:
        with torch.no_grad():
            for name, p in svh_params:
                p.copy_(originals[name])
    elif shard_map:
        root = Path(out_dir)
        by_shard: dict[str, dict[str, torch.Tensor]] = {}
        for name, p in svh_params:
            shard_rel = shard_map.get(name)
            if shard_rel is not None:
                by_shard.setdefault(str(shard_rel), {})[name] = p.detach().to(torch.float16).cpu()
                patched_keys.append(name)
        header_cache: dict[Any, Any] = {}
        for shard_rel, updates in by_shard.items():
            patch_tensors_in_place_batched(root / shard_rel, updates, header_cache=header_cache)

    return {
        "applied": True,
        "accepted": accepted,
        "reason": reason,
        "steps": len(losses),
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "before_kld": before_kld,
        "after_kld": after_kld,
        "patched_keys": patched_keys,
    }


def load_shard_map(model_dir: Any) -> dict[str, str]:
    """Return tensor_key -> relative shard filename map from model.safetensors.index.json or single shard."""
    import json
    from pathlib import Path

    root = Path(model_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = data.get("weight_map", {})
        if isinstance(wmap, dict):
            return {str(k): str(v) for k, v in wmap.items()}
    single = root / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {str(k): "model.safetensors" for k in f.keys()}  # noqa: SIM118
    shards = sorted(root.glob("*.safetensors"))
    if shards:
        from safetensors import safe_open

        out: dict[str, str] = {}
        for shard in shards:
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in f.keys():  # noqa: SIM118
                    out.setdefault(str(k), shard.name)
        return out
    return {}


class _EXL3SvhOverride:
    """Stock exllamav3 params['ovr'] shim routing LinearEXL3 through EXL3SvhAutograd with trainable svh."""

    def __init__(
        self,
        inner: Any,
        svh_param: torch.nn.Parameter,
        *,
        slice_cols: int = 2048,
    ) -> None:
        self.inner = inner
        self.svh_param = svh_param
        self.slice_cols = slice_cols

    def forward(
        self,
        x: torch.Tensor,
        params: dict[str, Any],
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        # Keep inner's stored FP16 svh synced to current parameter value for native forward.
        with torch.no_grad():
            self.inner.svh.copy_(self.svh_param.detach().to(self.inner.svh.dtype))
        y = exl3_svh_linear(
            x_c,
            self.svh_param,
            self.inner.suh,
            self.inner.trellis,
            getattr(self.inner, "bias", None),
            slice_cols=self.slice_cols,
            k_bits=float(getattr(self.inner, "K", 0)),
            exl3_linear=self.inner,
        )
        if out_dtype is not None and y.dtype != out_dtype:
            y = y.to(out_dtype)
        return y


def _collect_pre_head_hidden(
    model: Any,
    batches: list[torch.Tensor],
    *,
    ovr: dict[str, Any] | None = None,
) -> list[torch.Tensor]:
    """Run exllamav3 Model forward up to final norm (pre-lm_head) via stock params['skip_lm_head']=True."""
    hiddens: list[torch.Tensor] = []
    for batch in batches:
        ids = batch if batch.ndim == 2 else batch.unsqueeze(0)
        params: dict[str, Any] = {"skip_lm_head": True}
        if ovr:
            params["ovr"] = ovr
        x = model.forward(ids, params=params)
        hiddens.append(x)
    return hiddens


def _teacher_cache_fingerprint(
    ref_dir: Any,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
) -> str:
    """Deterministic fingerprint for cached Stage-5 teacher pre-head hidden states."""
    import hashlib

    h = hashlib.sha256()
    h.update(str(Path(ref_dir).resolve()).encode("utf-8"))
    h.update(f"|tr={len(train_batches)}|va={len(val_batches)}|".encode())
    for group_name, batches in (("tr", train_batches), ("va", val_batches)):
        h.update(group_name.encode())
        for b in batches:
            t = b.detach().cpu().contiguous()
            h.update(f"{tuple(t.shape)}:{t.dtype}:".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def _load_teacher_cache(
    cache_file: Path,
    n_train: int,
    n_val: int,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]] | None:
    """Load cached `(lm_head_w, teacher_train, teacher_val)` from a safetensors file if valid."""
    if not cache_file.is_file():
        return None
    from safetensors.torch import load_file

    data = load_file(str(cache_file), device="cpu")
    if "lm_head" not in data:
        return None
    tr = [data[f"tr_{i}"] for i in range(n_train) if f"tr_{i}" in data]
    va = [data[f"va_{i}"] for i in range(n_val) if f"va_{i}" in data]
    if len(tr) != n_train or len(va) != n_val:
        return None
    return data["lm_head"], tr, va


def _save_teacher_cache(
    cache_file: Path,
    lm_head_w: torch.Tensor,
    teacher_train: list[torch.Tensor],
    teacher_val: list[torch.Tensor],
) -> None:
    """Atomically save `(lm_head_w, teacher_train, teacher_val)` to disk."""
    import os

    from safetensors.torch import save_file

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {"lm_head": lm_head_w.detach().to(torch.float16).cpu().contiguous()}
    for i, h in enumerate(teacher_train):
        tensors[f"tr_{i}"] = h.detach().to(torch.float16).cpu().contiguous()
    for i, h in enumerate(teacher_val):
        tensors[f"va_{i}"] = h.detach().to(torch.float16).cpu().contiguous()
    tmp = cache_file.with_name(f"{cache_file.name}.tmp.{os.getpid()}")
    try:
        save_file(tensors, str(tmp))
        os.replace(tmp, cache_file)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def run_exl3_polish(
    out_dir: Any,
    ref_dir: Any,
    *,
    bits: float,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    mode: str = "fast",
    polish_norms: bool = True,
    steps: int = 12,
    damp: float = 5e-3,
    tr_radius: float = 0.03,
    max_p99_regress: float = 0.03,
    force: bool = False,
    alpha: float = 0.1,
    chunk_size: int = 2048,
    teacher_cache_dir: Any = None,
) -> dict[str, Any]:
    """Live Stage 5 end-to-end KL polish for an exported stock EXL3 directory (svh + optional FP16 RMSNorms).

    Streams BF16 reference once to cache pre-lm_head hidden states (optionally persisted on disk via
    `teacher_cache_dir` or `PACK_LLAMA_TEACHER_CACHE` for zero-BF16-VRAM reuse across bitrates),
    then optimizes FP16 svh (and optionally RMSNorm gamma) against ChunkedSkewedFKL with
    DiagonalFisherTrustRegion and strict held-out Mean/Med/p99 rollback.
    """
    import gc
    import os

    if mode == "off" or not should_run_polish(bits, force=force):
        return {
            "applied": False,
            "accepted": False,
            "reason": f"skipped: polish disabled for bpw={bits:.2f} (hard gate bpw <= 3.0)",
        }

    if not train_batches or not val_batches:
        return {
            "applied": False,
            "accepted": False,
            "reason": "skipped: empty train_batches or val_batches",
        }

    from exllamav3 import Config, Model  # type: ignore[import-not-found]
    from exllamav3.modules.quant.exl3 import LinearEXL3  # type: ignore[import-not-found]

    shard_map = load_shard_map(out_dir)

    # Pass 1: load cached teacher pre-lm_head hidden states + lm_head weight, or compute once from BF16.
    t_cache_root = teacher_cache_dir or os.environ.get("PACK_LLAMA_TEACHER_CACHE")
    cache_file: Path | None = None
    cached: tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]] | None = None
    if t_cache_root:
        fp = _teacher_cache_fingerprint(ref_dir, train_batches, val_batches)
        cache_file = Path(t_cache_root) / f"teacher_fkl.{fp}.safetensors"
        cached = _load_teacher_cache(cache_file, len(train_batches), len(val_batches))

    if cached is not None:
        lm_head_w, teacher_train, teacher_val = cached
    else:
        ref_cfg = Config.from_directory(str(ref_dir))
        ref_model = Model.from_config(ref_cfg)
        ref_model.load(progressbar=False)
        lm_head_w = None
        for mod in ref_model.modules:
            mkey = str(getattr(mod, "key", ""))
            if (mkey == "lm_head" or mkey.endswith(".lm_head")) and hasattr(mod, "inner"):
                w = getattr(mod.inner, "weight", None)
                if w is not None:
                    lm_head_w = w.detach().to(torch.float16).cpu()
                    break
        with torch.no_grad():
            teacher_train = [
                h.detach().to(torch.float16).cpu() for h in _collect_pre_head_hidden(ref_model, train_batches)
            ]
            teacher_val = [h.detach().to(torch.float16).cpu() for h in _collect_pre_head_hidden(ref_model, val_batches)]
        ref_model.unload()
        del ref_model, ref_cfg
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if lm_head_w is not None and cache_file is not None:
            _save_teacher_cache(cache_file, lm_head_w, teacher_train, teacher_val)

    if lm_head_w is None:
        return {
            "applied": False,
            "accepted": False,
            "reason": "skipped: could not locate lm_head weight on reference model",
        }

    # Pass 2: load quantized EXL3 model and attach trainable svh (+ optional RMSNorm) parameters.
    q_cfg = Config.from_directory(str(out_dir))
    q_model = Model.from_config(q_cfg)
    q_model.load(progressbar=False)
    dev = lm_head_w.device
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
    lm_head_gpu = lm_head_w.to(dev)

    trainable: list[tuple[str, torch.nn.Parameter]] = []
    ovr: dict[str, _EXL3SvhOverride] = {}
    for mod in q_model.modules:
        inner = getattr(mod, "inner", mod)
        key = str(getattr(mod, "key", ""))
        if isinstance(inner, LinearEXL3) and hasattr(inner, "svh") and key and "lm_head" not in key:
            svh_key = f"{key}.svh"
            if svh_key in shard_map:
                p = torch.nn.Parameter(inner.svh.detach().to(torch.float32).clone())
                trainable.append((svh_key, p))
                ovr[key] = _EXL3SvhOverride(inner, p)
        elif polish_norms and "norm" in key.lower() and hasattr(mod, "weight"):
            w = getattr(mod, "weight", None)
            w_key = f"{key}.weight"
            if isinstance(w, torch.Tensor) and w.ndim == 1 and w_key in shard_map:
                p = torch.nn.Parameter(w.detach().to(torch.float32).clone())
                eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
                orig_dtype = w.dtype

                def _make_norm_fwd(param: torch.nn.Parameter, norm_eps: float, out_dt: torch.dtype):
                    def _norm_fwd(x: torch.Tensor, _params: dict[str, Any] | None = None, out_dtype: torch.dtype | None = None) -> torch.Tensor:
                        x32 = x.to(torch.float32)
                        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
                        y = (x32 * inv_rms) * param
                        return y.to(out_dtype or out_dt)
                    return _norm_fwd

                mod.forward = _make_norm_fwd(p, eps, orig_dtype)
                trainable.append((w_key, p))

    if not trainable:
        q_model.unload()
        return {
            "applied": False,
            "accepted": False,
            "reason": "skipped: no polishable svh or norm tensors found in shard_map",
        }

    step_idx = {"i": 0}

    def _step_loss() -> torch.Tensor:
        idx = step_idx["i"] % len(train_batches)
        step_idx["i"] += 1
        h_s = _collect_pre_head_hidden(q_model, [train_batches[idx]], ovr=ovr)[0].to(dev)
        h_t = teacher_train[idx].to(dev)
        return chunked_skewed_fkl(h_s, h_t, lm_head_gpu, alpha=alpha, chunk_size=chunk_size)

    def _eval_kld() -> dict[str, float]:
        kls: list[torch.Tensor] = []
        with torch.no_grad():
            for b_idx, batch in enumerate(val_batches):
                h_s = _collect_pre_head_hidden(q_model, [batch], ovr=ovr)[0].to(dev)
                h_t = teacher_val[b_idx].to(dev)
                val_loss = chunked_skewed_fkl(h_s, h_t, lm_head_gpu, alpha=0.0, chunk_size=chunk_size)
                kls.append(val_loss.detach().cpu().reshape(1))
        vec = torch.cat(kls, dim=0).to(torch.float32)
        return {
            "mean": float(vec.mean().item()),
            "med": float(vec.median().item()),
            "p99": float(torch.quantile(vec, 0.99).item()) if vec.numel() > 1 else float(vec.max().item()),
        }

    try:
        result = run_polish_job(
            out_dir,
            bits=bits,
            mode=mode,
            svh_params=trainable,
            step_loss_fn=_step_loss,
            eval_kld_fn=_eval_kld,
            shard_map=shard_map,
            steps=steps,
            damp=damp,
            tr_radius=tr_radius,
            max_p99_regress=max_p99_regress,
            force=force,
        )
    finally:
        q_model.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


class _ScaledFrozenLinear(torch.nn.Module):
    """Exact bit-for-bit EXL3 linear surrogate: frozen Hadamard trellis Q_had [out, in] + trainable FP16 suh [in] & svh [out].

    Uses relative multiplicative parameterization (`base * (1 + delta)`) so every channel receives
    scale-invariant updates regardless of whether `svh` is 0.005 or 2.0.
    """

    def __init__(
        self,
        w_unit_oi: torch.Tensor,
        svh_init: torch.Tensor,
        suh_init: torch.Tensor | None = None,
        bias_init: torch.Tensor | None = None,
        *,
        train_suh: bool = True,
        train_bias: bool = True,
    ) -> None:
        super().__init__()
        self.register_buffer("w_unit", w_unit_oi.detach().to(torch.float16), persistent=False)
        self.register_buffer("svh_base", svh_init.detach().to(torch.float32).clone(), persistent=False)
        self.svh_delta = torch.nn.Parameter(torch.zeros_like(self.svh_base))
        if suh_init is not None:
            self.register_buffer("suh_base", suh_init.detach().to(torch.float32).clone(), persistent=False)
            if train_suh:
                self.suh_delta: torch.nn.Parameter | None = torch.nn.Parameter(torch.zeros_like(self.suh_base))
            else:
                self.suh_delta = None
        else:
            self.suh_base = None
            self.suh_delta = None
        if bias_init is not None:
            if train_bias:
                self.bias: torch.nn.Parameter | torch.Tensor | None = torch.nn.Parameter(
                    bias_init.detach().to(torch.float32).clone()
                )
            else:
                self.register_buffer("bias", bias_init.detach().to(torch.float16), persistent=False)
        else:
            self.bias = None

    def effective_svh(self) -> torch.Tensor:
        return self.svh_base * (1.0 + self.svh_delta)

    def effective_suh(self) -> torch.Tensor | None:
        if self.suh_base is None:
            return None
        if self.suh_delta is None:
            return self.suh_base
        return self.suh_base * (1.0 + self.suh_delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        xin = x.to(self.w_unit.dtype)
        su_eff = self.effective_suh()
        if su_eff is not None:
            su = ste_fp16(su_eff).to(xin.dtype) if self.suh_delta is not None else su_eff.to(xin.dtype)
            xin = xin * su
        y = F.linear(xin, self.w_unit)
        s = ste_fp16(self.effective_svh()).to(y.dtype)
        y = y * s
        if self.bias is not None:
            b = ste_fp16(self.bias).to(y.dtype) if isinstance(self.bias, torch.nn.Parameter) else self.bias.to(y.dtype)
            y = y + b
        return y.to(x.dtype)


def _extract_logit_scaling(config: Any) -> tuple[float, float]:
    """Read (output_multiplier, final_logit_softcapping) from HF config or nested text_config."""
    if config is None:
        return 1.0, 0.0
    sub = getattr(config, "text_config", None)

    def _get(attr: str, default: float) -> float:
        val = getattr(config, attr, None)
        if val is None and sub is not None:
            val = getattr(sub, attr, None)
        return float(default if val is None else val)

    return _get("output_multiplier", 1.0), _get("final_logit_softcapping", 0.0)


def snap_fp16_with_grad(
    param: torch.Tensor,
    grad: torch.Tensor | None,
    *,
    midpoint_band: float = 0.5,
) -> torch.Tensor:
    """Round FP32 scale tensor to FP16, flipping near-midpoint entries in the descent direction."""
    x = param.detach().to(torch.float32)
    y0_16 = x.to(torch.float16)
    if grad is None or midpoint_band <= 0.0:
        return y0_16
    g = grad.detach().to(device=x.device, dtype=torch.float32)
    y0 = y0_16.to(torch.float32)
    inf_neg = torch.full_like(y0_16, float("-inf"))
    inf_pos = torch.full_like(y0_16, float("inf"))
    target_16 = torch.where(g > 0.0, inf_neg, inf_pos)
    y_alt_16 = torch.nextafter(y0_16, target_16)
    y_alt = y_alt_16.to(torch.float32)
    mid = 0.5 * (y0 + y_alt)
    ulp = (y_alt - y0).abs()
    valid = torch.isfinite(x) & torch.isfinite(g) & (g != 0.0) & torch.isfinite(y_alt) & (ulp > 0.0)
    near_mid = valid & ((x - mid).abs() <= (0.5 * float(midpoint_band) * ulp))
    return torch.where(near_mid, y_alt_16, y0_16)


@torch.no_grad()
def _chunked_kl_per_token(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    chunk_size: int = 4096,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked forward KL per token [n_tok] in float32 with optional softcap."""
    hs = h_student.detach().reshape(-1, h_student.shape[-1]).to(torch.float32)
    ht = h_teacher.detach().reshape(-1, h_teacher.shape[-1]).to(torch.float32)
    w = lm_head_weight.detach().to(device=hs.device)
    d_model = hs.shape[-1]
    transposed = w.shape[1] != d_model
    n_tok = hs.shape[0]
    vocab = w.shape[1] if transposed else w.shape[0]
    csize = max(1, int(chunk_size))
    out_mult = float(output_multiplier)
    softcap = float(final_logit_softcapping)

    def _logits(h_mat: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
        z = (h_mat @ wc.T) * out_mult
        if softcap > 0.0:
            z = softcap * torch.tanh(z / softcap)
        return z

    lse_s = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    lse_t = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)
        lse_s = torch.logaddexp(lse_s, torch.logsumexp(_logits(hs, wc), dim=-1))
        lse_t = torch.logaddexp(lse_t, torch.logsumexp(_logits(ht, wc), dim=-1))

    kl = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)
        log_q = _logits(hs, wc) - lse_s.unsqueeze(-1)
        log_p = _logits(ht, wc) - lse_t.unsqueeze(-1)
        p = torch.exp(log_p)
        kl = kl + (p * (log_p - log_q)).sum(dim=-1)
    return kl.clamp(min=0.0)


def _reconstruct_exl3_unit_weight(
    trellis: torch.Tensor,
    suh: torch.Tensor | None,
    *,
    k_bits: float,
    mcg: bool = False,
    mul1: bool = True,
    slice_cols: int = 2048,
) -> torch.Tensor:
    """Reconstruct exact [out, in] FP16 weight matrix with svh=1 (and suh=1 when suh is None) via reconstruct_had_slice."""
    k_dim = int(trellis.shape[0]) * 16
    n_dim = int(trellis.shape[1]) * 16
    dev = trellis.device
    suh_f16 = (
        torch.ones((k_dim,), dtype=torch.float16, device=dev)
        if suh is None
        else suh.detach().contiguous().half().to(dev)
    )
    w_kn = torch.empty((k_dim, n_dim), dtype=torch.float16, device=dev)
    for n_off in range(0, n_dim, slice_cols):
        n_sl = min(slice_cols, n_dim - n_off)
        ones = torch.ones((n_sl,), dtype=torch.float16, device=dev)
        unpacked = torch.empty((k_dim, n_sl), dtype=torch.float16, device=dev)
        exllamav3_ext.reconstruct_had_slice(
            unpacked,
            trellis,
            suh_f16,
            ones,
            float(k_bits),
            bool(mcg),
            bool(mul1),
            int(n_off),
        )
        w_kn[:, n_off : n_off + n_sl] = unpacked
    return w_kn.T.contiguous()


def run_exl3_torch_polish(
    out_dir: Any,
    ref_dir: Any,
    *,
    bits: float,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    mode: str = "fast",
    polish_suh: bool = True,
    polish_norms: bool = True,
    polish_bias: bool = True,
    steps: int = 64,
    lr: float = 1e-3,
    warmup_steps: int = 8,
    grad_accum: int = 8,
    anchor_wd: float = 5e-4,
    eval_every: int = 8,
    alpha: float = 0.1,
    chunk_size: int = 8192,
    micro_batch_size: int = 1,
    max_p99_regress: float = 0.03,
    shuffle_seed: int = 42,
    force: bool = False,
    bitrate_lr_scale: bool = True,
    huber_delta: float = -1.0,
    conf_gamma: float = 0.5,
    damp_eps: float = 1e-4,
    ulp_snap: bool = True,
    ulp_snap_use_ema: bool = True,
    output_multiplier: float | None = None,
    final_logit_softcapping: float | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Differentiable PyTorch-autograd skewed-FKL scale polish for stock EXL3 checkpoints.

    Reconstructs exact frozen Hadamard trellis weights via stock exllamav3_ext.reconstruct_had_slice,
    jointly optimizes relative FP16 suh + svh (+ optional RMSNorm weights & biases) with STE FP16 rounding
    against exact softcap-aware log-Huber confidence-weighted ChunkedSkewedFKL to BF16 teacher hidden states,
    and patches safetensors in-place only if held-out per-token Mean/Med/p99 KLD improves.
    """
    if mode == "off" or not should_run_polish(bits, force=force):
        return {
            "applied": False,
            "accepted": False,
            "reason": f"skipped: polish disabled for bpw={bits:.2f}",
        }
    if not train_batches or not val_batches:
        return {"applied": False, "accepted": False, "reason": "skipped: empty batches"}

    import gc
    from pathlib import Path

    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    from .contract import patch_tensors_in_place_batched

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    load_dt = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    root = Path(out_dir)
    shard_map = load_shard_map(root)

    # Pass 1: Load teacher in BF16 (when supported), cache pre-lm_head hidden states, and grab lm_head weight.
    try:
        teacher = AutoModelForCausalLM.from_pretrained(
            str(ref_dir),
            torch_dtype=load_dt,
            device_map={"": dev},
            trust_remote_code=True,
        )
    except ValueError:
        import transformers as _tf  # type: ignore[import-not-found]

        teacher = None
        last_exc: Exception | None = None
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
            cls_obj = getattr(_tf, cls_name, None)
            if cls_obj is None:
                continue
            try:
                teacher = cls_obj.from_pretrained(
                    str(ref_dir),
                    torch_dtype=load_dt,
                    device_map={"": dev},
                    trust_remote_code=True,
                )
                break
            except ValueError as exc:
                last_exc = exc
        if teacher is None:
            raise (last_exc or ValueError(f"Could not load teacher model from {ref_dir}")) from last_exc
    teacher.eval()
    cfg_out_mult, cfg_softcap = _extract_logit_scaling(getattr(teacher, "config", None))
    eff_out_mult = cfg_out_mult if output_multiplier is None else float(output_multiplier)
    eff_softcap = cfg_softcap if final_logit_softcapping is None else float(final_logit_softcapping)
    lm_head_w = teacher.get_output_embeddings().weight.detach().to(device=dev, dtype=load_dt)

    def _get_pre_head(mdl: Any, batch: torch.Tensor) -> torch.Tensor:
        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
        base = getattr(mdl, "model", getattr(mdl, "transformer", None))
        if base is not None:
            base = getattr(base, "language_model", base)
            out = base(input_ids=ids, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        out = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
        return out.hidden_states[-1]

    with torch.no_grad():
        teacher_train = [_get_pre_head(teacher, b).detach().to(torch.float16).cpu() for b in train_batches]
        teacher_val = [_get_pre_head(teacher, b).detach().to(torch.float16).cpu() for b in val_batches]

    # Pass 2: Replace every quantized decoder nn.Linear in-place with _ScaledFrozenLinear loaded from EXL3 shards!
    shard_tensors: dict[str, dict[str, torch.Tensor]] = {}

    def _load_key(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_tensors:
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                shard_tensors[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        return shard_tensors[rel].get(key)

    for p in teacher.parameters():
        p.requires_grad_(False)

    # Each entry: (checkpoint_key, trainable_param, export_fn, orig_dtype, is_relative_delta, k_bits, base_tensor_or_none)
    trainable: list[tuple[str, torch.nn.Parameter, Any, torch.dtype, bool, float, torch.Tensor | None]] = []
    mod_items = list(teacher.named_modules())
    for name, mod in mod_items:
        if not name or "lm_head" in name or "embed_tokens" in name:
            continue
        if isinstance(mod, torch.nn.Linear):
            trellis = _load_key(f"{name}.trellis")
            suh = _load_key(f"{name}.suh")
            svh = _load_key(f"{name}.svh")
            if trellis is not None and suh is not None and svh is not None:
                k_bits = float(trellis.shape[2]) / 16.0
                mcg = _load_key(f"{name}.mcg") is not None
                mul1 = (_load_key(f"{name}.mul1") is not None) or (not mcg)
                w_unit = _reconstruct_exl3_unit_weight(
                    trellis.to(dev),
                    None if polish_suh else suh.to(dev),
                    k_bits=k_bits,
                    mcg=mcg,
                    mul1=mul1,
                )
                bias_t = _load_key(f"{name}.bias")
                if bias_t is None and mod.bias is not None:
                    bias_t = mod.bias.detach().cpu()
                wrapped = _ScaledFrozenLinear(
                    w_unit,
                    svh.to(dev),
                    suh.to(dev) if polish_suh else None,
                    bias_t.to(dev) if bias_t is not None else None,
                    train_suh=polish_suh,
                    train_bias=polish_bias and (f"{name}.bias" in shard_map),
                ).to(dev)
                parent_name, _, child_name = name.rpartition(".")
                parent = teacher.get_submodule(parent_name) if parent_name else teacher
                setattr(parent, child_name, wrapped)
                if polish_suh and wrapped.suh_delta is not None:
                    trainable.append(
                        (f"{name}.suh", wrapped.suh_delta, wrapped.effective_suh, suh.dtype, True, k_bits, wrapped.suh_base)
                    )
                trainable.append(
                    (f"{name}.svh", wrapped.svh_delta, wrapped.effective_svh, svh.dtype, True, k_bits, wrapped.svh_base)
                )
                if polish_bias and isinstance(wrapped.bias, torch.nn.Parameter):
                    dt_b = bias_t.dtype if bias_t is not None else torch.float16
                    trainable.append((f"{name}.bias", wrapped.bias, lambda w=wrapped: w.bias, dt_b, False, k_bits, None))
        elif polish_norms and "norm" in name.lower() and hasattr(mod, "weight"):
            w = getattr(mod, "weight", None)
            w_key = f"{name}.weight"
            w_disk = _load_key(w_key)
            if isinstance(w, torch.Tensor) and w.ndim == 1 and w_disk is not None:
                w.data = w_disk.detach().to(device=dev, dtype=torch.float32).clone()
                w.requires_grad_(True)
                trainable.append((w_key, w, lambda p=w: p, w_disk.dtype, False, float(bits), None))

    shard_tensors.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not trainable:
        del teacher, lm_head_w
        gc.collect()
        return {"applied": False, "accepted": False, "reason": "skipped: no EXL3 svh tensors matched"}

    if hasattr(teacher, "gradient_checkpointing_enable"):
        teacher.gradient_checkpointing_enable()
        if hasattr(teacher, "enable_input_require_grads"):
            teacher.enable_input_require_grads()

    originals = {k: p.detach().clone() for k, p, *_ in trainable}

    def _eval_val_kld() -> dict[str, float]:
        kls: list[torch.Tensor] = []
        with torch.no_grad():
            for idx, batch in enumerate(val_batches):
                h_s = _get_pre_head(teacher, batch)
                h_t = teacher_val[idx].to(dev)
                tok_kl = _chunked_kl_per_token(
                    h_s,
                    h_t,
                    lm_head_w,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                )
                kls.append(tok_kl.cpu())
        vec = torch.cat(kls, dim=0).to(torch.float32)
        return {
            "mean": float(vec.mean().item()),
            "med": float(vec.median().item()),
            "p99": float(torch.quantile(vec, 0.99).item()) if vec.numel() > 1 else float(vec.max().item()),
        }

    before_kld = _eval_val_kld()
    best_kld = dict(before_kld)
    best_state = {k: p.detach().clone() for k, p, *_ in trainable}

    eff_huber_delta = (
        2.5 * max(float(before_kld["med"]), 1e-4)
        if float(huber_delta) < 0.0
        else float(huber_delta)
    )
    eff_conf_gamma = max(0.0, float(conf_gamma))

    # Build bitrate-scaled AdamW param groups so high-bit tensors never thrash >1 FP16 ULP.
    grouped_params: dict[float, list[torch.nn.Parameter]] = {}
    for _, p, _, _, is_rel, k_b, _ in trainable:
        if is_rel:
            if bitrate_lr_scale:
                mult = min(2.0, max(0.15, 2.0 ** (-(float(k_b) - 2.5))))
                lr_grp = round(float(lr) * mult, 10)
            else:
                lr_grp = float(lr)
        else:
            lr_grp = float(lr) * 0.3
        grouped_params.setdefault(lr_grp, []).append(p)
    param_groups = [{"params": ps, "lr": g_lr} for g_lr, ps in sorted(grouped_params.items())]
    opt = torch.optim.AdamW(param_groups, eps=max(1e-8, float(damp_eps)), weight_decay=0.0)
    total_steps = max(1, int(steps))
    wu = max(0, min(int(warmup_steps), total_steps - 1))

    def _lr_lambda(s: int) -> float:
        if wu > 0 and s < wu:
            return float(s + 1) / float(wu)
        prog = float(s - wu) / float(max(1, total_steps - wu))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    accum = max(1, int(grad_accum))
    mbs = max(1, int(micro_batch_size))
    n_train = len(train_batches)
    g_shuf = torch.Generator(device="cpu")
    g_shuf.manual_seed(int(shuffle_seed))
    train_order = torch.randperm(n_train, generator=g_shuf).tolist()
    losses: list[float] = []
    val_history: list[dict[str, Any]] = [{"step": 0, **before_kld}]
    batch_cursor = 0
    ema_start_step = max(0, total_steps - 8)
    ema_decay = 0.8
    ema_grads: dict[str, torch.Tensor] = {}

    def _next_micro_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal batch_cursor
        if mbs == 1:
            idx = train_order[batch_cursor % n_train]
            batch_cursor += 1
            return train_batches[idx], teacher_train[idx].to(dev)
        picked_x: list[torch.Tensor] = []
        picked_t: list[torch.Tensor] = []
        target_len: int | None = None
        for _ in range(mbs):
            idx = train_order[batch_cursor % n_train]
            bx = train_batches[idx]
            bx2 = bx if bx.ndim == 2 else bx.unsqueeze(0)
            if target_len is None:
                target_len = int(bx2.shape[-1])
            elif int(bx2.shape[-1]) != target_len:
                break
            batch_cursor += 1
            picked_x.append(bx2)
            picked_t.append(teacher_train[idx])
        return torch.cat(picked_x, dim=0), torch.cat(picked_t, dim=0).to(dev)

    for step in range(total_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            bx, h_t = _next_micro_batch()
            h_s = _get_pre_head(teacher, bx)
            kl_loss = chunked_skewed_fkl(
                h_s,
                h_t,
                lm_head_w,
                alpha=alpha,
                chunk_size=chunk_size,
                output_multiplier=eff_out_mult,
                final_logit_softcapping=eff_softcap,
                huber_delta=eff_huber_delta,
                conf_gamma=eff_conf_gamma,
            )
            (kl_loss / float(accum)).backward()
            step_loss += float(kl_loss.detach().item()) / float(accum)

        if anchor_wd > 0.0:
            with torch.no_grad():
                g_list: list[torch.Tensor] = []
                p_list: list[torch.Tensor] = []
                o_list: list[torch.Tensor] = []
                for key, p, *_ in trainable:
                    if p.grad is not None:
                        g_list.append(p.grad)
                        p_list.append(p.detach())
                        o_list.append(originals[key])
                if g_list:
                    try:
                        diffs = torch._foreach_sub(p_list, o_list)
                        torch._foreach_add_(g_list, diffs, alpha=float(anchor_wd))
                    except RuntimeError:
                        for g_t, p_t, o_t in zip(g_list, p_list, o_list, strict=True):
                            g_t.add_(p_t - o_t, alpha=float(anchor_wd))

        if ulp_snap and ulp_snap_use_ema and step >= ema_start_step:
            with torch.no_grad():
                for key, p, _, dt, is_rel, _, _ in trainable:
                    if is_rel and dt == torch.float16 and p.grad is not None:
                        g_cur = p.grad.detach().float().cpu()
                        if key in ema_grads:
                            ema_grads[key].mul_(ema_decay).add_(g_cur, alpha=1.0 - ema_decay)
                        else:
                            ema_grads[key] = g_cur.clone()

        torch.nn.utils.clip_grad_norm_([p for _, p, *_ in trainable], max_norm=1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)

        if ((step + 1) % max(1, int(eval_every)) == 0) or (step + 1 == total_steps):
            cand_kld = _eval_val_kld()
            ok_cand, _cand_reason = evaluate_polish_rollback(best_kld, cand_kld, max_p99_regress=max_p99_regress)
            val_history.append({"step": step + 1, "train_loss": step_loss, **cand_kld, "ok": ok_cand})
            if ok_cand and cand_kld["mean"] < best_kld["mean"]:
                best_kld = dict(cand_kld)
                best_state = {k: p.detach().clone() for k, p, *_ in trainable}

    # Restore best held-out snapshot.
    with torch.no_grad():
        for key, p, *_ in trainable:
            p.copy_(best_state[key])

    after_kld = best_kld
    accepted, reason = evaluate_polish_rollback(before_kld, after_kld, max_p99_regress=max_p99_regress)
    if after_kld["mean"] >= before_kld["mean"]:
        accepted = False
        reason = f"rejected: no held-out mean improvement ({before_kld['mean']:.5g} -> {after_kld['mean']:.5g})"

    # Optional gradient-guided FP16 ULP snapping (zero val leakage).
    # Reuses EMA training gradients when ulp_snap_use_ema=True to skip extra fwd+bwd passes.
    ulp_snap_kept = False
    snapped_export: dict[str, torch.Tensor] = {}
    if accepted and ulp_snap:
        snap_grads: dict[str, torch.Tensor] = {}
        if ulp_snap_use_ema and ema_grads:
            snap_grads = ema_grads
        else:
            opt.zero_grad(set_to_none=True)
            n_snap = min(4, n_train)
            for s_i in range(n_snap):
                idx = train_order[s_i]
                h_s = _get_pre_head(teacher, train_batches[idx])
                h_t = teacher_train[idx].to(dev)
                kl_s = chunked_skewed_fkl(
                    h_s,
                    h_t,
                    lm_head_w,
                    alpha=alpha,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                    huber_delta=eff_huber_delta,
                    conf_gamma=eff_conf_gamma,
                )
                (kl_s / float(n_snap)).backward()
            snap_grads = {
                key: p.grad.detach().float()
                for key, p, _, dt, is_rel, _, _ in trainable
                if is_rel and dt == torch.float16 and p.grad is not None
            }

        with torch.no_grad():
            for key, p, export_fn, dt, is_rel, _, base_t in trainable:
                g_snap = snap_grads.get(key)
                if is_rel and dt == torch.float16 and g_snap is not None and base_t is not None:
                    g_snap_dev = g_snap.to(device=base_t.device, dtype=torch.float32)
                    eff = export_fn().detach().float()
                    g_eff = g_snap_dev * torch.where(base_t.detach().float() >= 0.0, 1.0, -1.0)
                    cand16 = snap_fp16_with_grad(eff, g_eff, midpoint_band=0.5)
                    snapped_export[key] = cand16
                    # Write snapped delta into p temporarily to evaluate exact held-out KLD.
                    safe_base = torch.where(base_t.abs() > 1e-12, base_t, torch.ones_like(base_t))
                    p.copy_(torch.where(base_t.abs() > 1e-12, cand16.float() / safe_base - 1.0, p))
            snap_kld = _eval_val_kld()
            ok_snap, _ = evaluate_polish_rollback(after_kld, snap_kld, max_p99_regress=max_p99_regress)
            if ok_snap and snap_kld["mean"] < after_kld["mean"]:
                after_kld = snap_kld
                ulp_snap_kept = True
            else:
                snapped_export.clear()
                for key, p, *_ in trainable:
                    p.copy_(best_state[key])

    patched_keys: list[str] = []
    if accepted:
        with torch.no_grad():
            by_shard: dict[str, dict[str, torch.Tensor]] = {}
            for key, _, export_fn, dt, *_ in trainable:
                rel = shard_map.get(key)
                if rel is not None:
                    if key in snapped_export:
                        val_t = snapped_export[key].to(dt).cpu()
                    else:
                        val_t = export_fn().detach().to(dt).cpu()
                    by_shard.setdefault(rel, {})[key] = val_t
                    patched_keys.append(key)
            header_cache: dict[Any, Any] = {}
            for rel, updates in by_shard.items():
                patch_tensors_in_place_batched(root / rel, updates, header_cache=header_cache)
    else:
        with torch.no_grad():
            for key, p, *_ in trainable:
                p.copy_(originals[key])

    teacher = None
    lm_head_w = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "applied": True,
        "accepted": accepted,
        "reason": reason,
        "num_params": len(trainable),
        "steps": len(losses),
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "before_kld": before_kld,
        "after_kld": after_kld,
        "val_history": val_history,
        "patched_keys": len(patched_keys),
        "ulp_snap_kept": ulp_snap_kept,
        "output_multiplier": eff_out_mult,
        "final_logit_softcapping": eff_softcap,
        "huber_delta": eff_huber_delta,
        "conf_gamma": eff_conf_gamma,
    }


def _select_ulp_fp16_quadratic(
    opt_val: torch.Tensor,
    quad_a: torch.Tensor,
    lin_b: torch.Tensor,
) -> torch.Tensor:
    """Select exact FP16 value in {prev_ulp, nearest, next_ulp} minimizing a*s^2 - 2*b*s."""
    s0 = opt_val.to(torch.float16)
    s_lo = torch.nextafter(s0, torch.full_like(s0, float("-inf")))
    s_hi = torch.nextafter(s0, torch.full_like(s0, float("inf")))
    calc_dt = opt_val.dtype
    a = quad_a.to(calc_dt)
    b = lin_b.to(calc_dt)
    inf_val = torch.full_like(a, float("inf"))

    def _loss(s16: torch.Tensor) -> torch.Tensor:
        sf = s16.to(calc_dt)
        ok = torch.isfinite(sf)
        safe = torch.where(ok, sf, torch.zeros_like(sf))
        return torch.where(ok, a * safe * safe - 2.0 * b * safe, inf_val)

    l_lo = _loss(s_lo)
    l_0 = _loss(s0)
    l_hi = _loss(s_hi)
    best = torch.where(l_lo < l_0, s_lo, s0)
    best_l = torch.minimum(l_lo, l_0)
    return torch.where(l_hi < best_l, s_hi, best)


def solve_diagonal_ridge_fp16(
    y_quant: torch.Tensor,
    y_ref: torch.Tensor,
    base_scale: torch.Tensor | None = None,
    *,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 0.0,
    eval_y_quant: torch.Tensor | None = None,
    eval_y_ref: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Closed-form per-channel diagonal ridge scale polish with FP16 ULP choice and rollback gate.

    Solves min ||y_ref - y_quant * m||^2 + lambda * ||m - 1||^2 in FP64 (with scale-invariant
    lambda scaled by mean channel energy). When base_scale is FP16, picks exact optimal FP16 ULP
    per channel. Accepts strictly only when evaluation MSE improves (by min_rel_gain when > 0).
    """
    yq_2d = y_quant.detach().reshape(-1, y_quant.shape[-1])
    yr_2d = y_ref.detach().to(device=yq_2d.device).reshape(-1, y_ref.shape[-1])
    if yq_2d.shape != yr_2d.shape:
        raise ValueError(f"y_quant shape {tuple(yq_2d.shape)} must match y_ref shape {tuple(yr_2d.shape)}")
    n_rows, dim = yq_2d.shape
    dev = yq_2d.device
    chunk_rows = 4096

    energy = torch.zeros((dim,), dtype=torch.float64, device=dev)
    cross = torch.zeros((dim,), dtype=torch.float64, device=dev)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        yq_c = yq_2d[r0:r1].to(torch.float64)
        yr_c = yr_2d[r0:r1].to(torch.float64)
        energy.add_(yq_c.square().sum(dim=0))
        cross.add_((yq_c * yr_c).sum(dim=0))

    mean_e = float(energy.mean().item())
    lam = max(0.0, float(ridge_lambda)) * max(mean_e, 1e-12)
    step = max(0.0, float(max_rel_step))

    m_raw = torch.where(
        energy > 1e-24,
        (cross + lam) / (energy + lam).clamp(min=1e-24),
        torch.ones_like(energy),
    )
    m_clamped = torch.clamp(m_raw, min=1.0 - step, max=1.0 + step)

    if base_scale is None:
        orig_out = torch.ones((dim,), dtype=y_quant.dtype, device=y_quant.device)
        cand_out = m_clamped.to(dtype=y_quant.dtype, device=y_quant.device)
        mult = cand_out.to(device=dev, dtype=torch.float64)
    else:
        b_orig = base_scale.detach()
        b64 = b_orig.to(device=dev, dtype=torch.float64).reshape(dim)
        zero_mask = b64.abs() <= 1e-30
        s_cont = torch.where(zero_mask, torch.zeros_like(b64), b64 * m_clamped)
        if b_orig.dtype == torch.float16:
            safe_b = torch.where(zero_mask, torch.ones_like(b64), b64)
            # In terms of s = b * m with ridge penalty lam * (m - 1)^2:
            # quad_a = (energy + lam) / b^2, lin_b = (cross + lam) / b.
            quad_a = torch.where(
                zero_mask, torch.zeros_like(energy), (energy + lam) / (safe_b * safe_b)
            )
            lin_b = torch.where(zero_mask, torch.zeros_like(cross), (cross + lam) / safe_b)
            s_ulp = _select_ulp_fp16_quadratic(s_cont, quad_a, lin_b)
            s_ulp = torch.where(zero_mask.to(s_ulp.device), torch.zeros_like(s_ulp), s_ulp)
            cand_out = s_ulp.to(device=b_orig.device).reshape(b_orig.shape)
        else:
            cand_out = s_cont.to(device=b_orig.device, dtype=b_orig.dtype).reshape(b_orig.shape)
        orig_out = b_orig
        safe_b = torch.where(zero_mask, torch.ones_like(b64), b64)
        mult = torch.where(
            zero_mask,
            torch.ones_like(b64),
            cand_out.to(device=dev, dtype=torch.float64).reshape(dim) / safe_b,
        )

    if eval_y_quant is not None and eval_y_ref is not None:
        ev_q_2d = eval_y_quant.detach().to(device=dev).reshape(-1, dim)
        ev_r_2d = eval_y_ref.detach().to(device=dev).reshape(-1, dim)
    else:
        ev_q_2d = yq_2d
        ev_r_2d = yr_2d

    ev_rows = ev_q_2d.shape[0]
    ev_denom = float(max(1, ev_rows * dim))
    before_sse = torch.zeros((), dtype=torch.float64, device=dev)
    after_sse = torch.zeros((), dtype=torch.float64, device=dev)
    mult_row = mult.unsqueeze(0)
    for r0 in range(0, ev_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, ev_rows)
        eq_c = ev_q_2d[r0:r1].to(torch.float64)
        er_c = ev_r_2d[r0:r1].to(torch.float64)
        before_sse.add_((eq_c - er_c).square().sum())
        after_sse.add_((eq_c * mult_row - er_c).square().sum())

    before_mse = float(before_sse.item() / ev_denom)
    after_mse = float(after_sse.item() / ev_denom)
    gain_margin = max(0.0, float(min_rel_gain))
    if gain_margin > 0.0:
        accepted = before_mse > 0.0 and after_mse < before_mse * (1.0 - gain_margin)
    else:
        accepted = after_mse < before_mse

    meta = {
        "accepted": 1.0 if accepted else 0.0,
        "before_mse": before_mse,
        "after_mse": after_mse if accepted else before_mse,
        "candidate_mse": after_mse,
        "mean_mult": float(mult.mean().item()),
    }
    return (cand_out if accepted else orig_out), meta


def run_closed_form_block_ridge_polish(
    blocks: Iterable[dict[str, Any]],
    *,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
) -> dict[str, Any]:
    """Stream blocks through closed-form diagonal ridge polish with zero autograd."""
    accepted_blocks = 0
    rejected_blocks = 0
    before_list: list[float] = []
    after_list: list[float] = []
    per_block: list[dict[str, Any]] = []

    for idx, blk in enumerate(blocks):
        name = str(blk.get("name", f"block_{idx}"))
        new_scale, meta = solve_diagonal_ridge_fp16(
            blk["y_quant_train"],
            blk["y_ref_train"],
            blk.get("base_scale"),
            ridge_lambda=ridge_lambda,
            max_rel_step=max_rel_step,
            eval_y_quant=blk.get("y_quant_val"),
            eval_y_ref=blk.get("y_ref_val"),
        )
        ok = bool(meta["accepted"] > 0.5)
        if ok:
            accepted_blocks += 1
            apply_fn = blk.get("apply_fn")
            if callable(apply_fn):
                apply_fn(new_scale)
        else:
            rejected_blocks += 1
        before_list.append(meta["before_mse"])
        after_list.append(meta["after_mse"])
        per_block.append({"name": name, "accepted": ok, **meta})

    total = accepted_blocks + rejected_blocks
    mean_before = sum(before_list) / float(total) if total else 0.0
    mean_after = sum(after_list) / float(total) if total else 0.0
    return {
        "accepted_blocks": accepted_blocks,
        "rejected_blocks": rejected_blocks,
        "total_blocks": total,
        "mean_mse_before": mean_before,
        "mean_mse_after": mean_after,
        "per_block": per_block,
    }


def run_exl3_block_ridge_polish(
    out_dir: Path | str,
    ref_dir: Path | str,
    *,
    batches: Sequence[torch.Tensor],
    num_train: int | None = None,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-4,
    target_suffixes: tuple[str, ...] = (".o_proj", ".out_proj", ".down_proj", ".w2"),
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Module-streamed closed-form block ridge polish (< 4 GB VRAM) patching svh in-place."""
    import gc

    from exllamav3 import Config, Model  # type: ignore[import-not-found]
    from exllamav3.modules import Linear  # type: ignore[import-not-found]

    out_path = Path(out_dir)
    ref_path = Path(ref_dir)
    seqs = [b.detach().to(dtype=torch.long, device="cpu") for b in batches]
    if len(seqs) < 2:
        return {
            "applied": False,
            "accepted": False,
            "accepted_blocks": 0,
            "rejected_blocks": 0,
            "total_blocks": 0,
            "patched_shards": [],
            "reason": "need at least 2 calibration batches for train/val ridge split",
        }
    n_train = (
        max(1, min(int(num_train), len(seqs) - 1))
        if num_train is not None
        else max(1, min(len(seqs) - 1, int(round(len(seqs) * 0.75))))
    )
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    def _clear(*, force: bool = False) -> None:
        if not force:
            if dev.type != "cuda" or not torch.cuda.is_available():
                return
            free_b, total_b = torch.cuda.mem_get_info(dev)
            if total_b > 0 and free_b * 4 >= total_b:
                return
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _keep_cap_on_gpu() -> bool:
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        free_b, _total_b = torch.cuda.mem_get_info(dev)
        return free_b >= 4 * 1024**3

    def _find_targets(module: Any) -> dict[str, Any]:
        targets: dict[str, Any] = {}
        stack = [module]
        while stack:
            m = stack.pop()
            if isinstance(m, Linear):
                key = str(getattr(m, "key", ""))
                if ".experts." in key and key.endswith((".w2", ".down_proj")):
                    continue
                if any(key.endswith(sfx) for sfx in target_suffixes):
                    targets[key] = m
            stack.extend(getattr(m, "modules", []))
        return targets

    def _run_rows(
        module: Any,
        states: list[Any],
        params_rows: list[dict[str, Any]],
        instance: Any,
        capture_keys: set[str] | None,
        *,
        cap_on_gpu: bool = False,
    ) -> tuple[list[Any], dict[str, list[torch.Tensor]]]:
        captured: dict[str, list[torch.Tensor]] = (
            {k: [] for k in capture_keys} if capture_keys else {}
        )
        orig_fwds: list[tuple[Any, Any]] = []
        if capture_keys:
            tmap = _find_targets(module)
            for key in capture_keys:
                lin = tmap.get(key)
                if lin is None:
                    continue
                orig_fwd = lin.forward
                orig_fwds.append((lin, orig_fwd))

                def _make_wrap(fn: Any, k_name: str, keep_gpu: bool) -> Any:
                    def _wrap(
                        x: torch.Tensor,
                        params: dict[str, Any],
                        out_dtype: torch.dtype | None = None,
                    ) -> torch.Tensor:
                        y = fn(x, params, out_dtype) if out_dtype is not None else fn(x, params)
                        cap_dt = (
                            torch.bfloat16
                            if y.dtype in (torch.float32, torch.bfloat16)
                            else torch.float16
                        )
                        y_cap = y.detach().to(cap_dt)
                        if not keep_gpu and y_cap.device.type != "cpu":
                            y_cap = y_cap.cpu()
                        captured[k_name].append(y_cap)
                        return y

                    return _wrap

                lin.forward = _make_wrap(orig_fwd, key, cap_on_gpu)

        next_states: list[Any] = []
        try:
            for r in range(len(states)):
                params = params_rows[r]
                params.setdefault("input_ids", seqs[r])
                params["layer_instance"] = instance
                x = module.prepare_for_device(states[r], params)
                y = module.forward(x, params)
                if torch.is_tensor(y):
                    y = y.detach().cpu() if y.device.type != "cpu" else y.detach().clone()
                next_states.append(y)
                del x
        finally:
            for lin, orig_fwd in orig_fwds:
                lin.forward = orig_fwd
        return next_states, captured

    shard_map = load_shard_map(out_path)
    ref_cfg: Any = None
    q_cfg: Any = None
    ref_model: Any = None
    q_model: Any = None
    ref_states: list[Any] = []
    q_states: list[Any] = []
    accepted_updates: dict[str, torch.Tensor] = {}
    accepted_blocks = 0
    rejected_blocks = 0
    before_list: list[float] = []
    after_list: list[float] = []
    per_tensor: list[dict[str, Any]] = []

    exl3_mod: Any = None
    prev_int8_mode: Any = None
    with suppress(Exception):
        from exllamav3.modules.quant import exl3 as exl3_mod  # type: ignore[import-not-found]

        if hasattr(exl3_mod, "int8_prefill_mode"):
            prev_int8_mode = exl3_mod.int8_prefill_mode
            exl3_mod.int8_prefill_mode = 0

    try:
        ref_cfg = Config.from_directory(str(ref_path))
        ref_model = Model.from_config(ref_cfg)
        q_cfg = Config.from_directory(str(out_path))
        q_model = Model.from_config(q_cfg)

        ref_steps = ref_model.fwd_modules
        q_steps = q_model.fwd_modules
        n_steps = min(len(ref_steps), len(q_steps))

        ref_params: list[dict[str, Any]] = [{} for _ in seqs]
        q_params: list[dict[str, Any]] = [{} for _ in seqs]
        ref_states = [
            ref_model.prepare_inputs(r, p) for r, p in zip(seqs, ref_params, strict=True)
        ]
        q_states = [q_model.prepare_inputs(r, p) for r, p in zip(seqs, q_params, strict=True)]

        with torch.inference_mode():
            for idx in range(n_steps):
                if idx == n_steps - 1:
                    break
                ref_mod, ref_inst, _ = ref_steps[idx]
                q_mod, q_inst, _ = q_steps[idx]

                ref_targets = _find_targets(ref_mod)
                q_targets = _find_targets(q_mod)
                common_keys = sorted(
                    k for k in ref_targets if k in q_targets and f"{k}.svh" in shard_map
                )
                cap_set = set(common_keys) if common_keys else None
                cap_gpu = _keep_cap_on_gpu() if cap_set else False

                ref_cfg.stc.begin_deferred_load()
                ref_mod.load(dev if not ref_mod.caps.get("prefer_cpu") else "cpu")
                ref_cfg.stc.end_deferred_load()
                ref_states, ref_cap = _run_rows(
                    ref_mod, ref_states, ref_params, ref_inst, cap_set, cap_on_gpu=cap_gpu
                )
                ref_mod.unload()
                ref_cfg.stc.close()
                _clear()

                q_cfg.stc.begin_deferred_load()
                q_mod.load(dev if not q_mod.caps.get("prefer_cpu") else "cpu")
                q_cfg.stc.end_deferred_load()
                q_params_before = [dict(p) for p in q_params]
                new_q_states, q_cap = _run_rows(
                    q_mod, q_states, q_params, q_inst, cap_set, cap_on_gpu=cap_gpu
                )

                layer_changed = False
                for key in common_keys:
                    q_lin = q_targets[key]
                    inner = getattr(q_lin, "inner", q_lin)
                    svh = getattr(inner, "svh", None)
                    if (
                        svh is None
                        or len(ref_cap.get(key, [])) < len(seqs)
                        or len(q_cap.get(key, [])) < len(seqs)
                    ):
                        continue
                    yr_tr = torch.cat(
                        [t.reshape(-1, svh.numel()) for t in ref_cap[key][:n_train]], dim=0
                    )
                    yq_tr = torch.cat(
                        [t.reshape(-1, svh.numel()) for t in q_cap[key][:n_train]], dim=0
                    )
                    yr_va = torch.cat(
                        [t.reshape(-1, svh.numel()) for t in ref_cap[key][n_train:]], dim=0
                    )
                    yq_va = torch.cat(
                        [t.reshape(-1, svh.numel()) for t in q_cap[key][n_train:]], dim=0
                    )

                    new_svh, meta = solve_diagonal_ridge_fp16(
                        yq_tr.to(dev),
                        yr_tr.to(dev),
                        base_scale=svh,
                        ridge_lambda=ridge_lambda,
                        max_rel_step=max_rel_step,
                        min_rel_gain=min_rel_gain,
                        eval_y_quant=yq_va.to(dev),
                        eval_y_ref=yr_va.to(dev),
                    )
                    ok = bool(meta["accepted"] > 0.5)
                    if ok:
                        accepted_blocks += 1
                        layer_changed = True
                        svh_16 = new_svh.detach().to(torch.float16).cpu()
                        accepted_updates[f"{key}.svh"] = svh_16
                        svh.copy_(svh_16.to(device=svh.device, dtype=svh.dtype))
                    else:
                        rejected_blocks += 1
                    before_list.append(meta["before_mse"])
                    after_list.append(meta["after_mse"])
                    per_tensor.append({"key": key, "accepted": ok, **meta})

                if layer_changed:
                    q_params = q_params_before
                    new_q_states, _ = _run_rows(q_mod, q_states, q_params, q_inst, None)
                q_states = new_q_states
                ref_cap.clear()
                q_cap.clear()
                q_mod.unload()
                q_cfg.stc.close()
                _clear()
    finally:
        if exl3_mod is not None and prev_int8_mode is not None:
            exl3_mod.int8_prefill_mode = prev_int8_mode
        for mdl in (ref_model, q_model):
            if mdl is not None:
                with suppress(Exception):
                    mdl.unload()
        for cfg_obj in (ref_cfg, q_cfg):
            if cfg_obj is not None and hasattr(cfg_obj, "stc"):
                with suppress(Exception):
                    cfg_obj.stc.close()
        ref_states.clear()
        q_states.clear()
        _clear(force=True)

    by_shard: dict[str, dict[str, torch.Tensor]] = {}
    for tkey, tensor in accepted_updates.items():
        rel = shard_map[tkey]
        by_shard.setdefault(rel, {})[tkey] = tensor

    header_cache: dict[Path, tuple[dict[str, Any], int]] = {}
    for rel, updates in by_shard.items():
        patch_tensors_in_place_batched(out_path / rel, updates, header_cache=header_cache)

    total = accepted_blocks + rejected_blocks
    return {
        "applied": bool(accepted_blocks > 0),
        "accepted": bool(accepted_blocks > 0),
        "accepted_blocks": accepted_blocks,
        "rejected_blocks": rejected_blocks,
        "total_blocks": total,
        "num_seqs": len(seqs),
        "num_train": n_train,
        "num_val": len(seqs) - n_train,
        "mean_mse_before": sum(before_list) / float(total) if total else 0.0,
        "mean_mse_after": sum(after_list) / float(total) if total else 0.0,
        "patched_shards": sorted(by_shard.keys()),
        "reason": "ridge_improved" if accepted_blocks > 0 else "no_improving_blocks",
        "per_tensor": per_tensor,
    }


def _topk_agreement(z_a: torch.Tensor, z_b: torch.Tensor, top_k: int) -> float:
    k = max(1, min(int(top_k), z_a.shape[-1]))
    tk_a = torch.topk(z_a, k=k, dim=-1).indices
    tk_b = torch.topk(z_b, k=k, dim=-1).indices
    matches = (tk_a.unsqueeze(-1) == tk_b.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
    return float((matches / float(k)).mean().item())


def align_moe_router_ridge(
    router_weight: torch.Tensor,
    x_quant_train: torch.Tensor,
    x_ref_train: torch.Tensor,
    *,
    x_quant_val: torch.Tensor | None = None,
    x_ref_val: torch.Tensor | None = None,
    top_k: int = 2,
    ridge_lambda: float = 1e-1,
    max_rel_frob: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Closed-form ridge alignment of an MoE router matrix [E, D] to suppress expert flips.

    Solves (X_q^T X_q + lam * I) dW^T = X_q^T (X_ref W^T - X_q W^T) in FP64, clamps relative
    Frobenius norm of dW, and accepts strictly only when held-out top-k routing agreement does
    not decrease and logit MSE improves.
    """
    if router_weight.ndim != 2:
        raise ValueError(f"router_weight must be 2D [E, D], got {tuple(router_weight.shape)}")
    n_exp, d_in = router_weight.shape
    w64 = router_weight.detach().to(torch.float64)
    dev = w64.device
    xq_2d = x_quant_train.detach().to(device=dev).reshape(-1, d_in)
    xr_2d = x_ref_train.detach().to(device=dev).reshape(-1, d_in)
    if xq_2d.shape != xr_2d.shape:
        raise ValueError(f"x_quant_train {tuple(xq_2d.shape)} must match x_ref_train {tuple(xr_2d.shape)}")

    chunk_rows = 4096
    use_f32_mm = dev.type == "cuda"
    mm_dt = torch.float32 if use_f32_mm else torch.float64
    w_mm_t = w64.to(mm_dt).T
    gram = torch.zeros((d_in, d_in), dtype=torch.float64, device=dev)
    rhs = torch.zeros((d_in, n_exp), dtype=torch.float64, device=dev)
    n_rows = xq_2d.shape[0]
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        xq_c = xq_2d[r0:r1].to(mm_dt)
        xr_c = xr_2d[r0:r1].to(mm_dt)
        res_c = (xr_c - xq_c) @ w_mm_t
        gram.add_((xq_c.T @ xq_c).to(torch.float64))
        rhs.add_((xq_c.T @ res_c).to(torch.float64))

    gram = 0.5 * (gram + gram.T)
    mean_diag = max(float(torch.diagonal(gram).mean().item()), 1e-12)
    damp = max(float(ridge_lambda) * mean_diag, 1e-12)
    gram.diagonal().add_(damp)

    try:
        l_mat, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) == 0:
            dw_t = torch.cholesky_solve(rhs, l_mat)
        else:
            dw_t = torch.linalg.solve(gram, rhs)
    except RuntimeError:
        dw_t = torch.linalg.lstsq(gram, rhs).solution

    dw = dw_t.T
    w_norm = float(torch.linalg.norm(w64).item())
    dw_norm = float(torch.linalg.norm(dw).item())
    cap = max(0.0, float(max_rel_frob)) * w_norm
    if cap > 0.0 and dw_norm > cap:
        dw = dw * (cap / max(dw_norm, 1e-24))
    elif cap == 0.0:
        dw = torch.zeros_like(dw)

    w_cand = (w64 + dw).to(dtype=router_weight.dtype, device=router_weight.device)
    wc64 = w_cand.detach().to(device=dev, dtype=torch.float64)
    wc_mm_t = wc64.to(mm_dt).T

    if x_quant_val is not None and x_ref_val is not None:
        ev_xq_2d = x_quant_val.detach().to(device=dev).reshape(-1, d_in)
        ev_xr_2d = x_ref_val.detach().to(device=dev).reshape(-1, d_in)
    else:
        ev_xq_2d = xq_2d
        ev_xr_2d = xr_2d

    ev_rows = ev_xq_2d.shape[0]
    agree_b_sum = 0.0
    agree_a_sum = 0.0
    mse_b_sse = torch.zeros((), dtype=torch.float64, device=dev)
    mse_a_sse = torch.zeros((), dtype=torch.float64, device=dev)
    for r0 in range(0, ev_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, ev_rows)
        weight_r = float(r1 - r0)
        exq_c = ev_xq_2d[r0:r1].to(mm_dt)
        exr_c = ev_xr_2d[r0:r1].to(mm_dt)
        ez_ref = exr_c @ w_mm_t
        ez_bef = exq_c @ w_mm_t
        ez_aft = exq_c @ wc_mm_t
        agree_b_sum += _topk_agreement(ez_bef, ez_ref, top_k=top_k) * weight_r
        agree_a_sum += _topk_agreement(ez_aft, ez_ref, top_k=top_k) * weight_r
        mse_b_sse.add_((ez_bef.to(torch.float64) - ez_ref.to(torch.float64)).square().sum())
        mse_a_sse.add_((ez_aft.to(torch.float64) - ez_ref.to(torch.float64)).square().sum())

    denom_r = float(max(1, ev_rows))
    denom_e = float(max(1, ev_rows * n_exp))
    agree_before = agree_b_sum / denom_r
    agree_after = agree_a_sum / denom_r
    mse_before = float(mse_b_sse.item() / denom_e)
    mse_after = float(mse_a_sse.item() / denom_e)
    accepted = (agree_after >= agree_before) and (mse_after < mse_before)

    meta = {
        "accepted": 1.0 if accepted else 0.0,
        "topk_agreement_before": agree_before,
        "topk_agreement_after": agree_after if accepted else agree_before,
        "topk_agreement_cand": agree_after,
        "logit_mse_before": mse_before,
        "logit_mse_after": mse_after if accepted else mse_before,
        "logit_mse_cand": mse_after,
        "rel_frob_step": float(torch.linalg.norm(wc64 - w64).item() / max(w_norm, 1e-24)),
        "num_experts": float(n_exp),
    }
    return (w_cand if accepted else router_weight), meta


def recommend_stage5_tuning(
    vram_gib: float | None = None,
    *,
    model_vram_gib: float = 10.5,
) -> dict[str, Any]:
    """Recommend Stage 5 slice_cols, checkpoint_stride, and batching based on GPU VRAM."""
    if vram_gib is None:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_gib = float(props.total_memory) / float(1024**3)
        else:
            total_gib = 24.0
    else:
        total_gib = float(vram_gib)

    stream_layers = bool(float(model_vram_gib) > total_gib - 6.0)
    if total_gib >= 32.0:
        return {
            "vram_gib": total_gib,
            "slice_cols": 4096,
            "checkpoint_stride": 2,
            "micro_batch_size": 2,
            "chunk_size": 8192,
            "stream_layers": stream_layers,
        }
    headroom = total_gib - float(model_vram_gib)
    return {
        "vram_gib": total_gib,
        "slice_cols": 2048,
        "checkpoint_stride": 1,
        "micro_batch_size": 2 if headroom >= 10.0 else 1,
        "chunk_size": 8192,
        "stream_layers": stream_layers,
    }


def _to_cpu_pinned(t: torch.Tensor, pin: bool) -> torch.Tensor:
    out = t.detach().cpu()
    if pin:
        with suppress(RuntimeError):
            out = out.pin_memory()
    return out


class StreamedBlockOffloader:
    """Double-buffered pinned-RAM offloader for frozen tensors inside transformer blocks.

    Keeps trainable parameters and small buffers resident on compute_device while streaming
    large frozen buffers, frozen parameters, and non-module .inner quantized tensors
    (e.g. EXL3 trellis buffers) via an async CUDA transfer stream.
    """

    def __init__(
        self,
        blocks: Sequence[torch.nn.Module],
        compute_device: torch.device | str,
        *,
        min_offload_bytes: int = 65536,
        pin_memory: bool = True,
        inner_tensor_attrs: tuple[str, ...] = ("trellis", "weight", "q_weight"),
    ) -> None:
        self.blocks = list(blocks)
        self.compute_device = torch.device(compute_device)
        self.use_cuda = self.compute_device.type == "cuda" and torch.cuda.is_available()
        self.pin_memory = bool(pin_memory and self.use_cuda)
        self._transfer_stream = (
            torch.cuda.Stream(device=self.compute_device) if self.use_cuda else None
        )
        # Per block: list of (owner, key, kind, cpu_tensor)
        self._slots: list[list[tuple[Any, str, str, torch.Tensor]]] = []
        self._prefetched: dict[int, tuple[list[torch.Tensor], Any]] = {}
        self._resident: set[int] = set()
        self.max_resident_blocks = 0
        self.transfer_count = 0
        self._total_bytes = 0

        threshold = max(0, int(min_offload_bytes))
        seen_slots: set[tuple[int, str, str]] = set()
        for blk in self.blocks:
            blk_slots: list[tuple[Any, str, str, torch.Tensor]] = []
            for mod in blk.modules():
                for bname, buf in list(mod._buffers.items()):
                    if isinstance(buf, torch.Tensor) and not buf.requires_grad:
                        nbytes = buf.numel() * buf.element_size()
                        slot_id = (id(mod), bname, "buffer")
                        if nbytes >= threshold and slot_id not in seen_slots:
                            seen_slots.add(slot_id)
                            cpu_t = _to_cpu_pinned(buf, self.pin_memory)
                            mod._buffers[bname] = cpu_t
                            blk_slots.append((mod, bname, "buffer", cpu_t))
                            self._total_bytes += nbytes
                for pname, param in list(mod._parameters.items()):
                    if isinstance(param, torch.Tensor) and not param.requires_grad:
                        nbytes = param.numel() * param.element_size()
                        slot_id = (id(mod), pname, "param")
                        if nbytes >= threshold and slot_id not in seen_slots:
                            seen_slots.add(slot_id)
                            cpu_t = _to_cpu_pinned(param.data, self.pin_memory)
                            param.data = cpu_t
                            blk_slots.append((mod, pname, "param", cpu_t))
                            self._total_bytes += nbytes
                inner = getattr(mod, "inner", None)
                if inner is not None and not isinstance(inner, torch.nn.Module):
                    for attr in inner_tensor_attrs:
                        t_val = getattr(inner, attr, None)
                        if isinstance(t_val, torch.Tensor) and not t_val.requires_grad:
                            nbytes = t_val.numel() * t_val.element_size()
                            slot_id = (id(inner), attr, "attr")
                            if nbytes >= threshold and slot_id not in seen_slots:
                                seen_slots.add(slot_id)
                                cpu_t = _to_cpu_pinned(t_val, self.pin_memory)
                                setattr(inner, attr, cpu_t)
                                blk_slots.append((inner, attr, "attr", cpu_t))
                                self._total_bytes += nbytes
            self._slots.append(blk_slots)

    def _assign(self, owner: Any, key: str, kind: str, tensor: torch.Tensor) -> None:
        if kind == "buffer":
            owner._buffers[key] = tensor
        elif kind == "param":
            owner._parameters[key].data = tensor
        else:
            setattr(owner, key, tensor)

    def _current(self, owner: Any, key: str, kind: str) -> torch.Tensor:
        if kind == "buffer":
            return owner._buffers[key]
        if kind == "param":
            return owner._parameters[key].data
        return getattr(owner, key)

    def offloaded_bytes(self) -> int:
        return self._total_bytes

    def prefetch(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._slots):
            return
        if idx in self._prefetched or idx in self._resident:
            return
        slots = self._slots[idx]
        if not slots:
            self._prefetched[idx] = ([], None)
            self.transfer_count += 1
            return
        if self.use_cuda and self._transfer_stream is not None:
            gpu_tensors: list[torch.Tensor] = []
            with torch.cuda.stream(self._transfer_stream):
                for _owner, _key, _kind, cpu_t in slots:
                    gpu_tensors.append(cpu_t.to(self.compute_device, non_blocking=True))
                evt = torch.cuda.Event()
                evt.record(self._transfer_stream)
            self._prefetched[idx] = (gpu_tensors, evt)
        else:
            gpu_tensors = [
                cpu_t.to(self.compute_device) if cpu_t.device != self.compute_device else cpu_t
                for _owner, _key, _kind, cpu_t in slots
            ]
            self._prefetched[idx] = (gpu_tensors, None)
        self.transfer_count += 1

    def activate(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._slots) or idx in self._resident:
            return
        if idx not in self._prefetched:
            self.prefetch(idx)
        gpu_tensors, ready_evt = self._prefetched.pop(idx)
        if self.use_cuda and ready_evt is not None:
            torch.cuda.current_stream(self.compute_device).wait_event(ready_evt)
        for (owner, key, kind, _cpu_t), gpu_t in zip(self._slots[idx], gpu_tensors, strict=True):
            self._assign(owner, key, kind, gpu_t)
        self._resident.add(idx)
        if len(self._resident) > self.max_resident_blocks:
            self.max_resident_blocks = len(self._resident)

    def evict(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._slots):
            return
        if idx in self._prefetched:
            gpu_tensors, _evt = self._prefetched.pop(idx)
            if self.use_cuda:
                cur_s = torch.cuda.current_stream(self.compute_device)
                for gpu_t in gpu_tensors:
                    if gpu_t.is_cuda:
                        gpu_t.record_stream(cur_s)
        if idx in self._resident:
            cur_s = torch.cuda.current_stream(self.compute_device) if self.use_cuda else None
            for owner, key, kind, cpu_t in self._slots[idx]:
                if cur_s is not None:
                    cur_t = self._current(owner, key, kind)
                    if cur_t.is_cuda:
                        cur_t.record_stream(cur_s)
                self._assign(owner, key, kind, cpu_t)
            self._resident.discard(idx)

    def evict_all(self) -> None:
        for idx in list(self._resident | set(self._prefetched.keys())):
            self.evict(idx)


@contextmanager
def TemporaryDeviceContext(
    target: torch.Tensor | torch.nn.Module,
    device: torch.device | str,
    *,
    non_blocking: bool = True,
):
    """Temporarily move a frozen head tensor or module onto device and restore CPU on exit."""
    dst = torch.device(device)
    if isinstance(target, torch.nn.Module):
        params = list(target.parameters())
        orig_dev = params[0].device if params else torch.device("cpu")
        if orig_dev != dst:
            target.to(dst, non_blocking=non_blocking)
        try:
            yield target
        finally:
            if orig_dev != dst:
                if dst.type == "cuda" and orig_dev.type == "cpu" and torch.cuda.is_available():
                    torch.cuda.current_stream(dst).synchronize()
                target.to(orig_dev, non_blocking=non_blocking)
    else:
        orig_dev = target.device
        moved = target.to(dst, non_blocking=non_blocking) if orig_dev != dst else target
        try:
            yield moved
        finally:
            del moved


def streamed_layer_stage5_step(
    blocks: Sequence[torch.nn.Module],
    micro_inputs: Sequence[torch.Tensor],
    loss_fn: Callable[[torch.Tensor, int], torch.Tensor],
    *,
    block_forward: Callable[[torch.nn.Module, torch.Tensor, int], torch.Tensor] | None = None,
    offloader: StreamedBlockOffloader | None = None,
    compute_device: torch.device | str | None = None,
    min_offload_bytes: int = 65536,
    pin_memory: bool = True,
) -> dict[str, Any]:
    """Run one exact batch-over-layer double-buffered Stage 5 forward+backward step.

    Streams each block once forward (0 -> L-1) and once backward (L-1 -> 0) across all
    micro-batches, keeping at most 1 active (+ 1 prefetched) block in VRAM with exact
    gradients identical to full-resident autograd. Block L-1 stays warm across the
    head/loss boundary so it is not re-transferred for backward (2*L - 1 transfers).
    """
    if not micro_inputs:
        raise ValueError("micro_inputs must be non-empty")
    if compute_device is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(compute_device)

    use_pin = bool(pin_memory and dev.type == "cuda" and torch.cuda.is_available())
    if offloader is None:
        offloader = StreamedBlockOffloader(
            blocks,
            dev,
            min_offload_bytes=min_offload_bytes,
            pin_memory=use_pin,
        )

    fwd_fn = (lambda blk, x, _m: blk(x)) if block_forward is None else block_forward
    num_blocks = len(blocks)
    num_mb = len(micro_inputs)
    saved_inputs: list[list[torch.Tensor | None]] = [[None] * num_mb for _ in range(num_blocks)]
    total_loss = 0.0

    try:
        # Forward pass: stream 0 -> L-1, running all micro-batches per resident block.
        cur_h = [_to_cpu_pinned(x, use_pin) for x in micro_inputs]
        if num_blocks > 0:
            offloader.prefetch(0)
        for i in range(num_blocks):
            offloader.activate(i)
            if i + 1 < num_blocks:
                offloader.prefetch(i + 1)
            for m in range(num_mb):
                saved_inputs[i][m] = cur_h[m]
                inp_dev = cur_h[m].to(dev, non_blocking=True)
                with torch.no_grad():
                    out_m = fwd_fn(blocks[i], inp_dev, m)
                cur_h[m] = _to_cpu_pinned(out_m, use_pin)
                del inp_dev, out_m
            if i < num_blocks - 1:
                offloader.evict(i)

        # Head / loss pass on boundary activations.
        cur_grad: list[torch.Tensor] = []
        for m in range(num_mb):
            h_m = cur_h[m].detach().to(dev, non_blocking=True).requires_grad_(True)
            loss_m = loss_fn(h_m, m) / float(num_mb)
            loss_m.backward()
            total_loss += float(loss_m.detach().item())
            if h_m.grad is None:
                cur_grad.append(torch.zeros_like(cur_h[m]))
            else:
                cur_grad.append(_to_cpu_pinned(h_m.grad, use_pin))
            del h_m, loss_m

        # Backward pass: stream L-1 -> 0, reusing warm block L-1 from end of forward.
        for i in range(num_blocks - 1, -1, -1):
            offloader.activate(i)
            if i - 1 >= 0:
                offloader.prefetch(i - 1)
            for m in range(num_mb):
                inp_cpu = saved_inputs[i][m]
                saved_inputs[i][m] = None
                assert inp_cpu is not None
                inp_m = inp_cpu.detach().to(dev, non_blocking=True).requires_grad_(True)
                g_out = cur_grad[m].to(dev, non_blocking=True)
                out_m = fwd_fn(blocks[i], inp_m, m)
                out_m.backward(g_out)
                if inp_m.grad is None:
                    cur_grad[m] = torch.zeros_like(inp_cpu)
                else:
                    cur_grad[m] = _to_cpu_pinned(inp_m.grad, use_pin)
                del inp_cpu, inp_m, g_out, out_m
            offloader.evict(i)
    finally:
        offloader.evict_all()

    return {
        "loss": total_loss,
        "num_blocks": num_blocks,
        "num_micro_batches": num_mb,
        "max_resident_blocks": offloader.max_resident_blocks,
        "transfer_count": offloader.transfer_count,
        "offloaded_bytes": offloader.offloaded_bytes(),
    }


def active_expert_ids_for_batch(topk_indices: torch.Tensor, num_experts: int) -> list[int]:
    """Return sorted unique expert IDs in [0, num_experts) that receive at least one token."""
    if topk_indices.numel() == 0 or num_experts <= 0:
        return []
    uniq = torch.unique(topk_indices.detach().reshape(-1)).tolist()
    return sorted(int(e) for e in uniq if 0 <= int(e) < int(num_experts))


def stream_active_moe_experts(
    experts: Sequence[torch.nn.Module],
    x_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    compute_device: torch.device | str | None = None,
    chunk_experts: int = 16,
    offloader: StreamedBlockOffloader | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Run MoE experts only for active IDs in chunks, skipping zero-token experts entirely."""
    n_experts = len(experts)
    if topk_indices.numel() == 0 or n_experts <= 0:
        return torch.zeros_like(x_flat), {"active_experts": 0, "skipped_experts": max(0, n_experts)}

    dev = x_flat.device if compute_device is None else torch.device(compute_device)
    c_size = max(1, int(chunk_experts))
    idx_2d = topk_indices.reshape(x_flat.shape[0], -1)
    n_slots = idx_2d.shape[1]
    flat_ids = idx_2d.detach().reshape(-1)
    w_flat = topk_weights.reshape(-1)

    # Sort token-slot assignments once per layer (no per-expert torch.nonzero host syncs).
    valid_mask = (flat_ids >= 0) & (flat_ids < n_experts)
    if not bool(valid_mask.any().item()):
        return torch.zeros_like(x_flat), {"active_experts": 0, "skipped_experts": n_experts}
    counts = torch.bincount(flat_ids[valid_mask], minlength=n_experts).cpu().tolist()
    active_ids = [eid for eid, cnt in enumerate(counts) if cnt > 0]
    skipped = n_experts - len(active_ids)

    order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    # Compute starting offsets in sorted_ids via searchsorted once on CPU/GPU.
    active_t = torch.tensor(active_ids, dtype=sorted_ids.dtype, device=sorted_ids.device)
    starts = torch.searchsorted(sorted_ids, active_t, right=False).cpu().tolist()
    tok_order = torch.div(order, n_slots, rounding_mode="floor")
    out = torch.zeros(x_flat.shape, dtype=x_flat.dtype, device=x_flat.device)
    grad_on = torch.is_grad_enabled()
    pos_map = {eid: (st, st + counts[eid]) for eid, st in zip(active_ids, starts, strict=True)}

    for c0 in range(0, len(active_ids), c_size):
        chunk = active_ids[c0 : c0 + c_size]
        if offloader is not None:
            for eid in chunk:
                offloader.activate(eid)
        try:
            for eid in chunk:
                st, en = pos_map[eid]
                tok_idx = tok_order[st:en]
                slot_pos = order[st:en]
                x_e = x_flat.index_select(0, tok_idx).to(dev)
                w_e = w_flat.index_select(0, slot_pos).to(device=x_flat.device, dtype=x_flat.dtype).unsqueeze(-1)
                y_e = experts[eid](x_e).to(device=x_flat.device, dtype=x_flat.dtype)
                contrib = y_e * w_e
                if grad_on:
                    out = out.index_add(0, tok_idx, contrib)
                else:
                    out.index_add_(0, tok_idx, contrib)
        finally:
            if offloader is not None and not grad_on:
                for eid in chunk:
                    offloader.evict(eid)

    return out, {"active_experts": len(active_ids), "skipped_experts": skipped}




