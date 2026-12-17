"""FR5: Runtime CustomOpLibrary loader for Mojo 1.3 kernels with exact PyTorch/CUDA fallback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

_KERNELS_DIR = Path(__file__).resolve().parent
_MOJO_LIB: Any = None
_MOJO_PROBED = False


def _load_mojo_lib() -> Any:
    global _MOJO_LIB, _MOJO_PROBED
    if _MOJO_PROBED:
        return _MOJO_LIB
    _MOJO_PROBED = True
    if not torch.cuda.is_available():
        return None
    try:
        from max.torch import CustomOpLibrary  # type: ignore[import-not-found]

        _MOJO_LIB = CustomOpLibrary(_KERNELS_DIR)
    except (ImportError, OSError, RuntimeError):
        # ignore: Modular MAX / Mojo 1.3 runtime not installed on this host
        _MOJO_LIB = None
    return _MOJO_LIB


def backend_info() -> dict[str, Any]:
    lib = _load_mojo_lib()
    mojo_files = sorted(p.name for p in _KERNELS_DIR.glob("*.mojo"))
    return {
        "backend": "mojo" if lib is not None else ("cuda-fallback" if torch.cuda.is_available() else "cpu-reference"),
        "mojo_loaded": lib is not None,
        "mojo_kernels": mojo_files,
        "cuda_available": torch.cuda.is_available(),
    }


def fwht_128(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform along the last dimension in block_size chunks."""
    orig_shape = x.shape
    d = orig_shape[-1]
    bsz = block_size if (d >= block_size and d % block_size == 0) else d
    if bsz <= 0 or (bsz & (bsz - 1)) != 0:
        raise ValueError(f"FWHT block size must be a power of 2, got {bsz}")

    y = x.to(torch.float32).reshape(-1, bsz).clone()
    h = 1
    while h < bsz:
        y = y.view(-1, bsz // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.view(-1, bsz)
        h *= 2
    y.mul_(1.0 / math.sqrt(bsz))
    return y.reshape(orig_shape).to(x.dtype)


def fwht_2d_128(w: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Compute H_block @ W @ H_block^T (exact self-adjoint 2D blockwise Walsh-Hadamard)."""
    lib = _load_mojo_lib()
    if lib is not None and w.is_cuda and w.shape[0] % block_size == 0 and w.shape[1] % block_size == 0:
        out = torch.empty_like(w, dtype=torch.float32)
        lib.hq_fwht_2d_128(out, w.to(torch.float32).contiguous())
        return out.to(w.dtype)
    # Row transform (last dim of W^T) followed by col transform (last dim).
    tmp = fwht_128(w.transpose(-1, -2), block_size=block_size).transpose(-1, -2)
    return fwht_128(tmp, block_size=block_size)


def fwht_sign_search(
    w: torch.Tensor,
    *,
    n_trials: int = 64,
    block_size: int = 128,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select +-1 (su_sign, sv_sign) minimizing max-abs peak of H @ diag(su) W diag(sv) @ H."""
    k, n = w.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w32 = w.detach().to(torch.float32)
    best_peak = float("inf")
    best_su = torch.ones(k, dtype=torch.float32, device=w.device)
    best_sv = torch.ones(n, dtype=torch.float32, device=w.device)

    for _ in range(max(1, n_trials)):
        su = torch.where(torch.randint(0, 2, (k,), generator=gen) > 0, 1.0, -1.0).to(w.device)
        sv = torch.where(torch.randint(0, 2, (n,), generator=gen) > 0, 1.0, -1.0).to(w.device)
        rot = fwht_2d_128(w32 * su.unsqueeze(1) * sv.unsqueeze(0), block_size=block_size)
        peak = float(rot.abs().max().item())
        if peak < best_peak:
            best_peak = peak
            best_su = su
            best_sv = sv
    return best_su, best_sv


def syrk_upper(x: torch.Tensor) -> torch.Tensor:
    """Compute symmetric X^T @ X via Mojo syrk_packed on GPU or exact matmul fallback."""
    lib = _load_mojo_lib()
    if lib is not None and x.is_cuda and x.dtype == torch.float32:
        k = x.shape[-1]
        out = torch.zeros((k, k), dtype=torch.float32, device=x.device)
        lib.hq_syrk_packed(out, x.reshape(-1, k).contiguous())
        return out
    x2d = x.reshape(-1, x.shape[-1])
    h = x2d.T @ x2d
    return 0.5 * (h + h.T)


def pcg_solve(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    x0: torch.Tensor | None = None,
    max_iters: int = 12,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Jacobi-preconditioned Conjugate Gradient for SPD scale refit systems A x = b."""
    lib = _load_mojo_lib()
    if lib is not None and a.is_cuda and a.dtype == torch.float32:
        x_out = torch.ones_like(b) if x0 is None else x0.clone()
        lib.hq_pcg_refit(x_out, a.contiguous(), b.contiguous(), int(max_iters))
        return x_out

    a64 = a.detach().to(torch.float64)
    b64 = b.detach().to(torch.float64)
    x = torch.ones_like(b64) if x0 is None else x0.detach().to(torch.float64).clone()
    inv_diag = 1.0 / torch.diag(a64).clamp(min=1e-12)

    r = b64 - a64 @ x
    z = inv_diag * r
    p = z.clone()
    rz_old = float(torch.dot(r, z).item())
    b_norm = max(float(torch.linalg.norm(b64).item()), 1e-12)

    for _ in range(max_iters):
        if float(torch.linalg.norm(r).item()) <= tol * b_norm:
            break
        ap = a64 @ p
        denom = float(torch.dot(p, ap).item())
        if denom <= 1e-18:
            break
        alpha = rz_old / denom
        x = x + alpha * p
        r = r - alpha * ap
        z = inv_diag * r
        rz_new = float(torch.dot(r, z).item())
        if rz_old <= 1e-24:
            break
        p = z + (rz_new / rz_old) * p
        rz_old = rz_new
    return x.to(b.dtype)


def exl3_bwd_dx_dsuh_dsvh(
    x: torch.Tensor,
    dy: torch.Tensor,
    w_rot: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact frozen-trellis backward for Y = ((X * suh) H W_rot H) * svh (zero dW GEMMs)."""
    x32 = x.to(torch.float32)
    dy32 = dy.to(torch.float32)
    w32 = w_rot.to(torch.float32)
    su32 = suh.to(torch.float32)
    sv32 = svh.to(torch.float32)

    # Recompute U = ((X * suh) H W_rot) H so dsvh is exact even when svh[j] == 0.
    x_h = fwht_128(x32 * su32, block_size=block_size)
    z = x_h @ w32
    u = fwht_128(z, block_size=block_size)
    dsvh = (dy32 * u).reshape(-1, sv32.shape[0]).sum(dim=0)

    dz = fwht_128(dy32 * sv32, block_size=block_size)
    dx_h = dz @ w32.T
    dx_u = fwht_128(dx_h, block_size=block_size)
    dsuh = (dx_u * x32).reshape(-1, su32.shape[0]).sum(dim=0)
    dx = dx_u * su32
    return dx.to(x.dtype), dsuh, dsvh
