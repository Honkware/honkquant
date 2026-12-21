"""Stage 5: Synergy X3 native compressed-EXL3 svh polish, ChunkedSkewedFKL, D-Fisher TR, and RoCo."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from typing import Any

import torch

from .contract import VALID_EXL3_BITS

try:
    import exllamav3_ext  # type: ignore[import-not-found]

    _HAS_EXLLAMAV3_EXT = hasattr(exllamav3_ext, "reconstruct_had_slice")
except ImportError:
    exllamav3_ext = None
    _HAS_EXLLAMAV3_EXT = False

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
                y = exl3_linear.forward(x)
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
        suh32 = suh_f16.to(torch.float32)

        for n_offset in range(0, n_dim, slice_cols):
            n_slice = min(slice_cols, n_dim - n_offset)
            # Mandatory Python-side slicing before reconstruct_had_slice.
            svh_slice = svh_f16[n_offset : n_offset + n_slice].contiguous().half()
            unpacked = torch.empty((k_dim, n_slice), dtype=torch.float16, device=x.device)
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
                exllamav3_ext.reconstruct_had_slice(
                    unpacked,
                    w_or_trellis,
                    suh_f16,
                    svh_slice,
                    float(ctx.k_bits),
                    bool(ctx.mcg),
                    bool(ctx.mul1),
                    int(n_offset),
                )
                dx_flat = dx_flat + dy_slice @ unpacked.to(torch.float32).T
                ones_slice = torch.ones((n_slice,), dtype=torch.float16, device=x.device)
                unpacked_unit = torch.empty((k_dim, n_slice), dtype=torch.float16, device=x.device)
                exllamav3_ext.reconstruct_had_slice(
                    unpacked_unit,
                    w_or_trellis,
                    suh_f16,
                    ones_slice,
                    float(ctx.k_bits),
                    bool(ctx.mcg),
                    bool(ctx.mul1),
                    int(n_offset),
                )
                u_slice = x_flat @ unpacked_unit.to(torch.float32)
                dsvh[n_offset : n_offset + n_slice] = (dy_slice * u_slice).sum(dim=0)
            else:
                w_rot_slice = w_or_trellis[:, n_offset : n_offset + n_slice].to(torch.float32)
                # H_128 is block-diagonal with block size 128, so it commutes with 128-aligned column slicing.
                w_had = _fwht_128(_fwht_128(w_rot_slice).T).T
                w_unit_slice = suh32.unsqueeze(1) * w_had
                w_full_slice = w_unit_slice * svh_slice.to(torch.float32).unsqueeze(0)
                unpacked.copy_(w_full_slice.to(torch.float16))
                dx_flat = dx_flat + dy_slice @ w_full_slice.T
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


class _ChunkedSkewedFKLFn(torch.autograd.Function):
    """Exact 2-pass vocab-chunked skewed forward KL with zero top-K truncation."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_student: torch.Tensor,
        h_teacher: torch.Tensor,
        lm_head_weight: torch.Tensor,
        alpha: float,
        temperature: float,
        chunk_size: int,
    ) -> torch.Tensor:
        orig_shape = h_student.shape
        d_model = orig_shape[-1]
        hs = h_student.detach().to(torch.float32).reshape(-1, d_model)
        ht = h_teacher.detach().to(torch.float32).reshape(-1, d_model)
        if hs.shape != ht.shape:
            raise ValueError(f"h_student shape {tuple(hs.shape)} != h_teacher shape {tuple(ht.shape)}")

        w = lm_head_weight.detach().to(torch.float32)
        if w.ndim != 2:
            raise ValueError(f"lm_head_weight must be 2D, got shape {tuple(w.shape)}")
        # Support standard nn.Linear [V, D] as well as [D, V] when V != D.
        if w.shape[1] == d_model:
            w_vd = w
        elif w.shape[0] == d_model:
            w_vd = w.T.contiguous()
        else:
            raise ValueError(f"lm_head_weight shape {tuple(w.shape)} incompatible with hidden dim {d_model}")

        n_tok = hs.shape[0]
        vocab = w_vd.shape[0]
        inv_t = 1.0 / max(temperature, 1e-6)
        a = max(0.0, min(1.0 - 1e-7, float(alpha)))
        csize = max(1, int(chunk_size))
        eps = 1e-12

        # Pass 1: exact streaming log-sum-exp across vocab chunks.
        lse_s = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
        lse_t = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
        for c0 in range(0, vocab, csize):
            c1 = min(vocab, c0 + csize)
            wc = w_vd[c0:c1]  # [C, D]
            ls_c = (hs @ wc.T) * inv_t
            lt_c = (ht @ wc.T) * inv_t
            lse_s = torch.logaddexp(lse_s, torch.logsumexp(ls_c, dim=-1))
            lse_t = torch.logaddexp(lse_t, torch.logsumexp(lt_c, dim=-1))

        # Pass 2: exact skewed FKL loss + exact analytical dL/dh_student in a single pass.
        # dL/ds_j = q_j * (sum_k r_k q_k - r_j), where r_k = (1 - a) * p_k / (a * p_k + (1 - a) * q_k).
        # Therefore dL/dh = ((w_dot_q) * (q @ W) - (q * r) @ W) * inv_t / n_tok.
        loss_sum = torch.zeros((), dtype=torch.float32, device=hs.device)
        w_dot_q = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
        qw_acc = torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs.device)
        qrw_acc = torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs.device)

        for c0 in range(0, vocab, csize):
            c1 = min(vocab, c0 + csize)
            wc = w_vd[c0:c1]  # [C, D]
            log_q = (hs @ wc.T) * inv_t - lse_s.unsqueeze(-1)
            log_p = (ht @ wc.T) * inv_t - lse_t.unsqueeze(-1)
            q = torch.exp(log_q)
            p = torch.exp(log_p)

            if a > 0.0:
                mix = (a * p + (1.0 - a) * q).clamp(min=eps)
                loss_sum = loss_sum + (p * (log_p - torch.log(mix))).sum()
                r = (1.0 - a) * (p / mix)
                w_dot_q = w_dot_q + (r * q).sum(dim=-1)
                qw_acc = qw_acc + q @ wc
                qrw_acc = qrw_acc + (q * r) @ wc
            else:
                loss_sum = loss_sum + (p * (log_p - log_q)).sum()
                w_dot_q = w_dot_q + p.sum(dim=-1)
                qw_acc = qw_acc + q @ wc
                qrw_acc = qrw_acc + p @ wc

        scale = inv_t / max(1, n_tok)
        grad_h = (w_dot_q.unsqueeze(-1) * qw_acc - qrw_acc) * scale
        ctx.save_for_backward(grad_h.reshape(orig_shape).to(h_student.dtype))
        return loss_sum / max(1, n_tok)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        (grad_h,) = ctx.saved_tensors
        return grad_h * grad_out.to(grad_h.dtype), None, None, None, None, None


def chunked_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    alpha: float = 0.1,
    temperature: float = 1.0,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked skewed forward KL D_KL(p || a*p + (1-a)*q) with zero top-K truncation."""
    return _ChunkedSkewedFKLFn.apply(h_student, h_teacher, lm_head_weight, alpha, temperature, chunk_size)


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

    from .contract import patch_tensor_in_place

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
        for name, p in svh_params:
            shard_rel = shard_map.get(name)
            if shard_rel is not None:
                patch_tensor_in_place(root / str(shard_rel), name, p.detach().to(torch.float16).cpu())
                patched_keys.append(name)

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
    """Run exllamav3 Model forward up to final norm (pre-lm_head) on token batches."""
    hiddens: list[torch.Tensor] = []
    params: dict[str, Any] = {}
    if ovr:
        params["ovr"] = ovr
    for batch in batches:
        ids = batch if batch.ndim == 2 else batch.unsqueeze(0)
        # exllamav3 Model.forward(..., return_last_hidden=True) or module walk fallback
        if hasattr(model, "prefill"):
            x = model.forward(ids, params=params, last_id_only=False)
        else:
            x = model.forward(ids, params=params)
        hiddens.append(x)
    return hiddens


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
) -> dict[str, Any]:
    """Live Stage 5 end-to-end KL polish for an exported stock EXL3 directory (svh + optional FP16 RMSNorms).

    Streams BF16 reference once to cache pre-lm_head hidden states, then optimizes FP16 svh
    (and optionally RMSNorm gamma) against ChunkedSkewedFKL with DiagonalFisherTrustRegion
    and strict held-out Mean/Med/p99 rollback.
    """
    import gc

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

    # Pass 1: cache teacher pre-lm_head hidden states and lm_head weight, then free BF16 model.
    ref_cfg = Config.from_directory(str(ref_dir))
    ref_model = Model.from_config(ref_cfg)
    ref_model.load(progressbar=False)
    lm_head_w: torch.Tensor | None = None
    for mod in ref_model.modules:
        if getattr(mod, "key", "") == "lm_head" and hasattr(mod, "inner"):
            w = getattr(mod.inner, "weight", None)
            if w is not None:
                lm_head_w = w.detach().to(torch.float16).cpu()
                break
    with torch.no_grad():
        teacher_train = [h.detach().to(torch.float16).cpu() for h in _collect_pre_head_hidden(ref_model, train_batches)]
        teacher_val = [h.detach().to(torch.float16).cpu() for h in _collect_pre_head_hidden(ref_model, val_batches)]
    ref_model.unload()
    del ref_model, ref_cfg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
                mod.weight = p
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


