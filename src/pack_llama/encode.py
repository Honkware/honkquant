"""Stage 4: Non-conflicting EXL3 pre-gauges, (e/h)^(1/4) scale init, hot-first, KronRefit, and hooks.

Tier 2 module: imports only `specs`, `cuda_patch`, `hessian`, and stdlib/numpy/torch.
100% compatible with unmodified stock exllamav3 (mul1) checkpoints.
"""

from __future__ import annotations

import importlib
import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from .cuda_patch import PATCH_MARKER
from .hessian import apply_gdn_diag_damping, compute_kronecker_coreq
from .specs import ArchTrait

FP16_OVERFLOW_LIMIT = 16376.0
_HOOK_LOCK = threading.RLock()
_ACTIVE_HOOKS: dict[int, dict[str, Any]] = {}
_TLS = threading.local()


_HAD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_normalized_hadamard(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached orthonormal Sylvester Walsh-Hadamard matrix [B, B] (FP16-overflow-free)."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    key = (int(block_size), str(device), dtype)
    cached = _HAD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    while h.shape[0] < block_size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h * (block_size**-0.5)).to(device=device, dtype=dtype).contiguous()
    _HAD_CACHE[key] = h
    return h


def _block_fwht(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Normalized power-of-2 block Walsh-Hadamard transform via cached orthonormal matmul."""
    orig_shape = x.shape
    d = orig_shape[-1]
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    if d % block_size != 0:
        raise ValueError(f"last dim {d} must be divisible by block_size={block_size}")
    h_mat = _get_normalized_hadamard(block_size, x.device, x.dtype)
    return (x.reshape(-1, block_size) @ h_mat).reshape(orig_shape)


def select_low_kurtosis_hadamard_signs(
    weight: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
    *,
    had_k: int = 128,
    had_n: int = 128,
    num_trials: int = 6,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Pick Hadamard sign flips minimizing rotated weight tail crest and kurtosis.

    Trial 0 evaluates the unchanged (su, sv). Trials 1..num_trials-1 apply deterministic
    Rademacher +-1 sign vectors while preserving exact shapes, dtypes, and magnitudes.
    Guarantees score_after <= score_before.
    """
    if (
        weight.ndim != 2
        or num_trials <= 1
        or weight.numel() >= 500_000_000
        or weight.shape[0] % had_k != 0
        or weight.shape[1] % had_n != 0
    ):
        return su, sv, {"improved": 0.0, "score_before": 0.0, "score_after": 0.0, "best_trial": 0.0}

    k_dim, n_dim = weight.shape
    work_dt = torch.float16 if weight.is_cuda else torch.float32
    w_w = weight.detach().to(dtype=work_dt)
    su_orig_shape = su.shape
    sv_orig_shape = sv.shape
    su_base = su.detach().to(device=weight.device, dtype=work_dt).reshape(k_dim)
    sv_base = sv.detach().to(device=weight.device, dtype=work_dt).reshape(n_dim)

    # Pre-multiply base scales once and reuse cached Hadamard blocks without .T copies.
    w_base = (su_base.view(-1, 1) * w_w) * sv_base.view(1, -1)
    h_n = _get_normalized_hadamard(had_n, weight.device, work_dt)
    h_k_t = _get_normalized_hadamard(had_k, weight.device, work_dt).T.contiguous()
    n_blocks_k = k_dim // had_k
    inf_t = torch.tensor(float("inf"), dtype=torch.float32, device=weight.device)

    def _score_tensor(w_scaled: torch.Tensor) -> torch.Tensor:
        w_r = (w_scaled.reshape(-1, had_n) @ h_n).view(n_blocks_k, had_k, n_dim)
        w_rot = (h_k_t @ w_r).view(k_dim, n_dim)
        wf = w_rot.float()
        w2 = wf * wf
        rms = w2.mean().sqrt().clamp(min=1e-12)
        crest = wf.abs().max() / rms
        kurt_root = ((w2 * w2).mean() / (rms * rms * rms * rms)).pow(0.25)
        score_t = crest + 0.25 * kurt_root
        return torch.where(torch.isfinite(score_t), score_t, inf_t)

    n_trials = int(num_trials)
    scores = torch.empty((n_trials,), dtype=torch.float32, device=weight.device)
    scores[0] = _score_tensor(w_base)

    cand_signs: list[tuple[torch.Tensor, torch.Tensor]] = []
    rng_dev = weight.device if weight.is_cuda else "cpu"
    for t in range(1, n_trials):
        gen = torch.Generator(device=rng_dev).manual_seed(int(seed) + t * 1009)
        sg_u = (torch.randint(0, 2, (k_dim,), generator=gen, device=rng_dev, dtype=torch.int8) * 2 - 1).to(
            device=weight.device, dtype=work_dt
        )
        sg_v = (torch.randint(0, 2, (n_dim,), generator=gen, device=rng_dev, dtype=torch.int8) * 2 - 1).to(
            device=weight.device, dtype=work_dt
        )
        cand_signs.append((sg_u, sg_v))
        w_cand = (sg_u.view(-1, 1) * w_base) * sg_v.view(1, -1)
        scores[t] = _score_tensor(w_cand)

    # Single GPU-CPU sync for all trials.
    scores_list = scores.tolist()
    score_before = float(scores_list[0])
    best_score = score_before
    best_trial = 0
    for t in range(1, n_trials):
        sc = float(scores_list[t])
        if sc < best_score:
            best_score = sc
            best_trial = t

    if best_trial == 0:
        return su, sv, {
            "improved": 0.0,
            "score_before": score_before,
            "score_after": score_before,
            "best_trial": 0.0,
        }

    best_sign_u, best_sign_v = cand_signs[best_trial - 1]
    su_out = (su.detach().reshape(k_dim) * best_sign_u.to(dtype=su.dtype)).reshape(su_orig_shape)
    sv_out = (sv.detach().reshape(n_dim) * best_sign_v.to(dtype=sv.dtype)).reshape(sv_orig_shape)
    return su_out, sv_out, {
        "improved": 1.0,
        "score_before": score_before,
        "score_after": best_score,
        "best_trial": float(best_trial),
    }


def _select_optimal_fp16_ulp_1d(
    opt_val: torch.Tensor,
    quad_a: torch.Tensor,
    lin_b: torch.Tensor,
) -> torch.Tensor:
    """Choose the exact FP16 value among {prev_ulp, nearest, next_ulp} minimizing a*s^2 - 2*b*s."""
    s0 = opt_val.to(torch.float16)
    neg_inf = torch.full_like(s0, float("-inf"))
    pos_inf = torch.full_like(s0, float("inf"))
    s_lo = torch.nextafter(s0, neg_inf)
    s_hi = torch.nextafter(s0, pos_inf)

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
    best = torch.where(l_hi < best_l, s_hi, best)
    return best


class CholeskyCache:
    """Thread-safe byte-bounded LRU cache for Hessian Cholesky factorizations."""

    def __init__(self, maxsize: int = 8, max_bytes: int = 2 * 1024**3) -> None:
        self.maxsize = max(1, int(maxsize))
        self.max_bytes = max(1, int(max_bytes))
        self._lock = threading.RLock()
        self._store: OrderedDict[tuple[Any, ...], tuple[Any, int]] = OrderedDict()
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0

    def _estimate_bytes(self, val: Any) -> int:
        if isinstance(val, torch.Tensor):
            return int(val.numel() * val.element_size())
        if isinstance(val, tuple):
            return sum(self._estimate_bytes(v) for v in val)
        return 0

    def _make_key(self, H: torch.Tensor, sigma_reg: float, extra_key: Any = None) -> tuple[Any, ...]:
        diag = torch.diagonal(H)
        stats = torch.stack(
            (diag.sum(), diag.square().sum(), H[0, 0], H[-1, -1])
        ).to(torch.float64).tolist()
        return (
            H.data_ptr(),
            tuple(H.shape),
            str(H.dtype),
            str(H.device),
            round(float(sigma_reg), 12),
            float(stats[0]),
            float(stats[1]),
            float(stats[2]),
            float(stats[3]),
            extra_key,
        )

    def get_or_compute(
        self,
        H: torch.Tensor,
        sigma_reg: float,
        compute_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
        *,
        extra_key: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
            return compute_fn()
        key = self._make_key(H, sigma_reg, extra_key=extra_key)
        with self._lock:
            hit = self._store.get(key)
            if hit is not None:
                self._store.move_to_end(key)
                self._hits += 1
                return hit[0]
        val = compute_fn()
        nbytes = self._estimate_bytes(val)
        with self._lock:
            self._misses += 1
            if nbytes <= self.max_bytes:
                old = self._store.pop(key, None)
                if old is not None:
                    self._used_bytes -= old[1]
                self._store[key] = (val, nbytes)
                self._used_bytes += nbytes
                self._store.move_to_end(key)
                while len(self._store) > self.maxsize or self._used_bytes > self.max_bytes:
                    _k, (_v, ev_b) = self._store.popitem(last=False)
                    self._used_bytes -= ev_b
        return val

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._used_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._store),
                "used_bytes": self._used_bytes,
            }


def cached_cholesky_ex(
    H: torch.Tensor,
    *,
    sigma_reg: float = 0.0,
    cache: CholeskyCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (and optionally cache) Cholesky factorization of a symmetrized damped Hessian."""
    def _compute() -> tuple[torch.Tensor, torch.Tensor]:
        h_work = 0.5 * (H + H.T)
        if sigma_reg > 0.0 and h_work.shape[0] > 0:
            damp = max(float(sigma_reg) * float(torch.diagonal(h_work).mean().item()), 1e-12)
            h_work.diagonal().add_(damp)
        return torch.linalg.cholesky_ex(h_work)

    if cache is None:
        return _compute()
    return cache.get_or_compute(H, sigma_reg, _compute)


def _clamp_slab_1d(vec: torch.Tensor, slab_size: int = 128, vmin: float = 0.25, vmax: float = 4.0) -> torch.Tensor:
    """Normalize each contiguous slab by its RMS and clamp to [vmin, vmax]."""
    out = vec.clone()
    n = int(out.numel())
    step = max(1, int(slab_size))
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        blk = out[i0:i1]
        rms = float(torch.sqrt((blk * blk).mean()).item())
        if rms > 1e-12:
            out[i0:i1] = (blk / rms).clamp(min=vmin, max=vmax) * rms
    return out


def compute_joint_sinkhorn_fisher_scales(
    W: torch.Tensor,
    H_in_diag: torch.Tensor,
    H_out_diag: torch.Tensor,
    su_sign: torch.Tensor,
    sv_sign: torch.Tensor,
    *,
    rounds: int = 3,
    slab_size: int = 128,
    slab_min: float = 0.25,
    slab_max: float = 4.0,
    x_max_abs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Joint 2-sided damped Sinkhorn-Fisher (su, sv) pre-LDLQ gauge with monotonic proxy check.

    Minimizes isotropic Hadamard trellis proxy (sum_i su_i^2 H_in_i) * (sum_j sv_j^2 H_out_j)
    subject to fixed per-element normalized weight energy, with [slab_min, slab_max] slab clamping,
    dead-row/col 0.10 floor, exact sv=0 on zero columns, and strict FP16 overflow clamp.
    """
    w64 = W.detach().to(torch.float64)
    in_dim, out_dim = w64.shape
    device = w64.device
    eps = 1e-12

    h_in = H_in_diag.detach().to(device=device, dtype=torch.float64).reshape(in_dim).clamp(min=eps)
    h_out = H_out_diag.detach().to(device=device, dtype=torch.float64).reshape(out_dim).clamp(min=eps)
    h_in_n = h_in / h_in.mean().clamp(min=eps)
    h_out_n = h_out / h_out.mean().clamp(min=eps)

    w2 = w64 * w64
    zero_col = w64.abs().amax(dim=0) == 0.0
    alive_col = ~zero_col
    e_row0 = (w2 * h_out_n.unsqueeze(0)).mean(dim=1)
    dead_row = (H_in_diag.detach().to(device=device, dtype=torch.float64).reshape(in_dim) <= eps) | (e_row0 <= eps)
    alive_row = ~dead_row

    def _proxy(u: torch.Tensor, v: torch.Tensor) -> float:
        safe_u = torch.where(alive_row, u.clamp(min=eps), torch.ones_like(u))
        safe_v = torch.where(alive_col, v.clamp(min=eps), torch.ones_like(v))
        scaled = (w2 / (safe_u * safe_u).unsqueeze(1)) / (safe_v * safe_v).unsqueeze(0)
        e_cell = float(scaled.mean().item())
        return e_cell * float((u * u * h_in_n).sum().item()) * float((v * v * h_out_n).sum().item())

    # Baseline (e/h)^(1/4) gauge
    su0 = (e_row0.clamp(min=eps) / h_in_n).pow(0.25)
    if bool(alive_row.any()):
        su0 = su0 / torch.exp(torch.log(su0[alive_row].clamp(min=eps)).mean()).clamp(min=eps)
    sv0 = torch.sqrt((w2 / su0.clamp(min=eps).square().unsqueeze(1)).mean(dim=0).clamp(min=eps))
    sv0 = torch.where(alive_col, sv0, torch.zeros_like(sv0))
    proxy_base = _proxy(su0, sv0)

    su_mag = su0.clone()
    sv_mag = torch.where(alive_col, sv0.clamp(min=eps), torch.ones_like(sv0))
    if bool(alive_col.any()):
        g0 = torch.exp(torch.log(sv_mag[alive_col]).mean()).clamp(min=eps)
        sv_mag = torch.where(alive_col, sv_mag / g0, torch.ones_like(sv_mag))

    for _ in range(max(1, int(rounds))):
        # Update su given sv
        row_e = (w2 / sv_mag.square().clamp(min=eps).unsqueeze(0)).mean(dim=1).clamp(min=eps)
        su_next = (row_e / h_in_n).pow(0.25)
        if bool(alive_row.any()):
            su_next = su_next / torch.exp(torch.log(su_next[alive_row].clamp(min=eps)).mean()).clamp(min=eps)
        su_mag = _clamp_slab_1d(su_next, slab_size=slab_size, vmin=slab_min, vmax=slab_max)

        # Update sv given su
        col_e = (w2 / su_mag.square().clamp(min=eps).unsqueeze(1)).mean(dim=0).clamp(min=eps)
        sv_next = (col_e / h_out_n).pow(0.25)
        if bool(alive_col.any()):
            sv_next = sv_next / torch.exp(torch.log(sv_next[alive_col].clamp(min=eps)).mean()).clamp(min=eps)
        sv_next = _clamp_slab_1d(sv_next, slab_size=slab_size, vmin=slab_min, vmax=slab_max)
        sv_mag = torch.where(alive_col, sv_next, torch.ones_like(sv_next))

    sv_mag = torch.where(alive_col, sv_mag, torch.zeros_like(sv_mag))
    proxy_sf = _proxy(su_mag, sv_mag)

    used_sinkhorn = proxy_sf <= proxy_base * 1.0001
    if not used_sinkhorn:
        su_mag = su0
        sv_mag = sv0

    # Dead-row / dead-col 0.10 relative floor & exact zero-col sv = 0
    if bool(alive_row.any()):
        u_floor = 0.10 * float(torch.median(su_mag[alive_row]).item())
        su_mag = torch.where(dead_row, torch.full_like(su_mag, max(u_floor, eps)), su_mag.clamp(min=max(u_floor, eps)))
    else:
        su_mag = torch.ones_like(su_mag)

    if bool(alive_col.any()):
        v_floor = 0.10 * float(torch.median(sv_mag[alive_col]).item())
        sv_mag = torch.where(alive_col, sv_mag.clamp(min=max(v_floor, eps)), torch.zeros_like(sv_mag))
        rms_u = max(float(torch.sqrt((su_mag * su_mag).mean()).item()), eps)
        rms_v = max(float(torch.sqrt((sv_mag[alive_col] * sv_mag[alive_col]).mean()).item()), eps)
        g = math.sqrt(rms_v / rms_u)
        su_mag = su_mag * g
        sv_mag = torch.where(alive_col, sv_mag / g, torch.zeros_like(sv_mag))
    else:
        sv_mag = torch.zeros_like(sv_mag)

    overflow_clamped = 0
    if x_max_abs is not None:
        xmax = x_max_abs.detach().to(device=device, dtype=torch.float64).reshape(in_dim).abs()
        max_allowed = (FP16_OVERFLOW_LIMIT * 0.999) / xmax.clamp(min=eps)
        over = su_mag > max_allowed
        overflow_clamped = int(over.sum().item())
        if overflow_clamped > 0:
            su_mag = torch.minimum(su_mag, max_allowed)

    s_u = torch.where(su_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)
    s_v = torch.where(sv_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)
    su_fp16 = (su_mag * s_u).to(torch.float16)
    sv_fp16 = (sv_mag * s_v).to(torch.float16)
    if bool(zero_col.any()):
        sv_fp16[zero_col] = 0.0

    if x_max_abs is not None:
        xmax32 = x_max_abs.detach().to(device=device, dtype=torch.float32).reshape(in_dim).abs()
        over16 = su_fp16.abs().to(torch.float32) * xmax32 >= FP16_OVERFLOW_LIMIT
        if bool(over16.any()):
            safe_mag = torch.floor((FP16_OVERFLOW_LIMIT * 0.995) / xmax32[over16].clamp(min=1e-12) * 1024.0) / 1024.0
            su_fp16[over16] = (safe_mag * s_u[over16].to(torch.float32)).to(torch.float16)

    meta = {
        "used_sinkhorn": used_sinkhorn,
        "proxy_base": proxy_base,
        "proxy_after": min(proxy_sf, proxy_base),
        "overflow_clamped_count": overflow_clamped,
    }
    return su_fp16, sv_fp16, meta


def _is_gdn_out_role(role: str) -> bool:
    r = role.strip().lower()
    return r == "gdn_out" or "gdn_out" in r or ("gdn" in r and "out_proj" in r)


def _walsh_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized n x n Walsh-Hadamard orthogonal matrix when n is a power of 2, else identity."""
    if n <= 0 or (n & (n - 1)) != 0:
        return torch.eye(max(n, 0), device=device, dtype=dtype)
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def _resolve_orth_matrix(h_mat: torch.Tensor | None, d_h: int, device: torch.device) -> torch.Tensor:
    if h_mat is None:
        return _walsh_hadamard(d_h, device=device, dtype=torch.float64)
    r64 = h_mat.detach().to(device=device, dtype=torch.float64)
    if r64.shape == (d_h, d_h):
        # Ensure exact orthogonality via polar/QR only if off-unitary; otherwise normalize scale.
        col_norm = torch.linalg.vector_norm(r64[:, 0])
        if abs(float(col_norm.item()) - 1.0) > 1e-3 and float(col_norm.item()) > 1e-12:
            r64 = r64 / col_norm
        gram_err = float((r64.T @ r64 - torch.eye(d_h, dtype=torch.float64, device=device)).abs().max().item())
        if gram_err > 1e-4:
            q, _ = torch.linalg.qr(r64)
            return q
        return r64
    return _walsh_hadamard(d_h, device=device, dtype=torch.float64)


def _compute_head_o_sensitivity(
    w_o: torch.Tensor,
    h_out: torch.Tensor | None,
    head_start: int,
    head_end: int,
    d_h: int,
) -> torch.Tensor:
    """Per-channel output sensitivity sum_{h in group} diag(W_O[h] H_out W_O[h]^T)."""
    device = w_o.device
    sens = torch.zeros(d_h, dtype=torch.float64, device=device)
    ho64 = None if h_out is None else h_out.detach().to(device=device, dtype=torch.float64)
    for h in range(head_start, head_end):
        wo_h = w_o[h * d_h : (h + 1) * d_h, :]
        if ho64 is None:
            sens = sens + (wo_h * wo_h).sum(dim=1)
        elif ho64.ndim == 1:
            sens = sens + ((wo_h * wo_h) * ho64.unsqueeze(0)).sum(dim=1)
        else:
            sens = sens + ((wo_h @ ho64) * wo_h).sum(dim=1)
    return sens


def compute_vo_equivalence_transform(
    W_V: torch.Tensor,
    W_O: torch.Tensor,
    V_cal_heads: torch.Tensor,
    H_out: torch.Tensor | None,
    n_q: int,
    n_kv: int,
    d_h: int,
    H128: torch.Tensor | None,
    traits: ArchTrait,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """3-way V <-> O equivalence transform (Synergy X1 Order A).

    MUST run BEFORE quantizing V and BEFORE Kronecker-CoreQ on O:
      1. HAS_V_NORM -> skip (per-head V RMSNorm breaks linear V <-> O equivalence).
      2. HAS_ATTN_GATE -> per-head diagonal M = diag(d) commuting with elementwise gate.
      3. Default -> Spectral Whitening M = D U lam^{-1/4} R with exact inverse on W_O.

    W_V has shape [d_in, n_kv * d_h], W_O has shape [n_q * d_h, d_out].
    V_cal_heads has shape [T, n_kv, d_h] (or [T, n_kv * d_h]).
    """
    if n_kv <= 0 or n_q <= 0 or n_q % n_kv != 0:
        raise ValueError(f"Invalid GQA head counts: n_q={n_q}, n_kv={n_kv}")
    if W_V.shape[1] != n_kv * d_h:
        raise ValueError(f"W_V out_dim {W_V.shape[1]} != n_kv * d_h ({n_kv * d_h})")
    if W_O.shape[0] != n_q * d_h:
        raise ValueError(f"W_O in_dim {W_O.shape[0]} != n_q * d_h ({n_q * d_h})")

    if ArchTrait.HAS_V_NORM in traits:
        return W_V.detach().clone(), W_O.detach().clone(), {"mode": "skip_v_norm", "transforms": None}

    device = W_V.device
    wv64 = W_V.detach().to(torch.float64).clone()
    wo64 = W_O.detach().to(device=device, dtype=torch.float64).clone()
    v_cal = V_cal_heads.detach().to(device=device, dtype=torch.float64)
    if v_cal.ndim in (2, 3):
        v_cal = v_cal.reshape(-1, n_kv, d_h)
    else:
        raise ValueError(f"V_cal_heads must be 2D or 3D, got shape {tuple(v_cal.shape)}")

    gqa = n_q // n_kv
    eps = 1e-12

    if ArchTrait.HAS_ATTN_GATE in traits:
        scales: list[torch.Tensor] = []
        for g in range(n_kv):
            vg = v_cal[:, g, :]  # [T, d_h]
            v_var = (vg * vg).mean(dim=0).clamp(min=eps)
            o_sens = _compute_head_o_sensitivity(wo64, H_out, g * gqa, (g + 1) * gqa, d_h).clamp(min=eps)
            d_g = (o_sens / v_var).pow(0.25)
            d_g = d_g / torch.exp(torch.log(d_g.clamp(min=eps)).mean())
            d_g = d_g.clamp(min=1.0 / 32.0, max=32.0)

            wv64[:, g * d_h : (g + 1) * d_h] = wv64[:, g * d_h : (g + 1) * d_h] * d_g.unsqueeze(0)
            inv_d = 1.0 / d_g
            for h in range(g * gqa, (g + 1) * gqa):
                wo64[h * d_h : (h + 1) * d_h, :] = wo64[h * d_h : (h + 1) * d_h, :] * inv_d.unsqueeze(1)
            scales.append(d_g.to(torch.float32))
        return (
            wv64.to(W_V.dtype),
            wo64.to(W_O.dtype),
            {"mode": "diagonal_attn_gate", "scales": scales},
        )

    # Default: Spectral Whitening M_g = D_g U_g lam_g^{-1/4} R, M_g^{-1} = R^T lam_g^{1/4} U_g^T D_g^{-1}.
    r_mat = _resolve_orth_matrix(H128, d_h, device)
    transforms: list[torch.Tensor] = []
    t_count = max(1, v_cal.shape[0])
    eye = torch.eye(d_h, dtype=torch.float64, device=device)

    for g in range(n_kv):
        vg = v_cal[:, g, :]  # [T, d_h]
        cov = (vg.T @ vg) / float(t_count)
        cov = 0.5 * (cov + cov.T)
        c_diag = torch.diagonal(cov).clamp(min=eps)
        ridge = max(1e-5 * float(c_diag.mean().item()), eps)
        cov_reg = cov + ridge * eye

        o_sens = _compute_head_o_sensitivity(wo64, H_out, g * gqa, (g + 1) * gqa, d_h).clamp(min=eps)
        d_g = (o_sens / c_diag).pow(0.25)
        d_g = d_g / torch.exp(torch.log(d_g.clamp(min=eps)).mean())
        d_g = d_g.clamp(min=1.0 / 16.0, max=16.0)
        inv_d = 1.0 / d_g

        # Eigendecompose D^{-1} Cov D^{-1} so M = D U lam^{-1/4} R whitens V_g accurately.
        cov_bal = (cov_reg * inv_d.unsqueeze(1)) * inv_d.unsqueeze(0)
        cov_bal = 0.5 * (cov_bal + cov_bal.T)
        eigvals, u_mat = torch.linalg.eigh(cov_bal)
        lam = eigvals.clamp(min=eps)
        lam_geom = torch.exp(torch.log(lam).mean())
        lam_norm = (lam / lam_geom.clamp(min=eps)).clamp(min=1e-4, max=1e4)
        lam_m14 = lam_norm.pow(-0.25)
        lam_p14 = lam_norm.pow(0.25)

        m_g = (d_g.unsqueeze(1) * u_mat) * lam_m14.unsqueeze(0) @ r_mat
        m_g_inv = (r_mat.T * lam_p14.unsqueeze(0)) @ (u_mat.T * inv_d.unsqueeze(0))

        wv64[:, g * d_h : (g + 1) * d_h] = wv64[:, g * d_h : (g + 1) * d_h] @ m_g
        for h in range(g * gqa, (g + 1) * gqa):
            wo64[h * d_h : (h + 1) * d_h, :] = m_g_inv @ wo64[h * d_h : (h + 1) * d_h, :]
        transforms.append(m_g.to(torch.float32))

    return (
        wv64.to(W_V.dtype),
        wo64.to(W_O.dtype),
        {"mode": "spectral_whitening", "transforms": transforms},
    )


def compute_lpt_permutation(
    W: torch.Tensor,
    block_energy_ratio: float,
    *,
    block_size: int = 128,
    threshold: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated LPT log(E_i) neuron permutation ONLY when block_energy_ratio > threshold (2.0).

    Returns `(perm, inv_perm)` of length `W.shape[0]`.
    """
    n = W.shape[0]
    device = W.device
    ident = torch.arange(n, dtype=torch.long, device=device)
    if float(block_energy_ratio) <= float(threshold) or n <= block_size:
        return ident, ident.clone()

    w64 = W.detach().to(torch.float64)
    energy = (w64 * w64).sum(dim=1)
    log_e = torch.log(energy.clamp(min=1e-12))
    scores = (log_e - log_e.min() + 1.0).cpu().tolist()

    num_blocks = (n + block_size - 1) // block_size
    capacities = [block_size] * num_blocks
    rem = n % block_size
    if rem != 0:
        capacities[-1] = rem

    order = sorted(range(n), key=lambda idx: scores[idx], reverse=True)
    bins: list[list[int]] = [[] for _ in range(num_blocks)]
    loads = [0.0] * num_blocks

    for idx in order:
        best_b = -1
        best_load = float("inf")
        for b in range(num_blocks):
            if len(bins[b]) < capacities[b] and loads[b] < best_load:
                best_load = loads[b]
                best_b = b
        bins[best_b].append(idx)
        loads[best_b] += scores[idx]

    perm_list = [idx for grp in bins for idx in grp]
    perm = torch.tensor(perm_list, dtype=torch.long, device=device)
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


def compute_eh14_scales_with_guards(
    W: torch.Tensor,
    H_damped: torch.Tensor,
    H_out: torch.Tensor | None,
    su_sign: torch.Tensor,
    sv_sign: torch.Tensor,
    had_r_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    x_max_abs: torch.Tensor | None = None,
    role: str = "",
    traits: ArchTrait = ArchTrait.NONE,
    block_energy_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute FP16 (su, sv) scales with (e/h)^(1/4), GDN RMS-equalize, ViT SINQ, and guards.

    Branches:
      - GDN out_proj: native FP16 suh RMS-equalize + out_scales="always".
      - ViT Damped SINQ (alpha=0.85, max_scale=32): gated STRICTLY on SPIKY_VIT and
        block_energy_ratio >= 2.0 (never applied to SPARSE_MOE).
      - Default: global Cauchy-Schwarz (e/h)^(1/4).

    Universal guards (all branches):
      - FP16 activation overflow clamp: |suh| * max|x| < 16376.
      - Dead-column/row 0.10 floor, and exact sv=0 on exact zero weight columns.
      - Symmetric RMS gauge balance without hard min-normal clamping.
      - Cast to FP16 before encoding.
    """
    w64 = W.detach().to(torch.float64)
    in_dim, out_dim = w64.shape
    device = w64.device
    eps = 1e-12

    if H_damped.ndim == 2:
        h_diag = torch.diagonal(H_damped).detach().to(device=device, dtype=torch.float64).clamp(min=0.0)
    else:
        h_diag = H_damped.detach().to(device=device, dtype=torch.float64).reshape(in_dim).clamp(min=0.0)

    if H_out is not None:
        if H_out.ndim == 2:
            ho_diag = torch.diagonal(H_out).detach().to(device=device, dtype=torch.float64).clamp(min=eps)
        else:
            ho_diag = H_out.detach().to(device=device, dtype=torch.float64).reshape(out_dim).clamp(min=eps)
        ho_diag = ho_diag / ho_diag.mean().clamp(min=eps)
    else:
        ho_diag = torch.ones(out_dim, dtype=torch.float64, device=device)

    e_row = ((w64 * w64) * ho_diag.unsqueeze(0)).mean(dim=1)
    zero_col = w64.abs().amax(dim=0) == 0.0
    dead_row = (h_diag <= eps) | (e_row <= eps)

    is_gdn_out = _is_gdn_out_role(role)
    use_vit_sinq = (
        (ArchTrait.SPIKY_VIT in traits)
        and (ArchTrait.SPARSE_MOE not in traits)
        and (float(block_energy_ratio) >= 2.0)
        and (not is_gdn_out)
    )

    if is_gdn_out:
        branch = "gdn_out_rms_equalize"
        out_scales_mode = "always"
        su_mag = torch.rsqrt(h_diag.clamp(min=eps))
        alive = ~dead_row
        if bool(alive.any()):
            rms_u = torch.sqrt((su_mag[alive] * su_mag[alive]).mean().clamp(min=eps))
            su_mag = su_mag / rms_u
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))
    elif use_vit_sinq:
        branch = "vit_damped_sinq"
        out_scales_mode = "yaqa" if H_out is not None else "auto"
        alpha = 0.85
        max_scale = 32.0
        su_mag = torch.ones(in_dim, dtype=torch.float64, device=device)
        sv_mag = torch.ones(out_dim, dtype=torch.float64, device=device)
        alive_col = ~zero_col
        for _ in range(5):
            w_cur = w64 / (su_mag.unsqueeze(1) * sv_mag.clamp(min=eps).unsqueeze(0))
            r_rms = torch.sqrt((w_cur * w_cur).mean(dim=1).clamp(min=eps))
            r_geom = torch.exp(torch.log(r_rms).mean())
            su_mag = (su_mag * (r_rms / r_geom.clamp(min=eps)).pow(alpha)).clamp(1.0 / max_scale, max_scale)

            w_cur = w64 / (su_mag.unsqueeze(1) * sv_mag.clamp(min=eps).unsqueeze(0))
            c_rms = torch.sqrt((w_cur * w_cur).mean(dim=0).clamp(min=eps))
            if bool(alive_col.any()):
                c_geom = torch.exp(torch.log(c_rms[alive_col]).mean())
                sv_mag = (sv_mag * (c_rms / c_geom.clamp(min=eps)).pow(alpha)).clamp(1.0 / max_scale, max_scale)
        # Scale sv_mag to match residual weight magnitude.
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))
    else:
        branch = "eh14_global"
        out_scales_mode = "yaqa" if H_out is not None else "auto"
        su_mag = (e_row.clamp(min=eps) / h_diag.clamp(min=eps)).pow(0.25)
        alive = ~dead_row
        if bool(alive.any()):
            geom_u = torch.exp(torch.log(su_mag[alive].clamp(min=eps)).mean())
            su_mag = su_mag / geom_u.clamp(min=eps)
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))

    # Universal guard 1: dead-row / dead-col 0.10 relative floor (NO hard min-normal clamp),
    # and exact sv = 0 on exact zero columns.
    alive_row = ~dead_row
    if bool(alive_row.any()):
        u_floor = 0.10 * float(torch.median(su_mag[alive_row]).item())
        su_mag = torch.where(dead_row, torch.full_like(su_mag, max(u_floor, eps)), su_mag.clamp(min=max(u_floor, eps)))
    else:
        su_mag = torch.ones_like(su_mag)

    alive_col = ~zero_col
    if bool(alive_col.any()):
        v_med = float(torch.median(sv_mag[alive_col]).item())
        v_floor = 0.10 * v_med
        sv_mag = torch.where(alive_col, sv_mag.clamp(min=max(v_floor, eps)), torch.zeros_like(sv_mag))
    else:
        sv_mag = torch.zeros_like(sv_mag)

    # Universal guard 2: symmetric RMS gauge balance (without hard min-normal clamp).
    if bool(alive_col.any()):
        rms_u = max(float(torch.sqrt((su_mag * su_mag).mean()).item()), eps)
        rms_v = max(float(torch.sqrt((sv_mag[alive_col] * sv_mag[alive_col]).mean()).item()), eps)
        g = math.sqrt(rms_v / rms_u)
        su_mag = su_mag * g
        sv_mag = torch.where(alive_col, sv_mag / g, torch.zeros_like(sv_mag))

    # Universal guard 3: FP16 activation overflow clamp |suh| * max|x| < 16376.
    overflow_clamped = 0
    if x_max_abs is not None:
        xmax = x_max_abs.detach().to(device=device, dtype=torch.float64).reshape(in_dim).abs()
        # Leave small FP16 rounding margin below 16376.0 so post-cast |suh| * max|x| < 16376.
        max_allowed = (FP16_OVERFLOW_LIMIT * 0.999) / xmax.clamp(min=eps)
        clamped_mask = su_mag > max_allowed
        overflow_clamped = int(clamped_mask.sum().item())
        if overflow_clamped > 0:
            su_mag = torch.minimum(su_mag, max_allowed)

    had_applied = bool(had_r_fn is not None)

    s_u = torch.where(su_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)
    s_v = torch.where(sv_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)

    su_fp16 = (su_mag * s_u).to(torch.float16)
    sv_fp16 = (sv_mag * s_v).to(torch.float16)
    if bool(zero_col.any()):
        sv_fp16[zero_col] = 0.0

    # Re-verify strict FP16 overflow guard after float16 rounding.
    if x_max_abs is not None:
        xmax32 = x_max_abs.detach().to(device=device, dtype=torch.float32).reshape(in_dim).abs()
        prod = su_fp16.abs().to(torch.float32) * xmax32
        over = prod >= FP16_OVERFLOW_LIMIT
        if bool(over.any()):
            safe_mag = torch.floor((FP16_OVERFLOW_LIMIT * 0.995) / xmax32[over].clamp(min=1e-12) * 1024.0) / 1024.0
            su_fp16[over] = (safe_mag * s_u[over].to(torch.float32)).to(torch.float16)

    meta = {
        "branch": branch,
        "out_scales_mode": out_scales_mode,
        "overflow_clamped_count": overflow_clamped,
        "dead_row_count": int(dead_row.sum().item()),
        "zero_col_count": int(zero_col.sum().item()),
        "had_applied": had_applied,
    }
    return su_fp16, sv_fp16, meta


def compute_block16_hot_first_order(
    H_damped: torch.Tensor,
    role: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pre-LDL block-16 hot-first permutation (descending diagonal block-16 energy).

    Synergy X1 saturation rule: returns identity permutation on `gdn_out`.
    Returns `(perm, inv_perm)` of length `n`.
    """
    n = H_damped.shape[0]
    device = H_damped.device
    ident = torch.arange(n, dtype=torch.long, device=device)
    if _is_gdn_out_role(role) or n < 16:
        return ident, ident.clone()

    diag = (
        torch.diagonal(H_damped.detach().to(torch.float64)).abs()
        if H_damped.ndim == 2
        else H_damped.detach().to(torch.float64).reshape(n).abs()
    )
    n_blocks = n // 16
    n_full = n_blocks * 16
    block_e = diag[:n_full].reshape(n_blocks, 16).sum(dim=1)
    block_order = torch.argsort(block_e, descending=True, stable=True)
    offsets = torch.arange(16, dtype=torch.long, device=device)
    perm_full = (block_order.unsqueeze(1) * 16 + offsets.unsqueeze(0)).reshape(-1)
    if n_full < n:
        perm = torch.cat([perm_full, torch.arange(n_full, n, dtype=torch.long, device=device)], dim=0)
    else:
        perm = perm_full
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


def _kronecker_loss(
    w_tgt: torch.Tensor,
    q: torch.Tensor,
    h_in: torch.Tensor,
    h_out: torch.Tensor | None,
    su: torch.Tensor,
    sv: torch.Tensor,
) -> float:
    e = (su.unsqueeze(1) * q) * sv.unsqueeze(0) - w_tgt
    he = h_in @ e
    if h_out is None:
        return float((e * he).sum().item())
    if h_out.ndim == 1:
        return float(((e * he) * h_out.unsqueeze(0)).sum().item())
    return float((he * (e @ h_out)).sum().item())


def refit_scales_kronecker_fp16(
    W_tgt: torch.Tensor,
    Q: torch.Tensor,
    H_in: torch.Tensor,
    H_out: torch.Tensor | None,
    su: torch.Tensor,
    sv: torch.Tensor,
    rounds: int = 2,
    su_max_abs: torch.Tensor | float | None = None,
    zero_v: torch.Tensor | None = None,
    enable_ulp_quadratic_refit: bool = True,
    return_losses: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """Exact multi-round H_out-coupled FP16 scale refit (one-way post-LDLQ boundary).

    Minimizes tr((diag(su) Q diag(sv) - W_tgt)^T H_in (diag(su) Q diag(sv) - W_tgt) H_out)
    in FP64/FP32, enforces `su_max_abs` and `zero_v`, casts to FP16, and guarantees monotonic
    non-increase of the exact Kronecker objective.
    """
    device = W_tgt.device
    in_dim, out_dim = W_tgt.shape
    work_dtype = torch.float32 if device.type == "cuda" else torch.float64

    w_w = W_tgt.detach().to(work_dtype)
    q_w = Q.detach().to(device=device, dtype=work_dtype)

    hin_w = H_in.detach().to(device=device, dtype=work_dtype)
    if hin_w.ndim == 1:
        hin_w = torch.diag(hin_w)
    hin_w = 0.5 * (hin_w + hin_w.T)

    hout_sqrt: torch.Tensor | None = None
    if H_out is None:
        hout_w = None
    else:
        hout_w = H_out.detach().to(device=device, dtype=work_dtype)
        if hout_w.ndim == 2:
            hout_w = 0.5 * (hout_w + hout_w.T)
        elif hout_w.ndim == 1:
            hout_sqrt = hout_w.clamp(min=0.0).sqrt()

    if su_max_abs is None:
        su_cap = None
    elif isinstance(su_max_abs, (int, float)):
        su_cap = torch.full((in_dim,), float(su_max_abs), dtype=work_dtype, device=device)
    else:
        su_cap = su_max_abs.detach().to(device=device, dtype=work_dtype).reshape(in_dim).abs()

    zv_mask = None if zero_v is None else zero_v.detach().to(device=device, dtype=torch.bool).reshape(out_dim)

    def _project_fp16(u_vec: torch.Tensor, v_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u_c = u_vec.clone()
        v_c = v_vec.clone()
        if su_cap is not None:
            u_c = torch.clamp(u_c, min=-su_cap, max=su_cap)
        if zv_mask is not None:
            v_c = torch.where(zv_mask, torch.zeros_like(v_c), v_c)
        u16 = u_c.to(torch.float16)
        v16 = v_c.to(torch.float16)
        if su_cap is not None:
            over = u16.abs().to(work_dtype) > su_cap
            if bool(over.any()):
                clipped = torch.sign(u_c[over]) * (su_cap[over] * 0.999)
                u16[over] = clipped.to(torch.float16)
        if zv_mask is not None:
            v16[zv_mask] = 0.0
        return u16, v16

    best_su16, best_sv16 = _project_fp16(
        su.detach().to(device=device, dtype=work_dtype).reshape(in_dim),
        sv.detach().to(device=device, dtype=work_dtype).reshape(out_dim),
    )
    hw = hin_w @ w_w
    init_loss = _kronecker_loss(w_w, q_w, hin_w, hout_w, best_su16.to(work_dtype), best_sv16.to(work_dtype))
    best_loss = init_loss

    cur_su = best_su16.to(work_dtype)
    cur_sv = best_sv16.to(work_dtype)

    for _ in range(max(0, int(rounds))):
        # Step A: exact closed-form su update given cur_sv.
        if hout_w is None:
            b_ho = q_w * cur_sv.unsqueeze(0)
            g_b = b_ho @ b_ho.T
        elif hout_sqrt is not None:
            b_s = q_w * (cur_sv * hout_sqrt).unsqueeze(0)
            g_b = b_s @ b_s.T
            b_ho = b_s * hout_sqrt.unsqueeze(0)
            del b_s
        else:
            b_mat = q_w * cur_sv.unsqueeze(0)
            b_ho = b_mat @ hout_w
            g_b = b_ho @ b_mat.T
            del b_mat
        a_u = hin_w * g_b
        del g_b
        a_u = 0.5 * (a_u + a_u.T)
        rhs_u = (b_ho * hw).sum(dim=1)
        del b_ho
        ridge_u = max(1e-6 * float(a_u.diagonal().abs().mean().item()), 1e-12)
        a_u.diagonal().add_(ridge_u)
        try:
            l_u, info_u = torch.linalg.cholesky_ex(a_u)
            if int(info_u.item()) == 0:
                su_next = torch.cholesky_solve(rhs_u.unsqueeze(-1), l_u).squeeze(-1)
            else:
                su_next = torch.linalg.solve(a_u, rhs_u)
            del l_u, info_u
        except RuntimeError:
            su_next = cur_su
        del a_u, rhs_u
        if su_cap is not None:
            su_next = torch.clamp(su_next, min=-su_cap, max=su_cap)
        cur_su = su_next

        # Step B: exact closed-form sv update given cur_su.
        c_mat = cur_su.unsqueeze(1) * q_w
        hc = hin_w @ c_mat
        if hout_w is not None and hout_w.ndim == 2:
            g_c = c_mat.T @ hc
            m_cw = hc.T @ w_w
            a_v = hout_w * g_c
            a_v = 0.5 * (a_v + a_v.T)
            rhs_v = (hout_w * m_cw).sum(dim=1)
            del g_c, m_cw
            ridge_v = max(1e-6 * float(a_v.diagonal().abs().mean().item()), 1e-12)
            a_v.diagonal().add_(ridge_v)
            try:
                l_v, info_v = torch.linalg.cholesky_ex(a_v)
                if int(info_v.item()) == 0:
                    sv_next = torch.cholesky_solve(rhs_v.unsqueeze(-1), l_v).squeeze(-1)
                else:
                    sv_next = torch.linalg.solve(a_v, rhs_v)
                del l_v, info_v
            except RuntimeError:
                sv_next = cur_sv
            del a_v, rhs_v
            sv_ulp_cand = None
        else:
            # Diagonal H_out (or identity) decouples output columns exactly.
            num_v = (c_mat * hw).sum(dim=0)
            den_v = (c_mat * hc).sum(dim=0)
            sv_next = torch.where(den_v > 1e-12, num_v / den_v.clamp(min=1e-12), cur_sv)
            sv_ulp_cand = (
                _select_optimal_fp16_ulp_1d(sv_next, den_v, num_v)
                if enable_ulp_quadratic_refit
                else None
            )
            if sv_ulp_cand is not None and zv_mask is not None:
                sv_ulp_cand = torch.where(zv_mask, torch.zeros_like(sv_ulp_cand), sv_ulp_cand)

        if zv_mask is not None:
            sv_next = torch.where(zv_mask, torch.zeros_like(sv_next), sv_next)
        cur_sv = sv_next

        cand_su16, cand_sv16 = _project_fp16(cur_su, cur_sv)
        cand_loss = _kronecker_loss(w_w, q_w, hin_w, hout_w, cand_su16.to(work_dtype), cand_sv16.to(work_dtype))
        if sv_ulp_cand is not None:
            ulp_loss = _kronecker_loss(w_w, q_w, hin_w, hout_w, cand_su16.to(work_dtype), sv_ulp_cand.to(work_dtype))
            if ulp_loss < cand_loss:
                cand_sv16 = sv_ulp_cand
                cand_loss = ulp_loss
        del c_mat, hc
        if cand_loss <= best_loss:
            best_loss = cand_loss
            best_su16 = cand_su16
            best_sv16 = cand_sv16
            cur_su = best_su16.to(work_dtype)
            cur_sv = best_sv16.to(work_dtype)

    if return_losses:
        if hout_w is None:
            den_loss = float((w_w * hw).sum().item())
        elif hout_w.ndim == 1:
            den_loss = float(((w_w * hw) * hout_w.unsqueeze(0)).sum().item())
        else:
            den_loss = float((hw * (w_w @ hout_w)).sum().item())
        return best_su16, best_sv16, float(init_loss), float(best_loss), float(den_loss)
    return best_su16, best_sv16


def refit_scales_kronecker_batch_fp16(
    W_batch: torch.Tensor,
    Q_batch: torch.Tensor,
    H_in_batch: torch.Tensor,
    H_out_diag_batch: torch.Tensor,
    su_batch: torch.Tensor,
    sv_batch: torch.Tensor,
    *,
    rounds: int = 2,
    su_max_abs_batch: torch.Tensor | None = None,
    enable_ulp_quadratic_refit: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[float], list[float], list[float]]:
    """Batched exact 1D-H_out FP16 Kronecker scale refit using batched bmm + batched cholesky_ex.

    Algebraically identical to calling `refit_scales_kronecker_fp16` per tensor for 1D `out_hessian_diag`.
    Accepts `W_batch, Q_batch: [B, K, N]`, `H_in_batch: [B, K, K]` or `[1, K, K]`,
    `H_out_diag_batch: [B, N]`, `su_batch: [B, K]`, `sv_batch: [B, N]`.
    Returns `(best_su16 [B, K], best_sv16 [B, N], init_losses, best_losses, den_losses)`.
    """
    device = W_batch.device
    bsz, in_dim, out_dim = W_batch.shape
    work_dtype = torch.float32 if device.type == "cuda" else torch.float64

    w_b = W_batch.detach().to(device=device, dtype=work_dtype)
    q_b = Q_batch.detach().to(device=device, dtype=work_dtype)
    h_b = H_in_batch.detach().to(device=device, dtype=work_dtype)
    if h_b.ndim == 2:
        h_b = h_b.unsqueeze(0)
    h_b = 0.5 * (h_b + h_b.transpose(-1, -2))
    ho_b = H_out_diag_batch.detach().to(device=device, dtype=work_dtype).reshape(bsz, out_dim)
    ho_sqrt = ho_b.clamp(min=0.0).sqrt()

    su_cap = (
        None
        if su_max_abs_batch is None
        else su_max_abs_batch.detach().to(device=device, dtype=work_dtype).reshape(bsz, in_dim).abs()
    )

    def _project_fp16_b(u_vec: torch.Tensor, v_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u_c = u_vec if su_cap is None else torch.clamp(u_vec, min=-su_cap, max=su_cap)
        u16 = u_c.to(torch.float16)
        v16 = v_vec.to(torch.float16)
        if su_cap is not None:
            over = u16.abs().to(work_dtype) > su_cap
            if bool(over.any()):
                clipped = (torch.sign(u_c) * (su_cap * 0.999)).to(torch.float16)
                u16 = torch.where(over, clipped, u16)
        return u16, v16

    def _batch_loss(u_w: torch.Tensor, v_w: torch.Tensor) -> torch.Tensor:
        e = (u_w.unsqueeze(2) * q_b) * v_w.unsqueeze(1) - w_b
        he = torch.matmul(h_b, e)
        return ((e * he) * ho_b.unsqueeze(1)).sum(dim=(1, 2))

    best_su16, best_sv16 = _project_fp16_b(
        su_batch.detach().to(device=device, dtype=work_dtype).reshape(bsz, in_dim),
        sv_batch.detach().to(device=device, dtype=work_dtype).reshape(bsz, out_dim),
    )
    hw_b = torch.matmul(h_b, w_b)
    den_loss_b = ((w_b * hw_b) * ho_b.unsqueeze(1)).sum(dim=(1, 2))
    init_loss_b = _batch_loss(best_su16.to(work_dtype), best_sv16.to(work_dtype))
    best_loss_b = init_loss_b.clone()

    cur_su = best_su16.to(work_dtype)
    cur_sv = best_sv16.to(work_dtype)

    for _ in range(max(0, int(rounds))):
        # Step A: batched exact closed-form su update.
        b_s = q_b * (cur_sv * ho_sqrt).unsqueeze(1)
        g_b = torch.bmm(b_s, b_s.transpose(1, 2))
        b_ho = b_s * ho_sqrt.unsqueeze(1)
        del b_s
        a_u = h_b * g_b
        del g_b
        a_u = 0.5 * (a_u + a_u.transpose(1, 2))
        rhs_u = (b_ho * hw_b).sum(dim=2)
        del b_ho
        ridge_u = (1e-6 * a_u.diagonal(dim1=1, dim2=2).abs().mean(dim=1)).clamp(min=1e-12)
        a_u.diagonal(dim1=1, dim2=2).add_(ridge_u.unsqueeze(1))

        l_u, info_u = torch.linalg.cholesky_ex(a_u)
        su_next = torch.cholesky_solve(rhs_u.unsqueeze(-1), l_u).squeeze(-1)
        if bool((info_u != 0).any()):
            bad_idxs = torch.nonzero(info_u != 0, as_tuple=False).reshape(-1).tolist()
            for bi in bad_idxs:
                try:
                    su_next[bi] = torch.linalg.solve(a_u[bi], rhs_u[bi])
                except RuntimeError:
                    su_next[bi] = cur_su[bi]
        del l_u, info_u, a_u, rhs_u
        if su_cap is not None:
            su_next = torch.clamp(su_next, min=-su_cap, max=su_cap)
        cur_su = su_next

        # Step B: exact decoupled closed-form sv update + FP16 ULP snap.
        c_mat = cur_su.unsqueeze(2) * q_b
        hc = torch.matmul(h_b, c_mat)
        num_v = (c_mat * hw_b).sum(dim=1)
        den_v = (c_mat * hc).sum(dim=1)
        sv_next = torch.where(den_v > 1e-12, num_v / den_v.clamp(min=1e-12), cur_sv)
        sv_ulp_cand = (
            _select_optimal_fp16_ulp_1d(sv_next, den_v, num_v)
            if enable_ulp_quadratic_refit
            else None
        )
        cur_sv = sv_next

        cand_su16, cand_sv16 = _project_fp16_b(cur_su, cur_sv)
        cand_loss = _batch_loss(cand_su16.to(work_dtype), cand_sv16.to(work_dtype))
        if sv_ulp_cand is not None:
            ulp_loss = _batch_loss(cand_su16.to(work_dtype), sv_ulp_cand.to(work_dtype))
            use_ulp = ulp_loss < cand_loss
            cand_sv16 = torch.where(use_ulp.unsqueeze(1), sv_ulp_cand, cand_sv16)
            cand_loss = torch.where(use_ulp, ulp_loss, cand_loss)
        del c_mat, hc

        improved = cand_loss <= best_loss_b
        best_loss_b = torch.where(improved, cand_loss, best_loss_b)
        best_su16 = torch.where(improved.unsqueeze(1), cand_su16, best_su16)
        best_sv16 = torch.where(improved.unsqueeze(1), cand_sv16, best_sv16)
        cur_su = torch.where(improved.unsqueeze(1), best_su16.to(work_dtype), cur_su)
        cur_sv = torch.where(improved.unsqueeze(1), best_sv16.to(work_dtype), cur_sv)

    # Single host sync for all B loss triples.
    packed_losses = torch.stack((init_loss_b, best_loss_b, den_loss_b), dim=0).to(torch.float64).tolist()
    return (
        best_su16,
        best_sv16,
        [float(v) for v in packed_losses[0]],
        [float(v) for v in packed_losses[1]],
        [float(v) for v in packed_losses[2]],
    )


@dataclass(frozen=True, slots=True)
class Exl3HookConfig:
    """Configuration for stock exllamav3 runtime encode hooks."""

    enable_eh14: bool = True
    enable_overflow_guard: bool = True
    enable_kron_refit: bool = True
    enable_gdn_out: bool = True
    enable_sinkhorn_fisher: bool = True
    enforce_gate_up_lockstep: bool = True
    enable_sign_search: bool = True
    sign_search_trials: int = 6
    enable_cholesky_cache: bool = True
    traits: ArchTrait = ArchTrait.NONE
    refit_rounds: int = 2
    overflow_limit: float = FP16_OVERFLOW_LIMIT
    eh14_cond_threshold: float = 1000.0


def _resolve_exl3_convert_module(target_module: Any) -> Any:
    if target_module is not None:
        return target_module
    for mod_name in (
        "exllamav3.modules.quant.exl3_lib.quantize",
        "exllamav3.conversion.convert",
        "exllamav3.conversion.quantize",
    ):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(
        "exllamav3 conversion module not found; pass `target_module` explicitly or install exllamav3."
    )


def _enforce_gate_up_lockstep(bpw_map: dict[str, float]) -> dict[str, float]:
    """Enforce K_gate == K_up hard constraint (exllamav3 Issue #502), including .w1/.w3."""
    out = dict(bpw_map)
    for key, val in list(out.items()):
        if "gate_proj" in key:
            up_key = key.replace("gate_proj", "up_proj")
            if up_key in out and out[up_key] != val:
                locked = max(float(val), float(out[up_key]))
                out[key] = locked
                out[up_key] = locked
        elif key.endswith(".w1") or ".w1." in key:
            up_key = key.replace(".w1", ".w3", 1) if ".w1." in key else f"{key[:-3]}.w3"
            if up_key in out and out[up_key] != val:
                locked = max(float(val), float(out[up_key]))
                out[key] = locked
                out[up_key] = locked
    return out


def _coerce_hout_tensor(ho: Any) -> torch.Tensor | None:
    """Coerce packed 2-sided Hessian handles or oversized 2D H_out into a torch.Tensor for kron_refit."""
    if ho is None:
        return None
    if not isinstance(ho, torch.Tensor):
        diag_fn = getattr(ho, "diag", None)
        if callable(diag_fn):
            ho = diag_fn()
        else:
            return None
    if not isinstance(ho, torch.Tensor):
        return None
    if ho.ndim == 2 and ho.shape[0] > 4096:
        return torch.diagonal(ho).detach().to(torch.float32).contiguous()
    return ho


def _record_su_meta(
    su_t: torch.Tensor,
    quant_args: dict[str, Any],
    *,
    k_dim: int,
    n_dim: int,
) -> None:
    """Stash per-tensor H_out / out_hessian_diag / x_max_abs keyed by su data_ptr for batched refit."""
    h_out = _coerce_hout_tensor(quant_args.get("H_out"))
    ho_diag = _coerce_hout_tensor(quant_args.get("out_hessian_diag"))
    if h_out is None and ho_diag is None:
        h_out = _coerce_hout_tensor(getattr(_TLS, "H_out", None))
    x_max = quant_args.get("x_max_abs")
    if h_out is None and ho_diag is None:
        return
    store: dict[int, tuple[Any, Any, Any, int, int]] | None = getattr(_TLS, "su_meta", None)
    if store is None:
        store = {}
        _TLS.su_meta = store
    ptr = int(su_t.data_ptr())
    store.pop(ptr, None)
    store[ptr] = (h_out, ho_diag, x_max, int(k_dim), int(n_dim))
    while len(store) > 32768:
        oldest = next(iter(store))
        store.pop(oldest, None)


def _pop_su_meta(su_t: torch.Tensor, k_dim: int, n_dim: int) -> tuple[Any, Any]:
    """Pop matching (ho, x_max_abs) for su_t if recorded by _wrapped_regularize."""
    store: dict[int, tuple[Any, Any, Any, int, int]] | None = getattr(_TLS, "su_meta", None)
    if not store:
        return None, None
    rec = store.pop(int(su_t.data_ptr()), None)
    if rec is None:
        return None, None
    h_out, ho_diag, x_max, rec_k, rec_n = rec
    if rec_k != int(k_dim) or rec_n != int(n_dim):
        return None, None
    ho = h_out if h_out is not None else ho_diag
    return _coerce_hout_tensor(ho), x_max


def _try_kron_refit_single(
    w_t: torch.Tensor,
    q_t: torch.Tensor,
    h_t: torch.Tensor,
    su_t: torch.Tensor,
    sv_t: torch.Tensor,
    ho: Any,
    x_max: Any,
    *,
    rounds: int,
    active_cfg: Exl3HookConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """Try multiplicative Kronecker FP16 scale refit on one tensor; return None on skip/no-gain."""
    ho_t = _coerce_hout_tensor(ho)
    if ho_t is None or ho_t.shape[0] != w_t.shape[1] or w_t.numel() * 4 > 1_500_000_000:
        return None
    ho = ho_t
    k_dim, n_dim = w_t.shape
    work_dt = torch.float32 if (q_t.device.type == "cuda" and max(k_dim, n_dim) > 512) else torch.float64
    su_max_abs: torch.Tensor | None = None
    if active_cfg.enable_overflow_guard and isinstance(x_max, torch.Tensor) and x_max.numel() == k_dim:
        xmax_f = x_max.detach().to(device=q_t.device, dtype=work_dt).reshape(k_dim).abs()
        su_abs = su_t.detach().to(device=q_t.device, dtype=work_dt).reshape(k_dim).abs().clamp(min=1e-12)
        su_max_abs = ((active_cfg.overflow_limit * 0.995) / xmax_f.clamp(min=1e-12)) / su_abs
    r_ones = torch.ones((k_dim,), dtype=work_dt, device=q_t.device)
    c_ones = torch.ones((n_dim,), dtype=work_dt, device=q_t.device)
    try:
        res_refit = refit_scales_kronecker_fp16(
            w_t, q_t, h_t, ho, r_ones, c_ones, rounds=rounds, su_max_abs=su_max_abs, return_losses=True
        )
        r_16, c_16, e_before, e_after, den_raw = res_refit  # type: ignore[misc]
        if e_after <= e_before and bool((r_16 > 0).all()) and bool((c_16 > 0).all()):
            den_e = max(den_raw, 1e-30)
            su_f = su_t.detach().to(device=q_t.device, dtype=torch.float32).reshape(k_dim)
            sv_f = sv_t.detach().to(device=q_t.device, dtype=torch.float32).reshape(n_dim)
            r_f = r_16.to(device=q_t.device, dtype=torch.float32).reshape(k_dim)
            c_f = c_16.to(device=q_t.device, dtype=torch.float32).reshape(n_dim)
            # Snap stored suh/svh directly to FP16 so quantized scales match the effective multiplier.
            su_16 = (su_f * r_f).to(torch.float16).to(torch.float32)
            sv_16 = (sv_f * c_f).to(torch.float16).to(torch.float32)
            r_eff = torch.where(su_f.abs() > 1e-12, su_16 / su_f.clamp(min=1e-12).copysign(su_f), r_f)
            c_eff = torch.where(sv_f.abs() > 1e-12, sv_16 / sv_f.clamp(min=1e-12).copysign(sv_f), c_f)
            if not (bool((r_eff > 0).all()) and bool((c_eff > 0).all())):
                r_eff, c_eff = r_f, c_f
                su_16, sv_16 = su_f * r_f, sv_f * c_f
            q_new = (
                q_t
                * r_eff.to(device=q_t.device, dtype=q_t.dtype).view(k_dim, 1)
                * c_eff.to(device=q_t.device, dtype=q_t.dtype).view(1, n_dim)
            )
            su_new = su_16.to(device=su_t.device, dtype=su_t.dtype).view(su_t.shape)
            sv_new = sv_16.to(device=sv_t.device, dtype=sv_t.dtype).view(sv_t.shape)
            return q_new, su_new, sv_new, float(e_before / den_e), float(e_after / den_e)
    except RuntimeError:
        return None
    return None


def install_exl3_hooks(
    config: Exl3HookConfig | None = None,
    *,
    target_module: Any = None,
    role_resolver: Callable[[str], str] | None = None,
) -> dict[str, bool]:
    """Thread-safely install pack-llama v2 runtime hooks onto stock exllamav3 convert module.

    Hooks `regularize`, `refit_scales`, `refit_scales_batch`, `quantize_tiles`, and
    Cholesky/LDL caches when present on `target_module`.
    Idempotent: re-installing updates configuration without double-wrapping original functions.
    """
    cfg = config or Exl3HookConfig()
    mod = _resolve_exl3_convert_module(target_module)
    mod_id = id(mod)

    with _HOOK_LOCK:
        entry = _ACTIVE_HOOKS.get(mod_id)
        if entry is None:
            originals: dict[str, Any] = {}
            for name in (
                "regularize",
                "refit_scales",
                "refit_scales_batch",
                "quantize_tiles",
                "cholesky_H",
                "prepare_H",
                "scaled_ldl",
            ):
                if hasattr(mod, name):
                    originals[name] = getattr(mod, name)
            entry = {
                "module": mod,
                "originals": originals,
                "config": cfg,
                "cholesky_cache": CholeskyCache(),
                "calls": {
                    "regularize_eh14": 0,
                    "regularize_orig": 0,
                    "refit_kron": 0,
                    "kron_refit_batch": 0,
                    "sign_search": 0,
                },
            }
            _ACTIVE_HOOKS[mod_id] = entry
        else:
            entry["config"] = cfg
            originals = entry["originals"]

        hooked: dict[str, bool] = {
            "regularize": False,
            "refit_scales": False,
            "refit_scales_batch": False,
            "quantize_tiles": False,
            "cholesky_cache": False,
            "cuda_patch_marker": bool(PATCH_MARKER),
        }

        if "regularize" in originals:
            orig_regularize = originals["regularize"]

            def _wrapped_regularize(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                role = str(kwargs.get("role", ""))
                if not role and role_resolver is not None and "name" in kwargs:
                    role = role_resolver(str(kwargs["name"]))

                # Real stock exllamav3 v1.7.5 positional signature:
                # regularize(weight, su, sv, quant_args, verbose, H_diag, pb, skip_g_scale=False, q_fallback=False)
                is_pos_exl3 = (
                    len(args) >= 6
                    and isinstance(args[0], torch.Tensor)
                    and isinstance(args[3], dict)
                    and isinstance(args[5], torch.Tensor)
                )
                if is_pos_exl3:
                    weight = args[0]
                    su_in = args[1]
                    sv_in = args[2]
                    quant_args = args[3]
                    if quant_args.get("out_hessian_diag") is not None:
                        _TLS.out_hessian_diag = quant_args.get("out_hessian_diag")
                    if quant_args.get("H_out") is not None:
                        _TLS.H_out = quant_args.get("H_out")
                    if quant_args.get("x_max_abs") is not None:
                        _TLS.x_max_abs = quant_args.get("x_max_abs")

                    had_k = int(getattr(mod, "had_k", 128))
                    had_n = int(getattr(mod, "had_n", 128))
                    if (
                        active_cfg.enable_sign_search
                        and active_cfg.sign_search_trials > 1
                        and weight.ndim == 2
                        and weight.shape[0] % had_k == 0
                        and weight.shape[1] % had_n == 0
                    ):
                        # Evaluate kurtosis on row/col-normalized weights so sign search reflects post-scale geometry.
                        w_ss = weight.detach().to(torch.float32)
                        r_sc = w_ss.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-6)
                        c_sc = (w_ss / r_sc).square().mean(dim=0, keepdim=True).sqrt().clamp(min=1e-6)
                        w_norm = w_ss / (r_sc * c_sc)
                        su_cand, sv_cand, _ss_meta = select_low_kurtosis_hadamard_signs(
                            w_norm,
                            su_in,
                            sv_in,
                            had_k=had_k,
                            had_n=had_n,
                            num_trials=int(active_cfg.sign_search_trials),
                            seed=int(quant_args.get("seed", 0)),
                        )
                        if bool(quant_args.get("scaled_hessian", True)):
                            su_in = su_cand
                        sv_in = sv_cand
                        # Propagate sign-searched su_in/sv_in even if falling through to orig_regularize.
                        args = (args[0], su_in, sv_in, *args[3:])
                        entry["calls"]["sign_search"] = entry["calls"].get("sign_search", 0) + 1

                if (
                    active_cfg.enable_eh14
                    and is_pos_exl3
                    and hasattr(mod, "block_rms")
                    and hasattr(mod, "blockwise_preapply_had_r_")
                    and hasattr(mod, "blockwise_preapply_had_l_")
                ):
                    weight = args[0]
                    su_in = args[1]
                    sv_in = args[2]
                    quant_args = args[3]
                    verbose = bool(args[4])
                    H_diag = args[5]
                    pb = args[6] if len(args) >= 7 else kwargs.get("pb")
                    skip_g_scale = bool(args[7]) if len(args) >= 8 else bool(kwargs.get("skip_g_scale", False))
                    q_fallback = bool(args[8]) if len(args) >= 9 else bool(kwargs.get("q_fallback", False))
                    had_k = int(getattr(mod, "had_k", 128))
                    had_n = int(getattr(mod, "had_n", 128))

                    if not q_fallback and H_diag.numel() == weight.shape[0]:
                        hc_cache: dict[tuple[Any, ...], float] = entry.setdefault("h_cond_cache", {})
                        hc_ver = -1 if H_diag.is_inference() else int(H_diag._version)
                        hc_key = (int(H_diag.data_ptr()), tuple(H_diag.shape), str(H_diag.device), hc_ver, id(H_diag))
                        h_cond = hc_cache.get(hc_key)
                        if h_cond is None:
                            h_chk = H_diag.detach().to(torch.float32).clamp(min=1e-12)
                            h_cond = float((h_chk.max() / h_chk.median().clamp(min=1e-12)).item())
                            if len(hc_cache) >= 64:
                                hc_cache.clear()
                            hc_cache[hc_key] = h_cond
                        use_eh14 = _is_gdn_out_role(role) or (h_cond >= active_cfg.eh14_cond_threshold)
                        if not use_eh14 and weight.ndim == 2:
                            # Cauchy-Schwarz optimality ratio: (mean(sqrt(e*h)))^2 / mean(e*h) <= 0.92.
                            e_chk = weight.detach().to(torch.float32).square().mean(dim=1).clamp(min=1e-12)
                            h_chk = H_diag.detach().to(device=weight.device, dtype=torch.float32).clamp(min=1e-12)
                            eh = e_chk * h_chk
                            cs_ratio = float(((eh.sqrt().mean().square()) / eh.mean().clamp(min=1e-30)).item())
                            if cs_ratio <= 0.92:
                                use_eh14 = True
                    else:
                        use_eh14 = False

                    if use_eh14:
                        codebook_scale = float(getattr(mod, "codebook_scale", 1.00031))
                        force_out_scales = quant_args.get("apply_out_scales")
                        quant_args["out_scales_hessian"] = False
                        apply_out_scales = True if force_out_scales is None else bool(force_out_scales)

                        out_channel_scales = mod.block_rms(weight, dim=0, keepdim=True)
                        mean_out = float(out_channel_scales.mean().item())
                        if mean_out > 1e-30:
                            out_channel_scales = out_channel_scales / mean_out
                            quant_args["zeros"] = False
                            out_hessian_diag = quant_args.get("out_hessian_diag")
                            out_sensitivity = quant_args.get("out_sensitivity")
                            if out_hessian_diag is not None and force_out_scales is None and hasattr(mod, "sensitivity_out_scales"):
                                h_scales = mod.sensitivity_out_scales(out_channel_scales, out_hessian_diag)
                                if h_scales is not None:
                                    out_channel_scales = h_scales
                                    quant_args["out_scales_hessian"] = True
                            elif out_sensitivity is not None and force_out_scales is None and hasattr(mod, "out_scales_ratio"):
                                ratio = mod.out_scales_ratio(out_channel_scales, out_sensitivity)
                                max_ratio = float(getattr(mod, "out_scales_max_ratio", 1.05))
                                if ratio is not None:
                                    apply_out_scales = ratio <= max_ratio
                        else:
                            quant_args["zeros"] = True
                            if force_out_scales is not None:
                                apply_out_scales = True

                        zero_out_scales = out_channel_scales.abs() < 1e-30
                        sv = sv_in
                        if apply_out_scales:
                            out_channel_scales = out_channel_scales.clone()
                            out_channel_scales[zero_out_scales] = 0.1
                            sv = (sv * out_channel_scales + 1e-10).to(torch.float16).float()
                            sv = torch.where(zero_out_scales, torch.ones_like(sv), sv)

                        weight /= sv
                        if apply_out_scales:
                            sv = sv.clone()
                            sv[zero_out_scales] = 0.0

                        # After dividing by YAQA sv, right-Hadamard mixes columns uniformly, so
                        # row energy e_u is unweighted post-sv mean square (do not double-count ho_w).
                        e_u = weight.float().square().mean(dim=1, keepdim=True)

                        mod.blockwise_preapply_had_r_(weight, had_n)

                        rms_ref = mod.block_rms(weight, dim=1, keepdim=True)
                        h_d = H_diag.detach().to(device=weight.device, dtype=torch.float32).clamp(min=1e-12)
                        h_norm = (h_d / h_d.mean().clamp(min=1e-12) + 0.02).view(-1, 1)
                        in_channel_scales = (e_u.clamp(min=1e-30) / h_norm).pow(0.25)
                        # Match global mean magnitude to block_rms and bound relative ratio to [0.4, 2.5].
                        valid_rows = e_u >= 1e-30
                        if bool(valid_rows.any()):
                            scale_match = rms_ref[valid_rows].mean().clamp(min=1e-12) / in_channel_scales[valid_rows].mean().clamp(min=1e-12)
                            in_channel_scales = in_channel_scales * scale_match
                            rel = (in_channel_scales / rms_ref.clamp(min=1e-12)).clamp(min=0.4, max=2.5)
                            in_channel_scales = rel * rms_ref
                        in_channel_scales[~valid_rows] = 0.1

                        su = (su_in * in_channel_scales / (-codebook_scale) + 1e-10).float()
                        if active_cfg.enable_overflow_guard:
                            x_max_abs = quant_args.get("x_max_abs")
                            if isinstance(x_max_abs, torch.Tensor):
                                xmax = x_max_abs.detach().to(device=su.device, dtype=torch.float32).abs().view(-1, 1)
                            else:
                                # Conservative 12-sigma upper bound from H_diag when x_max_abs is absent
                                xmax = (h_d.sqrt() * 12.0).view(-1, 1)
                            su_lim = (active_cfg.overflow_limit * 0.995) / xmax.clamp(min=1e-12)
                            su = torch.clamp(su, min=-su_lim, max=su_lim)
                        su = su.to(torch.float16).float()
                        su = torch.where(su.abs() < 1e-12, torch.full_like(su, 1e-4), su)

                        weight /= su
                        mod.blockwise_preapply_had_l_(weight, had_k)

                        if not skip_g_scale and hasattr(mod, "g_scale_gss"):
                            g_scale, mse_scale = mod.g_scale_gss(weight, False, quant_args, pb=pb)
                        else:
                            g_scale = 1.0
                            mse_scale = None
                        weight *= g_scale
                        su = (su / g_scale).to(torch.float16).float()

                        if verbose:
                            print(f"     - [pack-llama (e/h)^1/4] su/sv std: {su.std().item():.6f}   {sv.std().item():.6f}")
                            print(f"     - global scale: {g_scale:.6f}")
                            if mse_scale is not None:
                                print(f"     - sample mse: {mse_scale.item():.6f}")
                            print(f"     - apply_out_scales: {apply_out_scales}")

                        _record_su_meta(
                            su,
                            quant_args,
                            k_dim=weight.shape[0],
                            n_dim=weight.shape[1],
                        )
                        entry["calls"]["regularize_eh14"] += 1
                        return apply_out_scales, weight, g_scale, su, sv

                # GDN out_proj multiplicative diagonal damping hook.
                if active_cfg.enable_gdn_out and _is_gdn_out_role(role) and "H" in kwargs and isinstance(kwargs["H"], torch.Tensor):
                    kwargs["H"] = apply_gdn_diag_damping(kwargs["H"])

                if (
                    active_cfg.enable_eh14
                    and "W" in kwargs
                    and "H" in kwargs
                    and "su_sign" in kwargs
                    and "sv_sign" in kwargs
                ):
                    x_max = kwargs.get("x_max_abs") if active_cfg.enable_overflow_guard else None
                    su, sv, meta = compute_eh14_scales_with_guards(
                        kwargs["W"],
                        kwargs["H"],
                        kwargs.get("H_out"),
                        kwargs["su_sign"],
                        kwargs["sv_sign"],
                        kwargs.get("had_r_fn"),
                        x_max_abs=x_max,
                        role=role,
                        traits=active_cfg.traits,
                        block_energy_ratio=float(kwargs.get("block_energy_ratio", 1.0)),
                    )
                    entry["calls"]["regularize_eh14"] += 1
                    return su, sv, meta

                entry["calls"]["regularize_orig"] += 1
                res = orig_regularize(*args, **kwargs)
                if (
                    isinstance(res, tuple)
                    and len(res) >= 4
                    and isinstance(res[3], torch.Tensor)
                    and len(args) >= 4
                    and isinstance(args[0], torch.Tensor)
                    and isinstance(args[3], dict)
                    and args[0].ndim == 2
                ):
                    _record_su_meta(
                        res[3],
                        args[3],
                        k_dim=args[0].shape[0],
                        n_dim=args[0].shape[1],
                    )
                if (
                    active_cfg.enable_overflow_guard
                    and isinstance(res, tuple)
                    and len(res) >= 2
                    and isinstance(res[0], torch.Tensor)
                    and "x_max_abs" in kwargs
                    and kwargs["x_max_abs"] is not None
                ):
                    su_t = res[0]
                    xmax = kwargs["x_max_abs"].detach().to(device=su_t.device, dtype=torch.float32).abs()
                    limit = (active_cfg.overflow_limit * 0.995) / xmax.clamp(min=1e-12)
                    su_clamped = torch.clamp(su_t.to(torch.float32), min=-limit, max=limit).to(su_t.dtype)
                    return (su_clamped, *res[1:])
                return res

            mod.regularize = _wrapped_regularize
            hooked["regularize"] = True

        if "refit_scales" in originals:
            orig_refit = originals["refit_scales"]

            def _wrapped_refit_scales(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                if (
                    active_cfg.enable_kron_refit
                    and all(k in kwargs for k in ("W_tgt", "Q", "H_in", "su", "sv"))
                ):
                    entry["calls"]["kron_refit"] = entry["calls"].get("kron_refit", 0) + 1
                    return refit_scales_kronecker_fp16(
                        kwargs["W_tgt"],
                        kwargs["Q"],
                        kwargs["H_in"],
                        kwargs.get("H_out"),
                        kwargs["su"],
                        kwargs["sv"],
                        rounds=int(kwargs.get("rounds", active_cfg.refit_rounds)),
                        su_max_abs=kwargs.get("su_max_abs"),
                        zero_v=kwargs.get("zero_v"),
                    )
                ho = getattr(_TLS, "H_out", None)
                if ho is None:
                    ho = getattr(_TLS, "out_hessian_diag", None)
                x_max_tls = getattr(_TLS, "x_max_abs", None)
                _TLS.H_out = None
                _TLS.out_hessian_diag = None
                _TLS.x_max_abs = None
                if (
                    active_cfg.enable_kron_refit
                    and len(args) >= 5
                    and isinstance(args[0], torch.Tensor)
                    and isinstance(args[1], torch.Tensor)
                    and isinstance(args[2], torch.Tensor)
                    and isinstance(args[3], torch.Tensor)
                    and isinstance(args[4], torch.Tensor)
                ):
                    w_t, q_t, h_t, su_t, sv_t = args[0], args[1], args[2], args[3], args[4]
                    ho_meta, xm_meta = _pop_su_meta(su_t, w_t.shape[0], w_t.shape[1])
                    ho_eff = ho_meta if ho_meta is not None else ho
                    xm_eff = xm_meta if xm_meta is not None else x_max_tls
                    if ho_eff is not None:
                        rounds = int(args[5]) if len(args) >= 6 else int(kwargs.get("rounds", active_cfg.refit_rounds))
                        kron_res = _try_kron_refit_single(
                            w_t,
                            q_t,
                            h_t,
                            su_t,
                            sv_t,
                            ho_eff,
                            xm_eff,
                            rounds=rounds,
                            active_cfg=active_cfg,
                        )
                        if kron_res is not None:
                            entry["calls"]["kron_refit_pos"] = entry["calls"].get("kron_refit_pos", 0) + 1
                            entry["calls"]["kron_refit"] = entry["calls"].get("kron_refit", 0) + 1
                            return kron_res
                return orig_refit(*args, **kwargs)

            mod.refit_scales = _wrapped_refit_scales
            hooked["refit_scales"] = True

        if "refit_scales_batch" in originals:
            orig_refit_batch = originals["refit_scales_batch"]

            def _wrapped_refit_scales_batch(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                # Stock exllamav3 v1.7.5 signature:
                # refit_scales_batch(W_list, Q_list, H_list, su_list, sv_list, shared_H, rounds=2, damping=0.0)
                if not active_cfg.enable_kron_refit or len(args) < 5:
                    return orig_refit_batch(*args, **kwargs)
                w_list, q_list, h_list, su_list, sv_list = args[0], args[1], args[2], args[3], args[4]
                if not (
                    isinstance(w_list, list)
                    and isinstance(q_list, list)
                    and isinstance(h_list, list)
                    and isinstance(su_list, list)
                    and isinstance(sv_list, list)
                    and len(w_list) > 0
                ):
                    return orig_refit_batch(*args, **kwargs)

                shared_H = bool(args[5]) if len(args) >= 6 else bool(kwargs.get("shared_H", False))
                rounds = int(args[6]) if len(args) >= 7 else int(kwargs.get("rounds", active_cfg.refit_rounds))
                n_tot = len(w_list)

                kron_1d_groups: dict[tuple[Any, ...], list[tuple[int, torch.Tensor, Any]]] = {}
                kron_single: list[tuple[int, torch.Tensor, Any]] = []
                plain_idx: list[int] = []

                for idx in range(n_tot):
                    w_t = w_list[idx]
                    q_t = q_list[idx]
                    su_t = su_list[idx]
                    sv_t = sv_list[idx]
                    h_t = h_list[0] if shared_H else (h_list[idx] if idx < len(h_list) else None)
                    if not all(isinstance(t, torch.Tensor) for t in (w_t, q_t, su_t, sv_t, h_t)):
                        plain_idx.append(idx)
                        continue
                    ho_i, x_max_i = _pop_su_meta(su_t, w_t.shape[0], w_t.shape[1])
                    if (
                        not isinstance(ho_i, torch.Tensor)
                        or ho_i.shape[0] != w_t.shape[1]
                        or w_t.numel() * 4 > 1_500_000_000
                    ):
                        plain_idx.append(idx)
                        continue
                    if ho_i.ndim == 1:
                        has_xm = (
                            active_cfg.enable_overflow_guard
                            and isinstance(x_max_i, torch.Tensor)
                            and x_max_i.numel() == w_t.shape[0]
                        )
                        gkey = (tuple(w_t.shape), str(q_t.device), has_xm)
                        kron_1d_groups.setdefault(gkey, []).append((idx, ho_i, x_max_i if has_xm else None))
                    else:
                        kron_single.append((idx, ho_i, x_max_i))

                if not kron_1d_groups and not kron_single:
                    return orig_refit_batch(*args, **kwargs)

                su_out: list[Any] = [None] * n_tot
                sv_out: list[Any] = [None] * n_tot
                err_out: list[Any] = [0.0] * n_tot
                replaced = 0

                # Fast batched Kronecker refit for same-shape 1D out_hessian_diag tensors (e.g. MoE expert batches).
                for (_shape, _dev_s, has_xm), items in kron_1d_groups.items():
                    if len(items) == 1:
                        kron_single.append(items[0])
                        continue
                    g_idxs = [it[0] for it in items]
                    dev_g = q_list[g_idxs[0]].device
                    k_dim, n_dim = w_list[g_idxs[0]].shape
                    work_dt = torch.float32 if (dev_g.type == "cuda" and max(k_dim, n_dim) > 512) else torch.float64
                    try:
                        w_b = torch.stack([w_list[i].detach().to(device=dev_g, dtype=work_dt) for i in g_idxs], dim=0)
                        q_b = torch.stack([q_list[i].detach().to(device=dev_g, dtype=work_dt) for i in g_idxs], dim=0)
                        if shared_H:
                            h_b = h_list[0].detach().to(device=dev_g, dtype=work_dt).unsqueeze(0)
                        else:
                            h_b = torch.stack([h_list[i].detach().to(device=dev_g, dtype=work_dt) for i in g_idxs], dim=0)
                        ho_b = torch.stack([it[1].detach().to(device=dev_g, dtype=work_dt).reshape(n_dim) for it in items], dim=0)
                        su_cap_b: torch.Tensor | None = None
                        if has_xm:
                            caps = []
                            for i, _ho, xm in items:
                                xmax_f = xm.detach().to(device=dev_g, dtype=work_dt).reshape(k_dim).abs()
                                su_abs = su_list[i].detach().to(device=dev_g, dtype=work_dt).reshape(k_dim).abs().clamp(min=1e-12)
                                caps.append(((active_cfg.overflow_limit * 0.995) / xmax_f.clamp(min=1e-12)) / su_abs)
                            su_cap_b = torch.stack(caps, dim=0)
                        r_ones_b = torch.ones((len(g_idxs), k_dim), dtype=work_dt, device=dev_g)
                        c_ones_b = torch.ones((len(g_idxs), n_dim), dtype=work_dt, device=dev_g)
                        r16_b, c16_b, e_bef_l, e_aft_l, den_l = refit_scales_kronecker_batch_fp16(
                            w_b,
                            q_b,
                            h_b,
                            ho_b,
                            r_ones_b,
                            c_ones_b,
                            rounds=rounds,
                            su_max_abs_batch=su_cap_b,
                        )
                        for bi, idx in enumerate(g_idxs):
                            if e_aft_l[bi] <= e_bef_l[bi]:
                                den_e = max(den_l[bi], 1e-30)
                                su_t = su_list[idx]
                                sv_t = sv_list[idx]
                                su_out[idx] = (
                                    su_t.float().reshape(-1) * r16_b[bi].to(device=su_t.device, dtype=torch.float32)
                                ).to(su_t.dtype).view(su_t.shape)
                                sv_out[idx] = (
                                    sv_t.float().reshape(-1) * c16_b[bi].to(device=sv_t.device, dtype=torch.float32)
                                ).to(sv_t.dtype).view(sv_t.shape)
                                err_out[idx] = float(e_aft_l[bi] / den_e)
                                replaced += 1
                            else:
                                plain_idx.append(idx)
                    except RuntimeError:
                        kron_single.extend(items)

                for idx, ho_i, x_max_i in kron_single:
                    h_t = h_list[0] if shared_H else h_list[idx]
                    kron_res = _try_kron_refit_single(
                        w_list[idx],
                        q_list[idx],
                        h_t,
                        su_list[idx],
                        sv_list[idx],
                        ho_i,
                        x_max_i,
                        rounds=rounds,
                        active_cfg=active_cfg,
                    )
                    if kron_res is not None:
                        _q_new, su_new, sv_new, _e_bef, e_aft = kron_res
                        su_out[idx] = su_new
                        sv_out[idx] = sv_new
                        err_out[idx] = e_aft
                        replaced += 1
                    else:
                        plain_idx.append(idx)

                if plain_idx:
                    plain_idx.sort()
                    p_w = [w_list[i] for i in plain_idx]
                    p_q = [q_list[i] for i in plain_idx]
                    p_h = [h_list[0]] if shared_H else [h_list[i] for i in plain_idx]
                    p_su = [su_list[i] for i in plain_idx]
                    p_sv = [sv_list[i] for i in plain_idx]
                    plain_res = orig_refit_batch(p_w, p_q, p_h, p_su, p_sv, *args[5:], **kwargs)
                    if isinstance(plain_res, tuple) and len(plain_res) == 3:
                        r_su, r_sv, r_err = plain_res
                        if len(r_su) == len(plain_idx):
                            for k_i, idx in enumerate(plain_idx):
                                su_out[idx] = r_su[k_i]
                                sv_out[idx] = r_sv[k_i]
                                err_out[idx] = r_err[k_i]
                        elif len(r_su) == n_tot:
                            for idx in plain_idx:
                                su_out[idx] = r_su[idx]
                                sv_out[idx] = r_sv[idx]
                                err_out[idx] = r_err[idx]
                        else:
                            for idx in plain_idx:
                                su_out[idx] = su_list[idx]
                                sv_out[idx] = sv_list[idx]
                                err_out[idx] = 0.0
                    else:
                        for idx in plain_idx:
                            su_out[idx] = su_list[idx]
                            sv_out[idx] = sv_list[idx]
                            err_out[idx] = 0.0

                if replaced > 0:
                    entry["calls"]["kron_refit_batch"] = entry["calls"].get("kron_refit_batch", 0) + replaced
                return su_out, sv_out, err_out

            mod.refit_scales_batch = _wrapped_refit_scales_batch
            hooked["refit_scales_batch"] = True

        if "quantize_tiles" in originals:
            orig_qt = originals["quantize_tiles"]

            def _wrapped_quantize_tiles(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                if active_cfg.enforce_gate_up_lockstep and isinstance(kwargs.get("bpw_map"), dict):
                    kwargs["bpw_map"] = _enforce_gate_up_lockstep(kwargs["bpw_map"])
                return orig_qt(*args, **kwargs)

            mod.quantize_tiles = _wrapped_quantize_tiles
            hooked["quantize_tiles"] = True

        for chol_name in ("cholesky_H", "prepare_H", "scaled_ldl"):
            if chol_name in originals:
                orig_chol = originals[chol_name]
                chol_cache: CholeskyCache = entry["cholesky_cache"]

                def _make_chol_wrapper(fn: Any, c_obj: CholeskyCache, fn_name: str) -> Callable[..., Any]:
                    def _wrapped_chol(*args: Any, **kwargs: Any) -> Any:
                        active_cfg: Exl3HookConfig = entry["config"]
                        h_arg = args[0] if args else kwargs.get("H", kwargs.get("H_orig"))
                        if (
                            active_cfg.enable_cholesky_cache
                            and isinstance(h_arg, torch.Tensor)
                            and h_arg.ndim == 2
                            and h_arg.shape[0] == h_arg.shape[1]
                        ):
                            sig = float(kwargs.get("sigma_reg", 0.0))
                            extra_key: Any = None
                            if fn_name == "scaled_ldl":
                                su_arg = args[1] if len(args) >= 2 else kwargs.get("su")
                                qa_arg = args[2] if len(args) >= 3 else kwargs.get("quant_args")
                                if isinstance(qa_arg, dict) and "sigma_reg" in qa_arg:
                                    sig = float(qa_arg["sigma_reg"])
                                if isinstance(su_arg, torch.Tensor) and su_arg.numel() > 0:
                                    su_f = su_arg.detach().reshape(-1)
                                    # Pack all su stats into 1 GPU-CPU sync; bypass cache when su is non-constant
                                    # (per-tensor in_channel_scales have ~0% hit rate and would pin dead VRAM).
                                    su_stats = torch.stack(
                                        (
                                            su_f.min(),
                                            su_f.max(),
                                            su_f.sum(),
                                            su_f.square().sum(),
                                            su_f[0],
                                            su_f[-1],
                                        )
                                    ).to(torch.float64).tolist()
                                    if abs(float(su_stats[1]) - float(su_stats[0])) > 1e-6:
                                        return fn(*args, **kwargs)
                                    extra_key = (
                                        fn_name,
                                        su_f.data_ptr(),
                                        tuple(su_f.shape),
                                        str(su_f.dtype),
                                        float(su_stats[2]),
                                        float(su_stats[3]),
                                        float(su_stats[4]),
                                        float(su_stats[5]),
                                    )
                                else:
                                    return fn(*args, **kwargs)
                            return c_obj.get_or_compute(
                                h_arg, sig, lambda: fn(*args, **kwargs), extra_key=extra_key
                            )
                        return fn(*args, **kwargs)

                    return _wrapped_chol

                setattr(mod, chol_name, _make_chol_wrapper(orig_chol, chol_cache, chol_name))
                hooked["cholesky_cache"] = True

        return hooked


def remove_exl3_hooks(*, target_module: Any = None) -> bool:
    """Thread-safely restore all original exllamav3 functions hooked by `install_exl3_hooks`."""
    with _HOOK_LOCK:
        if target_module is not None:
            entry = _ACTIVE_HOOKS.pop(id(target_module), None)
            if entry is None:
                return False
            for name, orig_fn in entry["originals"].items():
                setattr(entry["module"], name, orig_fn)
            if "cholesky_cache" in entry:
                entry["cholesky_cache"].clear()
            return True

        if not _ACTIVE_HOOKS:
            return False
        for entry in list(_ACTIVE_HOOKS.values()):
            for name, orig_fn in entry["originals"].items():
                setattr(entry["module"], name, orig_fn)
            if "cholesky_cache" in entry:
                entry["cholesky_cache"].clear()
        _ACTIVE_HOOKS.clear()
        return True


def apply_block_vo_diagonal_transform(
    linears: list[Any],
    capture_H: dict[str, Any] | None,
    *,
    traits: ArchTrait = ArchTrait.NONE,
    o_hout_diag: torch.Tensor | None = None,
    head_dim: int | None = None,
    o_hin: torch.Tensor | None = None,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
    v_hout_div_out: dict[str, torch.Tensor] | None = None,
) -> bool:
    """Apply exact Diagonal V <-> O balancing on a TransformerBlock before quantizing V and O.

    Safe for both Glimmer-style elementwise gated attention (HAS_ATTN_GATE) and ungated GQA.
    When `o_hout_diag` is provided, weights o_proj output rows by E2E Fisher sensitivity.
    When `capture_H` is None, accepts an external `o_hin` matrix (e.g. uncalibrated / DFlash path).
    Skipped when HAS_V_NORM is set, when v_proj_ctx is present, or when v_proj/o_proj weights or H_o are unavailable.
    Updates W_V, W_O, and H_O in-place with zero functional drift.
    """
    if traits & ArchTrait.HAS_V_NORM:
        return False
    if not capture_H and o_hin is None:
        return False

    if any(
        str(getattr(m, "key", "")).endswith(".v_proj_ctx")
        or str(getattr(m, "key", "")) == "v_proj_ctx"
        for m in linears
    ):
        return False

    v_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".v_proj")), None)
    o_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".o_proj")), None)
    if v_lin is None or o_lin is None:
        return False

    v_inner = getattr(v_lin, "inner", v_lin)
    o_inner = getattr(o_lin, "inner", o_lin)
    w_v = getattr(v_inner, "weight", None)
    w_o = getattr(o_inner, "weight", None)
    o_qmap = getattr(o_lin, "qmap", None)
    if not isinstance(w_v, torch.Tensor) or not isinstance(w_o, torch.Tensor):
        return False
    # Skip if v_proj has a bias (would require shifting o_proj bias too)
    if getattr(v_inner, "bias", None) is not None:
        return False

    h_o: torch.Tensor | None = None
    if isinstance(capture_H, dict) and o_qmap in capture_H:
        h_entry = capture_H[o_qmap]
        h_o = h_entry.get("H") if isinstance(h_entry, dict) else None
    elif isinstance(o_hin, torch.Tensor):
        h_o = o_hin
    if not isinstance(h_o, torch.Tensor) or h_o.ndim not in (1, 2):
        return False

    # exllamav3 LinearFP16 stores weight as (in_features, out_features):
    # w_v: (d_model, n_kv_dim), w_o: (n_q_dim, d_model), h_o: (n_q_dim, n_q_dim) or 1D PACK_BLOCK=64 packed.
    pack_block = 64
    is_packed_1d = h_o.ndim == 1
    if is_packed_1d:
        n_q_dim = int(w_o.shape[0])
        nb = (n_q_dim + pack_block - 1) // pack_block
        expected_numel = (nb * (nb + 1) // 2) * pack_block * pack_block
        if n_q_dim <= 0 or h_o.numel() != expected_numel:
            return False
    else:
        n_q_dim = int(h_o.shape[0])
        nb = 0
        if h_o.shape[1] != n_q_dim or w_o.shape[0] != n_q_dim:
            return False
    n_kv_dim = int(w_v.shape[1])
    if n_kv_dim <= 0 or n_q_dim % n_kv_dim != 0:
        return False
    g_ratio = n_q_dim // n_kv_dim
    work_dt = torch.float32 if h_o.is_cuda else torch.float64

    with torch.no_grad():
        if is_packed_1d:
            blocks = h_o.view(nb * (nb + 1) // 2, pack_block, pack_block)
            diag_parts: list[torch.Tensor] = []
            start = 0
            for bi in range(nb):
                diag_parts.append(torch.diagonal(blocks[start]))
                start += nb - bi
            h_diag = torch.cat(diag_parts, dim=0)[:n_q_dim].detach().to(work_dt).clamp(min=1e-12)
        else:
            blocks = None
            h_diag = torch.diagonal(h_o).detach().to(work_dt).clamp(min=1e-12)
        wo_sq = w_o.detach().to(device=h_diag.device, dtype=work_dt).square()
        if isinstance(o_hout_diag, torch.Tensor) and o_hout_diag.numel() == w_o.shape[1]:
            ho_w = o_hout_diag.detach().to(device=h_diag.device, dtype=work_dt).reshape(1, -1).clamp(min=1e-12)
            ho_w = ho_w / ho_w.mean().clamp(min=1e-12)
            o_row_e = (wo_sq * ho_w).mean(dim=1).clamp(min=1e-12)
        else:
            o_row_e = wo_sq.mean(dim=1).clamp(min=1e-12)
        # Pool across GQA groups for each KV output channel:
        # reshape (n_kv_heads, g_ratio, head_dim) -> average over g_ratio
        if head_dim is not None and int(head_dim) > 0 and n_kv_dim % int(head_dim) == 0:
            eff_head_dim = int(head_dim)
        else:
            eff_head_dim = 128 if (n_kv_dim % 128 == 0) else (64 if (n_kv_dim % 64 == 0) else 1)
        n_kv_heads = n_kv_dim // eff_head_dim
        h_grp = h_diag.view(n_kv_heads, g_ratio, eff_head_dim).mean(dim=1).reshape(n_kv_dim)
        o_grp = o_row_e.view(n_kv_heads, g_ratio, eff_head_dim).mean(dim=1).reshape(n_kv_dim)

        d_kv = (o_grp / h_grp).pow(0.25)
        d_kv = d_kv / d_kv.log().mean().exp().clamp(min=1e-12)
        d_kv = d_kv.clamp(clamp_min, clamp_max)

        # Expand to query dimension (n_kv_heads, g_ratio, eff_head_dim) -> (n_q_dim,)
        d_q = d_kv.view(n_kv_heads, 1, eff_head_dim).expand(n_kv_heads, g_ratio, eff_head_dim).reshape(n_q_dim)
        inv_d_q = 1.0 / d_q

        # W_V <- W_V * diag(d_kv); W_O <- diag(1/d_q) * W_O; H_O <- diag(d_q) * H_O * diag(d_q)
        # Note: since y_v_new = y_v * d, input to o_proj scales by d, so H_o_new = E[(x*d)(x*d)^T] = D H_o D!
        w_v.mul_(d_kv.to(device=w_v.device, dtype=w_v.dtype).unsqueeze(0))
        w_o.mul_(inv_d_q.to(device=w_o.device, dtype=w_o.dtype).unsqueeze(1))
        d_h = d_q.to(device=h_o.device, dtype=h_o.dtype)
        if is_packed_1d and blocks is not None:
            d_pad = torch.zeros(nb * pack_block, dtype=h_o.dtype, device=h_o.device)
            d_pad[:n_q_dim] = d_h
            d_blocks = d_pad.view(nb, pack_block)
            start = 0
            for bi in range(nb):
                row_len = nb - bi
                blocks[start : start + row_len].mul_(d_blocks[bi].view(1, pack_block, 1))
                blocks[start : start + row_len].mul_(d_blocks[bi:].view(row_len, 1, pack_block))
                start += row_len
        else:
            h_o.mul_(d_h.unsqueeze(1))
            h_o.mul_(d_h.unsqueeze(0))
        if v_hout_div_out is not None:
            v_key_str = str(getattr(v_lin, "key", ""))
            if v_key_str:
                v_hout_div_out[v_key_str] = d_kv.detach().to(device="cpu", dtype=torch.float32).square()
    return True


def _unpack_sym_triu(t: torch.Tensor, n: int) -> torch.Tensor | None:
    """Unpack row-major upper-triangular symmetric matrix (or clone 2D) into a fresh float32 tensor."""
    if n <= 0:
        return None
    if t.ndim == 2 and tuple(t.shape) == (n, n):
        return t.detach().to(dtype=torch.float32, device="cpu").clone()
    if t.ndim == 1 and t.numel() == n * (n + 1) // 2:
        out = torch.zeros((n, n), dtype=torch.float32, device="cpu")
        r_idx, c_idx = torch.triu_indices(n, n)
        vals = t.detach().to(dtype=torch.float32, device="cpu")
        out[r_idx, c_idx] = vals
        out[c_idx, r_idx] = vals
        return out
    return None


def _load_o_hin(in_args: Any, linears: list[Any]) -> tuple[str, torch.Tensor] | None:
    """Load o_proj external 'hin' from in_args['hessians'] as a fresh 2D CPU float32 matrix."""
    if not isinstance(in_args, dict):
        return None
    hess_dir = in_args.get("hessians")
    if not hess_dir:
        return None
    o_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".o_proj")), None)
    if o_lin is None:
        return None
    import os

    path = os.path.join(str(hess_dir), f"{o_lin.key}.safetensors")
    if not os.path.isfile(path):
        return None
    n = int(getattr(o_lin, "in_features", 0) or 0)
    if n <= 0:
        o_inner = getattr(o_lin, "inner", o_lin)
        w_o = getattr(o_inner, "weight", None)
        if isinstance(w_o, torch.Tensor) and w_o.ndim == 2:
            n = int(w_o.shape[0])
    if n <= 0:
        return None
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            if "hin" not in f.keys():  # noqa: SIM118
                return None
            unpacked = _unpack_sym_triu(f.get_tensor("hin"), n)
            if unpacked is None:
                return None
            return str(o_lin.key), unpacked
    except Exception:
        return None


def _load_o_hout_diag(in_args: Any, linears: list[Any]) -> torch.Tensor | None:
    if not isinstance(in_args, dict):
        return None
    hess_dir = in_args.get("hessians")
    if not hess_dir:
        return None
    o_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".o_proj")), None)
    if o_lin is None:
        return None
    import os

    path = os.path.join(str(hess_dir), f"{o_lin.key}.safetensors")
    if not os.path.isfile(path):
        return None
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())  # noqa: SIM118
            if "hout_diag" in keys:
                return f.get_tensor("hout_diag").float()
            if "hout" in keys:
                o_inner = getattr(o_lin, "inner", o_lin)
                w_o = getattr(o_inner, "weight", None)
                m = int(getattr(o_lin, "out_features", 0) or (w_o.shape[1] if isinstance(w_o, torch.Tensor) and w_o.ndim == 2 else 0))
                if m > 0:
                    unpacked = _unpack_sym_triu(f.get_tensor("hout"), m)
                    if unpacked is not None:
                        return torch.diagonal(unpacked).clone()
    except Exception:
        return None
    return None


def install_block_vo_hooks(
    convert_mod: Any,
    *,
    traits: ArchTrait = ArchTrait.NONE,
) -> dict[str, Any]:
    """Wrap convert_model.quantize_linears_single/parallel to apply H_out-weighted Diagonal V <-> O."""
    originals: dict[str, Any] = {}
    stats = {"vo_applied": 0}
    override_lock = threading.Lock()
    hin_overrides: dict[str, torch.Tensor] = {}
    v_hout_divs: dict[str, torch.Tensor] = {}

    def _rescale_hout_tensor(hout_t: Any, div_sq: torch.Tensor) -> Any:
        if not isinstance(hout_t, torch.Tensor):
            return hout_t
        if hout_t.ndim == 1 and hout_t.numel() == div_sq.numel():
            return (hout_t.float() / div_sq.to(device=hout_t.device, dtype=torch.float32).clamp(min=1e-12)).to(hout_t.dtype)
        if hout_t.ndim == 2 and hout_t.shape[0] == div_sq.numel() and hout_t.shape[1] == div_sq.numel():
            inv_d = div_sq.to(device=hout_t.device, dtype=torch.float32).clamp(min=1e-12).rsqrt()
            return (hout_t.float() * inv_d.unsqueeze(1) * inv_d.unsqueeze(0)).to(hout_t.dtype)
        return hout_t

    orig_get_h_data = getattr(convert_mod, "get_H_data", None)
    if orig_get_h_data is not None:
        originals["get_H_data"] = orig_get_h_data

        def _wrapped_get_h_data(in_args: Any, linear: Any, capture_H: Any, state: Any) -> Any:
            hd, hout = orig_get_h_data(in_args, linear, capture_H, state)
            lin_key = str(getattr(linear, "key", ""))
            with override_lock:
                h_ov = hin_overrides.get(lin_key)
                v_div = v_hout_divs.get(lin_key)
            if h_ov is not None and not state and isinstance(hd, dict):
                hd["H"] = h_ov
                hd["count"] = 1
                if not hd.get("H_swap_device"):
                    hd["H_swap_device"] = getattr(linear, "device", None)
            if v_div is not None and hout is not None:
                if isinstance(hout, dict):
                    hout = dict(hout)
                    for hk in ("hout_diag", "H_out", "hout"):
                        if hk in hout and isinstance(hout[hk], torch.Tensor):
                            hout[hk] = _rescale_hout_tensor(hout[hk], v_div)
                elif isinstance(hout, torch.Tensor):
                    hout = _rescale_hout_tensor(hout, v_div)
            return hd, hout

        convert_mod.get_H_data = _wrapped_get_h_data

    orig_get_out_diags = getattr(convert_mod, "get_out_hessian_diags", None)
    if orig_get_out_diags is not None:
        originals["get_out_hessian_diags"] = orig_get_out_diags

        def _wrapped_get_out_diags(*args: Any, **kwargs: Any) -> Any:
            diags = orig_get_out_diags(*args, **kwargs)
            if isinstance(diags, dict):
                with override_lock:
                    cur_divs = dict(v_hout_divs)
                if cur_divs:
                    out_d = dict(diags)
                    for vk, d_sq in cur_divs.items():
                        if vk in out_d and isinstance(out_d[vk], torch.Tensor):
                            out_d[vk] = _rescale_hout_tensor(out_d[vk], d_sq)
                    return out_d
            return diags

        convert_mod.get_out_hessian_diags = _wrapped_get_out_diags

    for fn_name in ("quantize_linears_single", "quantize_linears_parallel"):
        if hasattr(convert_mod, fn_name):
            orig_fn = getattr(convert_mod, fn_name)
            originals[fn_name] = orig_fn

            def _make_wrapper(orig: Any) -> Any:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    # Signature: (args, linears, config, strategy, idx, devices, device_ratios, capture_H, ...)
                    ov_key: str | None = None
                    local_v_divs: dict[str, torch.Tensor] = {}
                    if len(args) >= 8 and isinstance(args[1], list) and isinstance(args[7], dict):
                        o_hout_diag = _load_o_hout_diag(args[0], args[1])
                        cfg_hd = getattr(args[2], "head_dim", None)
                        if apply_block_vo_diagonal_transform(
                            args[1],
                            args[7],
                            traits=traits,
                            o_hout_diag=o_hout_diag,
                            head_dim=cfg_hd,
                            v_hout_div_out=local_v_divs,
                        ):
                            stats["vo_applied"] += 1
                    elif (
                        len(args) >= 8
                        and isinstance(args[1], list)
                        and args[7] is None
                        and orig_get_h_data is not None
                        and not (traits & ArchTrait.HAS_V_NORM)
                        and not any(
                            str(getattr(m, "key", "")).endswith(".v_proj_ctx")
                            or str(getattr(m, "key", "")) == "v_proj_ctx"
                            for m in args[1]
                        )
                    ):
                        loaded = _load_o_hin(args[0], args[1])
                        if loaded is not None:
                            o_key, h_o_ext = loaded
                            o_hout_diag = _load_o_hout_diag(args[0], args[1])
                            cfg_hd = getattr(args[2], "head_dim", None)
                            if apply_block_vo_diagonal_transform(
                                args[1],
                                None,
                                traits=traits,
                                o_hout_diag=o_hout_diag,
                                head_dim=cfg_hd,
                                o_hin=h_o_ext,
                                v_hout_div_out=local_v_divs,
                            ):
                                with override_lock:
                                    hin_overrides[o_key] = h_o_ext
                                ov_key = o_key
                                stats["vo_applied"] += 1
                    if local_v_divs:
                        with override_lock:
                            v_hout_divs.update(local_v_divs)
                    try:
                        return orig(*args, **kwargs)
                    finally:
                        if ov_key is not None or local_v_divs:
                            with override_lock:
                                if ov_key is not None:
                                    hin_overrides.pop(ov_key, None)
                                for vk in local_v_divs:
                                    v_hout_divs.pop(vk, None)

                return _wrapped

            setattr(convert_mod, fn_name, _make_wrapper(orig_fn))
    return {"originals": originals, "stats": stats, "hin_overrides": hin_overrides, "v_hout_divs": v_hout_divs}


def remove_block_vo_hooks(convert_mod: Any, handle: dict[str, Any]) -> None:
    """Restore original quantize_linears_single/parallel and get_H_data functions on convert_mod."""
    for fn_name, orig_fn in handle.get("originals", {}).items():
        setattr(convert_mod, fn_name, orig_fn)
    overrides = handle.get("hin_overrides")
    if isinstance(overrides, dict):
        overrides.clear()


__all__ = [
    "CholeskyCache",
    "Exl3HookConfig",
    "FP16_OVERFLOW_LIMIT",
    "apply_block_vo_diagonal_transform",
    "cached_cholesky_ex",
    "compute_block16_hot_first_order",
    "compute_eh14_scales_with_guards",
    "compute_joint_sinkhorn_fisher_scales",
    "compute_kronecker_coreq",
    "compute_lpt_permutation",
    "compute_vo_equivalence_transform",
    "install_block_vo_hooks",
    "install_exl3_hooks",
    "refit_scales_kronecker_fp16",
    "remove_block_vo_hooks",
    "remove_exl3_hooks",
    "select_low_kurtosis_hadamard_signs",
]
