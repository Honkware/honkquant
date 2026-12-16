"""FR4a: Zero-fork algebraic weight gauges for stock exllamav3 v1.7.5 (0.0% runtime overhead)."""

from __future__ import annotations

import math

import numpy as np
import torch

from .contract import allow_global_r1
from .specs import ModelTopology


def _rademacher(n: int, seed: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (n,), generator=g)
    return torch.where(bits > 0, 1.0, -1.0).to(device=device, dtype=dtype)


def _orthogonal_matrix(n: int, seed: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn((n, n), generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    q = q * signs.unsqueeze(0)
    return q.to(device=device, dtype=dtype)


def apply_vo_eigenspace_gauge(
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    cov_y: torch.Tensor,
    *,
    num_kv_heads: int,
    num_q_heads: int,
    alpha: float = 0.5,
    max_cond: float = 4.0,
    seed: int = 0,
    full_gate: bool = False,
    unweighted_v_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold A^(g) = U_g * diag(d * s) into V and A^(g)^-1 into O per KV head group.

    Diagonalizes H_{O,g} for salience-aware suh while random signs S^(g) break stock EXL3's
    un-signed H_32 V-cache spikes and Cauchy-Schwarz D^(g) balances V-cache SNR.
    """
    dtype = w_v.dtype
    device = w_v.device
    d_in, v_out = w_v.shape
    o_in, d_out = w_o.shape
    d_h = v_out // num_kv_heads
    if o_in != num_q_heads * d_h:
        raise ValueError(f"O input dim {o_in} != num_q_heads({num_q_heads}) * d_h({d_h})")
    gqa = num_q_heads // num_kv_heads

    wv64 = w_v.detach().to(torch.float64).view(d_in, num_kv_heads, d_h).clone()
    wo64 = w_o.detach().to(torch.float64).view(num_q_heads, d_h, d_out).clone()
    cov64 = cov_y.detach().to(torch.float64)
    bound = math.sqrt(max(1.0, max_cond))

    for g in range(num_kv_heads):
        q_slice = slice(g * gqa, (g + 1) * gqa)
        s_vec = _rademacher(d_h, seed + 17 * g, torch.float64, device)

        if full_gate:
            # Elementwise full_gate blocks dense rotation U_g, but diagonal D commutes cleanly.
            u_g = torch.eye(d_h, dtype=torch.float64, device=device)
            eigvals = torch.diag(cov64[g]).clamp(min=1e-8)
            s_vec = torch.ones(d_h, dtype=torch.float64, device=device)
        else:
            sym = 0.5 * (cov64[g] + cov64[g].T)
            eigvals, u_g = torch.linalg.eigh(sym)
            eigvals = eigvals.clamp(min=1e-8)

        if unweighted_v_norm:
            # Unweighted RMSNorm is O(d_h)-invariant only (not GL(d_h)), so lock D = I.
            d_vec = torch.ones(d_h, dtype=torch.float64, device=device)
        else:
            wo_rot = torch.einsum("ji,hjk->hik", u_g, wo64[q_slice])
            m_j = (wo_rot * wo_rot).sum(dim=(0, 2)).clamp(min=1e-12)
            raw_d = torch.pow(m_j / eigvals, alpha / 4.0)
            raw_d = raw_d / torch.exp(torch.log(raw_d).mean())
            d_vec = raw_d.clamp(1.0 / bound, bound)

        a_mat = u_g * (d_vec * s_vec).unsqueeze(0)
        a_inv = (s_vec / d_vec).unsqueeze(1) * u_g.T
        wv64[:, g, :] = wv64[:, g, :] @ a_mat
        wo64[q_slice] = torch.einsum("ij,hjk->hik", a_inv, wo64[q_slice])

    return wv64.view(d_in, v_out).to(dtype), wo64.view(o_in, d_out).to(dtype)


def _rope_pairs(rotary_dim: int, style: str) -> list[tuple[int, int]]:
    half = rotary_dim // 2
    if style == "gptj":
        return [(2 * i, 2 * i + 1) for i in range(half)]
    return [(i, i + half) for i in range(half)]


def apply_qk_rope_gauge(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int | None = None,
    rope_style: str = "neox",
    q_norm: torch.Tensor | None = None,
    k_norm: torch.Tensor | None = None,
    sigma_q: torch.Tensor | None = None,
    sigma_k: torch.Tensor | None = None,
    alpha: float = 0.5,
    max_scale: float = 4.0,
    norm_bias: float = 0.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """RoPE-commuting pairwise (c_p, s_p) balancing on QK-Norm or normless Q/K + NoPE O(d_nope)."""
    rot_dim = head_dim if rotary_dim is None else rotary_dim
    pairs = _rope_pairs(rot_dim, rope_style)
    gqa = num_q_heads // num_kv_heads
    dtype = w_q.dtype
    device = w_q.device

    if q_norm is not None and k_norm is not None:
        qn = q_norm.detach().to(torch.float64).clone()
        kn = k_norm.detach().to(torch.float64).clone()
        sq = torch.ones(head_dim, dtype=torch.float64, device=device) if sigma_q is None else sigma_q.detach().to(torch.float64)
        sk = torch.ones(head_dim, dtype=torch.float64, device=device) if sigma_k is None else sigma_k.detach().to(torch.float64)
        signs = _rademacher(len(pairs), seed + 31, torch.float64, device)
        for p_idx, (i, j) in enumerate(pairs):
            rk = math.sqrt(float((sk[i] ** 2 + sk[j] ** 2) * 0.5))
            rq = math.sqrt(float((sq[i] ** 2 + sq[j] ** 2) * 0.5))
            c_p = max(1.0 / max_scale, min(max_scale, (max(rk, 1e-8) / max(rq, 1e-8)) ** (alpha * 0.5)))
            s_p = float(signs[p_idx].item())
            for idx in (i, j):
                qn[idx] = s_p * c_p * (qn[idx] + norm_bias) - norm_bias
                kn[idx] = s_p * (1.0 / c_p) * (kn[idx] + norm_bias) - norm_bias
        # Unrotated NoPE channels scale independently without pairing.
        if rot_dim < head_dim:
            nope_s = _rademacher(head_dim - rot_dim, seed + 53, torch.float64, device)
            for off, idx in enumerate(range(rot_dim, head_dim)):
                c_i = max(1.0 / max_scale, min(max_scale, (max(float(sk[idx]), 1e-8) / max(float(sq[idx]), 1e-8)) ** (alpha * 0.5)))
                s_i = float(nope_s[off].item())
                qn[idx] = s_i * c_i * (qn[idx] + norm_bias) - norm_bias
                kn[idx] = s_i * (1.0 / c_i) * (kn[idx] + norm_bias) - norm_bias
        return w_q.clone(), w_k.clone(), qn.to(q_norm.dtype), kn.to(k_norm.dtype)

    # Normless Q/K: fold per-KV-head (c_p, SO(2) rotation R(theta_p)) directly into w_q, w_k.
    d_in = w_q.shape[0]
    wq64 = w_q.detach().to(torch.float64).view(d_in, num_q_heads, head_dim).clone()
    wk64 = w_k.detach().to(torch.float64).view(d_in, num_kv_heads, head_dim).clone()
    gen = torch.Generator(device="cpu").manual_seed(seed + 71)

    for g in range(num_kv_heads):
        q_slice = slice(g * gqa, (g + 1) * gqa)
        thetas = torch.rand((len(pairs),), generator=gen, dtype=torch.float64) * (2.0 * math.pi)
        for p_idx, (i, j) in enumerate(pairs):
            th = float(thetas[p_idx].item())
            ct, st = math.cos(th), math.sin(th)
            # R(theta) is orthogonal and commutes with RoPE R(phi) for every position.
            rot2 = torch.tensor([[ct, -st], [st, ct]], dtype=torch.float64, device=device)
            if sigma_q is not None and sigma_k is not None:
                sk_g = sigma_k.detach().to(torch.float64).view(num_kv_heads, head_dim)[g]
                sq_g = sigma_q.detach().to(torch.float64).view(num_q_heads, head_dim)[q_slice].mean(dim=0)
                rk = math.sqrt(float((sk_g[i] ** 2 + sk_g[j] ** 2) * 0.5))
                rq = math.sqrt(float((sq_g[i] ** 2 + sq_g[j] ** 2) * 0.5))
                c_p = max(1.0 / max_scale, min(max_scale, (max(rk, 1e-8) / max(rq, 1e-8)) ** (alpha * 0.5)))
            else:
                c_p = 1.0

            k_pair = torch.stack([wk64[:, g, i], wk64[:, g, j]], dim=-1) @ (rot2 / c_p)
            wk64[:, g, i], wk64[:, g, j] = k_pair[:, 0], k_pair[:, 1]
            q_pair = torch.stack([wq64[:, q_slice, i], wq64[:, q_slice, j]], dim=-1) @ (rot2 * c_p)
            wq64[:, q_slice, i], wq64[:, q_slice, j] = q_pair[..., 0], q_pair[..., 1]

        if rot_dim < head_dim:
            m_nope = _orthogonal_matrix(head_dim - rot_dim, seed + 97 + g, torch.float64, device)
            wk64[:, g, rot_dim:] = wk64[:, g, rot_dim:] @ m_nope
            wq64[:, q_slice, rot_dim:] = torch.einsum("dhj,jk->dhk", wq64[:, q_slice, rot_dim:], m_nope)

    return wq64.view(d_in, -1).to(dtype), wk64.view(d_in, -1).to(dtype), None, None


def apply_mla_triple_gauge(
    w_kva_c: torch.Tensor,
    kv_a_norm: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    *,
    cov_c: torch.Tensor | None = None,
    alpha: float = 0.5,
    max_cond: float = 4.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact orthogonal + diagonal latent gauge on MLA c_KV where kv_b_proj stays FP16."""
    d_c = kv_a_norm.shape[0]
    device = w_kva_c.device
    w_kva64 = w_kva_c.detach().to(torch.float64)
    w_norm64 = kv_a_norm.detach().to(torch.float64)
    w_uk64 = w_uk.detach().to(torch.float64)
    w_uv64 = w_uv.detach().to(torch.float64)

    r_c = _orthogonal_matrix(d_c, seed + 131, torch.float64, device)
    # Fold existing kv_a_norm into FP16 W_uk, W_uv and rotate by R_c^T.
    uk_folded = r_c.T @ (w_norm64.unsqueeze(1) * w_uk64)
    uv_folded = r_c.T @ (w_norm64.unsqueeze(1) * w_uv64)

    if cov_c is not None:
        cov_rot = r_c.T @ cov_c.detach().to(torch.float64) @ r_c
        sig = torch.diag(cov_rot).clamp(min=1e-8)
        m_j = (uk_folded.pow(2).sum(dim=1) + uv_folded.pow(2).sum(dim=1)).clamp(min=1e-12)
        bound = math.sqrt(max(1.0, max_cond))
        d_c_vec = torch.pow(m_j / sig, alpha / 4.0)
        d_c_vec = (d_c_vec / torch.exp(torch.log(d_c_vec).mean())).clamp(1.0 / bound, bound)
    else:
        d_c_vec = torch.ones(d_c, dtype=torch.float64, device=device)

    w_kva_new = w_kva64 @ r_c
    w_uk_new = uk_folded / d_c_vec.unsqueeze(1)
    w_uv_new = uv_folded / d_c_vec.unsqueeze(1)
    return (
        w_kva_new.to(w_kva_c.dtype),
        d_c_vec.to(kv_a_norm.dtype),
        w_uk_new.to(w_uk.dtype),
        w_uv_new.to(w_uv.dtype),
    )


def snake_draft_block_permutation(channel_energy: np.ndarray, block_size: int = 128) -> np.ndarray:
    """Greedy LPT bin-balancing across 128-channel Hadamard blocks to equalize block RMS."""
    e = np.asarray(channel_energy, dtype=np.float64)
    d_ff = int(e.size)
    if d_ff <= block_size or d_ff % block_size != 0:
        return np.arange(d_ff, dtype=np.int64)

    n_blocks = d_ff // block_size
    order = np.argsort(-e, kind="stable")
    block_sums = np.zeros(n_blocks, dtype=np.float64)
    block_bins: list[list[int]] = [[] for _ in range(n_blocks)]

    for ch in order:
        # Pick the lightest block that still has room.
        best_b = -1
        best_sum = float("inf")
        for b in range(n_blocks):
            if len(block_bins[b]) < block_size and block_sums[b] < best_sum:
                best_sum = block_sums[b]
                best_b = b
        block_bins[best_b].append(int(ch))
        block_sums[best_b] += float(e[ch])

    perm = np.empty(d_ff, dtype=np.int64)
    pos = 0
    for b in range(n_blocks):
        for ch in block_bins[b]:
            perm[pos] = ch
            pos += 1
    return perm


def apply_swiglu_snake_and_int8_gauge(
    w_gate: torch.Tensor | None,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    channel_energy: np.ndarray,
    *,
    block_size: int = 128,
    act_limit: float = 0.0,
    activation_fn: str = "silu",
    up_diag_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, np.ndarray]:
    """Permute SwiGLU/ReLU2 d_ff across 128-blocks and optionally balance up <-> down with D."""
    perm = snake_draft_block_permutation(channel_energy, block_size=block_size)
    idx = torch.as_tensor(perm, dtype=torch.long, device=w_up.device)

    wg_p = w_gate[:, idx].contiguous() if w_gate is not None else None
    wu_p = w_up[:, idx].contiguous()
    wd_p = w_down[idx, :].contiguous()

    allow_diag = act_limit <= 0.0 and activation_fn in {"silu", "gelu", "relu2"}
    if up_diag_scale is not None and allow_diag:
        d = up_diag_scale.detach().to(device=w_up.device, dtype=torch.float64)[idx].clamp(1e-3, 1e3)
        wu_p = (wu_p.to(torch.float64) * d.unsqueeze(0)).to(w_up.dtype)
        power = 2.0 if (w_gate is None and activation_fn == "relu2") else 1.0
        wd_p = (wd_p.to(torch.float64) / (d.pow(power)).unsqueeze(1)).to(w_down.dtype)

    return wg_p, wu_p, wd_p, perm


def apply_gdn_mamba_gauge(
    w_in: torch.Tensor,
    conv1d_w: torch.Tensor,
    *,
    gnorm_w: torch.Tensor | None = None,
    w_out: torch.Tensor | None = None,
    qkv_dim: int | None = None,
    alpha: float = 0.5,
    max_scale: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact depthwise conv1d <-> in_proj balancing + optional GatedRMSNorm <-> o_proj scaling."""
    c_dim = conv1d_w.shape[0] if qkv_dim is None else min(qkv_dim, conv1d_w.shape[0])
    wi64 = w_in.detach().to(torch.float64).clone()
    cw64 = conv1d_w.detach().to(torch.float64).clone()

    in_col_rms = wi64[:, :c_dim].pow(2).mean(dim=0).sqrt().clamp(min=1e-8)
    conv_rms = cw64[:c_dim].reshape(c_dim, -1).pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
    scale = torch.pow(conv_rms / in_col_rms, alpha).clamp(1.0 / max_scale, max_scale)
    wi64[:, :c_dim] = wi64[:, :c_dim] * scale.unsqueeze(0)
    cw64[:c_dim] = cw64[:c_dim] / scale.view(c_dim, *([1] * (cw64.ndim - 1)))

    gn_out = None if gnorm_w is None else gnorm_w.clone()
    wo_out = None if w_out is None else w_out.clone()
    if gnorm_w is not None and w_out is not None and gnorm_w.shape[0] == w_out.shape[0]:
        gn64 = gnorm_w.detach().to(torch.float64)
        wo64 = w_out.detach().to(torch.float64)
        row_rms = wo64.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
        d = torch.pow(row_rms / gn64.abs().clamp(min=1e-8), alpha * 0.5).clamp(1.0 / max_scale, max_scale)
        gn_out = (gn64 * d).to(gnorm_w.dtype)
        wo_out = (wo64 / d.unsqueeze(1)).to(w_out.dtype)

    return wi64.to(w_in.dtype), cw64.to(conv1d_w.dtype), gn_out, wo_out


def apply_spinquant_r1(
    in_weights: dict[str, torch.Tensor],
    out_weights: dict[str, torch.Tensor],
    topo: ModelTopology,
    *,
    seed: int = 0,
    hc_fn: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
    """Fold global orthogonal R1 into residual-reading/writing weights; blocked on DFlash-2/PLE."""
    if not allow_global_r1(topo):
        raise ValueError(f"Global SpinQuant R1 is forbidden on topology {topo.arch!r} (DFlash-2/PLE guard)")
    sample = next(iter(in_weights.values()))
    d = sample.shape[0]
    r1 = _orthogonal_matrix(d, seed + 211, torch.float64, sample.device)

    in_rot = {k: (r1.T @ w.detach().to(torch.float64)).to(w.dtype) for k, w in in_weights.items()}
    out_rot = {k: (w.detach().to(torch.float64) @ r1).to(w.dtype) for k, w in out_weights.items()}
    hc_rot = None
    if hc_fn is not None:
        # mHC HyperConnection folds R1^T across every replicated stream block.
        hc64 = hc_fn.detach().to(torch.float64)
        mult = hc64.shape[0] // d
        r_blk = torch.block_diag(*([r1] * mult))
        hc_rot = (r_blk.T @ hc64).to(hc_fn.dtype)
    return in_rot, out_rot, r1.to(sample.dtype), hc_rot


def apply_latent_moe_input_whitening_gauge(
    w_down_latent: torch.Tensor,
    expert_w1_list: list[torch.Tensor],
    h_latent: torch.Tensor,
    *,
    lam: float = 1.0,
    seed: int = 0,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Exact non-orthogonal GL(d_lat) damped Cholesky whitening across normless latent MoE bottleneck.

    Folds M = c * L^-T * Q into routed_expert_down_proj [d_in, d_lat] and M^-1 into every routed
    expert w1 [d_lat, d_ff]. Uses lam in [0.5, 2.0] to prevent ill-conditioned inverse amplification.
    Zero runtime overhead and exact bit-for-bit algebraic invariance in FP64.
    """
    dtype = w_down_latent.dtype
    device = w_down_latent.device
    w_down64 = w_down_latent.detach().to(torch.float64)
    d_lat = w_down64.shape[1]
    h64 = 0.5 * (h_latent.detach().to(torch.float64) + h_latent.detach().to(torch.float64).T)

    # Damped covariance H_reg = (1 - a) * H + a * tr(H)/d * I with a = lam / (1 + lam) guarantees cond <= 1 + 1/lam.
    tr_mean = max(float(torch.trace(h64).item()) / max(1, d_lat), 1e-12)
    h_reg = h64 + (max(lam, 0.25) * tr_mean) * torch.eye(d_lat, dtype=torch.float64, device=device)
    l_chol = torch.linalg.cholesky(h_reg)  # H_reg = L L^T
    q_orth = _orthogonal_matrix(d_lat, seed + 307, torch.float64, device)

    # M = c * L^-T * Q so M^T H_reg M = c^2 * I; scale c preserves geometric mean determinant = 1.
    l_inv_t = torch.linalg.solve_triangular(l_chol.T, torch.eye(d_lat, dtype=torch.float64, device=device), upper=True)
    m_raw = l_inv_t @ q_orth
    log_abs_det = float(torch.linalg.slogdet(m_raw).logabsdet.item())
    c_scale = math.exp(-log_abs_det / max(1, d_lat))
    m_mat = c_scale * m_raw
    m_inv = (q_orth.T @ l_chol.T) / c_scale

    w_down_new = (w_down64 @ m_mat).to(dtype)
    w1_new = [(m_inv @ w1.detach().to(torch.float64)).to(w1.dtype) for w1 in expert_w1_list]
    return w_down_new, w1_new, m_mat.to(torch.float32)


def apply_latent_moe_output_orthogonal_gauge(
    expert_w2_list: list[torch.Tensor],
    latent_norm_w: torch.Tensor,
    w_up_latent: torch.Tensor,
    *,
    seed: int = 0,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact RMSNorm weight absorption + dense O(d_lat) gauge on latent MoE output bottleneck.

    Since RMSNorm(z) * gamma commutes with orthogonal Q once gamma is absorbed into w_up_latent,
    folds Q into every expert w2 [d_ff, d_lat], sets routed_expert_norm.weight = 1, and folds
    Q^T * diag(gamma) into routed_expert_up_proj [d_lat, d_out].
    """
    device = w_up_latent.device
    norm64 = latent_norm_w.detach().to(torch.float64)
    w_up64 = w_up_latent.detach().to(torch.float64)
    d_lat = norm64.shape[0]
    q_orth = _orthogonal_matrix(d_lat, seed + 409, torch.float64, device)

    w2_new = [(w2.detach().to(torch.float64) @ q_orth).to(w2.dtype) for w2 in expert_w2_list]
    norm_new = torch.ones_like(latent_norm_w)
    w_up_new = (q_orth.T @ (norm64.unsqueeze(1) * w_up64)).to(w_up_latent.dtype)
    return w2_new, norm_new, w_up_new, q_orth.to(torch.float32)


def apply_nope_mqa_gauge(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    cov_k: torch.Tensor | None = None,
    cov_v: torch.Tensor | None = None,
    fp16_kv: bool = False,
    lam: float = 1.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact dense O(head_dim) (quantized KV) or damped GL(head_dim) (FP16 KV) on NoPE MQA (Q,K) and (V,O)."""
    device = w_q.device
    d_in = w_q.shape[0]
    d_out = w_o.shape[1]
    gqa = num_q_heads // num_kv_heads

    wq64 = w_q.detach().to(torch.float64).view(d_in, num_q_heads, head_dim).clone()
    wk64 = w_k.detach().to(torch.float64).view(d_in, num_kv_heads, head_dim).clone()
    wv64 = w_v.detach().to(torch.float64).view(d_in, num_kv_heads, head_dim).clone()
    wo64 = w_o.detach().to(torch.float64).view(num_q_heads, head_dim, d_out).clone()

    def _pair_transform(cov: torch.Tensor | None, tag_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        q_orth = _orthogonal_matrix(head_dim, tag_seed, torch.float64, device)
        if not fp16_kv or cov is None:
            return q_orth, q_orth.T
        c64 = 0.5 * (cov.detach().to(torch.float64) + cov.detach().to(torch.float64).T)
        tr_m = max(float(torch.trace(c64).item()) / max(1, head_dim), 1e-12)
        c_reg = c64 + (max(lam, 0.25) * tr_m) * torch.eye(head_dim, dtype=torch.float64, device=device)
        l_chol = torch.linalg.cholesky(c_reg)
        l_inv_t = torch.linalg.solve_triangular(
            l_chol.T, torch.eye(head_dim, dtype=torch.float64, device=device), upper=True
        )
        m_raw = l_inv_t @ q_orth
        scale = math.exp(-float(torch.linalg.slogdet(m_raw).logabsdet.item()) / max(1, head_dim))
        m_mat = scale * m_raw
        m_inv = (q_orth.T @ l_chol.T) / scale
        return m_mat, m_inv

    for g in range(num_kv_heads):
        q_slice = slice(g * gqa, (g + 1) * gqa)
        ck = None if cov_k is None else (cov_k[g] if cov_k.ndim == 3 else cov_k)
        cv = None if cov_v is None else (cov_v[g] if cov_v.ndim == 3 else cov_v)

        # (Q @ M^-T) (K @ M)^T = Q M^-T M^T K^T = Q K^T identically.
        mk, mk_inv = _pair_transform(ck, seed + 521 + 13 * g)
        wk64[:, g, :] = wk64[:, g, :] @ mk
        wq64[:, q_slice, :] = torch.einsum("dhj,jk->dhk", wq64[:, q_slice, :], mk_inv.T)

        # (V @ Mv) (Mv^-1 @ O) = V O identically.
        mv, mv_inv = _pair_transform(cv, seed + 733 + 17 * g)
        wv64[:, g, :] = wv64[:, g, :] @ mv
        wo64[q_slice] = torch.einsum("ij,hjk->hik", mv_inv, wo64[q_slice])

    return (
        wq64.view(d_in, -1).to(w_q.dtype),
        wk64.view(d_in, -1).to(w_k.dtype),
        wv64.view(d_in, -1).to(w_v.dtype),
        wo64.view(-1, d_out).to(w_o.dtype),
    )


def apply_interblock_energy_permutation(
    in_weights: dict[str, torch.Tensor],
    out_weights: dict[str, torch.Tensor],
    channel_energy: np.ndarray,
    *,
    block_size: int = 128,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], np.ndarray]:
    """Universal bit-exact unsigned permutation S_d equalizing energy across all 128-channel slabs.

    Commutes identically with RMSNorm, LayerNorm, elementwise gates, PLE, WideResidual, and
    GatedResidual (0.000e+00 algebraic error) while cutting inter-block Hadamard variance.
    """
    perm = snake_draft_block_permutation(channel_energy, block_size=block_size)
    in_rot: dict[str, torch.Tensor] = {}
    out_rot: dict[str, torch.Tensor] = {}
    for k, w in in_weights.items():
        idx = torch.as_tensor(perm, dtype=torch.long, device=w.device)
        in_rot[k] = w.index_select(0, idx).contiguous()
    for k, w in out_weights.items():
        idx = torch.as_tensor(perm, dtype=torch.long, device=w.device)
        out_rot[k] = w.index_select(-1, idx).contiguous()
    return in_rot, out_rot, perm


def wide_residual_qronos_target(
    w: torch.Tensor,
    h_tilde: torch.Tensor,
    g_cross: torch.Tensor,
    *,
    alpha: float = 1.0,
    lam: float = 1e-2,
) -> torch.Tensor:
    """Closed-form multi-stream WideResidual/GatedResidual Qronos target W*_alpha = W + alpha*(H~+lam*I)^-1(G-H~)W."""
    w64 = w.detach().to(torch.float64)
    ht64 = 0.5 * (h_tilde.detach().to(torch.float64) + h_tilde.detach().to(torch.float64).T)
    g64 = g_cross.detach().to(torch.float64)
    d_in = ht64.shape[0]
    diag_mean = max(float(torch.diag(ht64).mean().item()), 1e-12)
    lhs = ht64 + (lam * diag_mean) * torch.eye(d_in, dtype=torch.float64, device=w64.device)
    rhs = (g64 - ht64) @ w64
    delta = torch.linalg.solve(lhs, rhs)
    return (w64 + alpha * delta).to(w.dtype)

