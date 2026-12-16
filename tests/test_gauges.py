"""FP64 algebraic invariance oracle tests for all 6 zero-fork gauges in FR4a gauges.py."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from honkquant.contract import inspect_model_topology
from honkquant.gauges import (
    apply_gdn_mamba_gauge,
    apply_mla_triple_gauge,
    apply_qk_rope_gauge,
    apply_spinquant_r1,
    apply_swiglu_snake_and_int8_gauge,
    apply_vo_eigenspace_gauge,
)


def _apply_rope(x: torch.Tensor, pos: torch.Tensor, rot_dim: int, style: str = "neox") -> torch.Tensor:
    out = x.clone()
    half = rot_dim // 2
    freqs = 10000.0 ** (-torch.arange(0, half, dtype=torch.float64) / half)
    angles = pos.unsqueeze(-1).to(torch.float64) * freqs.unsqueeze(0)  # [T, half]
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    for p in range(half):
        i, j = (2 * p, 2 * p + 1) if style == "gptj" else (p, p + half)
        x0, x1 = x[..., i], x[..., j]
        out[..., i] = x0 * cos_a[:, p] - x1 * sin_a[:, p]
        out[..., j] = x0 * sin_a[:, p] + x1 * cos_a[:, p]
    return out


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * w


def test_vo_eigenspace_gauge_is_exact_under_gqa_and_full_gate() -> None:
    torch.manual_seed(1)
    t_len, d_in, d_out, d_h, n_q, n_kv = 12, 32, 32, 16, 4, 2
    x = torch.randn((t_len, d_in), dtype=torch.float64)
    wv = torch.randn((d_in, n_kv * d_h), dtype=torch.float64)
    wo = torch.randn((n_q * d_h, d_out), dtype=torch.float64)
    attn = F.softmax(torch.randn((n_q, t_len, t_len), dtype=torch.float64), dim=-1)

    v = (x @ wv).view(t_len, n_kv, d_h)
    cov_y = torch.zeros((n_kv, d_h, d_h), dtype=torch.float64)
    for g in range(n_kv):
        for h in range(g * 2, (g + 1) * 2):
            y_h = attn[h] @ v[:, g, :]
            cov_y[g] += y_h.T @ y_h

    def _run_attn(w_v: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
        vv = (x @ w_v).view(t_len, n_kv, d_h)
        outs = []
        for g in range(n_kv):
            for h in range(g * 2, (g + 1) * 2):
                outs.append(attn[h] @ vv[:, g, :])
        cat = torch.cat(outs, dim=-1)
        return cat @ w_o

    ref = _run_attn(wv, wo)
    for full_gate in (False, True):
        wv2, wo2 = apply_vo_eigenspace_gauge(
            wv, wo, cov_y, num_kv_heads=n_kv, num_q_heads=n_q, full_gate=full_gate, seed=5
        )
        got = _run_attn(wv2, wo2)
        assert float((ref - got).abs().max().item()) < 1e-10


@pytest.mark.parametrize("style", ["neox", "gptj"])
@pytest.mark.parametrize("use_qk_norm", [True, False])
def test_qk_rope_gauge_preserves_attention_logits_at_all_positions(style: str, use_qk_norm: bool) -> None:
    torch.manual_seed(2)
    t_len, d_in, n_q, n_kv, d_h, rot_dim = 10, 32, 4, 2, 16, 12
    pos = torch.tensor([0, 1, 5, 17, 63, 128, 512, 1024, 4096, 8192])
    x = torch.randn((t_len, d_in), dtype=torch.float64)
    wq = torch.randn((d_in, n_q * d_h), dtype=torch.float64)
    wk = torch.randn((d_in, n_kv * d_h), dtype=torch.float64)
    qn = torch.rand((d_h,), dtype=torch.float64) + 0.5 if use_qk_norm else None
    kn = torch.rand((d_h,), dtype=torch.float64) + 0.5 if use_qk_norm else None

    def _scores(q_w, k_w, q_n, k_n) -> torch.Tensor:
        q = (x @ q_w).view(t_len, n_q, d_h)
        k = (x @ k_w).view(t_len, n_kv, d_h)
        if q_n is not None and k_n is not None:
            q = _rmsnorm(q, q_n)
            k = _rmsnorm(k, k_n)
        out = []
        for g in range(n_kv):
            kg = _apply_rope(k[:, g, :], pos, rot_dim, style=style)
            for h in range(g * 2, (g + 1) * 2):
                qh = _apply_rope(q[:, h, :], pos, rot_dim, style=style)
                out.append(qh @ kg.T / math.sqrt(d_h))
        return torch.stack(out, dim=0)

    ref = _scores(wq, wk, qn, kn)
    sq = torch.rand((d_h if use_qk_norm else n_q * d_h,), dtype=torch.float64) + 0.2
    sk = torch.rand((d_h if use_qk_norm else n_kv * d_h,), dtype=torch.float64) + 0.2
    wq2, wk2, qn2, kn2 = apply_qk_rope_gauge(
        wq,
        wk,
        num_q_heads=n_q,
        num_kv_heads=n_kv,
        head_dim=d_h,
        rotary_dim=rot_dim,
        rope_style=style,
        q_norm=qn,
        k_norm=kn,
        sigma_q=sq,
        sigma_k=sk,
        seed=9,
    )
    got = _scores(wq2, wk2, qn2, kn2)
    assert float((ref - got).abs().max().item()) < 1e-10


def test_mla_triple_gauge_preserves_projected_kv_exactly() -> None:
    torch.manual_seed(3)
    x = torch.randn((8, 32), dtype=torch.float64)
    w_kva = torch.randn((32, 16), dtype=torch.float64)
    kv_norm = torch.rand((16,), dtype=torch.float64) + 0.3
    w_uk = torch.randn((16, 24), dtype=torch.float64)
    w_uv = torch.randn((16, 24), dtype=torch.float64)

    c_ref = _rmsnorm(x @ w_kva, kv_norm)
    k_ref, v_ref = c_ref @ w_uk, c_ref @ w_uv

    cov_c = c_ref.T @ c_ref + 1e-3 * torch.eye(16, dtype=torch.float64)
    w_kva2, kv_norm2, w_uk2, w_uv2 = apply_mla_triple_gauge(w_kva, kv_norm, w_uk, w_uv, cov_c=cov_c, seed=4)
    c_got = _rmsnorm(x @ w_kva2, kv_norm2)
    assert float((k_ref - c_got @ w_uk2).abs().max().item()) < 1e-10
    assert float((v_ref - c_got @ w_uv2).abs().max().item()) < 1e-10


def test_swiglu_snake_drafting_balances_blocks_and_is_exact() -> None:
    torch.manual_seed(4)
    d_in, d_ff, d_out = 32, 256, 32
    x = torch.randn((8, d_in), dtype=torch.float64)
    wg = torch.randn((d_in, d_ff), dtype=torch.float64)
    wu = torch.randn((d_in, d_ff), dtype=torch.float64)
    wd = torch.randn((d_ff, d_out), dtype=torch.float64)
    # Cluster all huge outlier channels inside block 0.
    energy = np.ones(d_ff, dtype=np.float64)
    energy[:16] = 100.0
    d_scale = torch.linspace(0.5, 2.0, d_ff, dtype=torch.float64)

    ref = (F.silu(x @ wg) * (x @ wu)) @ wd
    wg2, wu2, wd2, perm = apply_swiglu_snake_and_int8_gauge(
        wg, wu, wd, energy, block_size=128, up_diag_scale=d_scale
    )
    assert wg2 is not None
    got = (F.silu(x @ wg2) * (x @ wu2)) @ wd2
    assert float((ref - got).abs().max().item()) < 1e-10

    # Block 0 and Block 1 energies should now be balanced (ratio ~ 1.0 instead of ~13.4).
    e_perm = energy[perm]
    b0, b1 = e_perm[:128].sum(), e_perm[128:].sum()
    assert max(b0, b1) / min(b0, b1) < 1.01


def test_gdn_mamba_and_spinquant_r1_guard() -> None:
    torch.manual_seed(5)
    x = torch.randn((6, 16), dtype=torch.float64)
    w_in = torch.randn((16, 24), dtype=torch.float64)
    conv_w = torch.randn((16, 1, 4), dtype=torch.float64)
    gn = torch.rand((16,), dtype=torch.float64) + 0.5
    w_out = torch.randn((16, 16), dtype=torch.float64)

    w_in2, conv_w2, gn2, w_out2 = apply_gdn_mamba_gauge(w_in, conv_w, gnorm_w=gn, w_out=w_out, qkv_dim=16)
    assert gn2 is not None and w_out2 is not None
    # Per-channel product w_in[:, c] * conv_w[c] and gn * w_out are exact invariants.
    for c in range(16):
        assert float((w_in[:, c].unsqueeze(1) * conv_w[c].reshape(1, -1) - w_in2[:, c].unsqueeze(1) * conv_w2[c].reshape(1, -1)).abs().max().item()) < 1e-11
    assert float(((x * gn) @ w_out - (x * gn2) @ w_out2).abs().max().item()) < 1e-11

    topo_blocked = inspect_model_topology({"architectures": ["MuseGlimmerForCausalLM"], "model_type": "glimmer", "num_hidden_layers": 4, "hidden_size": 16})
    with pytest.raises(ValueError):
        apply_spinquant_r1({"q": torch.randn((16, 16))}, {"o": torch.randn((16, 16))}, topo_blocked)

    topo_ok = inspect_model_topology({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "num_hidden_layers": 4, "hidden_size": 16})
    w_in_r, w_out_r, _, _ = apply_spinquant_r1({"q": w_out}, {"o": w_out.T}, topo_ok, seed=1)
    assert float((w_out.T @ w_out - w_out_r["o"] @ w_in_r["q"]).abs().max().item()) < 1e-11


def test_agent5_latent_moe_nope_mqa_interblock_perm_and_wide_res_qronos() -> None:
    from honkquant.gauges import (
        apply_interblock_energy_permutation,
        apply_latent_moe_input_whitening_gauge,
        apply_latent_moe_output_orthogonal_gauge,
        apply_nope_mqa_gauge,
        wide_residual_qronos_target,
    )

    torch.manual_seed(55)
    # 1. Latent MoE input GL(d) whitening + output O(d) norm-absorb gauge exact to <1e-11.
    x = torch.randn((16, 32), dtype=torch.float64)
    w_down = torch.randn((32, 24), dtype=torch.float64)
    w1_list = [torch.randn((24, 16), dtype=torch.float64) for _ in range(3)]
    w2_list = [torch.randn((16, 24), dtype=torch.float64) for _ in range(3)]
    lat_norm = torch.rand((24,), dtype=torch.float64) + 0.4
    w_up = torch.randn((24, 32), dtype=torch.float64)

    z = x @ w_down
    h_lat = (z.T @ z) / x.shape[0]
    w_down2, w1_list2, _ = apply_latent_moe_input_whitening_gauge(w_down, w1_list, h_lat, lam=1.0, seed=3)
    w2_list2, lat_norm2, w_up2, _ = apply_latent_moe_output_orthogonal_gauge(w2_list, lat_norm, w_up, seed=4)

    def _run_moe(wd, w1s, w2s, ln, wu) -> torch.Tensor:
        h = x @ wd
        acc = torch.zeros_like(h)
        for w1, w2 in zip(w1s, w2s, strict=True):
            acc = acc + torch.relu(h @ w1).pow(2).clamp(max=7.0) @ w2
        return _rmsnorm(acc, ln) @ wu

    ref_moe = _run_moe(w_down, w1_list, w2_list, lat_norm, w_up)
    got_moe = _run_moe(w_down2, w1_list2, w2_list2, lat_norm2, w_up2)
    assert float((ref_moe - got_moe).abs().max().item()) < 1e-10

    # 2. NoPE MQA O(d_h) and damped GL(d_h) gauges exact on both QK^T and attn @ V @ O.
    t_len, d_in, d_out, n_q, n_kv, d_h = 10, 32, 32, 4, 1, 16
    xm = torch.randn((t_len, d_in), dtype=torch.float64)
    wq = torch.randn((d_in, n_q * d_h), dtype=torch.float64)
    wk = torch.randn((d_in, n_kv * d_h), dtype=torch.float64)
    wv = torch.randn((d_in, n_kv * d_h), dtype=torch.float64)
    wo = torch.randn((n_q * d_h, d_out), dtype=torch.float64)
    km = (xm @ wk).view(t_len, d_h)
    vm = (xm @ wv).view(t_len, d_h)
    cov_k = (km.T @ km) / t_len
    cov_v = (vm.T @ vm) / t_len

    def _run_mqa(q_w, k_w, v_w, o_w) -> torch.Tensor:
        q = (xm @ q_w).view(t_len, n_q, d_h)
        k = (xm @ k_w).view(t_len, d_h)
        v = (xm @ v_w).view(t_len, d_h)
        outs = []
        for h in range(n_q):
            p = F.softmax((q[:, h, :] @ k.T) / math.sqrt(d_h), dim=-1)
            outs.append(p @ v)
        return torch.cat(outs, dim=-1) @ o_w

    ref_mqa = _run_mqa(wq, wk, wv, wo)
    for fp16_kv in (False, True):
        wq2, wk2, wv2, wo2 = apply_nope_mqa_gauge(
            wq, wk, wv, wo,
            num_q_heads=n_q, num_kv_heads=n_kv, head_dim=d_h,
            cov_k=cov_k, cov_v=cov_v, fp16_kv=fp16_kv, lam=1.0, seed=7,
        )
        assert float((ref_mqa - _run_mqa(wq2, wk2, wv2, wo2)).abs().max().item()) < 1e-10

    # 3. Universal inter-block-128 permutation is 0.000e+00 bit-exact and equalizes slab energy.
    energy = np.ones(256, dtype=np.float64)
    energy[:16] = 200.0
    w_in = torch.randn((256, 32), dtype=torch.float64)
    w_out = torch.randn((32, 256), dtype=torch.float64)
    in_r, out_r, perm = apply_interblock_energy_permutation({"a": w_in}, {"b": w_out}, energy, block_size=128)
    assert float((w_out @ w_in - out_r["b"] @ in_r["a"]).abs().max().item()) < 1e-12
    ep = energy[perm]
    assert max(ep[:128].sum(), ep[128:].sum()) / min(ep[:128].sum(), ep[128:].sum()) < 1.01

    # 4. WideResidual Qronos target strictly reduces drifted-activation MSE.
    x_clean = torch.randn((64, 16), dtype=torch.float64)
    x_drift = x_clean @ (torch.eye(16, dtype=torch.float64) + 0.25 * torch.randn((16, 16), dtype=torch.float64))
    w_lin = torch.randn((16, 12), dtype=torch.float64)
    h_t = (x_drift.T @ x_drift) / 64.0
    g_c = (x_drift.T @ x_clean) / 64.0
    w_star = wide_residual_qronos_target(w_lin, h_t, g_c, alpha=1.0, lam=1e-4)
    err_before = float(((x_drift @ w_lin - x_clean @ w_lin) ** 2).mean().item())
    err_after = float(((x_drift @ w_star - x_clean @ w_lin) ** 2).mean().item())
    assert err_after < 0.05 * err_before

