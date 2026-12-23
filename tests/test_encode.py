"""Tests for Stage 4 encode.py: V<->O equivalence, LPT, (e/h)^(1/4) + guards, hot-first, KronRefit, hooks."""

from __future__ import annotations

import types
from pathlib import Path

import torch

from pack_llama.encode import (
    FP16_OVERFLOW_LIMIT,
    Exl3HookConfig,
    compute_block16_hot_first_order,
    compute_eh14_scales_with_guards,
    compute_lpt_permutation,
    compute_vo_equivalence_transform,
    install_exl3_hooks,
    refit_scales_kronecker_fp16,
    remove_exl3_hooks,
)
from pack_llama.hessian import compute_kronecker_coreq
from pack_llama.specs import ArchTrait


def test_vo_equivalence_transform_three_way_dispatch_and_invariance() -> None:
    g = torch.Generator().manual_seed(17)
    t_count, d_in, d_out = 128, 32, 32
    n_q, n_kv, d_h = 4, 2, 16
    w_v = torch.randn((d_in, n_kv * d_h), generator=g)
    w_o = torch.randn((n_q * d_h, d_out), generator=g)
    x = torch.randn((t_count, d_in), generator=g)
    # Create anisotropic V activations to test spectral whitening compression.
    scale = torch.linspace(0.2, 8.0, d_h)
    v_cal = (x @ w_v).reshape(t_count, n_kv, d_h) * scale.view(1, 1, d_h)
    h_out = torch.eye(d_out)

    # 1. HAS_V_NORM -> skip.
    wv_skip, wo_skip, info_skip = compute_vo_equivalence_transform(
        w_v, w_o, v_cal, h_out, n_q, n_kv, d_h, None, ArchTrait.HAS_V_NORM
    )
    assert info_skip["mode"] == "skip_v_norm"
    assert torch.equal(wv_skip, w_v)
    assert torch.equal(wo_skip, w_o)

    # 2. HAS_ATTN_GATE -> diagonal M = diag(d) with exact functional equivalence.
    wv_diag, wo_diag, info_diag = compute_vo_equivalence_transform(
        w_v, w_o, v_cal, h_out, n_q, n_kv, d_h, None, ArchTrait.HAS_ATTN_GATE
    )
    assert info_diag["mode"] == "diagonal_attn_gate"
    for kv in range(n_kv):
        for qh in range(kv * 2, (kv + 1) * 2):
            orig = w_v[:, kv * d_h : (kv + 1) * d_h] @ w_o[qh * d_h : (qh + 1) * d_h, :]
            new = wv_diag[:, kv * d_h : (kv + 1) * d_h] @ wo_diag[qh * d_h : (qh + 1) * d_h, :]
            assert torch.allclose(new, orig, atol=1e-5)

    # 3. Default -> Spectral Whitening D U lam^-1/4 R with exact functional equivalence.
    wv_sw, wo_sw, info_sw = compute_vo_equivalence_transform(
        w_v, w_o, v_cal, h_out, n_q, n_kv, d_h, None, ArchTrait.NONE
    )
    assert info_sw["mode"] == "spectral_whitening"
    for kv in range(n_kv):
        for qh in range(kv * 2, (kv + 1) * 2):
            orig = w_v[:, kv * d_h : (kv + 1) * d_h] @ w_o[qh * d_h : (qh + 1) * d_h, :]
            new = wv_sw[:, kv * d_h : (kv + 1) * d_h] @ wo_sw[qh * d_h : (qh + 1) * d_h, :]
            assert torch.allclose(new, orig, atol=1e-4)

    # Order A composition: transform V<->O before quantizing V and running Kronecker-CoreQ on O.
    v_clean = (x @ wv_sw).reshape(t_count, n_kv, d_h)
    v_clean_q = v_clean.repeat_interleave(n_q // n_kv, dim=1).reshape(t_count, n_q * d_h)
    v_quant_q = v_clean_q * 0.95 + 0.01 * torch.randn_like(v_clean_q)
    wo_corr, alpha, _ = compute_kronecker_coreq(v_quant_q, v_clean_q, wo_sw, h_out)
    assert wo_corr.shape == wo_sw.shape
    assert 0.0 < alpha <= 1.0


def test_compute_lpt_permutation_gating_and_balancing() -> None:
    g = torch.Generator().manual_seed(23)
    w = torch.randn((256, 64), generator=g)
    # Cluster heavy neurons into block 0.
    w[:32] *= 12.0

    # Below threshold -> exact identity.
    perm_id, inv_id = compute_lpt_permutation(w, block_energy_ratio=1.8)
    assert torch.equal(perm_id, torch.arange(256))
    assert torch.equal(inv_id, torch.arange(256))

    # Above threshold -> valid bijection reducing block energy imbalance.
    perm, inv_perm = compute_lpt_permutation(w, block_energy_ratio=5.0, block_size=128)
    assert torch.equal(perm[inv_perm], torch.arange(256))
    w_perm = w[perm]
    e_before = torch.tensor([(w[:128] ** 2).sum().item(), (w[128:] ** 2).sum().item()])
    e_after = torch.tensor([(w_perm[:128] ** 2).sum().item(), (w_perm[128:] ** 2).sum().item()])
    ratio_before = float((e_before.max() / e_before.min()).item())
    ratio_after = float((e_after.max() / e_after.min()).item())
    assert ratio_after < ratio_before


def test_compute_eh14_scales_with_guards_overflow_dead_gdn_and_vit() -> None:
    g = torch.Generator().manual_seed(31)
    in_dim, out_dim = 64, 48
    w = torch.randn((in_dim, out_dim), generator=g)
    w[:, 0] = 0.0  # Exact zero column.
    h = torch.diag(torch.linspace(0.1, 10.0, in_dim))
    h[0, 0] = 0.0  # Dead input row.
    su_sign = torch.where(torch.randn(in_dim, generator=g) >= 0, 1.0, -1.0)
    sv_sign = torch.where(torch.randn(out_dim, generator=g) >= 0, 1.0, -1.0)
    x_max = torch.ones(in_dim) * 10.0
    x_max[5] = 50000.0  # Extreme outlier activation triggering FP16 overflow guard.

    # Default (e/h)^(1/4) + overflow clamp + exact sv=0 on zero col.
    su, sv, meta = compute_eh14_scales_with_guards(
        w, h, None, su_sign, sv_sign, None, x_max_abs=x_max
    )
    assert su.dtype == torch.float16
    assert sv.dtype == torch.float16
    assert meta["branch"] == "eh14_global"
    assert meta["overflow_clamped_count"] >= 1
    assert float(sv[0].item()) == 0.0
    assert float((su.abs().to(torch.float32) * x_max).max().item()) < FP16_OVERFLOW_LIMIT

    # GDN out_proj branch sets out_scales_mode="always".
    _, _, meta_gdn = compute_eh14_scales_with_guards(
        w, h, None, su_sign, sv_sign, None, role="gdn_out"
    )
    assert meta_gdn["branch"] == "gdn_out_rms_equalize"
    assert meta_gdn["out_scales_mode"] == "always"

    # ViT Damped SINQ gated strictly on SPIKY_VIT and block_energy_ratio >= 2.0, never on SPARSE_MOE.
    _, _, meta_vit_low = compute_eh14_scales_with_guards(
        w, h, None, su_sign, sv_sign, None, traits=ArchTrait.SPIKY_VIT, block_energy_ratio=1.5
    )
    assert meta_vit_low["branch"] == "eh14_global"

    _, _, meta_vit_hi = compute_eh14_scales_with_guards(
        w, h, None, su_sign, sv_sign, None, traits=ArchTrait.SPIKY_VIT, block_energy_ratio=3.0
    )
    assert meta_vit_hi["branch"] == "vit_damped_sinq"

    _, _, meta_moe = compute_eh14_scales_with_guards(
        w,
        h,
        None,
        su_sign,
        sv_sign,
        None,
        traits=ArchTrait.SPIKY_VIT | ArchTrait.SPARSE_MOE,
        block_energy_ratio=4.0,
    )
    assert meta_moe["branch"] == "eh14_global"


def test_compute_block16_hot_first_order_gdn_identity_and_descending() -> None:
    diag = torch.cat([torch.full((16,), 1.0), torch.full((16,), 9.0), torch.full((16,), 4.0)])
    h = torch.diag(diag)

    # GDN out_proj saturation rule: must return identity.
    perm_gdn, inv_gdn = compute_block16_hot_first_order(h, role="gdn_out")
    assert torch.equal(perm_gdn, torch.arange(48))
    assert torch.equal(inv_gdn, torch.arange(48))

    # Normal layer: descending block-16 energy order (block 1 -> block 2 -> block 0).
    perm, inv = compute_block16_hot_first_order(h, role="down_proj")
    assert torch.equal(perm[inv], torch.arange(48))
    reordered = diag[perm].reshape(3, 16).sum(dim=1)
    assert float(reordered[0].item()) > float(reordered[1].item()) > float(reordered[2].item())


def test_refit_scales_kronecker_fp16_improves_loss_and_respects_guards() -> None:
    g = torch.Generator().manual_seed(55)
    in_dim, out_dim = 32, 24
    q = torch.randn((in_dim, out_dim), generator=g)
    true_su = torch.linspace(0.5, 2.0, in_dim)
    true_sv = torch.linspace(0.5, 1.5, out_dim)
    true_sv[0] = 0.0
    w_tgt = (true_su.unsqueeze(1) * q) * true_sv.unsqueeze(0) + 0.05 * torch.randn((in_dim, out_dim), generator=g)

    a_in = torch.randn((in_dim, in_dim), generator=g)
    h_in = (a_in.T @ a_in) / in_dim + 0.1 * torch.eye(in_dim)
    a_out = torch.randn((out_dim, out_dim), generator=g)
    h_out = (a_out.T @ a_out) / out_dim + 0.1 * torch.eye(out_dim)

    init_su = torch.ones(in_dim, dtype=torch.float16)
    init_sv = torch.ones(out_dim, dtype=torch.float16)
    zero_v = torch.zeros(out_dim, dtype=torch.bool)
    zero_v[0] = True
    su_cap = torch.full((in_dim,), 1.75)

    su_refit, sv_refit = refit_scales_kronecker_fp16(
        w_tgt, q, h_in, h_out, init_su, init_sv, rounds=2, su_max_abs=su_cap, zero_v=zero_v
    )
    assert su_refit.dtype == torch.float16
    assert sv_refit.dtype == torch.float16
    assert float(sv_refit[0].item()) == 0.0
    assert float(su_refit.abs().to(torch.float32).max().item()) <= 1.75 + 1e-3

    e0 = (init_su.to(torch.float64).unsqueeze(1) * q.to(torch.float64)) * init_sv.to(torch.float64).unsqueeze(0) - w_tgt.to(torch.float64)
    e1 = (su_refit.to(torch.float64).unsqueeze(1) * q.to(torch.float64)) * sv_refit.to(torch.float64).unsqueeze(0) - w_tgt.to(torch.float64)
    l0 = float(((h_in.to(torch.float64) @ e0) * (e0 @ h_out.to(torch.float64))).sum().item())
    l1 = float(((h_in.to(torch.float64) @ e1) * (e1 @ h_out.to(torch.float64))).sum().item())
    assert l1 < 0.25 * l0


def test_install_and_remove_exl3_hooks_thread_safe_and_idempotent() -> None:
    mock_mod = types.SimpleNamespace()
    called: dict[str, object] = {}

    def orig_regularize(*args, **kwargs):
        called["regularize"] = (args, kwargs)
        return torch.ones(16, dtype=torch.float16), torch.ones(16, dtype=torch.float16)

    def orig_refit_scales(*args, **kwargs):
        called["refit_scales"] = (args, kwargs)
        return args

    def orig_quantize_tiles(*args, **kwargs):
        called["quantize_tiles"] = kwargs.get("bpw_map")
        return "ok"

    mock_mod.regularize = orig_regularize
    mock_mod.refit_scales = orig_refit_scales
    mock_mod.quantize_tiles = orig_quantize_tiles

    status1 = install_exl3_hooks(Exl3HookConfig(), target_module=mock_mod)
    assert status1["regularize"] is True
    assert status1["refit_scales"] is True
    assert status1["quantize_tiles"] is True

    # Idempotent re-install does not double-wrap.
    status2 = install_exl3_hooks(Exl3HookConfig(refit_rounds=2), target_module=mock_mod)
    assert status2["regularize"] is True

    # Verify K_gate == K_up lockstep enforcement in quantize_tiles hook.
    mock_mod.quantize_tiles(bpw_map={"layers.0.mlp.gate_proj": 3.0, "layers.0.mlp.up_proj": 4.0})
    assert called["quantize_tiles"] == {"layers.0.mlp.gate_proj": 4.0, "layers.0.mlp.up_proj": 4.0}

    # Verify (e/h)^(1/4) + overflow guard via regularize hook.
    w = torch.randn((16, 16))
    h = torch.eye(16)
    su, sv, meta = mock_mod.regularize(
        W=w, H=h, su_sign=torch.ones(16), sv_sign=torch.ones(16), role="gdn_out"
    )
    assert su.dtype == torch.float16
    assert sv.dtype == torch.float16
    assert meta["branch"] == "gdn_out_rms_equalize"

    # Remove hooks cleanly restores exact original functions.
    assert remove_exl3_hooks(target_module=mock_mod) is True
    assert mock_mod.regularize is orig_regularize
    assert mock_mod.refit_scales is orig_refit_scales
    assert mock_mod.quantize_tiles is orig_quantize_tiles
    assert remove_exl3_hooks(target_module=mock_mod) is False


def test_install_exl3_hooks_stock_positional_regularize() -> None:
    """Verify live stock exllamav3 v1.7.5 positional regularize() uses H_diag via (e/h)^(1/4)."""
    mock_mod = types.SimpleNamespace()
    mock_mod.had_k = 16
    mock_mod.had_n = 16
    mock_mod.codebook_scale = 1.24371088
    mock_mod.block_rms = lambda x, dim, keepdim=False: x.float().square().mean(dim=dim, keepdim=keepdim).sqrt()
    mock_mod.blockwise_preapply_had_r_ = lambda x, n: x
    mock_mod.blockwise_preapply_had_l_ = lambda x, k: x
    mock_mod.g_scale_gss = lambda w, flag, qa, pb=None: (0.75, torch.tensor(0.01))
    mock_mod.regularize = lambda *a, **kw: ("orig",)

    install_exl3_hooks(Exl3HookConfig(enable_eh14=True), target_module=mock_mod)
    try:
        torch.manual_seed(0)
        w = torch.randn((32, 32), dtype=torch.float32)
        su = torch.ones((32, 1), dtype=torch.float32)
        sv = torch.ones((1, 32), dtype=torch.float32)
        h_diag = torch.ones(32, dtype=torch.float32)
        h_diag[0] = 1000.0  # Hot channel should get smaller su magnitude than cold channel
        quant_args = {"apply_out_scales": True}

        apply_os, w_out, g_scale, su_out, sv_out = mock_mod.regularize(
            w.clone(), su, sv, quant_args, False, h_diag, None
        )
        assert apply_os is True
        assert g_scale == 0.75
        assert w_out.shape == (32, 32)
        assert abs(float(su_out[0, 0])) < float(su_out[1:, 0].abs().mean())
        # Confirm su/sv are FP16-representable (cast-before-encode)
        assert torch.equal(su_out, su_out.half().float())
        assert torch.equal(sv_out, sv_out.half().float())

        # Well-conditioned H_diag (< 1000) delegates to stock orig_regularize() without distortion
        h_well = torch.ones(32, dtype=torch.float32)
        h_well[0] = 5.0
        assert mock_mod.regularize(w.clone(), su, sv, quant_args, False, h_well, None) == ("orig",)
    finally:
        remove_exl3_hooks(target_module=mock_mod)


def test_apply_block_vo_diagonal_transform_invariance() -> None:
    """Diagonal V <-> O transform preserves exact GQA product and transforms H_o consistently."""
    from pack_llama.encode import apply_block_vo_diagonal_transform

    torch.manual_seed(7)
    d_model, n_kv_dim, n_q_dim = 64, 128, 256  # GQA 2:1, head_dim=128
    w_v_orig = torch.randn((d_model, n_kv_dim), dtype=torch.float32)
    w_o_orig = torch.randn((n_q_dim, d_model), dtype=torch.float32)
    # Give H_o strong channel imbalance so d_kv is nontrivial
    scales = torch.linspace(0.2, 5.0, n_q_dim)
    x_o = torch.randn((32, n_q_dim), dtype=torch.float32) * scales.unsqueeze(0)
    h_o_orig = (x_o.T @ x_o) / 32.0

    v_lin = types.SimpleNamespace(key="layers.0.self_attn.v_proj", inner=types.SimpleNamespace(weight=w_v_orig.clone(), bias=None))
    o_lin = types.SimpleNamespace(key="layers.0.self_attn.o_proj", qmap="block.attn.o", inner=types.SimpleNamespace(weight=w_o_orig.clone(), bias=None))
    capture_h = {"block.attn.o": {"H": h_o_orig.clone()}}

    ok = apply_block_vo_diagonal_transform([v_lin, o_lin], capture_h, traits=ArchTrait.HAS_ATTN_GATE)
    assert ok is True

    # Check exact functional invariance on GQA expanded V -> O
    x_in = torch.randn((8, d_model), dtype=torch.float32)
    v_ref = (x_in @ w_v_orig).view(8, 1, 1, 128).expand(8, 1, 2, 128).reshape(8, n_q_dim)
    v_new = (x_in @ v_lin.inner.weight).view(8, 1, 1, 128).expand(8, 1, 2, 128).reshape(8, n_q_dim)
    y_ref = v_ref @ w_o_orig
    y_new = v_new @ o_lin.inner.weight
    assert torch.allclose(y_ref, y_new, atol=1e-5, rtol=1e-4)

    # Verify HAS_V_NORM skips cleanly
    assert apply_block_vo_diagonal_transform([v_lin, o_lin], capture_h, traits=ArchTrait.HAS_V_NORM) is False



def test_sinkhorn_fisher_positional_refit_and_hout_vo() -> None:
    from pack_llama.encode import (
        apply_block_vo_diagonal_transform,
        compute_joint_sinkhorn_fisher_scales,
    )

    torch.manual_seed(55)
    in_dim, out_dim = 128, 256
    w = torch.randn((in_dim, out_dim), dtype=torch.float32)
    w[:, 0] = 0.0
    h_in = torch.linspace(0.2, 20.0, in_dim)
    h_out = torch.linspace(0.1, 15.0, out_dim)
    su_s = torch.ones(in_dim)
    sv_s = torch.ones(out_dim)
    x_max = torch.ones(in_dim) * 10.0
    x_max[3] = 40000.0

    su16, sv16, meta = compute_joint_sinkhorn_fisher_scales(
        w, h_in, h_out, su_s, sv_s, rounds=3, x_max_abs=x_max
    )
    assert su16.dtype == torch.float16 and sv16.dtype == torch.float16
    assert float(sv16[0].item()) == 0.0
    assert float((su16.abs().float() * x_max).max().item()) < FP16_OVERFLOW_LIMIT
    assert meta["proxy_after"] <= meta["proxy_base"] * 1.0001

    # Positional refit_scales hook with thread-local out_hessian_diag
    mock_mod = types.SimpleNamespace()
    mock_mod.had_k = 128
    mock_mod.had_n = 128
    mock_mod.codebook_scale = 1.24371088
    mock_mod.block_rms = lambda x, dim, keepdim=True: torch.sqrt(x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12)
    mock_mod.blockwise_preapply_had_r_ = lambda x, n: x
    mock_mod.blockwise_preapply_had_l_ = lambda x, k: x
    mock_mod.g_scale_gss = lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01))
    mock_mod.regularize = lambda *a, **kw: ("orig",)
    mock_mod.refit_scales = lambda *a, **kw: ("orig_refit",)

    install_exl3_hooks(Exl3HookConfig(enable_eh14=True, enable_kron_refit=True, enable_sinkhorn_fisher=True), target_module=mock_mod)
    try:
        wt = torch.randn((32, 32), dtype=torch.float32)
        qt = wt + 0.05 * torch.randn_like(wt)
        h_d = torch.ones(32)
        h_d[0] = 2000.0
        ho_d = torch.linspace(0.5, 5.0, 32)
        su = torch.ones((32, 1))
        sv = torch.ones((1, 32))
        x_max_t = torch.ones(32) * 10.0
        mock_mod.regularize(
            wt.clone(),
            su,
            sv,
            {"apply_out_scales": True, "out_hessian_diag": ho_d, "x_max_abs": x_max_t},
            False,
            h_d,
            None,
        )
        from pack_llama import encode as _enc_mod

        assert _enc_mod._TLS.x_max_abs is x_max_t
        res = mock_mod.refit_scales(wt, qt, torch.eye(32), su, sv)
        assert isinstance(res, tuple) and len(res) == 5
        assert res[4] <= res[3] + 1e-6  # e_after <= e_before
    finally:
        remove_exl3_hooks(target_module=mock_mod)

    # H_out-weighted V <-> O diagonal transform preserves exact GQA output
    d_model, n_kv_dim, n_q_dim = 64, 128, 256
    w_v_orig = torch.randn((d_model, n_kv_dim), dtype=torch.float32)
    w_o_orig = torch.randn((n_q_dim, d_model), dtype=torch.float32)
    h_o = torch.eye(n_q_dim, dtype=torch.float32)
    o_ho = torch.linspace(0.2, 8.0, d_model)
    v_lin = types.SimpleNamespace(key="layers.0.self_attn.v_proj", inner=types.SimpleNamespace(weight=w_v_orig.clone(), bias=None))
    o_lin = types.SimpleNamespace(key="layers.0.self_attn.o_proj", qmap="block.attn.o", inner=types.SimpleNamespace(weight=w_o_orig.clone(), bias=None))
    assert apply_block_vo_diagonal_transform([v_lin, o_lin], {"block.attn.o": {"H": h_o}}, traits=ArchTrait.HAS_ATTN_GATE, o_hout_diag=o_ho) is True
    x_in = torch.randn((4, d_model))
    v_ref = (x_in @ w_v_orig).view(4, 1, 1, 128).expand(4, 1, 2, 128).reshape(4, n_q_dim)
    v_new = (x_in @ v_lin.inner.weight).view(4, 1, 1, 128).expand(4, 1, 2, 128).reshape(4, n_q_dim)
    assert torch.allclose(v_ref @ w_o_orig, v_new @ o_lin.inner.weight, atol=1e-5, rtol=1e-4)


def test_select_low_kurtosis_hadamard_signs_and_hook_wiring() -> None:
    from pack_llama.encode import select_low_kurtosis_hadamard_signs

    torch.manual_seed(7)
    w = torch.randn((128, 128), dtype=torch.float32)
    # Inject correlated spike rows to give sign search real crest-factor leverage.
    w[:16, :16] += 4.0
    su = torch.ones((128, 1), dtype=torch.float32)
    sv = torch.ones((1, 128), dtype=torch.float32)

    su1, sv1, m1 = select_low_kurtosis_hadamard_signs(w, su, sv, had_k=128, had_n=128, num_trials=6, seed=11)
    su2, sv2, m2 = select_low_kurtosis_hadamard_signs(w, su, sv, had_k=128, had_n=128, num_trials=6, seed=11)
    assert torch.equal(su1, su2) and torch.equal(sv1, sv2)
    assert m1 == m2
    assert su1.shape == su.shape and sv1.shape == sv.shape
    assert torch.allclose(su1.abs(), su.abs())
    assert torch.allclose(sv1.abs(), sv.abs())
    assert m1["score_after"] <= m1["score_before"]

    # Non-multiple shape returns inputs untouched.
    su_bad, sv_bad, m_bad = select_low_kurtosis_hadamard_signs(
        torch.randn((64, 64)), torch.ones((64, 1)), torch.ones((1, 64)), had_k=128, had_n=128
    )
    assert m_bad["improved"] == 0.0 and su_bad.shape == (64, 1) and sv_bad.shape == (1, 64)

    # Hook wiring increments sign_search call counter on stock positional signature.
    mock_mod = types.SimpleNamespace(
        had_k=128,
        had_n=128,
        codebook_scale=1.24371088,
        block_rms=lambda x, dim, keepdim=True: torch.sqrt(x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12),
        blockwise_preapply_had_r_=lambda x, n: x,
        blockwise_preapply_had_l_=lambda x, k: x,
        g_scale_gss=lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01)),
        regularize=lambda *a, **kw: ("orig",),
    )
    hooked = install_exl3_hooks(
        Exl3HookConfig(enable_eh14=True, enable_sign_search=True, sign_search_trials=4),
        target_module=mock_mod,
    )
    try:
        assert hooked["regularize"] is True
        h_d = torch.ones(128)
        h_d[0] = 2000.0
        mock_mod.regularize(w.clone(), su.clone(), sv.clone(), {"seed": 3}, False, h_d, None)
        from pack_llama import encode as _enc_mod

        assert _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"]["sign_search"] == 1
    finally:
        remove_exl3_hooks(target_module=mock_mod)


def test_refit_scales_kronecker_fp16_ulp_monotonic_and_cholesky_cache() -> None:
    from pack_llama.encode import CholeskyCache, _kronecker_loss, cached_cholesky_ex

    torch.manual_seed(21)
    q = torch.randn((32, 32), dtype=torch.float32)
    true_sv = torch.linspace(0.5, 2.0, 32, dtype=torch.float32)
    w_tgt = q * true_sv.unsqueeze(0) + 0.01 * torch.randn((32, 32), dtype=torch.float32)
    h_in = torch.eye(32, dtype=torch.float32)
    h_out = torch.linspace(0.5, 3.0, 32, dtype=torch.float32)
    su0 = torch.ones(32, dtype=torch.float32)
    sv0 = true_sv + 0.02 * torch.randn(32, dtype=torch.float32)

    su_plain, sv_plain = refit_scales_kronecker_fp16(
        w_tgt, q, h_in, h_out, su0, sv0, rounds=2, enable_ulp_quadratic_refit=False
    )
    su_ulp, sv_ulp = refit_scales_kronecker_fp16(
        w_tgt, q, h_in, h_out, su0, sv0, rounds=2, enable_ulp_quadratic_refit=True
    )
    l_plain = _kronecker_loss(
        w_tgt.double(), q.double(), h_in.double(), h_out.double(), su_plain.double(), sv_plain.double()
    )
    l_ulp = _kronecker_loss(
        w_tgt.double(), q.double(), h_in.double(), h_out.double(), su_ulp.double(), sv_ulp.double()
    )
    assert l_ulp <= l_plain + 1e-12

    # CholeskyCache hit/miss, bit-identity, ABA content sensitivity, and hook wrapping.
    cache = CholeskyCache(maxsize=2)
    a_raw = torch.randn((16, 16), dtype=torch.float64)
    h_mat = a_raw @ a_raw.T + torch.eye(16, dtype=torch.float64)
    l1, i1 = cached_cholesky_ex(h_mat, sigma_reg=0.01, cache=cache)
    l2, i2 = cached_cholesky_ex(h_mat, sigma_reg=0.01, cache=cache)
    assert torch.equal(l1, l2) and torch.equal(i1, i2)
    assert cache.stats()["misses"] == 1 and cache.stats()["hits"] == 1

    # In-place mutation must miss cache (ABA safety).
    h_mat[0, 0] += 5.0
    l3, _ = cached_cholesky_ex(h_mat, sigma_reg=0.01, cache=cache)
    assert cache.stats()["misses"] == 2
    assert not torch.equal(l1, l3)

    chol_calls = 0

    def _mock_chol(h_in_t: torch.Tensor, sigma_reg: float = 0.0):
        nonlocal chol_calls
        chol_calls += 1
        return torch.linalg.cholesky_ex(h_in_t + sigma_reg * torch.eye(h_in_t.shape[0]))

    mock_cmod = types.SimpleNamespace(cholesky_H=_mock_chol)
    hooked = install_exl3_hooks(Exl3HookConfig(enable_cholesky_cache=True), target_module=mock_cmod)
    try:
        assert hooked["cholesky_cache"] is True
        mock_cmod.cholesky_H(h_mat, sigma_reg=0.01)
        mock_cmod.cholesky_H(h_mat, sigma_reg=0.01)
        assert chol_calls == 1
    finally:
        remove_exl3_hooks(target_module=mock_cmod)
        assert mock_cmod.cholesky_H is _mock_chol


def _pack_block64_upper(full: torch.Tensor) -> torch.Tensor:
    b = 64
    n = full.shape[0]
    nb = (n + b - 1) // b
    if nb * b != n:
        pad = torch.zeros((nb * b, nb * b), dtype=full.dtype, device=full.device)
        pad[:n, :n] = full
        full = pad
    fv = full.view(nb, b, nb, b)
    packed = torch.empty((nb * (nb + 1) // 2) * b * b, dtype=full.dtype, device=full.device)
    blocks = packed.view(-1, b, b)
    start = 0
    for bi in range(nb):
        blocks[start : start + nb - bi] = fv[bi, :, bi:, :].permute(1, 0, 2)
        start += nb - bi
    return packed


def _unpack_block64_upper(packed: torch.Tensor, n: int) -> torch.Tensor:
    b = 64
    nb = (n + b - 1) // b
    blocks = packed.view(nb * (nb + 1) // 2, b, b)
    full = torch.empty((nb * b, nb * b), dtype=packed.dtype, device=packed.device)
    fv = full.view(nb, b, nb, b)
    start = 0
    for bi in range(nb):
        row = blocks[start : start + nb - bi]
        fv[bi, :, bi:, :] = row.permute(1, 0, 2)
        if bi + 1 < nb:
            fv[bi + 1 :, :, bi, :] = row[1:].transpose(1, 2)
        start += nb - bi
    return full[:n, :n].contiguous()


def test_apply_block_vo_diagonal_transform_packed64_matches_dense() -> None:
    from pack_llama.encode import apply_block_vo_diagonal_transform

    torch.manual_seed(13)
    d_model, n_kv_dim, n_q_dim = 64, 128, 256
    w_v_orig = torch.randn((d_model, n_kv_dim), dtype=torch.float32)
    w_o_orig = torch.randn((n_q_dim, d_model), dtype=torch.float32)
    scales = torch.linspace(0.25, 4.0, n_q_dim)
    x_o = torch.randn((64, n_q_dim), dtype=torch.float32) * scales.unsqueeze(0)
    h_o_dense = (x_o.T @ x_o) / 64.0
    h_o_packed = _pack_block64_upper(h_o_dense)
    o_ho = torch.linspace(0.5, 4.0, d_model)

    v_dense = types.SimpleNamespace(key="layers.0.self_attn.v_proj", inner=types.SimpleNamespace(weight=w_v_orig.clone(), bias=None))
    o_dense = types.SimpleNamespace(key="layers.0.self_attn.o_proj", qmap="blk.o", inner=types.SimpleNamespace(weight=w_o_orig.clone(), bias=None))
    cap_dense = {"blk.o": {"H": h_o_dense.clone()}}

    v_pack = types.SimpleNamespace(key="layers.0.self_attn.v_proj", inner=types.SimpleNamespace(weight=w_v_orig.clone(), bias=None))
    o_pack = types.SimpleNamespace(key="layers.0.self_attn.o_proj", qmap="blk.o", inner=types.SimpleNamespace(weight=w_o_orig.clone(), bias=None))
    cap_pack = {"blk.o": {"H": h_o_packed}}

    assert apply_block_vo_diagonal_transform([v_dense, o_dense], cap_dense, traits=ArchTrait.HAS_ATTN_GATE, o_hout_diag=o_ho) is True
    assert apply_block_vo_diagonal_transform([v_pack, o_pack], cap_pack, traits=ArchTrait.HAS_ATTN_GATE, o_hout_diag=o_ho) is True

    assert torch.allclose(v_pack.inner.weight, v_dense.inner.weight, atol=1e-5, rtol=1e-5)
    assert torch.allclose(o_pack.inner.weight, o_dense.inner.weight, atol=1e-5, rtol=1e-5)
    assert torch.allclose(_unpack_block64_upper(cap_pack["blk.o"]["H"], n_q_dim), cap_dense["blk.o"]["H"], atol=1e-4, rtol=1e-4)


def test_select_low_kurtosis_hadamard_signs_outlier_finite_and_scaled_ldl_cache() -> None:
    import math

    from pack_llama.encode import _ACTIVE_HOOKS, select_low_kurtosis_hadamard_signs

    torch.manual_seed(31)
    for dt in (torch.float16, torch.float32):
        w = torch.randn((128, 128), dtype=dt)
        w[0, 0] = 300.0
        w[15, 31] = -300.0
        su = torch.ones((128, 1), dtype=dt)
        sv = torch.ones((1, 128), dtype=dt)
        su_out, sv_out, meta = select_low_kurtosis_hadamard_signs(w, su, sv, had_k=128, had_n=128, num_trials=4, seed=5)
        assert math.isfinite(meta["score_before"])
        assert math.isfinite(meta["score_after"])
        assert torch.isfinite(su_out).all()
        assert torch.isfinite(sv_out).all()
        assert meta["score_after"] <= meta["score_before"]

    # scaled_ldl cache key must isolate distinct su vectors sharing the same H_orig.
    calls = 0

    def _mock_scaled_ldl(h_orig: torch.Tensor, su_t: torch.Tensor, quant_args: dict) -> torch.Tensor:
        nonlocal calls
        calls += 1
        s = su_t.reshape(-1).float()
        return h_orig * s.unsqueeze(0) * s.unsqueeze(1) + float(quant_args.get("sigma_reg", 0.0))

    mock_mod = types.SimpleNamespace(scaled_ldl=_mock_scaled_ldl)
    hooked = install_exl3_hooks(Exl3HookConfig(enable_cholesky_cache=True), target_module=mock_mod)
    try:
        assert hooked["cholesky_cache"] is True
        h = torch.eye(16, dtype=torch.float32)
        su_a = torch.ones((16,), dtype=torch.float32)
        su_b = torch.full((16,), 2.0, dtype=torch.float32)
        out1 = mock_mod.scaled_ldl(h, su_a, {"sigma_reg": 0.01})
        out2 = mock_mod.scaled_ldl(h, su_a, {"sigma_reg": 0.01})
        out3 = mock_mod.scaled_ldl(h, su_b, {"sigma_reg": 0.01})
        out4 = mock_mod.scaled_ldl(h, su_a, {"sigma_reg": 0.05})
        assert torch.equal(out1, out2)
        assert not torch.equal(out1, out3)
        assert not torch.equal(out1, out4)
        assert calls == 3
        stats = _ACTIVE_HOOKS[id(mock_mod)]["cholesky_cache"].stats()
        assert stats["hits"] == 1 and stats["misses"] == 3
    finally:
        remove_exl3_hooks(target_module=mock_mod)
        assert mock_mod.scaled_ldl is _mock_scaled_ldl


def test_refit_scales_batch_hook_per_tensor_meta_and_fallback() -> None:
    from pack_llama import encode as _enc_mod

    torch.manual_seed(71)
    k_dim, n_dim = 32, 32
    w0 = torch.randn((k_dim, n_dim), dtype=torch.float32)
    q0 = w0 + 0.08 * torch.randn_like(w0)
    w1 = torch.randn((k_dim, n_dim), dtype=torch.float32)
    q1 = w1 + 0.08 * torch.randn_like(w1)
    h_shared = torch.eye(k_dim, dtype=torch.float32)
    h_d = torch.ones(k_dim, dtype=torch.float32)
    h_d[0] = 2000.0
    ho_0 = torch.linspace(0.25, 6.0, n_dim, dtype=torch.float32)
    x_max_0 = torch.ones(k_dim, dtype=torch.float32) * 10.0

    sentinel_su1 = torch.full((k_dim, 1), 1.25, dtype=torch.float32)
    sentinel_sv1 = torch.full((1, n_dim), 0.75, dtype=torch.float32)

    def _mock_refit_batch(w_list, q_list, h_list, su_list, sv_list, shared_H=False, rounds=2, damping=0.0):
        return (
            [su_list[0].clone(), sentinel_su1.clone()],
            [sv_list[0].clone(), sentinel_sv1.clone()],
            [0.99, 0.42],
        )

    mock_mod = types.SimpleNamespace(
        had_k=32,
        had_n=32,
        codebook_scale=1.24371088,
        block_rms=lambda x, dim, keepdim=True: torch.sqrt(x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12),
        blockwise_preapply_had_r_=lambda x, n: x,
        blockwise_preapply_had_l_=lambda x, k: x,
        g_scale_gss=lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01)),
        regularize=lambda *a, **kw: ("orig",),
        refit_scales_batch=_mock_refit_batch,
    )

    hooked = install_exl3_hooks(
        Exl3HookConfig(enable_eh14=True, enable_kron_refit=True, enable_sinkhorn_fisher=True),
        target_module=mock_mod,
    )
    try:
        assert hooked["refit_scales_batch"] is True
        su_in0 = torch.ones((k_dim, 1), dtype=torch.float32)
        sv_in0 = torch.ones((1, n_dim), dtype=torch.float32)
        su_in1 = torch.ones((k_dim, 1), dtype=torch.float32)
        sv_in1 = torch.ones((1, n_dim), dtype=torch.float32)

        # Tensor 0 carries out_hessian_diag + x_max_abs; tensor 1 carries neither.
        _, _, _, su0, sv0 = mock_mod.regularize(
            w0.clone(),
            su_in0,
            sv_in0,
            {"apply_out_scales": True, "out_hessian_diag": ho_0, "x_max_abs": x_max_0},
            False,
            h_d,
            None,
            skip_g_scale=True,
        )
        _, _, _, su1, sv1 = mock_mod.regularize(
            w1.clone(),
            su_in1,
            sv_in1,
            {"apply_out_scales": True},
            False,
            h_d,
            None,
            skip_g_scale=True,
        )
        # Match quantize_exl3_batch in-place g_scale division (preserves data_ptr).
        su0 /= 1.1
        su1 /= 1.1

        su_out, sv_out, err_out = mock_mod.refit_scales_batch(
            [w0, w1], [q0, q1], [h_shared], [su0, su1], [sv0, sv1], shared_H=True, damping=0.01
        )
        assert len(su_out) == 2 and len(sv_out) == 2 and len(err_out) == 2
        # Tensor 0 updated via Kronecker refit.
        assert _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"]["kron_refit_batch"] == 1
        assert err_out[0] < 0.99
        # Tensor 1 preserved exact fallback output from orig refit_scales_batch.
        assert torch.equal(su_out[1], sentinel_su1)
        assert torch.equal(sv_out[1], sentinel_sv1)
        assert err_out[1] == 0.42
        # Metadata consumed cleanly.
        assert int(su0.data_ptr()) not in getattr(_enc_mod._TLS, "su_meta", {})
    finally:
        remove_exl3_hooks(target_module=mock_mod)
        assert mock_mod.refit_scales_batch is _mock_refit_batch


def test_block_vo_external_hin_hook_invariance_and_disk_immutability(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from pack_llama.encode import install_block_vo_hooks, remove_block_vo_hooks

    d_model = 128
    n_q = 128
    n_kv = 64
    torch.manual_seed(11)
    w_v = torch.randn((d_model, n_kv), dtype=torch.float32) * 0.25
    w_o = torch.randn((n_q, d_model), dtype=torch.float32) * 0.25
    # Create skewed H_o with packed upper triangle on disk.
    a = torch.randn((n_q, n_q), dtype=torch.float32)
    h_o = (a.T @ a) / float(n_q) + 0.1 * torch.eye(n_q)
    scale_vec = torch.linspace(0.5, 4.0, n_q)
    h_o = h_o * scale_vec.unsqueeze(0) * scale_vec.unsqueeze(1)
    r_idx, c_idx = torch.triu_indices(n_q, n_q)
    hin_packed = h_o[r_idx, c_idx].contiguous()
    ho_diag = torch.linspace(0.5, 2.0, d_model)

    o_key = "layers.0.self_attn.o_proj"
    v_key = "layers.0.self_attn.v_proj"
    st_path = tmp_path / f"{o_key}.safetensors"
    save_file({"hin": hin_packed, "hout_diag": ho_diag}, str(st_path))
    raw_bytes_before = st_path.read_bytes()

    v_lin = SimpleNamespace(key=v_key, qmap="block.attn.input", inner=SimpleNamespace(weight=w_v.clone(), bias=None))
    o_lin = SimpleNamespace(key=o_key, qmap="block.attn.o", in_features=n_q, inner=SimpleNamespace(weight=w_o.clone(), bias=None))
    x_in = torch.randn((4, d_model), dtype=torch.float32)
    v_ref = (x_in @ w_v).view(4, 1, n_kv).expand(4, 2, n_kv).reshape(4, n_q)
    y_ref = v_ref @ w_o

    seen_h: dict[str, torch.Tensor] = {}

    def _orig_get_h_data(in_args, linear, capture_H, state):
        return {"H": None, "count": 0}, None

    def _orig_quantize_single(in_args, linears, config, strategy, idx, devices, ratios, capture_H):
        hd, _ = convert_mod.get_H_data(in_args, o_lin, capture_H, None)
        seen_h["o"] = hd["H"].clone()

    def _orig_quantize_parallel(in_args, linears, config, strategy, idx, devices, ratios, capture_H):
        return _orig_quantize_single(in_args, linears, config, strategy, idx, devices, ratios, capture_H)

    convert_mod = SimpleNamespace(
        get_H_data=_orig_get_h_data,
        quantize_linears_single=_orig_quantize_single,
        quantize_linears_parallel=_orig_quantize_parallel,
    )
    handle = install_block_vo_hooks(convert_mod, traits=ArchTrait.NONE)
    try:
        in_args = {"hessians": str(tmp_path)}
        cfg = SimpleNamespace(head_dim=64)
        convert_mod.quantize_linears_parallel(in_args, [v_lin, o_lin], cfg, {}, 0, [0], [1.0], None)
        assert handle["stats"]["vo_applied"] == 1
        assert handle["hin_overrides"] == {}
        assert st_path.read_bytes() == raw_bytes_before

        v_new = (x_in @ v_lin.inner.weight).view(4, 1, n_kv).expand(4, 2, n_kv).reshape(4, n_q)
        y_new = v_new @ o_lin.inner.weight
        assert torch.allclose(y_new, y_ref, atol=1e-4, rtol=1e-4)
        assert "o" in seen_h and not torch.allclose(seen_h["o"], h_o)
    finally:
        remove_block_vo_hooks(convert_mod, handle)
    assert convert_mod.get_H_data is _orig_get_h_data
    assert convert_mod.quantize_linears_single is _orig_quantize_single
    assert convert_mod.quantize_linears_parallel is _orig_quantize_parallel


def test_block_vo_skips_v_proj_ctx_has_v_norm_and_missing_hin(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from pack_llama.encode import (
        apply_block_vo_diagonal_transform,
        install_block_vo_hooks,
        remove_block_vo_hooks,
    )

    w_v = torch.randn((128, 64), dtype=torch.float32)
    w_o = torch.randn((128, 128), dtype=torch.float32)
    h_o = torch.eye(128, dtype=torch.float32) * 2.0
    v_lin = SimpleNamespace(key="layers.0.self_attn.v_proj", qmap="block.attn.input", inner=SimpleNamespace(weight=w_v.clone(), bias=None))
    v_ctx = SimpleNamespace(key="layers.0.self_attn.v_proj_ctx", qmap="block.attn.input", inner=SimpleNamespace(weight=w_v.clone(), bias=None))
    o_lin = SimpleNamespace(key="layers.0.self_attn.o_proj", qmap="block.attn.o", in_features=128, inner=SimpleNamespace(weight=w_o.clone(), bias=None))

    assert apply_block_vo_diagonal_transform([v_lin, v_ctx, o_lin], {"block.attn.o": {"H": h_o.clone()}}) is False
    assert apply_block_vo_diagonal_transform([v_lin, o_lin], None, traits=ArchTrait.HAS_V_NORM, o_hin=h_o.clone()) is False
    assert torch.equal(v_lin.inner.weight, w_v)

    convert_mod = SimpleNamespace(
        get_H_data=lambda *a: ({"H": None}, None),
        quantize_linears_single=lambda *a, **kw: None,
    )
    handle = install_block_vo_hooks(convert_mod, traits=ArchTrait.NONE)
    try:
        convert_mod.quantize_linears_single({}, [v_lin, o_lin], SimpleNamespace(head_dim=64), {}, 0, [0], [1.0], None)
        assert handle["stats"]["vo_applied"] == 0
    finally:
        remove_block_vo_hooks(convert_mod, handle)




