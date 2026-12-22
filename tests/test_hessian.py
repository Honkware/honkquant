"""Tests for Stage 3 hessian.py: packed SYRK, EAQuant supplement, EB_Shared, LW-QIS, CoreQ, ConciseQuant."""

from __future__ import annotations

import pytest
import torch

from pack_llama.hessian import (
    accumulate_moe_hessians_with_cold_supplement,
    apply_gdn_diag_damping,
    apply_q_mask_k_keep,
    compute_kronecker_coreq,
    concisequant_stage2_target,
    pack_upper_tri,
    shrink_eb_shared,
    shrink_lw_qis,
    unpack_upper_tri,
)
from pack_llama.specs import ArchTrait


def test_pack_and_unpack_upper_tri_roundtrip() -> None:
    g = torch.Generator().manual_seed(7)
    a = torch.randn((32, 32), generator=g)
    h = 0.5 * (a + a.T)

    packed = pack_upper_tri(h)
    assert packed.dtype == torch.float32
    assert packed.shape == (32 * 33 // 2,)

    unpacked = unpack_upper_tri(packed, 32)
    assert unpacked.shape == (32, 32)
    assert torch.allclose(unpacked, h, atol=1e-6)
    assert torch.allclose(unpacked, unpacked.T, atol=0.0)


def test_accumulate_moe_hessians_with_cold_supplement_decouples_hot_experts() -> None:
    g = torch.Generator().manual_seed(11)
    d_in = 8
    num_experts = 4
    # Base: 200 tokens mostly routed to expert 0 (hot) and 1 (hot), very few to 2 and 3 (cold).
    x_base = torch.randn((200, d_in), generator=g)
    x_supp = torch.randn((160, d_in), generator=g) * 2.0

    def router_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        if n == 200:
            ids = torch.zeros((n, 1), dtype=torch.long)
            ids[100:190, 0] = 1
            ids[190:198, 0] = 2
            ids[198:200, 0] = 3
            w = torch.full((n, 1), 0.7)
            w[:5, 0] = 10.0  # Extreme weight on hot expert 0 to test winsorization.
            return ids, w
        # Supplemental tokens route evenly across all 4 experts.
        ids = (torch.arange(n, dtype=torch.long) % num_experts).unsqueeze(1)
        w = torch.ones((n, 1), dtype=torch.float32)
        return ids, w

    res_no_supp = accumulate_moe_hessians_with_cold_supplement(
        router_fn, x_base, None, num_experts=num_experts, tau_min=64
    )
    res_with_supp = accumulate_moe_hessians_with_cold_supplement(
        router_fn, x_base, x_supp, num_experts=num_experts, tau_min=64
    )

    # Hot experts (0 and 1, base_counts >= 64) must be strictly untouched by X_supp.
    assert res_with_supp["supp_counts"][0] == 0
    assert res_with_supp["supp_counts"][1] == 0
    assert torch.allclose(res_with_supp["hessians"][0], res_no_supp["hessians"][0], atol=1e-7)
    assert torch.allclose(res_with_supp["hessians"][1], res_no_supp["hessians"][1], atol=1e-7)

    # Kish n_eff guard on hot expert 0 (n_e = 100 >= 2 * 8): n_eff >= 0.5 * n_e.
    assert res_with_supp["n_eff"][0] >= 0.49 * res_with_supp["base_counts"][0]

    # Cold experts (2 and 3) receive supplemental tokens.
    assert res_with_supp["supp_counts"][2] > 0
    assert res_with_supp["supp_counts"][3] > 0
    assert res_with_supp["total_counts"][2] > res_no_supp["total_counts"][2]
    assert res_with_supp["total_counts"][3] > res_no_supp["total_counts"][3]


def test_shrink_eb_shared_gated_strictly_to_gate_up() -> None:
    d = 16
    h_exp = torch.eye(d) * 3.0
    h_shared = torch.eye(d) * 1.0

    # Zero-hit cold expert collapses exactly to H_shared.
    h0 = shrink_eb_shared(h_exp, h_shared, n_eff=0.0, tau=128.0, role="gate_proj")
    assert torch.allclose(h0, h_shared, atol=1e-6)

    # n_eff == tau gives exact 50/50 blend on up_proj.
    h_half = shrink_eb_shared(h_exp, h_shared, n_eff=128.0, tau=128.0, role="up_proj")
    assert torch.allclose(h_half, torch.eye(d) * 2.0, atol=1e-6)

    # Strictly forbidden on down_proj and w2.
    with pytest.raises(ValueError, match="down_proj"):
        shrink_eb_shared(h_exp, h_shared, n_eff=32.0, tau=128.0, role="down_proj")
    with pytest.raises(ValueError):
        shrink_eb_shared(h_exp, h_shared, n_eff=32.0, tau=128.0, role="w2")


@pytest.mark.parametrize("n_eff", [4.0, 15.0, 20.0, 48.0, 256.0])
def test_shrink_lw_qis_zero_fp32_cholesky_failures(n_eff: float) -> None:
    g = torch.Generator().manual_seed(int(n_eff) + 101)
    p = 64
    # Construct severely rank-deficient / ill-conditioned Hessian (rank 8 out of 64).
    x = torch.randn((8, p), generator=g, dtype=torch.float64)
    x[:, 0] *= 1e4
    h = (x.T @ x) / 8.0

    h_shrunk = shrink_lw_qis(h.to(torch.float32), n_eff=n_eff, rank_guard=1e-5)
    assert h_shrunk.shape == (p, p)
    assert torch.allclose(h_shrunk, h_shrunk.T, atol=1e-6)

    # Must pass FP32 Cholesky with 0% failure rate.
    _, info = torch.linalg.cholesky_ex(h_shrunk.to(torch.float32))
    assert int(info.item()) == 0

    eigvals = torch.linalg.eigvalsh(h_shrunk.to(torch.float64))
    assert float(eigvals.min().item()) >= 0.99e-5 * float(eigvals.max().item())


def test_shrink_lw_qis_preserves_isotropic() -> None:
    h_iso = torch.eye(32, dtype=torch.float32) * 2.5
    h_out = shrink_lw_qis(h_iso, n_eff=100.0)
    assert torch.allclose(h_out, h_iso, atol=1e-4)


def test_apply_gdn_diag_damping_multiplicative() -> None:
    h = torch.tensor([[4.0, 1.0], [1.0, 2.0]], dtype=torch.float32)
    h_orig = h.clone()
    h_d = apply_gdn_diag_damping(h, sigma_reg=0.025)
    assert torch.allclose(h, h_orig)  # No in-place mutation.
    assert torch.isclose(h_d[0, 0], torch.tensor(4.0 * 1.025))
    assert torch.isclose(h_d[1, 1], torch.tensor(2.0 * 1.025))
    assert torch.isclose(h_d[0, 1], torch.tensor(1.0))


def test_apply_q_mask_k_keep_policy() -> None:
    w1d = torch.ones(16)
    w2d = torch.ones((4, 16))

    for mask_role in ("q_proj", "gate_proj", "up_proj", "down_proj", "mlp"):
        m1 = apply_q_mask_k_keep(w1d, mask_role)
        m2 = apply_q_mask_k_keep(w2d, mask_role)
        assert float(m1[0].item()) == 0.0
        assert float(m1[1:].sum().item()) == 15.0
        assert float(m2[:, 0].abs().sum().item()) == 0.0
        assert float(m2[:, 1:].sum().item()) == 60.0

    for keep_role in ("k_proj", "v_proj", "kv_a_proj", "kv_b_proj"):
        k1 = apply_q_mask_k_keep(w1d, keep_role)
        k2 = apply_q_mask_k_keep(w2d, keep_role)
        assert torch.equal(k1, w1d)
        assert torch.equal(k2, w2d)


def test_compute_kronecker_coreq_cancels_upstream_error() -> None:
    g = torch.Generator().manual_seed(42)
    t_count, d_in, d_out = 256, 32, 24
    x_n = torch.randn((t_count, d_in), generator=g)
    # Correlated upstream quantization error (e.g. systematic scale + linear drift).
    drift = torch.eye(d_in) * 0.9 + 0.05 * torch.randn((d_in, d_in), generator=g)
    x_q = x_n @ drift
    w = torch.randn((d_in, d_out), generator=g)
    a = torch.randn((d_out, d_out), generator=g)
    h_out = (a.T @ a) / d_out + 0.1 * torch.eye(d_out)

    # Zero upstream error -> W_corr == W.
    w_exact, alpha_zero, h_qq_exact = compute_kronecker_coreq(x_n, x_n, w, h_out)
    assert torch.allclose(w_exact, w, atol=1e-6)
    assert alpha_zero == 0.0
    assert h_qq_exact.shape == (d_in, d_in)

    # Non-zero upstream error -> strictly lowers H_out-weighted downstream distortion.
    w_corr, alpha_kl, _ = compute_kronecker_coreq(x_q, x_n, w, h_out, sigma_reg=0.025)
    assert 0.0 < alpha_kl <= 1.0

    err_before = x_q @ w - x_n @ w
    err_after = x_q @ w_corr - x_n @ w
    loss_before = float((err_before * (err_before @ h_out)).sum().item())
    loss_after = float((err_after * (err_after @ h_out)).sum().item())
    assert loss_after < 0.25 * loss_before


def test_concisequant_stage2_target_gated_and_reduces_reflection_drift() -> None:
    g = torch.Generator().manual_seed(99)
    t_count, d_in, d_out = 256, 32, 48
    x_cal = torch.randn((t_count, d_in), generator=g)
    h = (x_cal.T @ x_cal) / t_count
    w = torch.randn((d_in, d_out), generator=g)
    v_refl = torch.randn(d_out, generator=g)
    v_unit = v_refl / torch.linalg.vector_norm(v_refl)

    # Systematic rank-1 reflection drift along v_refl.
    true_u = torch.randn(d_in, generator=g) * 0.2
    delta_cal = torch.outer(x_cal @ true_u, v_unit)

    # Gated off when HAS_THINK_TOKENS is absent.
    w_skip = concisequant_stage2_target(
        w, h, x_cal, delta_cal, v_refl, damp_frac=0.01, traits=ArchTrait.NONE
    )
    assert torch.equal(w_skip, w)

    # Active when HAS_THINK_TOKENS is present.
    w_tgt = concisequant_stage2_target(
        w, h, x_cal, delta_cal, v_refl, damp_frac=0.01, traits=ArchTrait.HAS_THINK_TOKENS
    )
    diff = w - w_tgt
    # Rank-1 shift along v_refl.
    svals = torch.linalg.svdvals(diff.to(torch.float64))
    assert float(svals[1].item()) < 1e-6 * float(svals[0].item())

    # Reflection-direction drift sharply reduced.
    drift_before = float(((delta_cal @ v_unit) ** 2).mean().item())
    resid_after = ((x_cal @ w_tgt - (x_cal @ w - delta_cal)) @ v_unit) ** 2
    drift_after = float(resid_after.mean().item())
    assert drift_after < 0.05 * drift_before


def test_moe_eb_shared_hessian_hot_cold_zero_and_role_guard() -> None:
    import pytest

    from pack_llama.hessian import moe_eb_shared_hessian

    g = torch.Generator().manual_seed(13)
    d = 16
    x = torch.randn((256, d), generator=g, dtype=torch.float32)
    h_shared = torch.eye(d, dtype=torch.float32) * 3.0

    # Zero-token cold expert returns exact H_shared with n_eff=0.
    h_zero, n_zero = moe_eb_shared_hessian(x, torch.zeros(256), h_shared, tau=128.0, role="gate_proj")
    assert n_zero == 0.0
    assert torch.equal(h_zero, h_shared)

    # Cold expert (4 tokens) stays close to H_shared; hot expert (256 tokens) moves toward empirical H.
    rw_cold = torch.zeros(256)
    rw_cold[:4] = 1.0
    x_bias = x.clone()
    x_bias[:, 0] *= 4.0
    h_cold, n_cold = moe_eb_shared_hessian(x_bias, rw_cold, h_shared, tau=128.0, role="gate_proj")
    h_hot, n_hot = moe_eb_shared_hessian(x_bias, torch.ones(256), h_shared, tau=32.0, role="up_proj")
    assert n_hot > n_cold > 0.0
    dist_cold = float((h_cold - h_shared).abs().mean().item())
    dist_hot = float((h_hot - h_shared).abs().mean().item())
    assert dist_hot > dist_cold

    # Strictly rejects down_proj.
    with pytest.raises(ValueError, match="down_proj|gate_proj"):
        moe_eb_shared_hessian(x, torch.ones(256), h_shared, role="down_proj")
    with pytest.raises(ValueError, match="down_proj|gate_proj"):
        moe_eb_shared_hessian(x, torch.zeros(256), h_shared, role="down_proj")

