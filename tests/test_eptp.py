"""Tests for Stage 4.5 EPTP (selective E2E-proximal trellis re-packing)."""

from __future__ import annotations

import torch

from pack_llama.eptp import (
    compute_eptp_target_weight,
    run_selective_eptp_repack,
    select_top_kl_tensors,
)


def test_select_top_kl_tensors_share_and_cap() -> None:
    kl = {"a": 0.50, "b": 0.30, "c": 0.15, "d": 0.05}
    assert select_top_kl_tensors(kl, max_tensors=48, min_kl_share=0.75) == ["a", "b"]
    assert select_top_kl_tensors(kl, max_tensors=1, min_kl_share=0.99) == ["a"]
    assert select_top_kl_tensors({}, max_tensors=10) == []


def test_compute_eptp_target_weight_zero_drift_and_trust_region() -> None:
    torch.manual_seed(13)
    d_in, d_out = 16, 12
    w_orig = torch.randn((d_in, d_out), dtype=torch.float32)
    w_hat = w_orig + 0.1 * torch.randn((d_in, d_out), dtype=torch.float32)
    a = torch.randn((d_in, d_in))
    b = torch.randn((d_out, d_out))
    h_in = a.T @ a + torch.eye(d_in)
    h_out = b.T @ b + torch.eye(d_out)

    # Pure local PTQ gradient -> residual G_res = 0 -> exact zero drift!
    g_loc = h_in @ (w_hat - w_orig) @ h_out
    w_zero, meta_zero = compute_eptp_target_weight(w_orig, w_hat, g_loc, h_in, h_out)
    assert torch.allclose(w_zero, w_orig, atol=1e-6)
    assert meta_zero["step_norm_h"] < 1e-4

    # Large non-local residual gradient -> clipped strictly to trust_ratio * ||E||_H
    g_big = g_loc + 50.0 * torch.randn_like(w_orig)
    w_star, meta_big = compute_eptp_target_weight(
        w_orig, w_hat, g_big, h_in, h_out, eta=1.0, trust_ratio=0.35
    )
    assert meta_big["clipped"] is True
    assert meta_big["step_norm_h"] <= 0.35 * meta_big["err_norm_h"] + 1e-6
    assert torch.isfinite(w_star).all()


def test_run_selective_eptp_repack_monotonic_rollback() -> None:
    torch.manual_seed(19)
    state = {
        "k1": (torch.zeros((8, 8)), torch.ones((8, 8)) * 0.1, torch.ones((8, 8)), torch.eye(8), None),
        "k2": (torch.zeros((8, 8)), torch.ones((8, 8)) * 0.1, torch.ones((8, 8)), torch.eye(8), None),
    }
    val_kld = [0.10]
    applied_w: dict[str, torch.Tensor] = {}

    def _repack(key: str, w_star: torch.Tensor):
        prev_val = val_kld[0]
        prev_w = applied_w.get(key)
        applied_w[key] = w_star.clone()
        # k1 improves KLD; k2 regresses KLD and must be rolled back!
        val_kld[0] = 0.08 if key == "k1" else 0.12

        def _restore() -> None:
            val_kld[0] = prev_val
            if prev_w is None:
                applied_w.pop(key, None)
            else:
                applied_w[key] = prev_w

        return _restore

    out = run_selective_eptp_repack(
        ["k1", "k2"],
        get_state_fn=lambda k: state[k],
        repack_fn=_repack,
        eval_val_kld_fn=lambda: val_kld[0],
    )
    assert out["accepted_keys"] == ["k1"]
    assert out["rejected_keys"] == ["k2"]
    assert out["final_kld"] == 0.08
    assert "k1" in applied_w and "k2" not in applied_w
