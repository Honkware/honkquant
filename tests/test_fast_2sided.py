"""Unit tests for bit-exact 2-sided YAQA acceleration hooks in pack_llama.fast_2sided."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from pack_llama.fast_2sided import (
    _PackedSymHandle,
    install_fast_2sided_hooks,
    pack_tril_fast,
    remove_fast_2sided_hooks,
    ribbon_ldlq_2hess,
    unpack_sym_fast,
    unpack_tril_fast,
)


def _reference_stock_ldlq_2hess(weight: torch.Tensor, L_in: torch.Tensor, L_out: torch.Tensor, quant_mod):
    """Exact replica of stock EXL3 quantize.py:768-835 for CPU/GPU comparison."""
    device = L_in.device
    size_k, size_n = weight.shape
    tiles_k, tiles_n = size_k // 16, size_n // 16
    Lk = L_in.clone()
    Lk.diagonal().fill_(1.0)
    Ln = L_out.clone()
    Ln.diagonal().fill_(1.0)
    F = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    weight_q = torch.zeros_like(weight)
    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)
    W4 = weight.view(tiles_k, 16, tiles_n, 16)
    Q4 = weight_q.view(tiles_k, 16, tiles_n, 16)
    F4 = F.view(tiles_k, 16, tiles_n, 16)
    perm = quant_mod.tensor_core_perm(device)
    perm_i = quant_mod.tensor_core_perm_i(device)
    ar16 = torch.arange(16, device=device)

    steps = tiles_k + tiles_n - 1
    for s in range(steps - 1, -1, -1):
        a = torch.arange(max(0, s - (tiles_n - 1)), min(tiles_k - 1, s) + 1, device=device)
        c = s - a
        tiles = (W4[a, :, c, :] + F4[a, :, c, :]).reshape(-1, 256)
        quant_w, quant_i = quant_mod.quantize_tiles_multigpu(tiles[:, perm].contiguous(), {})
        quant_w = quant_w[:, perm_i].view(-1, 16, 16)
        Q4[a, :, c, :] = quant_w
        encoded[a, c] = quant_i
        if s > 0:
            dE = W4[a, :, c, :] - quant_w
            rows = (a.unsqueeze(1) * 16 + ar16).flatten()
            cols = c.unsqueeze(1) * 16 + ar16
            k_hi = int(a.max().item()) * 16 + 16
            n_hi = int(c.max().item()) * 16 + 16
            right = torch.bmm(dE, Ln[cols][:, :, :n_hi])
            F[:k_hi, :n_hi].addmm_(Lk[rows, :k_hi].T, right.reshape(-1, n_hi))
    return weight_q, encoded


def _make_mock_quant_mod():
    # Deterministic uniform quantizer simulating EXL3 trellis quantization
    def _perm(device):
        g = torch.Generator().manual_seed(42)
        return torch.randperm(256, generator=g).to(device)

    perm_cpu = _perm(torch.device("cpu"))
    perm_i_cpu = torch.argsort(perm_cpu)

    def quantize_tiles_multigpu(tiles, quant_args):
        q_idx = torch.round(tiles * 4.0).clamp(-8, 7)
        return q_idx / 4.0, q_idx.to(torch.short)

    return SimpleNamespace(
        tensor_core_perm=lambda d: perm_cpu.to(d),
        tensor_core_perm_i=lambda d: perm_i_cpu.to(d),
        quantize_tiles_multigpu=quantize_tiles_multigpu,
    )


def _make_block_ldl(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    L = torch.tril(torch.randn((n, n), generator=g) * 0.05)
    # Zero out 16x16 diagonal blocks (matching EXL3 block_ldl + diagonal().fill_(0))
    m = n // 16
    Lb = L.view(m, 16, m, 16).permute(0, 2, 1, 3)
    dr = torch.arange(m)
    Lb[dr, dr] = 0.0
    return L.contiguous()


@pytest.mark.parametrize(
    "k,n,ribbon_m",
    [
        (128, 128, 4),
        (128, 384, 4),
        (384, 128, 4),
        (256, 384, 8),
        (256, 384, 16),
        (160, 224, 5),
    ],
)
def test_ribbon_ldlq_2hess_matches_stock_exact(k: int, n: int, ribbon_m: int) -> None:
    torch.manual_seed(123)
    W = torch.randn((k, n), dtype=torch.float32) * 0.5
    L_in = _make_block_ldl(k, seed=11)
    L_out = _make_block_ldl(n, seed=22)
    qmod = _make_mock_quant_mod()

    q_ref, enc_ref = _reference_stock_ldlq_2hess(W, L_in, L_out, qmod)
    q_rib, enc_rib = ribbon_ldlq_2hess(
        W,
        L_in,
        L_out,
        {"devices": [0]},
        quant_mod=qmod,
        ribbon_width=ribbon_m,
    )

    max_diff = (q_ref - q_rib).abs().max().item()
    assert max_diff < 1e-5, f"ribbon_ldlq_2hess diverged: max_diff={max_diff}"
    assert torch.equal(enc_ref, enc_rib), "encoded trellis indices must match exactly"
    assert torch.all(L_in.diagonal() == 0.0), "L_in diagonal must be restored to 0.0"
    assert torch.all(L_out.diagonal() == 0.0), "L_out diagonal must be restored to 0.0"


def test_vision_cache_populates_and_skips(tmp_path) -> None:
    calls = {"ql": 0, "save": 0}

    def orig_ql_single(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens=None):
        calls["ql"] += 1

    def orig_ql_parallel(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens=None):
        calls["ql"] += 1

    def orig_save(tensor, filename, args):
        calls["save"] += 1
        out_p = tmp_path / "work" / filename
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"QUANTIZED_VISION_BYTES")

    qmod = SimpleNamespace()
    cmod = SimpleNamespace(
        quantize_linears_single=orig_ql_single,
        quantize_linears_parallel=orig_ql_parallel,
        save_tensor=orig_save,
    )
    vcache = tmp_path / "vis_cache"
    handle = install_fast_2sided_hooks(qmod, cmod, vision_cache_dir=vcache)
    try:
        args1 = {"work_dir": str(tmp_path / "work"), "vision_bits": 6, "codebook": "mul1"}
        linears = [SimpleNamespace(key="model.vision_tower.layers.0.attn.q_proj")]
        # First pass: quantizes and populates cache
        cmod.quantize_linears_single(args1, linears, None, None, 0, [0], None, None, None)
        cmod.save_tensor({}, "qtensors/model.vision_tower.layers.0.safetensors", args1)
        assert calls["ql"] == 1 and calls["save"] == 1

        # Second pass (different work_dir): skips quantization and copies cached bytes verbatim
        w2 = tmp_path / "work2"
        args2 = {"work_dir": str(w2), "vision_bits": 6, "codebook": "mul1"}
        cmod.quantize_linears_single(args2, linears, None, None, 0, [0], None, None, None)
        cmod.save_tensor({"fp16": 1}, "qtensors/model.vision_tower.layers.0.safetensors", args2)
        assert calls["ql"] == 1 and calls["save"] == 1
        assert (w2 / "qtensors/model.vision_tower.layers.0.safetensors").read_bytes() == b"QUANTIZED_VISION_BYTES"
    finally:
        remove_fast_2sided_hooks(handle)
    assert cmod.quantize_linears_single is orig_ql_single
    assert cmod.save_tensor is orig_save


def test_unpack_sym_fast_matches_stock_and_scales() -> None:
    torch.manual_seed(7)
    n = 300
    A = torch.randn((n, n), dtype=torch.float32)
    S = 0.5 * (A + A.T)
    mask = torch.ones((n, n), dtype=torch.bool).triu_()
    packed = S[mask].contiguous()
    scale = torch.randn((n,), dtype=torch.float32)

    unpacked = unpack_sym_fast(packed, n, torch.device("cpu"))
    assert torch.equal(unpacked, S)

    handle = _PackedSymHandle(packed, n, key="layers.0.mlp.down_proj")
    assert handle.shape == (n, n)
    unpacked_scaled = handle.unpack_scaled(torch.device("cpu"), scale)
    expected_scaled = S * scale.unsqueeze(0) * scale.unsqueeze(1)
    assert torch.allclose(unpacked_scaled, expected_scaled, atol=1e-6)


def test_pack_unpack_tril_roundtrip() -> None:
    torch.manual_seed(9)
    n = 144
    L = torch.tril(torch.randn((n, n), dtype=torch.float32))
    packed = pack_tril_fast(L)
    assert packed.shape == (n * (n + 1) // 2,)
    restored = unpack_tril_fast(packed, n, torch.device("cpu"))
    assert torch.equal(restored, L)


def test_install_and_remove_fast_2sided_hooks_restores_originals() -> None:
    def orig_ldlq(*a, **kw):
        return "orig_ldlq"

    def orig_prep(*a, **kw):
        return "orig_prep"

    def orig_orig_h(*a, **kw):
        return "orig_h"

    def orig_refit(*a, **kw):
        return "orig_refit"

    def orig_get_h(*a, **kw):
        return "orig_get_h"

    qmod = SimpleNamespace(
        ldlq_2hess=orig_ldlq,
        prepare_H_out=orig_prep,
        original_H=orig_orig_h,
        refit_scales=orig_refit,
    )
    cmod = SimpleNamespace(get_H_data=orig_get_h, unpack_sym=lambda t, n: t)

    handle = install_fast_2sided_hooks(qmod, cmod, ribbon_width=16)
    assert qmod.ldlq_2hess is not orig_ldlq
    assert qmod.prepare_H_out is not orig_prep
    assert qmod.original_H is not orig_orig_h
    assert qmod.refit_scales is not orig_refit
    assert cmod.get_H_data is not orig_get_h

    remove_fast_2sided_hooks(handle)
    assert qmod.ldlq_2hess is orig_ldlq
    assert qmod.prepare_H_out is orig_prep
    assert qmod.original_H is orig_orig_h
    assert qmod.refit_scales is orig_refit
    assert cmod.get_H_data is orig_get_h


def test_packed_sym_handle_diag_matches_dense() -> None:
    torch.manual_seed(11)
    n = 192
    A = torch.randn((n, n), dtype=torch.float32)
    S = A @ A.T + torch.eye(n)
    mask = torch.ones((n, n), dtype=torch.bool).triu_()
    packed = S[mask].contiguous()

    h_computed = _PackedSymHandle(packed, n, key="layers.0.mlp.down_proj")
    assert torch.allclose(h_computed.diag(), torch.diagonal(S), atol=1e-6)

    pre_diag = torch.diagonal(S).clone()
    h_pre = _PackedSymHandle(packed, n, key="layers.0.mlp.down_proj", diag_1d=pre_diag)
    assert h_pre.diag() is pre_diag


def test_encode_hooks_stack_kron_refit_and_sign_search_with_packed_2sided_hout() -> None:
    from pack_llama import encode as enc_mod
    from pack_llama.config import BUILT_IN_DEFAULTS, EFFORT_PRESETS

    assert BUILT_IN_DEFAULTS["kron_refit"] is True
    assert BUILT_IN_DEFAULTS["salience_suh"] is False
    assert EFFORT_PRESETS["max"]["enable_sign_search"] is True
    assert EFFORT_PRESETS["max"]["sign_search_trials"] == 8
    assert EFFORT_PRESETS["max"]["kron_refit_rounds"] == 3

    torch.manual_seed(13)
    k_dim, n_dim = 128, 128
    W = torch.randn((k_dim, n_dim), dtype=torch.float32) * 0.1
    Q = W + torch.randn_like(W) * 0.01
    A = torch.randn((k_dim, k_dim), dtype=torch.float32) * 0.1
    H_in = A @ A.T + torch.eye(k_dim)
    B = torch.randn((n_dim, n_dim), dtype=torch.float32) * 0.1
    H_out_dense = B @ B.T + torch.eye(n_dim)
    packed_hout = H_out_dense[torch.ones((n_dim, n_dim), dtype=torch.bool).triu_()].contiguous()
    hout_handle = _PackedSymHandle(packed_hout, n_dim, key="layers.0.self_attn.q_proj")

    su_init = torch.ones((k_dim,), dtype=torch.float32)
    sv_init = torch.ones((n_dim,), dtype=torch.float32)

    def orig_regularize(weight, su, sv, quant_args, verbose, H_diag, pb=None, *a, **kw):
        return True, weight, 1.0, su.clone(), sv.clone()

    def orig_refit(weight, weight_q, H, su, sv, *a, **kw):
        return weight_q, su, sv, 1.0, 1.0

    def orig_refit_batch(w_l, q_l, h_l, su_l, sv_l, *a, **kw):
        return su_l, sv_l, [1.0] * len(w_l)

    qmod = SimpleNamespace(
        had_k=128,
        had_n=128,
        regularize=orig_regularize,
        refit_scales=orig_refit,
        refit_scales_batch=orig_refit_batch,
    )
    f_handle = install_fast_2sided_hooks(qmod)
    enc_cfg = enc_mod.Exl3HookConfig(
        enable_eh14=False,
        enable_kron_refit=True,
        enable_sign_search=True,
        sign_search_trials=4,
        refit_rounds=2,
    )
    enc_mod.install_exl3_hooks(enc_cfg, target_module=qmod)
    try:
        qa = {"H_out": hout_handle, "seed": 0, "scaled_hessian": True}
        _aos, _w, _gs, su_out, sv_out = qmod.regularize(
            W, su_init, sv_init, qa, False, torch.diagonal(H_in), None
        )
        # Single refit path with _PackedSymHandle
        res_single = qmod.refit_scales(W, Q, H_in, su_out, sv_out, 2)
        assert res_single is not None

        # Batched refit path with _PackedSymHandle (2 identical-shape tensors)
        _aos2, _w2, _gs2, su_b1, sv_b1 = qmod.regularize(
            W, su_init, sv_init, qa, False, torch.diagonal(H_in), None
        )
        _aos3, _w3, _gs3, su_b2, sv_b2 = qmod.regularize(
            W, su_init, sv_init, qa, False, torch.diagonal(H_in), None
        )
        qmod.refit_scales_batch([W, W], [Q, Q], [H_in], [su_b1, su_b2], [sv_b1, sv_b2], True, 2)

        calls = enc_mod._ACTIVE_HOOKS[id(qmod)]["calls"]
        assert calls.get("sign_search", 0) == 3
        assert calls.get("regularize_eh14", 0) == 0
        assert calls.get("kron_refit", 0) >= 1
        assert calls.get("kron_refit_batch", 0) >= 2
    finally:
        enc_mod.remove_exl3_hooks(target_module=qmod)
        remove_fast_2sided_hooks(f_handle)

