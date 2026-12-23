"""Unit tests for pack_llama.yaqa_fast (pack_sym_gpu and mix_hessians)."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from pack_llama.fast_2sided import unpack_sym_fast
from pack_llama.yaqa_fast import mix_hessians, pack_sym_gpu


def test_pack_sym_gpu_roundtrip() -> None:
    torch.manual_seed(42)
    n = 640
    a = torch.randn((n, n), dtype=torch.float32)
    sym = 0.5 * (a + a.T)
    packed = pack_sym_gpu(sym)
    assert packed.shape == (n * (n + 1) // 2,)
    restored = unpack_sym_fast(packed, n, torch.device("cpu"))
    assert torch.equal(restored, sym)


def test_mix_hessians_exact_linear_combination(tmp_path: Path) -> None:
    da = tmp_path / "a"
    db = tmp_path / "b"
    do = tmp_path / "out"
    da.mkdir()
    db.mkdir()

    torch.manual_seed(7)
    ha = torch.randn((210,), dtype=torch.float32)
    hb = torch.randn((210,), dtype=torch.float32)
    d_a = torch.randn((20,), dtype=torch.float32)
    d_b = torch.randn((20,), dtype=torch.float32)

    save_file({"hout": ha, "hout_diag": d_a}, str(da / "layers.0.mlp.down_proj.safetensors"))
    save_file({"hout": hb, "hout_diag": d_b}, str(db / "layers.0.mlp.down_proj.safetensors"))

    count = mix_hessians(da, 0.85, db, 0.15, do, workers=2)
    assert count == 1
    out = load_file(str(do / "layers.0.mlp.down_proj.safetensors"), device="cpu")
    assert torch.allclose(out["hout"], 0.85 * ha + 0.15 * hb, atol=1e-6)
    assert torch.allclose(out["hout_diag"], 0.85 * d_a + 0.15 * d_b, atol=1e-6)
