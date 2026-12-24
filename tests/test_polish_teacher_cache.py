"""Unit tests for Stage-5 FKL polish disk teacher cache helpers."""

from __future__ import annotations

from pathlib import Path

import torch

from pack_llama.polish import (
    _load_teacher_cache,
    _save_teacher_cache,
    _teacher_cache_fingerprint,
)


def test_teacher_cache_roundtrip_and_fingerprint(tmp_path: Path) -> None:
    ref_dir = tmp_path / "bf16_model"
    ref_dir.mkdir()
    tr_ids = [torch.arange(16, dtype=torch.int64).reshape(1, 16), torch.arange(16, 32, dtype=torch.int64).reshape(1, 16)]
    va_ids = [torch.arange(32, 48, dtype=torch.int64).reshape(1, 16)]

    fp1 = _teacher_cache_fingerprint(ref_dir, tr_ids, va_ids)
    fp2 = _teacher_cache_fingerprint(ref_dir, tr_ids, va_ids)
    fp3 = _teacher_cache_fingerprint(ref_dir, [tr_ids[0]], va_ids)
    assert fp1 == fp2
    assert fp1 != fp3

    cache_file = tmp_path / "cache" / f"teacher_fkl.{fp1}.safetensors"
    assert _load_teacher_cache(cache_file, 2, 1) is None

    lm_head = torch.randn(32, 8, dtype=torch.float32)
    h_tr = [torch.randn(1, 16, 8, dtype=torch.float32), torch.randn(1, 16, 8, dtype=torch.float32)]
    h_va = [torch.randn(1, 16, 8, dtype=torch.float32)]

    _save_teacher_cache(cache_file, lm_head, h_tr, h_va)
    assert cache_file.is_file()

    loaded = _load_teacher_cache(cache_file, 2, 1)
    assert loaded is not None
    lm_out, tr_out, va_out = loaded
    assert lm_out.dtype == torch.float16
    assert torch.allclose(lm_out, lm_head.half())
    assert len(tr_out) == 2 and len(va_out) == 1
    assert torch.allclose(tr_out[0], h_tr[0].half())
    assert torch.allclose(tr_out[1], h_tr[1].half())
    assert torch.allclose(va_out[0], h_va[0].half())
    # Mismatched batch count rejects stale cache cleanly
    assert _load_teacher_cache(cache_file, 3, 1) is None
