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


def test_plan_yaqa_ram_batches_and_cli() -> None:
    import pytest

    from pack_llama.cli import build_parser
    from pack_llama.yaqa_fast import plan_yaqa_ram_batches

    empty_batches, empty_flush = plan_yaqa_ram_batches([], seq_len=2048, avail_ram_bytes=64 * 1024**3)
    assert empty_batches == []
    assert empty_flush == 16

    # Typical 30B decoder linear output widths
    dims = [(f"l{i}.down", 4096) for i in range(40)]

    # Ample RAM (512 GiB): 1-pass with requested flush_rows=16
    b_big, f_big = plan_yaqa_ram_batches(
        dims,
        seq_len=2048,
        avail_ram_bytes=512 * 1024**3,
        requested_flush_rows=16,
    )
    assert len(b_big) == 1
    assert len(b_big[0]) == 40
    assert f_big == 16

    # Tight RAM (3 GiB -> 2.0 GiB budget < 2.5 GiB 1-pass cost): splits into multiple passes
    b_tight, f_tight = plan_yaqa_ram_batches(
        dims,
        seq_len=2048,
        avail_ram_bytes=3 * 1024**3,
        requested_flush_rows=16,
        min_flush_rows=2,
    )
    assert len(b_tight) > 1
    assert f_tight == 2
    assert [n for batch in b_tight for n in batch] == [n for n, _ in dims]

    # Medium RAM: fits 1 pass only after lowering flush_rows below 16
    acc_bytes = 40 * (4096 * 4097 // 2 + 4096) * 4
    grad_per_row = 40 * 4096 * 2048 * 2
    budget_for_4 = acc_bytes + 4 * grad_per_row
    avail_med = int(budget_for_4 / 0.65) + 1024
    b_med, f_med = plan_yaqa_ram_batches(
        dims,
        seq_len=2048,
        avail_ram_bytes=avail_med,
        requested_flush_rows=16,
        min_flush_rows=2,
    )
    assert len(b_med) == 1
    assert 2 <= f_med < 16

    # Oversized single tensor still gets its own 1-element batch
    b_huge, _ = plan_yaqa_ram_batches(
        [("huge", 32768), ("small", 2048)],
        seq_len=2048,
        avail_ram_bytes=2 * 1024**3,
        requested_flush_rows=8,
    )
    assert b_huge == [["huge"], ["small"]]

    # Verify CLI wiring for `pack-llama yaqa collect/mix`
    parser = build_parser()
    parsed = parser.parse_args(
        ["yaqa", "collect", "-i", "m", "-cd", "c.safetensors", "-o", "h", "--max-ram-gb", "48"]
    )
    assert parsed.yaqa_cmd == "collect"
    assert parsed.max_ram_gb == 48.0
    parsed_mix = parser.parse_args(["yaqa", "mix", "--a", "ha", "--b", "hb", "-o", "ho"])
    assert parsed_mix.yaqa_cmd == "mix"
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["yaqa", "--help"])
    assert exc.value.code == 0
