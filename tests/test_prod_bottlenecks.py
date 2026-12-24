from __future__ import annotations

import json
from pathlib import Path

import torch

from pack_llama.polish import topk_cakld_loss
from pack_llama.runner import (
    QuantJobConfig,
    _build_resume_convert_argv,
    _build_sc_measure_cmd,
    _cleanup_convert_work_scratch,
    _detect_existing_convert_ckpt,
    _resolve_cached_ngram_file,
    _store_cached_ngram_file,
)


def test_detect_existing_convert_ckpt_and_minimal_resume_argv(tmp_path: Path) -> None:
    work = tmp_path / "convert_4bpw"
    work.mkdir()
    assert not _detect_existing_convert_ckpt(work)

    (work / "args.json").write_text("{}", encoding="utf-8")
    (work / "ckpt").mkdir()
    (work / "ckpt" / "job.json").write_text(json.dumps({"next_module_idx": 0}), encoding="utf-8")
    assert not _detect_existing_convert_ckpt(work)

    (work / "ckpt" / "job.json").write_text(json.dumps({"next_module_idx": 11}), encoding="utf-8")
    assert _detect_existing_convert_ckpt(work)

    cfg = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=work,
        out_dir=tmp_path / "out",
        target_bpw=3.5,
        devices="0,1",
        shard_size_mb=4096,
        no_swap=True,
    )
    argv = _build_resume_convert_argv(cfg)
    assert argv == ["-w", str(work), "-r", "-d", "0,1", "-ss", "4096", "--no_swap"]


def test_ngram_cache_roundtrip_and_hardlink(tmp_path: Path) -> None:
    prep = tmp_path / "prep"
    out = tmp_path / "out"
    out.mkdir()
    src = out / "ngram_embedding.safetensors"
    src.write_bytes(b"fake-engram-bytes")

    assert _resolve_cached_ngram_file(prep, 3.5, None) is None
    stored = _store_cached_ngram_file(out, prep, 3.5, None)
    assert stored is not None
    assert stored.name == "ngram_K4.safetensors"
    assert stored.stat().st_ino == src.stat().st_ino

    # Both 3.5 and 4.0 round to K=4 and share the exact cached file.
    hit = _resolve_cached_ngram_file(prep, 4.0, None)
    assert hit == stored


def test_cleanup_convert_work_scratch_requires_verified_out(tmp_path: Path) -> None:
    work = tmp_path / "work"
    out = tmp_path / "out"
    out.mkdir()
    for sub in ("qtensors", "ckpt", "ckpt_old"):
        d = work / sub
        d.mkdir(parents=True)
        (d / "dummy.bin").write_bytes(b"x")
    (work / "args.json").write_text("{}", encoding="utf-8")

    # Incomplete out_dir -> refuse to clean
    assert _cleanup_convert_work_scratch(work, out) == []
    assert (work / "qtensors").is_dir()

    # Verified out_dir -> clean scratch while preserving args.json
    (out / "config.json").write_text("{}", encoding="utf-8")
    (out / "model-00001.safetensors").write_bytes(b"ok")
    removed = _cleanup_convert_work_scratch(work, out)
    assert set(removed) == {"qtensors", "ckpt", "ckpt_old"}
    assert not (work / "qtensors").exists()
    assert (work / "args.json").is_file()


def test_sc_measure_cmd_passes_all_gpus(tmp_path: Path) -> None:
    cmd = _build_sc_measure_cmd(
        tmp_path / "exl3",
        tmp_path / "model",
        tmp_path / "trace.safetensors",
        tmp_path / "meas.json",
        "0,1",
        streaming=True,
        max_sys_gb=350,
    )
    d_idx = cmd.index("-d")
    assert cmd[d_idx + 1] == "0,1"


def test_topk_cakld_loss_matches_exact_fkl_and_backprops() -> None:
    torch.manual_seed(0)
    t_logits = torch.randn(2, 8, 32)
    s_logits = (t_logits + 0.1 * torch.randn_like(t_logits)).requires_grad_(True)

    loss_fkl = topk_cakld_loss(s_logits, t_logits, topk=32, mode="fkl")
    p = torch.softmax(t_logits, dim=-1)
    exact = (p * (torch.log_softmax(t_logits, dim=-1) - torch.log_softmax(s_logits, dim=-1))).sum(dim=-1).mean()
    assert torch.allclose(loss_fkl, exact, atol=1e-6)

    loss_cakld = topk_cakld_loss(s_logits, t_logits, topk=16, mode="cakld")
    assert loss_cakld.item() > 0.0
    loss_cakld.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
