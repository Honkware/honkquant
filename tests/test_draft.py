"""Tests for Wave 2 pack-llama draft (DFlash-2 pipeline, polish, cache, CLI, and tau benchmark)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from safetensors.torch import save_file

from pack_llama.cli import build_parser, main
from pack_llama.draft import (
    DRAFT_PROMPT_SUITE,
    DraftJobConfig,
    benchmark_draft_tau,
    build_draft_recipe,
    build_or_load_target_cache,
    compute_target_acceptance_weights,
    resolve_drafter_profile,
    run_draft_batch,
    run_draft_job,
    solve_weighted_draft_logit_ridge,
    summarize_tau_stats,
)
from pack_llama.runner import QuantJobConfig, run_quant_job


def _make_dflash2_draft(root: Path, *, num_layers: int = 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash",
        "num_hidden_layers": num_layers,
        "hidden_size": 128,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "dflash_config": {
            "target_layer_ids": [2, 6, 10],
            "block_size": 16,
            "selector_rank": 32,
            "conv_kernel_size": 4,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {
        "fc.weight": torch.randn((128, 384), dtype=torch.float16) * 0.02,
        "norm.weight": torch.ones((128,), dtype=torch.float16),
        "hidden_norm.weight": torch.ones((128,), dtype=torch.float16),
    }
    for i in range(num_layers):
        tensors.update(
            {
                f"layers.{i}.self_attn.q_proj.weight": torch.randn((128, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.self_attn.k_proj.weight": torch.randn((32, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.self_attn.v_proj.weight": torch.randn((32, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.self_attn.o_proj.weight": torch.randn((128, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.mlp.gate_proj.weight": torch.randn((512, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.mlp.up_proj.weight": torch.randn((512, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.mlp.down_proj.weight": torch.randn((128, 512), dtype=torch.float16) * 0.02,
                f"layers.{i}.attention_conv.kernel_projection.weight": torch.randn((64, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.candidate_selector.hidden_projection.weight": torch.randn((32, 128), dtype=torch.float16) * 0.02,
                f"layers.{i}.input_layernorm.weight": torch.ones((128,), dtype=torch.float16),
            }
        )
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_target_dir(root: Path, *, exl3: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "num_hidden_layers": 12,
        "hidden_size": 128,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "dflash_config": {"num_layers": 5},
    }
    if exl3:
        cfg["quantization_config"] = {"quant_method": "exl3", "bits": 4.0}
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return root


def _make_mock_convert(out_dir: Path):
    def _prepare(parsed):
        return parsed, {}, True, ""

    def _main(in_args, job_state):
        del in_args, job_state
        out_dir.mkdir(parents=True, exist_ok=True)
        qcfg = {
            "quant_method": "exl3",
            "bits": 4.0,
            "spinquant_r1_applied": False,
        }
        (out_dir / "quantization_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["DFlash2DraftModel"],
                    "model_type": "dflash",
                    "num_hidden_layers": 2,
                    "hidden_size": 128,
                    "vocab_size": 1024,
                    "quantization_config": qcfg,
                }
            ),
            encoding="utf-8",
        )
        save_file(
            {
                "layers.0.self_attn.q_proj.trellis": torch.zeros((4, 4, 16), dtype=torch.int16),
                "layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
                "layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
                "layers.0.self_attn.q_proj.mul1": torch.tensor(1, dtype=torch.int32),
            },
            str(out_dir / "model.safetensors"),
        )

    parser = build_parser()
    del parser
    import argparse

    cp = argparse.ArgumentParser()
    cp.add_argument("-i", dest="in_dir")
    cp.add_argument("-w", dest="work_dir")
    cp.add_argument("-o", dest="out_dir")
    cp.add_argument("-b", dest="bits", type=float)
    cp.add_argument("-hb", dest="head_bits", type=int)
    cp.add_argument("-cb", dest="codebook", default="mul1")
    cp.add_argument("--out_scales", dest="out_scales", default="auto")
    cp.add_argument("-hess", dest="hessians", default=None)
    cp.add_argument("-h1", dest="hessians_one_sided", action="store_true")
    cp.add_argument("-hreg", dest="hessians_reg", type=float, default=None)
    cp.add_argument("-rcp", dest="recipe")
    cp.add_argument("-ss", dest="shard_size", type=int)
    cp.add_argument("-d", dest="devices")
    cp.add_argument("-cd", dest="cal_data", default=None)
    cp.add_argument("--no_swap", action="store_true")
    cp.add_argument("-r", dest="resume", action="store_true")
    return SimpleNamespace(parser=cp, prepare=_prepare, main=_main)


def test_resolve_drafter_profile_and_rejects_target(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft")
    prof = resolve_drafter_profile(d_dir)
    assert prof.family == "dflash2"
    assert prof.version == 2
    assert prof.target_layer_ids == (2, 6, 10)
    assert prof.block_size == 16
    assert prof.num_layers == 2

    t_dir = _make_target_dir(tmp_path / "target")
    with pytest.raises(ValueError, match="not recognized as a standalone DFlash draft"):
        resolve_drafter_profile(t_dir)


def test_build_draft_recipe_pins_glue_16bit_and_protects_fc_kv(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft", num_layers=2)
    prof = resolve_drafter_profile(d_dir)

    for bpw in (3.0, 4.0, 6.0):
        yml, bits = build_draft_recipe(d_dir, bpw, prof)
        parsed = yaml.safe_load(yml)
        assert parsed["target_bpw"] == bpw
        assert parsed["head_bits"] == 16
        assert bits["layers.0.attention_conv.kernel_projection"] == 16.0
        assert bits["layers.0.candidate_selector.hidden_projection"] == 16.0
        assert bits["layers.1.attention_conv.kernel_projection"] == 16.0
        # fc/k/v protected above general gate/down weights.
        assert bits["fc"] >= bits["layers.0.mlp.gate_proj"]
        assert bits["layers.0.self_attn.k_proj"] >= bits["layers.0.mlp.gate_proj"]
        assert bits["layers.0.self_attn.v_proj"] >= bits["layers.0.mlp.gate_proj"]
        if bpw <= 4.0:
            assert bits["layers.0.self_attn.k_proj"] >= 5.0
            assert bits["layers.0.self_attn.v_proj"] >= 5.0


def test_target_cache_single_pass_reuse_and_cap(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft")
    t_dir = _make_target_dir(tmp_path / "target_exl3", exl3=True)
    prof = resolve_drafter_profile(d_dir)
    calls = {"n": 0}

    def _fake_capture(**kwargs):
        calls["n"] += 1
        assert kwargs["target_format"] == "exl3"
        return {
            "aux_hidden_states": torch.randn((8, 16, 384), dtype=torch.bfloat16),
            "input_ids": torch.randint(0, 1024, (8, 16), dtype=torch.long),
            "target_probs": torch.rand((8, 16), dtype=torch.float16),
        }

    c1 = build_or_load_target_cache(
        t_dir,
        prof,
        tmp_path / "cache",
        max_rows=8,
        max_cols=16,
        max_bytes=40_000,
        capture_fn=_fake_capture,
    )
    assert c1.reused_cache is False
    assert c1.target_format == "exl3"
    assert c1.num_rows < 8  # trimmed to honor byte cap
    assert calls["n"] == 1

    c2 = build_or_load_target_cache(
        t_dir,
        prof,
        tmp_path / "cache",
        max_rows=8,
        max_cols=16,
        max_bytes=40_000,
        capture_fn=_fake_capture,
    )
    assert c2.reused_cache is True
    assert calls["n"] == 1


def test_target_weighted_draft_ridge_polish_accepts_and_gates() -> None:
    torch.manual_seed(0)
    n_tok, dim, vocab = 64, 32, 48
    h_ref = torch.randn((n_tok, dim))
    true_mult = torch.linspace(0.97, 1.03, dim)
    h_quant = h_ref / true_mult
    lm_head = torch.randn((vocab, dim))
    base_scale = torch.ones((dim,), dtype=torch.float16)

    t_logits = torch.randn((n_tok, vocab))
    d_logits = t_logits + 0.1 * torch.randn((n_tok, vocab))
    weights = compute_target_acceptance_weights(t_logits, d_logits, gamma=0.5)
    assert torch.isclose(weights.mean(), torch.tensor(1.0), atol=1e-4)

    new_scale, info = solve_weighted_draft_logit_ridge(
        h_quant, h_ref, lm_head, weights, base_scale=base_scale, ridge_lambda=1e-3, max_rel_step=0.05
    )
    assert info["accepted"] is True
    assert info["val_logit_mse_after"] < info["val_logit_mse_before"]
    assert new_scale.dtype == torch.float16

    # Identical inputs must not accept spurious changes.
    same_scale, same_info = solve_weighted_draft_logit_ridge(
        h_ref, h_ref, lm_head, weights, base_scale=base_scale, ridge_lambda=1e-2, max_rel_step=0.05
    )
    assert same_info["accepted"] is False
    assert torch.equal(same_scale, base_scale)


def test_tau_stats_and_prompt_suite(tmp_path: Path) -> None:
    assert len(DRAFT_PROMPT_SUITE) == 8
    cats = {p["category"] for p in DRAFT_PROMPT_SUITE}
    assert cats == {"code", "math", "reasoning", "chat"}

    s = summarize_tau_stats(
        accepted_per_step=[4, 5, 3, 4],
        wall_times_s=[1.0, 1.0],
        generated_tokens=[120, 130],
        bf16_tau=5.2,
        bf16_tps=120.0,
        baseline_tau=4.6,
        baseline_tps=115.0,
    )
    assert s["tau"] == 5.0
    assert s["tok_per_s"] == 125.0
    assert s["beats_baseline"] is True
    assert s["speedup_vs_bf16"] > 1.0

    out_json = tmp_path / "draft_bench.json"
    res = benchmark_draft_tau(
        tmp_path / "d",
        tmp_path / "t",
        out_json=out_json,
        eval_fn=lambda **kw: {"modes": {"greedy": s, "sampled_t0.6": s}},
    )
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8"))["modes"]["greedy"]["tau"] == 5.0
    assert res["modes"]["sampled_t0.6"]["tok_per_s"] == 125.0


def test_run_draft_job_strict_target_no_target_and_e2e_batch(tmp_path: Path, capsys) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft")
    t_dir = _make_target_dir(tmp_path / "target")
    work = tmp_path / "work"
    out = tmp_path / "out"

    # Strict default: omitting --target without --no-target raises clearly.
    with pytest.raises(ValueError, match="requires --target"):
        run_draft_job(DraftJobConfig(draft_dir=d_dir, work_dir=work, out_dir=out))

    # --no-target prints a loud warning and works in dry-run.
    dry_nt = run_draft_job(
        DraftJobConfig(draft_dir=d_dir, work_dir=work, out_dir=out, no_target=True, dry_run=True)
    )
    assert dry_nt["dry_run"] is True
    assert dry_nt["target_mode"] == "uncalibrated_no_target"
    assert "warn:" in capsys.readouterr().err

    # CLI missing --target returns exit code 2.
    rc = main(["draft", "-i", str(d_dir), "-w", str(work), "-o", str(out)])
    assert rc == 2

    # CLI default -b is 6.0.
    parsed = build_parser().parse_args(["draft", "-i", str(d_dir), "-w", str(work), "-o", str(out), "--target", str(t_dir), "--dry-run"])
    assert parsed.bits == "6.0"

    # Full mocked batch ladder reusing a single target cache.
    cache_calls = {"n": 0}

    def _cap(**kw):
        cache_calls["n"] += 1
        return {
            "aux_hidden_states": torch.randn((4, 8, 384), dtype=torch.bfloat16),
            "input_ids": torch.randint(0, 1024, (4, 8), dtype=torch.long),
            "target_probs": torch.rand((4, 8), dtype=torch.float16),
        }

    def _pol(**kw):
        return {"applied": True, "accepted": True, "mode": "draft_weighted_ridge", "reason": "improved"}

    def _bnc(**kw):
        return {"modes": {"greedy": {"tau": 4.8, "tok_per_s": 140.0}}}

    def _run_one(j_cfg: DraftJobConfig):
        return run_draft_job(
            j_cfg,
            convert_mod=_make_mock_convert(j_cfg.out_dir),
            capture_fn=_cap,
            polish_fn=_pol,
            bench_fn=_bnc,
        )

    batch = run_draft_batch(
        DraftJobConfig(
            draft_dir=d_dir,
            work_dir=work,
            out_dir=tmp_path / "ladder",
            target_dir=t_dir,
            cal_rows=4,
            cal_cols=8,
        ),
        [3.0, 4.0, 6.0, 8.0],
        job_fn=_run_one,
    )
    assert cache_calls["n"] == 1
    assert len(batch["results"]) == 4
    assert batch["results"][0]["cache_reused"] is False
    assert batch["results"][1]["cache_reused"] is True
    for r in batch["results"]:
        out_p = Path(r["out_dir"])
        assert (out_p / "pack_llama_run.yaml").is_file()
        assert (out_p / "draft_bench.json").is_file()
        qcfg = json.loads((out_p / "quantization_config.json").read_text(encoding="utf-8"))
        assert qcfg["pack_llama_mode"] == "draft"
        assert qcfg["spinquant_r1_applied"] is False


def test_quant_auto_routes_dflash_draft(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft")
    dry = run_quant_job(
        QuantJobConfig(
            in_dir=d_dir,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=6.0,
            dry_run=True,
        )
    )
    assert dry["mode"] == "draft"
    assert dry["family"] == "dflash2"
    assert dry["spinquant_r1_allowed"] is False

    # Without --dry-run or --target, auto-routed draft gives clear error.
    with pytest.raises(ValueError, match="requires --target"):
        run_quant_job(
            QuantJobConfig(
                in_dir=d_dir,
                work_dir=tmp_path / "w",
                out_dir=tmp_path / "o",
                target_bpw=6.0,
                dry_run=False,
            )
        )
