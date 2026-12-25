"""Tests for config presets, preflight guardrails, SC orchestration, polish CLI, and bug fixes."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import yaml
from safetensors.torch import save_file

from pack_llama.allocate import generate_recipe, measure_adjoint_sensitivities
from pack_llama.cli import _resolve_recipe_target_bpw
from pack_llama.cli import main as cli_main
from pack_llama.config import (
    load_run_config,
    merge_config_and_cli,
    validate_and_flatten_config,
    write_run_config,
)
from pack_llama.runner import (
    QuantJobConfig,
    _cal_cache_key,
    _hout_cache_valid,
    _load_cal_split_rows,
    _write_hout_meta,
    build_convert_argv,
    estimate_model_footprint,
    plan_preflight,
    run_quant_job,
    run_sc_job,
)
from pack_llama.specs import GpuInfo, HostProfile, ModelTopology

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_configs_load_and_precedence(tmp_path: Path) -> None:
    from pack_llama.config import format_replay_command

    for name in ("glimmer_max.yaml", "low_vram_24gb.yaml", "sc_stack.yaml"):
        cfg_path = REPO_ROOT / "configs" / name
        assert cfg_path.is_file(), f"missing {cfg_path}"
        flat = load_run_config(cfg_path)
        assert flat["effort"] in ("fast", "standard", "max")
        assert flat["salience_suh"] is False
        assert flat["one_sided_hout"] is False
        assert flat["auto_hout"] is False
        assert flat["out_scales"] == "auto"
        assert flat["hessians_reg"] == 0.10

    # Precedence: defaults < effort preset < YAML config < explicit CLI flags.
    yaml_cfg = load_run_config(REPO_ROOT / "configs" / "low_vram_24gb.yaml")
    merged = merge_config_and_cli(yaml_cfg, {"bits": 3.5, "polish_mode": "off", "devices": None})
    assert merged["effort"] == "fast"
    assert merged["bits"] == 3.5
    assert merged["polish_mode"] == "off"
    assert merged["devices"] == "0"
    assert merged["auto_hout"] is False

    # Legacy alias 'high' maps to 'max'.
    assert merge_config_and_cli({"effort": "high"}, {})["effort"] == "max"

    # Unknown keys and invalid out_scales rejected cleanly.
    with pytest.raises(ValueError, match="unknown config key"):
        validate_and_flatten_config({"bogus_key": 1})
    with pytest.raises(ValueError, match="unknown key"):
        validate_and_flatten_config({"polish": {"nonexistent": True}})
    with pytest.raises(ValueError, match="invalid alloc.out_scales"):
        validate_and_flatten_config({"alloc": {"out_scales": "bogus"}})

    # Auto-emitted pack_llama_run.yaml round-trips YAQA & alloc settings through load_run_config.
    yaqa_merged = merge_config_and_cli(
        yaml_cfg,
        {
            "bits": 3.5,
            "polish_mode": "off",
            "hessians_dir": "/tmp/hout",
            "out_scales": "yaqa",
            "hessians_reg": 0.05,
            "one_sided_hout": False,
            "salience_suh": False,
        },
    )
    run_yaml = write_run_config(
        tmp_path,
        yaqa_merged,
        receipt={"recipe": "adjoint_milp", "hout_diag": 16, "eh14": 0},
    )
    assert run_yaml.is_file()
    text = run_yaml.read_text(encoding="utf-8")
    assert "# replay: pack-llama quant" in text
    assert "# receipt: recipe=adjoint_milp" in text
    reloaded = load_run_config(run_yaml)
    assert reloaded["bits"] == 3.5
    assert reloaded["polish_mode"] == "off"
    assert reloaded["hessians_dir"] == "/tmp/hout"
    assert reloaded["out_scales"] == "yaqa"
    assert reloaded["hessians_reg"] == 0.05
    assert reloaded["one_sided_hout"] is False
    assert reloaded["salience_suh"] is False
    assert reloaded["auto_hout"] is False

    # Replay command omits --no-auto-hout on default False and emits non-default YAQA/alloc flags.
    default_replay = format_replay_command(merged)
    assert "--no-auto-hout" not in default_replay
    assert "--adjoint-alloc" not in default_replay
    custom_replay = format_replay_command(
        {
            **yaqa_merged,
            "one_sided_hout": True,
            "auto_hout": True,
        }
    )
    assert "-hess /tmp/hout" in custom_replay
    assert "--out-scales yaqa" in custom_replay
    assert "-hreg 0.05" in custom_replay
    assert "--one-sided-hout" in custom_replay
    assert "--adjoint-alloc" in custom_replay


def test_adjoint_no_weight_grads_and_zero_hook_warnings() -> None:
    class _Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 128)
            self.layers = nn.ModuleList([_Block(128), _Block(128)])
            self.lm_head = nn.Linear(128, 64, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for b in self.layers:
                h = b(h)
            return self.lm_head(h)

    model = _LM()
    batches = [torch.randint(0, 64, (2, 16), dtype=torch.long)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        groups = measure_adjoint_sensitivities(model, batches)
    assert groups
    hook_warns = [w for w in caught if "register_full_backward_hook" in str(w.message)]
    assert hook_warns == []
    for p in model.parameters():
        assert p.grad is None


def test_generate_recipe_preserves_head_bits_and_uniform_moe_experts() -> None:
    topo = ModelTopology(
        arch="MixtralForCausalLM",
        num_layers=2,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=512,
        head_dim=64,
        num_q_heads=2,
        num_kv_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
    )
    bits_map = {
        "model.layers.0.mlp.experts.0.w1": 2.5,
        "model.layers.0.mlp.experts.0.w3": 3.0,
        "model.layers.0.mlp.experts.1.w1": 2.0,
        "model.layers.0.mlp.experts.1.w3": 2.5,
        "model.layers.0.mlp.experts.0.w2": 3.0,
        "model.layers.0.mlp.experts.1.w2": 4.0,
    }
    rcp = generate_recipe(bits_map, head_bits=6, topo=topo, target_bpw=3.0)
    assert rcp["head_bits"] == 6
    ov = rcp["overrides"]
    assert ov["model.layers.0.mlp.experts.0.w1"] == ov["model.layers.0.mlp.experts.0.w3"] == 3
    assert ov["model.layers.0.mlp.experts.1.w1"] == ov["model.layers.0.mlp.experts.1.w3"] == 3
    assert ov["model.layers.0.mlp.experts.0.w2"] == ov["model.layers.0.mlp.experts.1.w2"] == 4


def test_load_cal_split_rows_respects_lengths_and_input_ids_key(tmp_path: Path) -> None:
    cal_path = tmp_path / "sc_trace.safetensors"
    ids = torch.zeros((4, 32), dtype=torch.long)
    for i in range(4):
        ids[i, : 8 + i] = torch.arange(1, 9 + i)
    lengths = torch.tensor([8, 9, 10, 11], dtype=torch.long)
    # Include an alphabetically earlier key to verify input_ids is picked explicitly.
    save_file(
        {
            "attention_mask": torch.ones((4, 32), dtype=torch.long),
            "input_ids": ids,
            "lengths": lengths,
        },
        str(cal_path),
    )
    tr, va = _load_cal_split_rows(cal_path, max_len=32)
    all_rows = tr + va
    assert len(all_rows) == 4
    seen_lens = sorted(int(r.shape[1]) for r in all_rows)
    assert seen_lens == [8, 9, 10, 11]
    for r in all_rows:
        assert int((r == 0).sum().item()) == 0


def test_resolve_recipe_achieved_bpw_and_omit_b_when_not_explicit(tmp_path: Path) -> None:
    rcp = tmp_path / "sc.yaml"
    rcp.write_text(yaml.safe_dump({"achieved_bpw": 2.75, "head_bits": 5}), encoding="utf-8")
    assert _resolve_recipe_target_bpw(rcp) == 2.75

    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=1,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=256,
        head_dim=64,
        num_q_heads=2,
        num_kv_heads=2,
    )
    argv = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=2.75,
            recipe_path=rcp,
            explicit_bits=False,
        ),
        topo,
    )
    assert "-rcp" in argv
    assert "-b" not in argv
    assert "-hb" not in argv


def test_hout_cache_invalidates_on_cal_change(tmp_path: Path) -> None:
    hout_dir = tmp_path / "hout_diag"
    hout_dir.mkdir()
    save_file({"hout_diag": torch.ones((8,))}, str(hout_dir / "l0.safetensors"))
    cal_a = tmp_path / "a.safetensors"
    cal_b = tmp_path / "b.safetensors"
    cal_a.write_bytes(b"aaa")
    cal_b.write_bytes(b"bbbb")

    key_a = _cal_cache_key(cal_a)
    key_b = _cal_cache_key(cal_b)
    _write_hout_meta(hout_dir, key_a, one_sided=True)
    assert _hout_cache_valid(hout_dir, key_a) is True
    assert _hout_cache_valid(hout_dir, key_b) is False
    assert _hout_cache_valid(hout_dir, "stock") is False


def test_preflight_auto_degrade_and_dry_run_quant_and_sc(tmp_path: Path, capsys) -> None:
    in_dir = tmp_path / "base"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros((128, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.zeros((128, 128), dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros((256, 128), dtype=torch.bfloat16),
        },
        str(in_dir / "model.safetensors"),
    )
    fp = estimate_model_footprint(in_dir, target_bpw=3.5)
    assert fp["has_weights"] is True
    assert fp["decoder_linear_count"] == 2

    # Tiny host forces graceful auto-degrade on a large fake footprint.
    tiny_host = HostProfile(
        gpus=(GpuInfo(index=0, name="TinyGPU", vram_gb=8.0, vram_free_gb=8.0),),
        ram_gb=16.0,
        ram_available_gb=12.0,
        shm_free_gb=4.0,
        disk_free_gb=100.0,
    )
    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=2,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=256,
        head_dim=64,
        num_q_heads=2,
        num_kv_heads=2,
    )
    big_fp = {**fp, "bf16_gb": 56.0, "est_exl3_gb": 12.0}
    plan = plan_preflight(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=3.5,
            enable_adjoint_alloc=True,
        ),
        topo,
        tiny_host,
        big_fp,
    )
    assert plan["bf16_fits"] is False
    assert any("auto hout_diag needs" in msg for msg in plan["auto_degrades"])

    # --dry-run does not invoke convert_mod.main and prints banner to stderr.
    called = {"main": False}
    mock_conv = SimpleNamespace(
        parser=None,
        prepare=lambda a: (a, {}, True, ""),
        main=lambda *a: called.__setitem__("main", True),
    )
    dry = run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=3.5,
            dry_run=True,
        ),
        convert_mod=mock_conv,
    )
    assert dry["dry_run"] is True
    assert called["main"] is False
    err_txt = capsys.readouterr().err
    assert "[pack-llama] plan:" in err_txt

    # pack-llama sc --dry-run prints the 4-step pipeline and exits 0.
    sc_dry = run_sc_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=tmp_path / "w_sc",
            out_dir=tmp_path / "o_sc",
            target_bpw=3.5,
            dry_run=True,
        )
    )
    assert sc_dry["dry_run"] is True
    assert len(sc_dry["steps"]) == 4
    sc_err = capsys.readouterr().err
    assert "[1/4] trace" in sc_err and "[4/4] quant" in sc_err


def test_cli_polish_ridge_allowed_above_4bpw_and_version(tmp_path: Path, capsys) -> None:
    rc = cli_main(["polish", "-o", str(tmp_path), "-b", "4.0", "--mode", "ridge"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "ridge"
    assert out["status"] == "skipped"
    assert "base-model" in out["reason"]

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--version"])
    assert exc_info.value.code == 0
    assert "pack-llama" in capsys.readouterr().out


def test_receipt_reports_real_encode_call_keys_when_target_mod_resolved(tmp_path: Path, capsys) -> None:
    import argparse

    from pack_llama import encode as enc_mod

    in_dir = tmp_path / "base"
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 128,
                "num_hidden_layers": 1,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    q_mod = SimpleNamespace(
        had_k=128,
        had_n=128,
        codebook_scale=1.24371088,
        block_rms=lambda x, dim, keepdim=True: torch.sqrt(x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12),
        blockwise_preapply_had_r_=lambda x, n: x,
        blockwise_preapply_had_l_=lambda x, k: x,
        g_scale_gss=lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01)),
        regularize=lambda *a, **kw: (True, a[0], 1.0, a[1], a[2]),
        refit_scales=lambda w, q, h, s_u, s_v, *a, **kw: (q, s_u, s_v, 1.0, 0.9),
    )

    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-cb", "codebook"),
        ("-ss", "shard_size"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-d", "devices"),
        ("-eb", "embed_bits"),
        ("-b", "bits"),
        ("-hb", "head_bits"),
        ("-rcp", "recipe"),
        ("-hess", "hessians"),
    ):
        mock_parser.add_argument(flag, f"--{dest}", dest=dest, default=None)
    mock_parser.add_argument("--out_scales", default=None)
    mock_parser.add_argument("-h1", action="store_true")

    def _mock_main(in_args, _state):
        o_p = Path(in_args.out_dir)
        o_p.mkdir(parents=True, exist_ok=True)
        (o_p / "config.json").write_text((in_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
        (o_p / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 3.5, "head_bits": 6}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.layers.0.self_attn.q_proj.trellis": torch.zeros((8, 8, 40), dtype=torch.int16),
                "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(o_p / "model.safetensors"),
        )
        h_d = torch.ones(128)
        h_d[0] = 2000.0
        q_mod.regularize(
            torch.randn((128, 128)),
            torch.ones((128, 1)),
            torch.ones((1, 128)),
            {"apply_out_scales": True},
            False,
            h_d,
            None,
        )
        # Simulate kron_refit_batch counter recorded during refit_scales_batch.
        entry = enc_mod._ACTIVE_HOOKS.get(id(q_mod))
        if entry is not None:
            entry["calls"]["kron_refit_batch"] = 3

    summary = run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=3.5,
            enable_salience_suh=True,
            enable_two_sided_refit=True,
        ),
        convert_mod=SimpleNamespace(parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main),
        exl3_quant_mod=q_mod,
        exl3_linear_mod=SimpleNamespace(),
    )
    assert summary["encode_calls"]["regularize_eh14"] == 1
    assert summary["encode_calls"]["kron_refit_batch"] == 3
    assert Path(summary["run_config_path"]).is_file()
    err = capsys.readouterr().err
    assert "eh14=1 kron=0+3" in err


def test_effort_max_auto_builds_and_reuses_probe_cache(tmp_path: Path, monkeypatch) -> None:
    import argparse
    import sys

    from pack_llama import allocate as alloc_mod
    from pack_llama import runner as runner_mod

    in_dir = tmp_path / "base"
    work_dir = tmp_path / "work"
    out_40 = tmp_path / "out_40"
    out_35 = tmp_path / "out_35"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 128,
                "num_hidden_layers": 1,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros((128, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.zeros((128, 128), dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros((256, 128), dtype=torch.bfloat16),
        },
        str(in_dir / "model.safetensors"),
    )

    # Verify preflight advertises auto-build before any cache exists.
    fp = estimate_model_footprint(in_dir, target_bpw=4.0)
    host = HostProfile(
        gpus=(GpuInfo(index=0, name="BigGPU", vram_gb=80.0, vram_free_gb=80.0),),
        ram_gb=64.0,
        ram_available_gb=60.0,
        shm_free_gb=16.0,
        disk_free_gb=200.0,
    )
    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=1,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=256,
        head_dim=64,
        num_q_heads=2,
        num_kv_heads=2,
    )
    plan = plan_preflight(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_40,
            target_bpw=4.0,
            effort="max",
            alloc_mode="probe",
            enable_adjoint_alloc=True,
        ),
        topo,
        host,
        fp,
    )
    assert "auto-builds probe_2.5bpw once" in plan["recipe_action"]

    counters = {"adj": 0, "bkl": 0, "probe": 0, "main": 0}

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *a, **kw):
            return SimpleNamespace()

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=_FakeAutoModel)
    )
    monkeypatch.setattr(
        runner_mod,
        "_load_auto_cal_rows",
        lambda *a, **kw: [torch.randint(0, 256, (1, 16), dtype=torch.long)],
    )

    def _fake_adj(model, batches, *, hout_dir, export_full_hout=True):
        counters["adj"] += 1
        h_p = Path(hout_dir)
        h_p.mkdir(parents=True, exist_ok=True)
        save_file(
            {"hout_diag": torch.ones((128,))},
            str(h_p / "model.layers.0.self_attn.q_proj.safetensors"),
        )
        save_file(
            {"hout_diag": torch.ones((128,))},
            str(h_p / "model.layers.0.mlp.down_proj.safetensors"),
        )
        return []

    def _fake_bkl(ref_dir, probe_dir, eval_batches, target_bpw, **kw):
        counters["bkl"] += 1
        assert Path(probe_dir) == work_dir / "prep" / "probe_2.5bpw"
        Path(kw["out_path"]).write_text("target_bpw: 4\nhead_bits: 6\n", encoding="utf-8")
        return {}, None, {"model.layers.0.self_attn": 0.02, "model.layers.0.mlp": 0.01}

    monkeypatch.setattr(alloc_mod, "measure_adjoint_sensitivities", _fake_adj)
    monkeypatch.setattr(alloc_mod, "measure_exact_block_kl_recipe", _fake_bkl)

    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-cb", "codebook"),
        ("-ss", "shard_size"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-d", "devices"),
        ("-eb", "embed_bits"),
        ("-b", "bits"),
        ("-hb", "head_bits"),
        ("-rcp", "recipe"),
        ("-hess", "hessians"),
    ):
        mock_parser.add_argument(flag, f"--{dest}", dest=dest, default=None)
    mock_parser.add_argument("--out_scales", default=None)
    mock_parser.add_argument("-h1", action="store_true")
    mock_parser.add_argument("-hreg", "--hessians_reg", default=None)

    def _mock_main(in_args, _state):
        o_p = Path(in_args.out_dir)
        o_p.mkdir(parents=True, exist_ok=True)
        if o_p.name == "probe_2.5bpw":
            counters["probe"] += 1
        else:
            counters["main"] += 1
        (o_p / "config.json").write_text(
            (in_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (o_p / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 4.0, "head_bits": 6}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.layers.0.self_attn.q_proj.trellis": torch.zeros(
                    (8, 8, 40), dtype=torch.int16
                ),
                "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(o_p / "model.safetensors"),
        )

    mock_conv = SimpleNamespace(
        parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main
    )

    # Run 1 (4.0 bpw): auto-builds probe_2.5bpw, measures hout_diag + block_kl.json.
    res1 = run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_40,
            target_bpw=4.0,
            effort="max",
            polish_mode="off",
            enable_adjoint_alloc=True,
        ),
        convert_mod=mock_conv,
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
    )
    assert res1["recipe_source"] == "two_level_milp"
    assert res1["hout_diag_count"] == 2
    assert (work_dir / "prep" / "probe_2.5bpw").is_dir()
    assert (work_dir / "prep" / "block_kl.json").is_file()
    assert counters == {"adj": 1, "bkl": 1, "probe": 1, "main": 1}

    # Run 2 (3.5 bpw, same work_dir): reuses cached block_kl.json + hout_diag with zero probe rebuild.
    res2 = run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_35,
            target_bpw=3.5,
            effort="max",
            polish_mode="off",
            enable_adjoint_alloc=True,
        ),
        convert_mod=mock_conv,
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
    )
    assert res2["recipe_source"] == "two_level_milp"
    assert res2["hout_diag_count"] == 2
    assert counters == {"adj": 1, "bkl": 1, "probe": 1, "main": 2}


def test_preflight_and_runner_select_layer_streamed_on_24gb_30b_model(
    tmp_path: Path, monkeypatch
) -> None:
    import argparse
    import sys

    from pack_llama import allocate as alloc_mod
    from pack_llama import runner as runner_mod

    in_dir = tmp_path / "base"
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out_40"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "hidden_size": 128,
                "num_hidden_layers": 52,
                "vocab_size": 256,
                "eos_token_id": 200008,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(
                (128, 128), dtype=torch.bfloat16
            ),
            "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(
                (128, 128), dtype=torch.bfloat16
            ),
            "lm_head.weight": torch.zeros((256, 128), dtype=torch.bfloat16),
        },
        str(in_dir / "model.safetensors"),
    )

    host_4090 = HostProfile(
        gpus=(GpuInfo(index=0, name="NVIDIA GeForce RTX 4090", vram_gb=24.0, vram_free_gb=24.0),),
        ram_gb=54.9,
        ram_available_gb=53.2,
        shm_free_gb=16.0,
        disk_free_gb=500.0,
    )
    topo = ModelTopology(
        arch="MuseGlimmerForConditionalGeneration",
        num_layers=52,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=256,
        head_dim=64,
        num_q_heads=2,
        num_kv_heads=2,
    )
    glimmer_fp = {
        "has_weights": True,
        "bf16_gb": 55.5,
        "max_layer_bf16_gb": 1.05,
        "head_bf16_gb": 2.5,
        "embed_bf16_gb": 2.5,
        "est_exl3_gb": 16.0,
        "tensor_numels": {
            "model.language_model.layers.0.self_attn.q_proj": 128 * 128,
            "model.language_model.layers.0.mlp.down_proj": 128 * 128,
        },
    }
    plan = plan_preflight(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=4.0,
            effort="max",
            enable_adjoint_alloc=True,
        ),
        topo,
        host_4090,
        glimmer_fp,
    )
    assert plan["gpu_only_fits"] is False
    assert plan["stream_fits"] is True
    assert plan["bf16_fits"] is True
    assert plan["hout_mode"] == "streamed"
    assert plan["auto_degrades"] == []
    assert "layer-streamed" in plan["hout_action"]
    assert "layer-streamed" in plan["recipe_action"]

    seen = {"streamed_adj": 0, "streaming_flag": None}

    class _FailAutoModel:
        @classmethod
        def from_pretrained(cls, *a, **kw):
            raise AssertionError("resident AutoModelForCausalLM.from_pretrained must not be called")

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=_FailAutoModel)
    )
    monkeypatch.setattr(runner_mod, "probe_host", lambda *a, **kw: host_4090)
    monkeypatch.setattr(runner_mod, "estimate_model_footprint", lambda *a, **kw: glimmer_fp)
    monkeypatch.setattr(
        runner_mod,
        "_load_auto_cal_rows",
        lambda *a, **kw: [torch.randint(0, 256, (1, 16), dtype=torch.long)],
    )

    def _fake_streamed_adj(ref_dir, batches, *, hout_dir, export_full_hout=True, device=None):
        seen["streamed_adj"] += 1
        h_p = Path(hout_dir)
        h_p.mkdir(parents=True, exist_ok=True)
        save_file(
            {"hout_diag": torch.ones((128,))},
            str(h_p / "model.language_model.layers.0.self_attn.q_proj.safetensors"),
        )
        save_file(
            {"hout_diag": torch.ones((128,))},
            str(h_p / "model.language_model.layers.0.mlp.down_proj.safetensors"),
        )
        return []

    def _fake_bkl(ref_dir, probe_dir, eval_batches, target_bpw, **kw):
        seen["streaming_flag"] = kw.get("streaming")
        Path(kw["out_path"]).write_text("target_bpw: 4\nhead_bits: 6\n", encoding="utf-8")
        return (
            {},
            None,
            {
                "model.language_model.layers.0.self_attn": 0.02,
                "model.language_model.layers.0.mlp": 0.01,
            },
        )

    monkeypatch.setattr(alloc_mod, "measure_adjoint_sensitivities_streamed", _fake_streamed_adj)
    monkeypatch.setattr(alloc_mod, "measure_exact_block_kl_recipe", _fake_bkl)

    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-cb", "codebook"),
        ("-ss", "shard_size"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-d", "devices"),
        ("-eb", "embed_bits"),
        ("-b", "bits"),
        ("-hb", "head_bits"),
        ("-rcp", "recipe"),
        ("-hess", "hessians"),
    ):
        mock_parser.add_argument(flag, f"--{dest}", dest=dest, default=None)
    mock_parser.add_argument("--out_scales", default=None)
    mock_parser.add_argument("-h1", action="store_true")
    mock_parser.add_argument("-hreg", "--hessians_reg", default=None)

    def _mock_main(in_args, _state):
        o_p = Path(in_args.out_dir)
        o_p.mkdir(parents=True, exist_ok=True)
        (o_p / "config.json").write_text(
            (in_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (o_p / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 4.0, "head_bits": 6}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.language_model.layers.0.self_attn.q_proj.trellis": torch.zeros(
                    (8, 8, 40), dtype=torch.int16
                ),
                "model.language_model.layers.0.self_attn.q_proj.suh": torch.ones(
                    (128,), dtype=torch.float16
                ),
                "model.language_model.layers.0.self_attn.q_proj.svh": torch.ones(
                    (128,), dtype=torch.float16
                ),
                "model.language_model.layers.0.self_attn.q_proj.mul1": torch.tensor(
                    [1], dtype=torch.int32
                ),
            },
            str(o_p / "model.safetensors"),
        )

    res = run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=4.0,
            effort="max",
            polish_mode="off",
            enable_adjoint_alloc=True,
        ),
        convert_mod=SimpleNamespace(
            parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main
        ),
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
    )
    assert res["recipe_source"] == "two_level_milp"
    assert res["hout_diag_count"] == 2
    assert seen["streamed_adj"] == 1
    assert seen["streaming_flag"] is True


def test_estimate_model_footprint_dflash_draft_and_cal_helpers(tmp_path: Path, monkeypatch) -> None:
    import pack_llama.runner as runner_mod
    from pack_llama.cli import build_parser
    from pack_llama.config import format_replay_command
    from pack_llama.runner import (
        _load_auto_cal_rows,
        _load_cal_split_rows,
        estimate_model_footprint,
        plan_preflight,
    )
    from pack_llama.specs import HostProfile, ModelTopology

    d_dir = tmp_path / "draft"
    d_dir.mkdir()
    save_file(
        {
            "fc.weight": torch.zeros((128, 256), dtype=torch.float16),
            "encoder.fc.weight": torch.zeros((128, 256), dtype=torch.float16),
            "layers.0.self_attn.q_proj.weight": torch.zeros((128, 128), dtype=torch.float16),
            "layers.0.self_attn.o_proj.weight": torch.zeros((128, 128), dtype=torch.float16),
            "layers.0.mlp.down_proj.weight": torch.zeros((128, 256), dtype=torch.float16),
            "layers.0.attention_conv.kernel_projection.weight": torch.zeros((128, 128), dtype=torch.float16),
            "layers.0.mlp_conv.kernel_projection.weight": torch.zeros((128, 128), dtype=torch.float16),
            "hidden_norm.weight": torch.ones((128,), dtype=torch.float16),
            "norm.weight": torch.ones((128,), dtype=torch.float16),
        },
        str(d_dir / "model.safetensors"),
    )
    fp_none = estimate_model_footprint(d_dir, target_bpw=4.0, topo=None)
    assert fp_none["decoder_linear_count"] == 3
    assert "fc" not in fp_none["tensor_numels"]

    d_topo = ModelTopology(
        arch="DFlash2DraftModel",
        num_layers=1,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=2,
        num_kv_heads=2,
        is_dflash_draft=True,
        dflash_version=2,
    )
    fp_draft = estimate_model_footprint(d_dir, target_bpw=4.0, topo=d_topo)
    assert fp_draft["decoder_linear_count"] == 7
    assert "fc" in fp_draft["tensor_numels"]
    assert "encoder.fc" in fp_draft["tensor_numels"]
    assert "layers.0.attention_conv.kernel_projection" in fp_draft["tensor_numels"]
    assert "layers.0.mlp_conv.kernel_projection" in fp_draft["tensor_numels"]

    # Underscore CLI aliases + replay command -vb inclusion.
    parser = build_parser()
    parsed = parser.parse_args(
        ["quant", "-i", "m", "-w", "w", "-o", "o", "-b", "4.25", "--vision_bits", "4", "--head_bits", "8"]
    )
    assert parsed.vision_bits == 4
    assert parsed.head_bits == 8
    replay = format_replay_command(
        {"model": "m", "work_dir": "w", "out_dir": "o", "bits": 4.25, "head_bits": 8, "vision_bits": 4}
    )
    assert "-vb 4" in replay

    # _load_cal_split_rows max_rows cap.
    cal_path = tmp_path / "cal.safetensors"
    save_file({"input_ids": torch.randint(0, 100, (50, 32), dtype=torch.long)}, str(cal_path))
    tr_b, va_b = _load_cal_split_rows(cal_path, max_len=16, max_rows=20)
    assert len(tr_b) + len(va_b) == 20

    # _load_auto_cal_rows tokenizer_dir override.
    import sys
    from types import ModuleType

    seen_dirs: list[str] = []
    fake_exl3 = ModuleType("exllamav3")
    fake_exl3.Config = SimpleNamespace(from_directory=lambda d: seen_dirs.append(d) or d)
    fake_exl3.Tokenizer = SimpleNamespace(from_config=lambda c: c)
    fake_conv = ModuleType("exllamav3.conversion")
    fake_cal = ModuleType("exllamav3.conversion.calibration_data")
    fake_cal.get_default_calibration = lambda opts, tok: [torch.ones((1, 4), dtype=torch.long)]
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)
    monkeypatch.setitem(sys.modules, "exllamav3.conversion", fake_conv)
    monkeypatch.setitem(sys.modules, "exllamav3.conversion.calibration_data", fake_cal)
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    _load_auto_cal_rows(d_dir, None, tokenizer_dir=target_dir)
    assert seen_dirs == [str(target_dir)]
    _load_auto_cal_rows(d_dir, None)
    assert seen_dirs[-1] == str(d_dir)

    # plan_preflight detects cached prep/hout_diag alongside block_kl.json without _meta.json.
    prep_dir = tmp_path / "work" / "prep"
    hout_dir = prep_dir / "hout_diag"
    hout_dir.mkdir(parents=True)
    (prep_dir / "block_kl.json").write_text("{}", encoding="utf-8")
    save_file({"hout_diag": torch.ones((16,), dtype=torch.float32)}, str(hout_dir / "layers.0.q_proj.safetensors"))
    cfg = runner_mod.QuantJobConfig(
        in_dir=d_dir,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        target_bpw=4.0,
        effort="max",
    )
    host = HostProfile(gpus=(), ram_gb=64.0, shm_free_gb=16.0, disk_free_gb=200.0, ram_available_gb=60.0)
    plan = plan_preflight(cfg, d_topo, host, fp_draft)
    assert "use cached" in plan["hout_action"]



