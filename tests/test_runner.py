"""Tests for pack-llama v2 Tier 4 runner orchestrator, reversible hooks, and recipe compiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from pack_llama.contract import inspect_model_topology
from pack_llama.runner import (
    QuantJobConfig,
    build_convert_argv,
    build_launch_recipe,
    compile_recipe_from_sc_measure,
    export_shared_moe_yaqa_hessians,
    inspect_model,
    install_pack_llama_hooks,
    pack_upper_triangle,
    quantize_with_pre_ldl_order,
    run_doctor,
    run_quant_job,
    run_verify,
)


def test_reversible_pack_llama_hooks_and_pre_ldl_order() -> None:
    torch.manual_seed(40)

    def _orig_sens(out_scales: torch.Tensor, out_sens: torch.Tensor) -> torch.Tensor:
        return out_scales * torch.sqrt(out_sens)

    def _orig_reg(
        weight, su, sv, quant_args, verbose, H_diag, pb, skip_g_scale=False, q_fallback=False
    ):
        return True, weight / su.unsqueeze(1), 1.0, su, sv

    def _orig_prep_hout(H_out, sv, quant_args, verbose, device):
        return H_out.clone(), quant_args["sigma_reg_out"]

    def _orig_refit(weight, weight_q, H, su, sv, *args, **kwargs):
        return weight_q, su, sv, 0.1, 0.05

    def _orig_quantize_gate_up(module, linears, capture_H, store, quantize_fn, device):
        return linears

    class _FakeLinear:
        captured: list[torch.Tensor] = []

        def capture_H(self, x: torch.Tensor, params: dict, bad_rows_out=None):
            self.captured.append(params["capture_row_w"].clone())
            return x

    fake_q = SimpleNamespace(
        sensitivity_out_scales=_orig_sens,
        regularize=_orig_reg,
        prepare_H_out=_orig_prep_hout,
        refit_scales=_orig_refit,
        NO_SWAP=True,
    )
    fake_lin = SimpleNamespace(Linear=_FakeLinear)
    fake_aff = SimpleNamespace(quantize_gate_up=_orig_quantize_gate_up, EXPERT_BATCH=4)

    with install_pack_llama_hooks(
        exl3_quant_mod=fake_q,
        exl3_linear_mod=fake_lin,
        exl3_moe_aff_mod=fake_aff,
    ) as stats:
        # 1. Slab-128 Zipf clipping guard keeps sensitivity scales inside [0.25, 4.0].
        raw_out = torch.ones((256,), dtype=torch.float32)
        zipf_sens = torch.cat([torch.full((128,), 1e4), torch.full((128,), 1e-2)])
        clamped = fake_q.sensitivity_out_scales(raw_out, zipf_sens)
        assert float(clamped.min().item()) >= 0.25 - 1e-6
        assert float(clamped.max().item()) <= 4.0 + 1e-6

        # 2. Salience-weighted suh modifies su using H_diag.
        w = torch.randn((256, 32), dtype=torch.float32)
        h_diag = torch.exp(torch.linspace(-3.0, 3.0, 256, dtype=torch.float32))
        su0 = torch.ones((256,), dtype=torch.float32)
        _, _, _, su_used, _ = fake_q.regularize(w, su0, torch.ones((32,)), {}, False, h_diag, None)
        assert float((su_used - su0).abs().max().item()) > 0.1

        # 3. Quadratic MoE weighting squares stock params["capture_row_w"] before stock .sqrt().
        lin = _FakeLinear()
        rw = torch.tensor([0.5, 0.25])
        lin.capture_H(torch.randn((2, 16)), {"capture_row_w": rw})
        assert torch.allclose(lin.captured[-1], rw * rw)

        # 4. prepare_H_out enforces sigma_reg_out >= 0.05 and two-sided refit + RMS balance fire.
        ho = torch.eye(32, dtype=torch.float32)
        _, reg_used = fake_q.prepare_H_out(ho, torch.ones((32,)), {"sigma_reg_out": 0.01}, False, "cpu")
        assert reg_used >= 0.05
        wq_ref, su_ref, sv_ref, _, _ = fake_q.refit_scales(
            w, w * 0.9, torch.eye(256), torch.full((256,), 0.02), torch.full((32,), 1.5)
        )
        assert abs(float(su_ref.pow(2).mean().sqrt()) - float(sv_ref.pow(2).mean().sqrt())) < 1e-4
        assert wq_ref.shape == w.shape

        # 5. Ungated MoE affinity hook processes ungated w1 experts with EB_Shared Hessians.
        u0 = SimpleNamespace(key="model.layers.0.ffn.experts.0.w1", qmap="block.moe")
        u1 = SimpleNamespace(key="model.layers.0.ffn.experts.1.w1", qmap="block.moe")
        fake_moe_mod = SimpleNamespace(key="model.layers.0.ffn", gated=False, ups=[u0, u1])
        seen_qmaps: list[str] = []
        rem = fake_aff.quantize_gate_up(
            [fake_moe_mod],
            [u0, u1],
            {"block.moe": {"H": torch.eye(16), "count": 1, "packed": False, "n": 16}},
            {
                "layers": {
                    "model.layers.0.ffn": {
                        "x": [torch.randn((16, 16))],
                        "sel": [torch.tensor([[0], [1]] * 8)],
                        "w": [torch.full((16, 1), 0.5)],
                    }
                }
            },
            lambda sub, loc: seen_qmaps.extend(lin.qmap for lin in sub),
            torch.device("cpu"),
        )
        assert rem == [] and len(seen_qmaps) == 2

        assert stats == {
            "salience_suh_calls": 1,
            "slab_out_scales_calls": 1,
            "quadratic_moe_calls": 1,
            "hot_first_calls": 0,
            "prepare_hout_damped_calls": 1,
            "two_sided_refit_calls": 1,
            "fp16_gauge_balance_calls": 1,
            "ungated_moe_affinity_experts": 2,
            "eb_shared_hessian_calls": 2,
            "viterbi_v2_enabled": 1,
        }

    # Verify pre-block_ldl hot_first ordering permutes H before block_ldl and unpermutes weight_q + encoded.
    h_in_test = torch.diag(torch.cat([torch.full((128,), 100.0), torch.ones((128,))]))
    wq_ord, enc_ord = quantize_with_pre_ldl_order(
        w,
        h_in_test,
        lambda h_mat: torch.tril(h_mat, diagonal=-1),
        lambda wp, lp: (wp.clone(), torch.arange(wp.shape[0] // 16).unsqueeze(1).repeat(1, 2)),
    )
    assert torch.allclose(wq_ord, w)
    assert enc_ord.shape == (16, 2)

    # Verify complete restoration on context exit.
    assert fake_q.sensitivity_out_scales is _orig_sens
    assert fake_q.regularize is _orig_reg
    assert fake_q.prepare_H_out is _orig_prep_hout
    assert fake_q.refit_scales is _orig_refit
    assert fake_aff.quantize_gate_up is _orig_quantize_gate_up
    assert fake_lin.Linear.capture_H is _FakeLinear.capture_H


def test_recipes_inspect_doctor_and_mocked_quant_job(tmp_path: Path) -> None:
    # 1. Trait-driven MoE recipe protects index_qk_proj and splits gate/up vs down.
    qwen4_cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "moe_intermediate_size": 128,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 1024,
            "indexer_n_heads": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "mtp_num_hidden_layers": 1,
        },
        "vision_config": {"num_hidden_layers": 4},
    }
    topo = inspect_model_topology(qwen4_cfg)
    launch_yaml = build_launch_recipe(topo, 2.80)
    assert "head_bits: 8" in launch_yaml
    assert '"*.self_attn.indexer.index_qk_proj": 8' in launch_yaml
    assert '"*.mlp.experts.*.gate_proj": 2.5' in launch_yaml
    assert '"*.mlp.experts.*.up_proj": 2.5' in launch_yaml
    assert '"*.mlp.experts.*.down_proj": 3.5' in launch_yaml

    # 2. SC-measure JSON -> HiGHS MILP recipe pins index_qk_proj=8 and locks gate == up.
    sc_path = tmp_path / "sc.json"
    sc_path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "key": "model.layers.0.self_attn.index_qk_proj",
                        "numel": 128 * 128,
                        "qbits_key": "bits",
                        "levels": [
                            {"rfn_actual": 0.29, "kld": 0.001},
                            {"rfn_actual": 0.145, "kld": 0.00025},
                        ],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.gate_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [
                            {"rfn_actual": 0.29, "kld": 0.02},
                            {"rfn_actual": 0.145, "kld": 0.005},
                        ],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.up_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [
                            {"rfn_actual": 0.29, "kld": 0.05},
                            {"rfn_actual": 0.145, "kld": 0.0125},
                        ],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.down_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [
                            {"rfn_actual": 0.29, "kld": 0.25},
                            {"rfn_actual": 0.145, "kld": 0.0625},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    yaml_sc, bits_map = compile_recipe_from_sc_measure(sc_path, 2.80, topo)
    assert bits_map["model.layers.0.self_attn.index_qk_proj"] == 8.0
    assert (
        bits_map["model.layers.0.mlp.experts.gate_proj"]
        == bits_map["model.layers.0.mlp.experts.up_proj"]
    )
    assert (
        bits_map["model.layers.0.mlp.experts.down_proj"]
        > bits_map["model.layers.0.mlp.experts.gate_proj"]
    )
    assert '"model.layers.0.self_attn.index_qk_proj": 8' in yaml_sc

    # 3. inspect_model + run_doctor work cleanly on CPU without exllamav3.
    in_dir = tmp_path / "base"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(json.dumps(qwen4_cfg), encoding="utf-8")
    profile_path = tmp_path / "profile.json"
    prof = inspect_model(in_dir, profile_out=profile_path)
    assert prof["arch"] == "Qwen4MoeForConditionalGeneration"
    assert prof["is_moe"] is True
    assert profile_path.exists()

    doc = run_doctor(tmp_path)
    assert "has_mojo" not in doc
    assert "ram_gb" in doc and "has_exllamav3" in doc

    # 4. End-to-end mocked run_quant_job enforces cal_cols >= 4096, mul1, provenance, and contract.
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    cfg = QuantJobConfig(
        in_dir=in_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        target_bpw=2.80,
        devices="0",
    )
    argv = build_convert_argv(cfg, topo)
    assert "-cc" in argv and argv[argv.index("-cc") + 1] == "4096"
    assert "-cb" in argv and argv[argv.index("-cb") + 1] == "mul1"
    assert "-mae" in argv

    argv_h = build_convert_argv(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=2.80,
            hessians_dir=tmp_path / "hout",
            devices="0",
        ),
        topo,
    )
    assert "--out_scales" in argv_h and argv_h[argv_h.index("--out_scales") + 1] == "auto"
    assert "-hreg" in argv_h and argv_h[argv_h.index("-hreg") + 1] == "0.1"
    assert "-h1" not in argv_h

    argv_h1 = build_convert_argv(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=2.80,
            hessians_dir=tmp_path / "hout",
            hessians_one_sided=True,
            out_scales="yaqa",
            devices="0",
        ),
        topo,
    )
    assert "--out_scales" in argv_h1 and argv_h1[argv_h1.index("--out_scales") + 1] == "yaqa"
    assert "-h1" in argv_h1

    mock_parser = argparse.ArgumentParser()
    mock_parser.add_argument("-i", "--in_dir")
    mock_parser.add_argument("-w", "--work_dir")
    mock_parser.add_argument("-o", "--out_dir")
    mock_parser.add_argument("-cb", "--codebook")
    mock_parser.add_argument("-ss", "--shard_size", type=int)
    mock_parser.add_argument("-cr", "--cal_rows", type=int)
    mock_parser.add_argument("-cc", "--cal_cols", type=int)
    mock_parser.add_argument("-d", "--devices")
    mock_parser.add_argument("-eb", "--embed_bits", type=int)
    mock_parser.add_argument("-b", "--bits", type=float)
    mock_parser.add_argument("-hb", "--head_bits", type=float)
    mock_parser.add_argument("-rcp", "--recipe")
    mock_parser.add_argument("-vb", "--vision_bits", type=int)
    mock_parser.add_argument("-mb", "--mtp_bits", type=float)
    mock_parser.add_argument("-mae", "--moe_affinity_eps", type=float)
    mock_parser.add_argument("-mar", "--moe_affinity_rows", type=int)
    mock_parser.add_argument("--out_scales")

    def _mock_main(in_args, job_state):
        save_file(
            {
                "model.layers.0.self_attn.index_qk_proj.trellis": torch.zeros(
                    (8, 8, 128), dtype=torch.int16
                ),
                "model.layers.0.self_attn.index_qk_proj.suh": torch.ones(
                    (128,), dtype=torch.float16
                ),
                "model.layers.0.self_attn.index_qk_proj.svh": torch.ones(
                    (128,), dtype=torch.float16
                ),
                "model.layers.0.self_attn.index_qk_proj.mul1": torch.tensor(
                    [1], dtype=torch.int32
                ),
            },
            str(Path(in_args.out_dir) / "model.safetensors"),
        )

    mock_conv = SimpleNamespace(
        parser=mock_parser,
        prepare=lambda a: (a, {}, True, ""),
        main=_mock_main,
    )
    summary = run_quant_job(
        cfg,
        convert_mod=mock_conv,
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
    )
    assert summary["topology"] == "Qwen4MoeForConditionalGeneration"
    assert summary["calibration"] == "zero_gen_80_20_cold_supplement"
    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_method"] == "pack_llama_v2"

    verdict = run_verify(out_dir, base_config=in_dir / "config.json")
    assert verdict["contract_ok"] is True
    assert verdict["passed"] is True


def test_shared_moe_yaqa_exporter(tmp_path: Path) -> None:
    a = torch.randn((16, 16))
    hout = a.T @ a + torch.eye(16)
    packed = pack_upper_triangle(hout)
    assert packed.shape == (16 * 17 // 2,)

    stats = export_shared_moe_yaqa_hessians(
        tmp_path / "hess",
        {"layer0": hout},
        {"layer0": ["model.layers.0.ffn.experts.0.w2", "model.layers.0.ffn.experts.1.w2"]},
    )
    assert stats == {"layers_written": 1, "expert_links": 2}
    loaded = load_file(str(tmp_path / "hess" / "model.layers.0.ffn.experts.1.w2.safetensors"))
    assert torch.allclose(loaded["hout"], packed)
    assert torch.allclose(loaded["hout_diag"], torch.diagonal(hout))

def test_cli_new_sota_flags_parse_into_config() -> None:
    from pack_llama.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "quant",
            "--model",
            "m",
            "--work-dir",
            "w",
            "--out-dir",
            "o",
            "--bits",
            "2.5",
            "--two-sided-hout",
            "--adjoint-alloc",
            "--eptp",
            "--eptp-max-tensors",
            "32",
            "--no-ulp-snap",
        ]
    )
    assert args.two_sided_hout is True
    assert args.adjoint_alloc is True
    assert not hasattr(args, "coreq")
    assert args.eptp is True
    assert args.eptp_max_tensors == 32
    assert args.no_ulp_snap is True


def test_hook_tls_forwarding_shapes_and_no_double_wrap(tmp_path: Path, monkeypatch) -> None:
    from pack_llama import encode as enc_mod
    from pack_llama import eptp as eptp_mod
    from pack_llama.runner import install_pack_llama_hooks

    # 1. prepare_H_out forwards H_out into encode._TLS; refit_scales preserves (k, 1)/(1, n) shapes.
    wt = torch.randn((32, 32), dtype=torch.float32)
    qt = wt + 0.05 * torch.randn_like(wt)
    h_in = torch.eye(32, dtype=torch.float32)
    h_out = torch.eye(32, dtype=torch.float32) * 2.0
    su = torch.ones((32, 1), dtype=torch.float32)
    sv = torch.ones((1, 32), dtype=torch.float32)

    q_mod = SimpleNamespace(
        prepare_H_out=lambda ho, s, qa, v, d: ho,
        refit_scales=lambda w, q, h, s_u, s_v, *a, **kw: (q, s_u, s_v, 1.0, 0.9),
    )
    enc_mod._TLS.H_out = None
    with install_pack_llama_hooks(
        exl3_quant_mod=q_mod,
        exl3_linear_mod=SimpleNamespace(),
        enable_salience_suh=False,
        enable_two_sided_refit=True,
        enable_fp16_gauge_balance=True,
    ):
        q_mod.prepare_H_out(h_out, sv, {}, False, "cpu")
        assert enc_mod._TLS.H_out is h_out
        _wq, su_out, sv_out, _eb, _ea = q_mod.refit_scales(wt, qt, h_in, su, sv)
        assert su_out.shape == (32, 1)
        assert sv_out.shape == (1, 32)
    enc_mod._TLS.H_out = None

    # 2. run_quant_job skips runner regularize/2-sided-refit double-wrap when encode hooks install,
    #    and calls eptp.run_exl3_eptp_job when enable_eptp=True.
    in_dir = tmp_path / "base"
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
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
    cal_path = tmp_path / "cal.safetensors"
    save_file({"input_ids": torch.randint(0, 256, (10, 32), dtype=torch.long)}, str(cal_path))

    reg_calls: list[str] = []

    def _base_reg(*a, **kw):
        reg_calls.append("orig")
        return (True, a[0], 1.0, a[1], a[2])

    q_mod2 = SimpleNamespace(
        had_k=128,
        had_n=128,
        codebook_scale=1.24371088,
        block_rms=lambda x, dim, keepdim=True: torch.sqrt(x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12),
        blockwise_preapply_had_r_=lambda x, n: x,
        blockwise_preapply_had_l_=lambda x, k: x,
        g_scale_gss=lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01)),
        regularize=_base_reg,
        refit_scales=lambda w, q, h, s_u, s_v, *a, **kw: (q, s_u, s_v, 1.0, 0.9),
    )

    eptp_called: dict[str, object] = {}

    def _fake_eptp(o_dir, r_dir, *, train_batches, val_batches, hessians_dir=None, max_tensors=48):
        eptp_called["out_dir"] = str(o_dir)
        eptp_called["ref_dir"] = str(r_dir)
        eptp_called["max_tensors"] = max_tensors
        eptp_called["n_train"] = len(train_batches)
        eptp_called["n_val"] = len(val_batches)
        return {"applied": True, "accepted_keys": ["k0"], "rejected_keys": [], "reason": "improved"}

    monkeypatch.setattr(eptp_mod, "run_exl3_eptp_job", _fake_eptp)

    import argparse

    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-cb", "codebook"),
        ("-ss", "shard_size"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-cd", "cal_data"),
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
    mock_parser.add_argument("-r", action="store_true")

    def _mock_main(in_args, _state):
        o_p = Path(in_args.out_dir)
        o_p.mkdir(parents=True, exist_ok=True)
        (o_p / "config.json").write_text((in_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
        (o_p / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 2.5, "head_bits": 8}),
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
        # Call regularize inside main to verify hook_stats['salience_suh_calls'] stays 0 (no double wrap).
        h_d = torch.ones(128)
        h_d[0] = 2000.0
        q_mod2.regularize(torch.randn((128, 128)), torch.ones((128, 1)), torch.ones((1, 128)), {"apply_out_scales": True}, False, h_d, None)

    mock_conv = SimpleNamespace(parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main)
    cfg = QuantJobConfig(
        in_dir=in_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        target_bpw=2.5,
        cal_data=cal_path,
        enable_eptp=True,
        eptp_max_tensors=16,
    )
    summary = run_quant_job(cfg, convert_mod=mock_conv, exl3_quant_mod=q_mod2, exl3_linear_mod=SimpleNamespace())
    assert summary["hook_stats"]["salience_suh_calls"] == 0
    assert summary["hook_stats"]["two_sided_refit_calls"] == 0
    assert summary["eptp_result"]["applied"] is True
    assert eptp_called["max_tensors"] == 16
    assert eptp_called["n_train"] == 9 and eptp_called["n_val"] == 1
    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_eptp_applied"] is True
    assert qcfg["pack_llama_eptp_accepted"] == 1
    assert "pack_llama_coreq_enabled" not in qcfg


def test_phase3_throughput_helpers_and_eb_shared_wiring() -> None:
    import pytest

    from pack_llama.runner import (
        AsyncCheckpointWriter,
        AsyncLayerPrefetcher,
        batched_cholesky_ex,
        quantize_moe_experts_parallel,
    )

    torch.manual_seed(3)
    # 1. batched_cholesky_ex matches per-matrix Cholesky and rescues a singular entry.
    a = torch.randn((3, 8, 8), dtype=torch.float64)
    h_stack = torch.bmm(a, a.transpose(-1, -2))
    h_stack[1].zero_()  # rank-0 ill-conditioned entry
    l_bat, info = batched_cholesky_ex(h_stack, sigma_reg=0.05, rank_guard=1e-4)
    assert l_bat.shape == h_stack.shape
    assert bool((info == 0).all())
    mean_d0 = float(torch.diagonal(h_stack[0]).mean().item())
    l_ref0 = torch.linalg.cholesky(h_stack[0] + max(mean_d0 * 0.05, 1e-4) * torch.eye(8, dtype=torch.float64))
    assert torch.allclose(l_bat[0], l_ref0, atol=1e-10, rtol=1e-10)

    # 2. quantize_moe_experts_parallel shards round-robin across devices and preserves order.
    seen_devs: dict[int, str] = {}
    items = [(i, i * 10) for i in range(6)]
    out = quantize_moe_experts_parallel(
        items,
        lambda e_id, payload, dev: (seen_devs.__setitem__(e_id, str(dev)), (e_id, payload, str(dev)))[1],
        devices=["cuda:0", "cuda:1"],
    )
    assert [r[0] for r in out] == [0, 1, 2, 3, 4, 5]
    assert [r[1] for r in out] == [0, 10, 20, 30, 40, 50]
    assert seen_devs[0] == "cuda:0" and seen_devs[1] == "cuda:1" and seen_devs[2] == "cuda:0"

    # 3. AsyncLayerPrefetcher yields items in order.
    with AsyncLayerPrefetcher([1, 2, 3, 4], lambda x: x * 100) as pref:
        collected = list(pref)
    assert collected == [(1, 100), (2, 200), (3, 300), (4, 400)]

    # 4. AsyncCheckpointWriter flushes writes and propagates background errors.
    written: list[int] = []
    with AsyncCheckpointWriter(lambda v: written.append(v), max_pending=2) as writer:
        writer.submit(1)
        writer.submit(2)
        writer.flush()
    assert written == [1, 2]

    def _boom(_v: int) -> None:
        raise RuntimeError("disk_full")

    with (
        pytest.raises(RuntimeError, match="disk_full"),
        AsyncCheckpointWriter(_boom, max_pending=1) as writer,
    ):
        writer.submit(1)
        writer.flush()

    # 5. install_pack_llama_hooks resolves real hessian.moe_eb_shared_hessian and increments counter.
    from pack_llama.hessian import moe_eb_shared_hessian as _real_eb

    captured_calls: list[int] = []

    class _FakeProj:
        def __init__(self, key: str, qmap: str) -> None:
            self.key = key
            self.qmap = qmap

    g0 = _FakeProj("l0.experts.0.gate", "shared")
    u0 = _FakeProj("l0.experts.0.up", "shared")
    moe_mod = SimpleNamespace(key="l0.mlp", gated=True, gates=[g0], ups=[u0])
    aff_mod = SimpleNamespace(
        EXPERT_BATCH=4,
        quantize_gate_up=lambda *a, **kw: [],
    )
    q_mod = SimpleNamespace(NO_SWAP=True)
    with install_pack_llama_hooks(
        exl3_quant_mod=q_mod,
        exl3_linear_mod=SimpleNamespace(),
        exl3_moe_aff_mod=aff_mod,
        enable_ungated_moe_affinity=True,
    ) as stats:
        store = {
            "layers": {
                "l0.mlp": {
                    "x": [torch.randn((32, 8))],
                    "sel": [torch.zeros((32, 1), dtype=torch.long)],
                    "w": [torch.ones((32, 1))],
                }
            }
        }
        cap_h = {"shared": {"H": torch.eye(8), "count": 1}}
        rem = aff_mod.quantize_gate_up(
            [moe_mod], [g0, u0], cap_h, store, lambda sub, local: captured_calls.append(len(sub)), "cpu"
        )
        assert rem == []
        assert stats["eb_shared_hessian_calls"] == 1
        assert stats["ungated_moe_affinity_experts"] == 1
        assert callable(_real_eb)
        assert captured_calls == [2]


def test_dropin_cli_aliases_and_recipe_target_bpw(tmp_path: Path, monkeypatch) -> None:
    from pack_llama import cli as cli_mod
    from pack_llama.cli import build_parser
    from pack_llama.cli import main as cli_main

    parser = build_parser()
    args = parser.parse_args(
        [
            "quant",
            "-i",
            "in_m",
            "-w",
            "work_m",
            "-o",
            "out_m",
            "-b",
            "3.5",
            "-hb",
            "5",
            "-rcp",
            "sc.yaml",
            "-cd",
            "trace.safetensors",
            "-hess",
            "h_dir",
            "-d",
            "0,1",
            "-r",
        ]
    )
    assert args.model == "in_m"
    assert args.work_dir == "work_m"
    assert args.out_dir == "out_m"
    assert args.bits == "3.5"
    assert args.head_bits == 5.0
    assert args.recipe == "sc.yaml"
    assert args.cal_data == "trace.safetensors"
    assert args.hessians == "h_dir"
    assert args.devices == "0,1"
    assert args.resume is True
    assert args.polish is None
    assert args.no_auto_hout is False

    # Missing both -b and -rcp returns exit code 2.
    assert cli_main(["quant", "-i", "in_m", "-w", "work_m", "-o", "out_m"]) == 2

    # --recipe without --bits reads target_bpw from YAML and preserves head_bits=None.
    rcp = tmp_path / "sc.yaml"
    rcp.write_text("target_bpw: 3.75\nhead_bits: 5\n", encoding="utf-8")
    captured_cfg: dict[str, object] = {}

    def _fake_run(cfg: QuantJobConfig) -> dict[str, object]:
        captured_cfg["cfg"] = cfg
        return {"ok": True}

    monkeypatch.setattr(cli_mod, "run_quant_job", _fake_run)
    rc = cli_main(
        [
            "quant",
            "-i",
            str(tmp_path),
            "-w",
            str(tmp_path / "w"),
            "-o",
            str(tmp_path / "o"),
            "-rcp",
            str(rcp),
            "--no-auto-hout",
        ]
    )
    assert rc == 0
    cfg = captured_cfg["cfg"]
    assert isinstance(cfg, QuantJobConfig)
    assert cfg.target_bpw == 3.75
    assert cfg.head_bits is None
    assert cfg.enable_adjoint_alloc is False
    assert cfg.polish_mode == "auto"


def test_build_convert_argv_head_bits_rules(tmp_path: Path) -> None:
    from pack_llama.specs import ModelTopology

    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=2,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=4,
    )
    rcp = tmp_path / "sc.yaml"
    rcp.write_text("target_bpw: 4.0\nhead_bits: 5\n", encoding="utf-8")

    # With recipe and head_bits=None: omit -hb so recipe head_bits is preserved.
    argv_rcp = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=4.0,
            recipe_path=rcp,
            head_bits=None,
        ),
        topo,
    )
    assert "-rcp" in argv_rcp
    assert "-hb" not in argv_rcp

    # Without recipe and head_bits=None: default to -hb 6.
    argv_no_rcp = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=3.5,
            head_bits=None,
        ),
        topo,
    )
    assert "-hb" in argv_no_rcp and argv_no_rcp[argv_no_rcp.index("-hb") + 1] == "6"

    # Explicit head_bits always passes -hb.
    argv_exp = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=4.0,
            recipe_path=rcp,
            head_bits=5.0,
        ),
        topo,
    )
    assert "-hb" in argv_exp and argv_exp[argv_exp.index("-hb") + 1] == "5"


def test_pl_refit_scales_preserves_encode_tls_x_max_abs() -> None:
    from pack_llama import encode as enc_mod
    from pack_llama.runner import install_pack_llama_hooks

    seen: dict[str, object] = {}

    def _orig_refit(w, q, h, s_u, s_v, *a, **kw):
        seen["x_max_abs"] = getattr(enc_mod._TLS, "x_max_abs", None)
        return (q, s_u, s_v, 1.0, 0.9)

    q_mod = SimpleNamespace(refit_scales=_orig_refit)
    sentinel = torch.ones((16,), dtype=torch.float32) * 3.0
    enc_mod._TLS.x_max_abs = sentinel
    try:
        with install_pack_llama_hooks(
            exl3_quant_mod=q_mod,
            exl3_linear_mod=SimpleNamespace(),
            enable_salience_suh=False,
            enable_two_sided_refit=False,
            enable_fp16_gauge_balance=True,
        ):
            q_mod.refit_scales(
                torch.randn((16, 16)),
                torch.randn((16, 16)),
                torch.eye(16),
                torch.ones((16, 1)),
                torch.ones((1, 16)),
            )
        assert seen["x_max_abs"] is sentinel
    finally:
        enc_mod._TLS.x_max_abs = None


def test_run_quant_job_receipt_and_user_recipe_provenance(tmp_path: Path, capsys) -> None:
    import argparse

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
    rcp = tmp_path / "sc.yaml"
    rcp.write_text("target_bpw: 4.0\nhead_bits: 5\n", encoding="utf-8")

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
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 4.0, "head_bits": 5}),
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

    summary = run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=4.0,
            recipe_path=rcp,
        ),
        convert_mod=SimpleNamespace(parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main),
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
    )
    assert summary["recipe_source"] == "user"
    assert summary["hout_diag_count"] == 0
    assert summary["vo_applied"] == 0
    assert isinstance(summary["encode_calls"], dict)
    assert isinstance(summary["cholesky_cache_stats"], dict)
    assert summary["warnings"] == []
    assert "-hb" not in summary["argv"]

    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_recipe_source"] == "user"
    assert qcfg["pack_llama_hout_diag_count"] == 0
    assert qcfg["pack_llama_vo_applied"] == 0
    assert "pack_llama_encode_calls" in qcfg
    assert "pack_llama_warnings" in qcfg

    captured_io = capsys.readouterr()
    assert captured_io.out == ""
    assert "[pack-llama] receipt: recipe=user hout_diag=0" in captured_io.err


def test_two_level_cached_prep_uses_fisher_sens_and_couples_moe(tmp_path: Path) -> None:
    import yaml

    from pack_llama.allocate import build_two_level_tensor_milp_recipe
    from pack_llama.runner import _build_two_level_from_cached_prep

    prep_root = tmp_path / "prep"
    hout_dir = prep_root / "hout_diag"
    hout_dir.mkdir(parents=True)

    # Identical hout_diag means and numels, but _fisher_sens.json gives q_proj 1e4x weight.
    t_names = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
    ]
    for tn in t_names:
        save_file({"hout_diag": torch.ones((128,), dtype=torch.float32)}, str(hout_dir / f"{tn}.safetensors"))
    (prep_root / "block_kl.json").write_text(
        json.dumps({"probe_bpw": 2.5, "block_kl": {"model.layers.0.self_attn": 1.0}}),
        encoding="utf-8",
    )
    footprint = {"tensor_numels": {tn: 128 * 128 for tn in t_names}}

    rcp_legacy = tmp_path / "legacy.yaml"
    assert _build_two_level_from_cached_prep(
        prep_root,
        footprint,
        3.0,
        head_bits=6,
        recipe_path=rcp_legacy,
        probe_bpw=2.5,
    )
    legacy_bits = yaml.safe_load(rcp_legacy.read_text(encoding="utf-8"))["overrides"]

    (hout_dir / "_fisher_sens.json").write_text(
        json.dumps(
            {
                t_names[0]: 1e6,
                t_names[1]: 1e-2,
                t_names[2]: 1e-2,
                t_names[3]: 1e-2,
            }
        ),
        encoding="utf-8",
    )
    rcp_fisher = tmp_path / "fisher.yaml"
    assert _build_two_level_from_cached_prep(
        prep_root,
        footprint,
        3.0,
        head_bits=6,
        recipe_path=rcp_fisher,
        probe_bpw=2.5,
    )
    fisher_bits = yaml.safe_load(rcp_fisher.read_text(encoding="utf-8"))["overrides"]

    # With true Fisher, q_proj must strictly outrank the other projections (unlike uniform legacy).
    assert fisher_bits[t_names[0]] > fisher_bits[t_names[1]]
    assert fisher_bits[t_names[0]] >= legacy_bits[t_names[0]]

    # MoE coupling in build_two_level_tensor_milp_recipe keeps expert roles and w1/w3 locked.
    moe_numels = {
        "model.layers.0.mlp.experts.0.w1": 128 * 128,
        "model.layers.0.mlp.experts.0.w3": 128 * 128,
        "model.layers.0.mlp.experts.0.w2": 128 * 128,
        "model.layers.0.mlp.experts.1.w1": 128 * 128,
        "model.layers.0.mlp.experts.1.w3": 128 * 128,
        "model.layers.0.mlp.experts.1.w2": 128 * 128,
    }
    moe_sens = {
        "model.layers.0.mlp.experts.0.w1": 100.0,
        "model.layers.0.mlp.experts.0.w3": 1.0,
        "model.layers.0.mlp.experts.0.w2": 50.0,
        "model.layers.0.mlp.experts.1.w1": 1.0,
        "model.layers.0.mlp.experts.1.w3": 1.0,
        "model.layers.0.mlp.experts.1.w2": 1.0,
    }
    moe_rcp = tmp_path / "moe.yaml"
    _, sol, _ = build_two_level_tensor_milp_recipe(
        {"model.layers.0.mlp.experts": 0.5},
        moe_numels,
        moe_sens,
        target_bpw=3.0,
        probe_bpw=2.5,
        head_bits=6,
        out_path=moe_rcp,
    )
    mb = sol.bits_by_group
    assert mb["model.layers.0.mlp.experts.0.w1"] == mb["model.layers.0.mlp.experts.0.w3"]
    assert mb["model.layers.0.mlp.experts.0.w1"] == mb["model.layers.0.mlp.experts.1.w1"]
    assert mb["model.layers.0.mlp.experts.0.w2"] == mb["model.layers.0.mlp.experts.1.w2"]
    assert sol.total_bits / sum(moe_numels.values()) <= 3.0 + 1e-6


def test_compile_recipe_sc_measure_eb_alpha_nope_and_members_expansion(tmp_path: Path) -> None:
    import yaml

    from pack_llama.allocate import _estimate_scalar_rfn_anchor, shrink_per_tensor_alpha
    from pack_llama.specs import ModelTopology

    # Empirical-Bayes shrinkage clamps and blends toward median.
    assert shrink_per_tensor_alpha(5.0, 2.0, shrinkage=0.5, lo=1.2, hi=2.6) == 2.6
    assert shrink_per_tensor_alpha(1.0, 2.0, shrinkage=0.5, lo=1.2, hi=2.6) == 1.5
    assert shrink_per_tensor_alpha(None, 1.8, shrinkage=0.5, lo=1.2, hi=2.6) == 1.8

    # Scalar RFN anchor reacts to heavy-tailed outlier weights.
    w_gauss = torch.randn((256, 256))
    w_spike = w_gauss.clone()
    w_spike[0, :] *= 25.0
    assert _estimate_scalar_rfn_anchor(w_spike) > _estimate_scalar_rfn_anchor(w_gauss)

    # Hybrid model with NoPE full-attention layer 3 and grouped qkv + experts members.
    topo = ModelTopology(
        arch="MuseGlimmerForConditionalGeneration",
        num_layers=4,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=2,
        nope_layers=(1, 3),
    )
    sc_json = tmp_path / "shaped_sens.json"
    sc_json.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "key": "model.layers.3.self_attn.qkv",
                        "members": [
                            "model.layers.3.self_attn.q_proj",
                            "model.layers.3.self_attn.k_proj",
                            "model.layers.3.self_attn.v_proj",
                        ],
                        "qbits_key": "bits",
                        "numel": 3 * 256 * 256,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 0.0005},
                            {"rfn_actual": 0.125, "kld": 0.0002},
                        ],
                    },
                    {
                        "key": "model.layers.1.self_attn.k_proj",
                        "qbits_key": "bits",
                        "numel": 256 * 128,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 0.0002},
                            {"rfn_actual": 0.125, "kld": 0.00005},
                        ],
                    },
                    {
                        "key": "model.layers.2.mlp.down_proj",
                        "qbits_key": "bits",
                        "numel": 5 * 256 * 128,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 0.05},
                            {"rfn_actual": 0.125, "kld": 0.0125},
                        ],
                    },
                    {
                        "key": "model.layers.0.mlp.experts",
                        "members": [
                            "model.layers.0.mlp.experts.0.w1",
                            "model.layers.0.mlp.experts.0.w3",
                            "model.layers.0.mlp.experts.0.w2",
                        ],
                        "qbits_key": "bits",
                        "numel": 3 * 512 * 512,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 0.02},
                            {"rfn_actual": 0.125, "kld": 0.005},
                        ],
                    },
                    {
                        "key": "lm_head",
                        "qbits_key": "head_bits",
                        "numel": 256 * 1024,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 1e-5},
                            {"rfn_actual": 0.125, "kld": 2.5e-6},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    yaml_text, bits_map = compile_recipe_from_sc_measure(
        sc_json, 4.0, topo, default_head_bits=6
    )
    parsed = yaml.safe_load(yaml_text)
    assert parsed["target_bpw"] == 4
    assert parsed["head_bits"] == 6
    ov = parsed["tensors"]
    # Grouped members expanded into individual overrides.
    assert "model.layers.3.self_attn.k_proj" in ov
    assert "model.layers.3.self_attn.v_proj" in ov
    assert "model.layers.0.mlp.experts.0.w1" in ov
    assert "model.layers.3.self_attn.qkv" not in ov
    # Fused NoPE qkv floors at target_bpw (4.0) instead of escalating large q/gate to 5.0.
    assert (
        ov["model.layers.3.self_attn.q_proj"]
        == ov["model.layers.3.self_attn.k_proj"]
        == ov["model.layers.3.self_attn.v_proj"]
        == 4
    )
    assert bits_map["model.layers.3.self_attn.q_proj"] == 4.0
    # Standalone NoPE k_proj retains its full >= target_bpw + 1.0 (5.0) floor.
    assert ov["model.layers.1.self_attn.k_proj"] >= 5
    assert "med_alpha=" in yaml_text


def test_sc_measure_cmd_batch_helpers_and_shaped_preflight(tmp_path: Path) -> None:
    from pack_llama.runner import (
        _build_sc_measure_cmd,
        parse_bits_spec,
        partition_gpu_pairs,
        plan_preflight,
        run_quant_batch,
        run_sc_batch,
    )
    from pack_llama.specs import GpuInfo, HostProfile, ModelTopology

    cmd = _build_sc_measure_cmd(
        tmp_path,
        tmp_path / "m",
        tmp_path / "t.safetensors",
        tmp_path / "out.json",
        "0,1",
        streaming=True,
        max_sys_gb=24,
    )
    d_idx = cmd.index("-d")
    assert cmd[d_idx + 1] == "0,1"
    assert "--load-mode" in cmd and "streaming" in cmd
    assert "-ms" in cmd and "24" in cmd

    assert parse_bits_spec("4.0") == [4.0]
    assert parse_bits_spec("2.5, 3.0,3.5,4.0") == [2.5, 3.0, 3.5, 4.0]
    assert partition_gpu_pairs("0,1") == ["0,1"]
    assert partition_gpu_pairs("0,1,2,3") == ["0,1", "2,3"]

    cfg_base = QuantJobConfig(
        in_dir=tmp_path / "model",
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        target_bpw=3.0,
        effort="max",
        devices="0,1,2,3",
        dry_run=True,
    )
    b_q = run_quant_batch(
        cfg_base,
        [2.5, 3.5],
        job_fn=lambda c: {"out": str(c.out_dir), "bpw": c.target_bpw, "dev": c.devices},
    )
    assert b_q["mode"] == "batch_quant"
    assert b_q["gpu_groups"] == ["0,1", "2,3"]
    assert b_q["jobs"][0]["dev"] == "0,1"
    assert b_q["jobs"][1]["dev"] == "2,3"
    assert b_q["jobs"][0]["out"].endswith("2.5bpw")

    b_sc = run_sc_batch(
        cfg_base,
        [3.0, 4.0],
        sc_fn=lambda c, **kw: {"out": str(c.out_dir), "bpw": c.target_bpw, "dev": c.devices},
    )
    assert b_sc["mode"] == "batch_sc"
    assert b_sc["jobs"][1]["out"].endswith("sc-4bpw")

    # Preflight shows probe-free shaped MILP when alloc_mode=auto/shaped and cache hit when file exists.
    host = HostProfile(
        gpus=(GpuInfo(index=0, name="RTX 4090", vram_gb=24.0, vram_free_gb=23.5, compute_cap="8.9"),),
        ram_gb=64.0,
        ram_available_gb=58.0,
        shm_free_gb=32.0,
        disk_free_gb=200.0,
        has_xet=True,
    )
    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=32,
        hidden_size=4096,
        intermediate_size=11008,
        vocab_size=32000,
        head_dim=128,
        num_q_heads=32,
        num_kv_heads=8,
    )
    fp = {"has_weights": True, "bf16_gb": 55.0, "est_exl3_gb": 16.0, "max_layer_bf16_gb": 1.8, "head_bf16_gb": 1.6, "embed_bf16_gb": 1.6}
    plan_shaped = plan_preflight(replace_cfg := QuantJobConfig(in_dir=tmp_path, work_dir=tmp_path / "w", out_dir=tmp_path / "o", target_bpw=4.0, effort="max", alloc_mode="auto"), topo, host, fp)
    assert "probe-free" in plan_shaped["recipe_action"]

    prep = tmp_path / "w" / "prep"
    prep.mkdir(parents=True)
    (prep / "shaped_sens.json").write_text("{}", encoding="utf-8")
    plan_cached = plan_preflight(replace_cfg, topo, host, fp)
    assert "cached" in plan_cached["recipe_action"] and "shaped_sens.json" in plan_cached["recipe_action"]

    plan_probe = plan_preflight(
        QuantJobConfig(in_dir=tmp_path, work_dir=tmp_path / "w2", out_dir=tmp_path / "o", target_bpw=4.0, effort="max", alloc_mode="probe"),
        topo,
        host,
        fp,
    )
    assert "probe_2.5bpw" in plan_probe["recipe_action"]


