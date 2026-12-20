"""Tests for FR8 live stock exllamav3 runner bridge, reversible hooks, and recipe compiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from honkquant.contract import inspect_model_topology
from honkquant.runner import (
    ConvertConfig,
    build_convert_argv,
    build_surgical_launch_recipe,
    compile_recipe_from_sc_measure,
    install_honkquant_hooks,
    run_honkquant_convert,
)


def test_reversible_honkquant_hooks_apply_all_four_nukes_and_restore() -> None:
    torch.manual_seed(40)

    def _orig_sens(out_scales: torch.Tensor, out_sens: torch.Tensor) -> torch.Tensor:
        return out_scales * torch.sqrt(out_sens)

    def _orig_reg(weight, su, sv, quant_args, verbose, H_diag, pb, skip_g_scale=False, q_fallback=False):
        return True, weight / su.unsqueeze(1), 1.0, su, sv

    def _orig_prep_hout(H_out, sv, quant_args, verbose, device):
        return H_out.clone(), quant_args["sigma_reg_out"]

    def _orig_refit(weight, weight_q, H, su, sv, *args, **kwargs):
        return weight_q, su, sv, 0.1, 0.05

    def _orig_ldlq_2hess(weight, L_in, L_out, quant_args, pb=None):
        raise AssertionError("should be replaced by FastKron cubic ldlq_2hess")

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
        ldlq_2hess=_orig_ldlq_2hess,
        quantize_tiles_multigpu=lambda tiles, qa: (torch.round(tiles * 4.0) / 4.0, torch.zeros((tiles.shape[0], 256), dtype=torch.short)),
        tensor_core_perm=lambda dev: torch.arange(256, device=dev),
        tensor_core_perm_i=lambda dev: torch.arange(256, device=dev),
        NO_SWAP=True,
    )
    fake_lin = SimpleNamespace(Linear=_FakeLinear)
    fake_aff = SimpleNamespace(quantize_gate_up=_orig_quantize_gate_up, EXPERT_BATCH=4)

    with install_honkquant_hooks(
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

        # 4. prepare_H_out enforces sigma_reg_out >= 0.05, FastKron runs 2-hess, and two-sided refit + FP16 balance fire.
        ho = torch.eye(32, dtype=torch.float32)
        _, reg_used = fake_q.prepare_H_out(ho, torch.ones((32,)), {"sigma_reg_out": 0.01}, False, "cpu")
        assert reg_used >= 0.05
        wq_fk, enc_fk = fake_q.ldlq_2hess(
            torch.randn((32, 32)),
            torch.zeros((32, 32)),
            torch.zeros((32, 32)),
            {},
        )
        assert wq_fk.shape == (32, 32) and enc_fk.shape == (2, 2, 256)
        wq_ref, su_ref, sv_ref, _, _ = fake_q.refit_scales(
            w, w * 0.9, torch.eye(256), torch.full((256,), 0.02), torch.full((32,), 1.5)
        )
        assert abs(float(su_ref.pow(2).mean().sqrt()) - float(sv_ref.pow(2).mean().sqrt())) < 1e-4
        assert wq_ref.shape == w.shape

        # 5. Ungated NemoChonk MoE affinity hook processes ungated w1 experts with EB Kish-neff Hessians.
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
            "fastkron_2hess_calls": 1,
            "ungated_moe_affinity_experts": 2,
        }

    # Verify pre-block_ldl hot_first ordering permutes H before block_ldl and unpermutes weight_q + encoded.
    from honkquant.runner import quantize_with_pre_ldl_order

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
    assert fake_q.ldlq_2hess is _orig_ldlq_2hess
    assert fake_aff.quantize_gate_up is _orig_quantize_gate_up
    assert fake_lin.Linear.capture_H is _FakeLinear.capture_H


def test_surgical_recipes_sc_milp_recipe_and_mocked_convert_pipeline(tmp_path: Path) -> None:
    # 1. NemoChonk surgical recipe uses exact stock nemochonk.py keys (latent K=8, tied GDP3 K=6, L10/12/13/14 w2=3).
    nemo_topo = inspect_model_topology(
        {
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "vocab_size": 262144,
            "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128},
            "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_shared_experts": 1},
            "ffn_type": "squared_relu",
            "mtp": {"n_layers": 1, "depth": 3},
            "vision_encoder": {"num_hidden_layers": 30},
        }
    )
    nemo_yaml = build_surgical_launch_recipe(nemo_topo, 2.40)
    assert "head_bits: 6" in nemo_yaml
    assert '"*.ffn.routed_expert_down_proj": 8' in nemo_yaml
    assert '"*.ffn.routed_expert_up_proj": 8' in nemo_yaml
    assert '"*.ffn.experts.*.w1": 2' in nemo_yaml
    assert '"*.ffn.experts.*.w2": 2.5' in nemo_yaml
    assert '"*.layers.10.ffn.experts.*.w2": 3' in nemo_yaml

    # 2. SC-measure JSON -> HiGHS MILP recipe pins index_qk_proj=8 and couples gate/up.
    sc_path = tmp_path / "sc.json"
    sc_path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "key": "model.layers.0.self_attn.index_qk_proj",
                        "numel": 128 * 128,
                        "qbits_key": "bits",
                        "levels": [{"rfn_actual": 0.29, "kld": 0.001}, {"rfn_actual": 0.145, "kld": 0.00025}],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.gate_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [{"rfn_actual": 0.29, "kld": 0.02}, {"rfn_actual": 0.145, "kld": 0.005}],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.up_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [{"rfn_actual": 0.29, "kld": 0.05}, {"rfn_actual": 0.145, "kld": 0.0125}],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.down_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [{"rfn_actual": 0.29, "kld": 0.25}, {"rfn_actual": 0.145, "kld": 0.0625}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    qwen4_topo = inspect_model_topology(
        {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "vocab_size": 248320,
                "indexer_n_heads": 4,
                "layer_types": ["linear_attention", "full_attention"],
                "mtp_num_hidden_layers": 1,
            },
            "vision_config": {"num_hidden_layers": 24},
        }
    )
    yaml_sc, bits_map = compile_recipe_from_sc_measure(sc_path, 2.80, qwen4_topo)
    assert bits_map["model.layers.0.self_attn.index_qk_proj"] == 8.0
    assert bits_map["model.layers.0.mlp.experts.gate_proj"] == bits_map["model.layers.0.mlp.experts.up_proj"]
    assert bits_map["model.layers.0.mlp.experts.down_proj"] > bits_map["model.layers.0.mlp.experts.gate_proj"]
    assert '"model.layers.0.self_attn.index_qk_proj": 8' in yaml_sc

    # 3. End-to-end mocked run_honkquant_convert enforces cal_cols >= 4096, mul1, provenance, and contract.
    in_dir = tmp_path / "base"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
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
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"

    cfg = ConvertConfig(in_dir=in_dir, work_dir=work_dir, out_dir=out_dir, target_bpw=2.80, devices="0,1,2,3")
    argv = build_convert_argv(cfg, qwen4_topo)
    assert "-cc" in argv and argv[argv.index("-cc") + 1] == "4096"
    assert "-cb" in argv and argv[argv.index("-cb") + 1] == "mul1"
    assert "-mae" in argv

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
    mock_parser.add_argument("-rcp", "--recipe")
    mock_parser.add_argument("-vb", "--vision_bits", type=int)
    mock_parser.add_argument("-mb", "--mtp_bits", type=float)
    mock_parser.add_argument("-mae", "--moe_affinity_eps", type=float)
    mock_parser.add_argument("-mar", "--moe_affinity_rows", type=int)
    mock_parser.add_argument("--out_scales")

    def _mock_main(in_args, job_state):
        save_file(
            {
                "model.layers.0.self_attn.index_qk_proj.trellis": torch.zeros((8, 8, 128), dtype=torch.int16),
                "model.layers.0.self_attn.index_qk_proj.suh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.index_qk_proj.svh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.index_qk_proj.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(Path(in_args.out_dir) / "model.safetensors"),
        )

    mock_conv = SimpleNamespace(
        parser=mock_parser,
        prepare=lambda a: (a, {}, True, ""),
        main=_mock_main,
    )
    summary = run_honkquant_convert(
        cfg,
        convert_mod=mock_conv,
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
    )
    assert summary["topology"] == "Qwen4MoeForConditionalGeneration"
    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["honkquant_method"] == "honkquant_v1"


def test_shared_moe_yaqa_exporter_ear_and_loop_detector(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    from honkquant.polish import detect_reasoning_loop
    from honkquant.runner import export_shared_moe_yaqa_hessians, pack_upper_triangle
    from honkquant.verify import score_logit_axis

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

    z = torch.randn((32, 64))
    same = score_logit_axis(z, z)
    assert abs(same["ear"] - 1.0) < 1e-6 and abs(same["top1_agree"] - 1.0) < 1e-6
    noisy = score_logit_axis(z, z + 0.5 * torch.randn_like(z))
    assert 0.0 < noisy["ear"] < 0.99

    assert detect_reasoning_loop([1, 2, 3, 4, 5, 6, 7, 8] * 3, ngram=8, min_repeats=3) is True
    assert detect_reasoning_loop(list(range(40)), ngram=8, min_repeats=3) is False

