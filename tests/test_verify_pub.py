"""Tests for pack-llama v2 verify.py, publish.py, and cli.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from pack_llama.allocate import TensorGroupSens
from pack_llama.cli import build_parser
from pack_llama.cli import main as cli_main
from pack_llama.publish import (
    DEFAULT_HF_ORG,
    CapabilityRow,
    FidelityVariant,
    build_deterministic_shard_plan,
    configure_xet_env,
    default_capability_benchmarks,
    default_repo_id,
    publish_checkpoint,
    render_model_card,
)
from pack_llama.specs import BenchRecord, DiagReport
from pack_llama.verify import (
    append_bench_ledger,
    detect_layer_spikes,
    evaluate_red_flags,
    kv_amplification_ratio,
    plan_exact_bpw_swap,
    score_logit_axis,
    should_accept_repair,
)


def _sample_report(bits: float = 3.5, **overrides) -> DiagReport:
    base = dict(
        bits=bits,
        chat_med_kl=0.004,
        chat_p95_kl=0.025,
        chat_p99_kl=0.080,
        cvar90_kl=0.030,
        flip_crit=0.012,
        kld_crit=0.015,
        delta_h_hi=-0.02,
        t_eff=0.99,
        wiki2_mean_kl=0.014,
        wiki2_med_kl=0.005,
        wiki2_ppl=6.10,
        needle_kld=0.010,
        needle_flip=0.01,
        needle_nll_delta=0.02,
        max_attn_drift=0.015,
        kv_q6_6_kl=0.006,
        kv_q4_6_kl=0.007,
        kv_q4_4_kl=0.012,
        rho_kv_6_6=1.05,
        rho_kv_4_4=1.10,
    )
    base.update(overrides)
    return DiagReport(**base)


def test_verify_scorers_kv_ratio_and_mad_spike_detector() -> None:
    torch.manual_seed(30)
    z_p = torch.randn((128, 64)) * 2.5
    z_q = z_p + 0.15 * torch.randn_like(z_p)
    scores = score_logit_axis(z_p, z_q)
    assert scores["kld_median"] > 0.0
    assert scores["kld_p99"] >= scores["kld_p95"] >= scores["kld_median"]
    assert scores["cvar90_kl"] >= scores["kld_median"]

    assert abs(kv_amplification_ratio(0.012, 0.006, 0.004) - 1.5) < 1e-9
    spikes = detect_layer_spikes([0.02, 0.04, 0.06, 0.08, 0.25, 0.27, 0.29])
    assert 4 in spikes


def test_self_heal_exact_bpw_swap_and_rollback_gate(tmp_path: Path) -> None:
    clean = _sample_report(3.5)
    assert evaluate_red_flags(clean, stock_wiki2_med=0.005) == []

    broken = _sample_report(3.5, rho_kv_6_6=1.60, needle_flip=0.18, layer_rfn_spikes=(46,))
    flags = evaluate_red_flags(broken)
    assert "kv_cache_fragility" in flags
    assert "long_context_needle" in flags
    assert any(f.startswith("layer_rfn_spikes") for f in flags)

    def _c(v: float) -> dict[float, float]:
        return {b: v * (1.96 ** (-2.0 * (b - 3.5))) for b in (2.5, 3.0, 3.5, 4.0, 5.0)}

    groups = [
        TensorGroupSens(
            name="L46.v_proj", numel=100, kl_by_bits=_c(0.05), allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0)
        ),
        TensorGroupSens(
            name="L18.mlp", numel=100, kl_by_bits=_c(0.002), allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0)
        ),
        TensorGroupSens(
            name="L20.mlp", numel=100, kl_by_bits=_c(0.003), allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0)
        ),
    ]
    cur = {"L46.v_proj": 3.5, "L18.mlp": 3.5, "L20.mlp": 3.5}
    swapped, bpw_delta = plan_exact_bpw_swap(["L46.v_proj"], groups, cur, delta_k=0.5)
    assert swapped["L46.v_proj"] == 4.0
    assert swapped["L18.mlp"] == 3.0
    assert abs(bpw_delta) < 1e-6

    repaired = _sample_report(3.5, rho_kv_6_6=1.08, needle_flip=0.02, kv_q6_6_kl=0.006)
    ok, _ = should_accept_repair(broken, repaired, "needle_flip", bpw_delta)
    assert ok is True

    regressed = _sample_report(3.5, needle_flip=0.02, wiki2_med_kl=0.0065)
    ok_bad, _ = should_accept_repair(broken, regressed, "needle_flip", bpw_delta)
    assert ok_bad is False

    ledger = tmp_path / "bench.jsonl"
    append_bench_ledger(
        ledger,
        BenchRecord("r1", "org/m", 3.5, 900.0, 300.0, 3.0, 0.04, 0.025, 0.625, True, 14000.0),
    )
    assert ledger.exists() and '"speedup": 3.0' in ledger.read_text(encoding="utf-8")


def test_publish_two_table_model_card_text_and_vlm(tmp_path: Path) -> None:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    configure_xet_env()
    assert "HF_HUB_DISABLE_XET" not in os.environ
    assert os.environ["HF_XET_HIGH_PERFORMANCE"] == "1"

    assert default_repo_id("Qwen4-35B-A3B", 3.2) == f"{DEFAULT_HF_ORG}/Qwen4-35B-A3B-EXL3-3.20bpw"
    assert default_repo_id("org/MyModel", 4.0, org="CustomOrg") == "CustomOrg/MyModel-EXL3-4.00bpw"

    sizes = {
        "model.embed_tokens.weight": 2_000_000,
        "model.layers.0.self_attn.q_proj.trellis": 4_000_000,
        "model.layers.1.self_attn.q_proj.trellis": 4_000_000,
        "lm_head.trellis": 1_500_000,
        "vision_tower.patch.weight": 1_000_000,
    }
    plan = build_deterministic_shard_plan(sizes, max_shard_bytes=5_000_000)
    assert plan["model.embed_tokens.weight"] != plan["model.layers.0.self_attn.q_proj.trellis"]
    assert plan["lm_head.trellis"] != plan["model.layers.1.self_attn.q_proj.trellis"]
    assert plan["vision_tower.patch.weight"] != plan["lm_head.trellis"]

    variants = [
        FidelityVariant(
            name="Official FP8",
            url="https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8",
            vram_gib=37.0,
            ppl=6.45,
            mean_kld=0.0118,
            median_kld=0.0042,
            p99_kld=0.0940,
            top1_pct=97.1,
            divergence64=0.0185,
            sw_gate="PASS",
            tempquant=(0.70, 0.95),
        ),
        FidelityVariant(
            name="BF16",
            url="https://huggingface.co/Qwen/Qwen4-35B-A3B",
            vram_gib=70.0,
            ppl=6.42,
            top1_pct=100.0,
            is_bf16=True,
        ),
        FidelityVariant(
            name="pack-llama 3.20 bpw",
            vram_gib=13.8,
            ppl=6.44,
            mean_kld=0.0094,
            median_kld=0.0031,
            p99_kld=0.0710,
            top1_pct=97.6,
            divergence64=0.0142,
            sw_gate="PASS",
            tempquant=(0.60, 0.95),
            is_active=True,
        ),
    ]
    cap_cols = [
        ("BF16", "https://huggingface.co/Qwen/Qwen4-35B-A3B", False),
        ("pack-llama 3.20 bpw", None, True),
        ("Official FP8", "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8", False),
    ]
    cap_rows = [
        CapabilityRow("MMLU-Pro", ("79.4%", "79.0%", "78.7%"), (79.4, 79.0, 78.7)),
    ]

    # Text-only card: MMMU-Pro MUST be omitted; missing benchmarks show Pending; crayon omitted by default.
    text_card = render_model_card(
        title="Qwen4-35B-A3B EXL3 3.20bpw",
        repo_id="PackLlama/Qwen4-35B-A3B-EXL3-3.20bpw",
        base_model="Qwen/Qwen4-35B-A3B",
        license_id="apache-2.0",
        bpw=3.20,
        vram_gib=13.8,
        variants=variants,
        capability_cols=cap_cols,
        capability_rows=cap_rows,
        is_vlm=False,
    )
    assert "\u2014" not in text_card
    assert "blockquant" not in text_card.lower()
    assert "- **" not in text_card
    assert "Table 1: Quantization Fidelity" in text_card
    assert "Table 2: General Capabilities" in text_card
    assert "Divergence-64 @32" in text_card
    assert "2s SW Gate" in text_card
    assert "T=0.60, top_p=0.95" in text_card
    assert "GPQA-Diamond" in text_card
    assert "LiveCodeBench v6" in text_card
    assert "MMLU-Pro" in text_card
    assert "IFEval (strict)" in text_card
    assert "MMMU-Pro" not in text_card
    assert "| GPQA-Diamond | - | Pending | Pending |" in text_card
    assert "| MMLU-Pro | 79.4% | **79.0%** | 78.7% |" in text_card
    assert "pack_llama_v2" in text_card
    assert "![Quantization fidelity chart]" not in text_card
    assert text_card.index("pack-llama 3.20 bpw") < text_card.index("Official FP8")

    # VLM card with explicit crayon_asset_path includes MMMU-Pro and crayon image.
    vlm_card = render_model_card(
        title="Qwen4-35B-A3B EXL3 3.20bpw",
        repo_id="PackLlama/Qwen4-35B-A3B-EXL3-3.20bpw",
        base_model="Qwen/Qwen4-35B-A3B",
        license_id="apache-2.0",
        bpw=3.20,
        vram_gib=13.8,
        variants=variants,
        capability_cols=cap_cols,
        capability_rows=cap_rows,
        is_vlm=True,
        crayon_asset_path="assets/qbench.png",
    )
    assert "MMMU-Pro" in vlm_card
    assert "![Quantization fidelity chart](assets/qbench.png)" in vlm_card
    assert default_capability_benchmarks(is_vlm=True)[-1] == "MMMU-Pro"
    assert "MMMU-Pro" not in default_capability_benchmarks(is_vlm=False)

    # Mocked publish_checkpoint supports default PackLlama org and custom orgs.
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "README.md").write_text(text_card, encoding="utf-8")
    calls: dict[str, object] = {}

    class _FakeApi:
        def create_repo(self, **kw):
            calls["create_repo"] = kw

        def create_commit(self, **kw):
            calls["create_commit"] = kw
            return SimpleNamespace(commit_url="https://example.invalid")

    res = publish_checkpoint(
        ckpt_dir,
        model_name="Qwen4-35B-A3B",
        bpw=3.20,
        api=_FakeApi(),
    )
    assert res["repo_id"] == "PackLlama/Qwen4-35B-A3B-EXL3-3.20bpw"
    assert res["files_uploaded"] == 1


def test_pack_llama_cli_subcommands(tmp_path: Path) -> None:
    assert cli_main(["doctor"]) == 0

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "num_hidden_layers": 2,
                "hidden_size": 256,
                "intermediate_size": 512,
                "vocab_size": 1024,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["inspect", "--model", str(cfg_path)]) == 0
    assert cli_main(["polish", "--out-dir", str(tmp_path), "--bits", "4.0"]) == 0

    parser = build_parser()
    q_default = parser.parse_args(
        ["quant", "--model", "m", "--work-dir", "w", "--out-dir", "o", "--bits", "3.0"]
    )
    assert q_default.stock_cal is False
    q_stock = parser.parse_args(
        ["quant", "--model", "m", "--work-dir", "w", "--out-dir", "o", "--bits", "3.0", "--stock-cal"]
    )
    assert q_stock.stock_cal is True
    p_args = parser.parse_args(["publish", "--out-dir", "o", "--model-name", "M", "--bits", "3.0"])
    assert p_args.org == "PackLlama"
