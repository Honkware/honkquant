"""Reference-oracle tests for FR7 verify.py, publish.py, and cli.py."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from honkquant.allocate import TensorGroupSens
from honkquant.cli import main as cli_main
from honkquant.publish import (
    build_deterministic_shard_plan,
    build_quality_panel_svg,
    configure_xet_env,
    render_model_card,
)
from honkquant.specs import BenchRecord, DiagReport
from honkquant.verify import (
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


def test_hq_diag60_scorers_kv_ratio_and_mad_spike_detector() -> None:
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


def test_self_heal_triggers_exact_bpw_swap_and_rollback_gate(tmp_path: Path) -> None:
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
        TensorGroupSens(name="L46.v_proj", numel=100, kl_by_bits=_c(0.05), allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0)),
        TensorGroupSens(name="L18.mlp", numel=100, kl_by_bits=_c(0.002), allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0)),
        TensorGroupSens(name="L20.mlp", numel=100, kl_by_bits=_c(0.003), allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0)),
    ]
    cur = {"L46.v_proj": 3.5, "L18.mlp": 3.5, "L20.mlp": 3.5}
    swapped, bpw_delta = plan_exact_bpw_swap(["L46.v_proj"], groups, cur, delta_k=0.5)
    assert swapped["L46.v_proj"] == 4.0
    assert swapped["L18.mlp"] == 3.0
    assert abs(bpw_delta) < 1e-6

    repaired = _sample_report(3.5, rho_kv_6_6=1.08, needle_flip=0.02, kv_q6_6_kl=0.006)
    ok, _ = should_accept_repair(broken, repaired, "needle_flip", bpw_delta)
    assert ok is True

    # Rollback when wiki2 regresses >3% even if needle improved.
    regressed = _sample_report(3.5, needle_flip=0.02, wiki2_med_kl=0.0065)
    ok_bad, _ = should_accept_repair(broken, regressed, "needle_flip", bpw_delta)
    assert ok_bad is False

    ledger = tmp_path / "bench.jsonl"
    append_bench_ledger(
        ledger,
        BenchRecord("r1", "org/m", 3.5, 900.0, 300.0, 3.0, 0.04, 0.025, 0.625, True, 14000.0),
    )
    assert ledger.exists() and '"speedup": 3.0' in ledger.read_text(encoding="utf-8")


def test_deterministic_shards_xet_env_svg_card_and_cli() -> None:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    configure_xet_env()
    assert "HF_HUB_DISABLE_XET" not in os.environ
    assert os.environ["HF_XET_HIGH_PERFORMANCE"] == "1"

    sizes = {
        "model.embed_tokens.weight": 2_000_000,
        "model.layers.0.self_attn.q_proj.trellis": 4_000_000,
        "model.layers.1.self_attn.q_proj.trellis": 4_000_000,
        "lm_head.trellis": 1_500_000,
        "vision_tower.patch.weight": 1_000_000,
    }
    plan = build_deterministic_shard_plan(sizes, max_shard_bytes=5_000_000)
    # Dedicated shards isolate embed, lm_head, and vision away from decoder layers.
    assert plan["model.embed_tokens.weight"] != plan["model.layers.0.self_attn.q_proj.trellis"]
    assert plan["lm_head.trellis"] != plan["model.layers.1.self_attn.q_proj.trellis"]
    assert plan["vision_tower.patch.weight"] != plan["lm_head.trellis"]

    ladder = [_sample_report(2.0, chat_med_kl=0.03), _sample_report(3.5), _sample_report(5.0, chat_med_kl=0.001)]
    svg = build_quality_panel_svg(ladder, active_bits=3.5, stock_ref=_sample_report(3.5, wiki2_med_kl=0.007))
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")

    card = render_model_card(
        "meta-models/Muse-Glimmer-1.5-30B",
        "Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-3.5bpw",
        ladder[1],
        ladder,
    )
    assert "honkquant_v1" in card
    assert "quality_panel.svg" in card
    assert "\u2014" not in card

    assert cli_main(["doctor"]) == 0


def test_honkware_model_card_and_pareto_svg():
    from honkquant.publish import (
        BenchmarkVariant,
        CapabilityRow,
        ParetoPoint,
        build_pareto_kl_svg,
        render_honkware_model_card,
    )

    variants = [
        BenchmarkVariant(
            name="Official FP8",
            url="https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8",
            vram_gib=37.0,
            mean_kl=0.0118,
            p99_kl=0.0940,
            ppl=6.45,
            top1_pct=97.1,
        ),
        BenchmarkVariant(
            name="BF16",
            url="https://huggingface.co/Qwen/Qwen4-35B-A3B",
            vram_gib=70.0,
            mean_kl=None,
            p99_kl=None,
            ppl=6.42,
            top1_pct=100.0,
            is_bf16=True,
        ),
        BenchmarkVariant(
            name="HonkQuant 3.20",
            vram_gib=13.8,
            mean_kl=0.0094,
            p99_kl=0.0710,
            ppl=6.44,
            top1_pct=97.6,
            is_active=True,
        ),
    ]
    cap_cols = [
        ("BF16", "https://huggingface.co/Qwen/Qwen4-35B-A3B", False),
        ("HonkQuant 3.20", None, True),
        ("Official FP8", "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8", False),
    ]
    cap_rows = [
        CapabilityRow("MMLU-Pro", ("79.4%", "79.0%", "78.7%"), (79.4, 79.0, 78.7)),
        CapabilityRow("16K Context ΔKL", ("-", "0.007", "0.008"), (None, 0.007, 0.008), lower_is_better=True),
    ]
    card = render_honkware_model_card(
        title="Qwen4-35B-A3B",
        repo_id="Honkware/Qwen4-35B-A3B-exl3-HQ-3.20bpw",
        base_model="Qwen/Qwen4-35B-A3B",
        license_id="apache-2.0",
        bpw=3.20,
        vram_gib=13.8,
        extras="Vision + MTP-1",
        variants=variants,
        capability_cols=cap_cols,
        capability_rows=cap_rows,
        recipe_meta=[("Format", "EXL3 (mul1)")],
        alloc_rows=[("Attention", 160, 4.5, "4.0-5.0")],
        languages=["en", "zh"],
        tags=["exl3", "exllamav3", "honkquant", "qwen4"],
    )
    assert "\u2014" not in card
    assert "blockquant" not in card.lower()
    assert "[BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) *(ref)* | 70.0&nbsp;GiB | - | - |" in card
    assert "[Official FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)" in card
    assert card.index("HonkQuant 3.20") < card.index("Official FP8")
    assert "| MMLU-Pro | 79.4% | **79.0%** | 78.7% |" in card
    assert "| 16K Context ΔKL | - | **0.007** | 0.008 |" in card
    assert "kl.svg" not in card

    svg = build_pareto_kl_svg(
        "Qwen4-35B-A3B",
        3.20,
        [ParetoPoint(10.6, 0.074, 6.94), ParetoPoint(17.5, 0.0156, 6.49)],
        ParetoPoint(13.8, 0.0094, 6.44, "HQ 3.20"),
        bf16_ppl=6.42,
        fp8_kl=0.0118,
    )
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "#14120e" in svg and "#c63010" in svg

