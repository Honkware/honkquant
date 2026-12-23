"""Focused CPU unit tests for MoE reliability gaps: cal_rows clamping, fast inspect, native hout_diag, and streamed shaped_sens."""

from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import pack_llama.allocate as alloc_mod
from pack_llama.allocate import (
    _compute_exact_logit_fisher_diag,
    build_adjoint_milp_recipe_streamed,
    measure_hout_diag_exl3_native,
    measure_shaped_noise_sensitivities,
)
from pack_llama.contract import inspect_model_topology
from pack_llama.geometry import inspect_checkpoint
from pack_llama.runner import (
    QuantJobConfig,
    _measure_hout_diag_with_fallback,
    _resolve_effective_cal_rows,
    build_convert_argv,
    inspect_model,
)

# ---------------------------------------------------------------------------
# Gap 1: Auto-clamp standard_cal_data cal_rows x cal_cols
# ---------------------------------------------------------------------------


def test_cal_rows_auto_clamp_for_4096_vs_2048_and_explicit_cal_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Bundled standard_cal_data with cal_cols=4096 clamps 250 -> 128 (524,288 token budget).
    assert _resolve_effective_cal_rows(250, 4096, None) == 128
    err = capsys.readouterr().err
    assert "clamping standard_cal_data cal_rows 250 -> 128" in err

    # 2. Bundled standard_cal_data with cal_cols=2048 keeps 250 unchanged (512,000 <= 524,288) and does not log.
    assert _resolve_effective_cal_rows(250, 2048, None) == 250
    assert capsys.readouterr().err == ""

    # 3. Explicit --cal-data is NEVER clamped even for 250 x 4096.
    custom_cal = tmp_path / "custom_cal.safetensors"
    assert _resolve_effective_cal_rows(250, 4096, custom_cal) == 250
    assert capsys.readouterr().err == ""

    # 4. End-to-end build_convert_argv on a hybrid 4096-min-seqlen model (NemoChonk-like).
    hybrid_cfg = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "text_config": {
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "intermediate_size": 512,
            "vocab_size": 262144,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "hybrid_layer_pattern": "M-M*EM-M",
            "ffn_type": "squared_relu",
            "moe_num_experts": 16,
            "moe_num_experts_per_tok": 2,
        },
    }
    topo_hybrid = inspect_model_topology(hybrid_cfg)

    argv_bundled = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path / "in",
            work_dir=tmp_path / "work",
            out_dir=tmp_path / "out",
            target_bpw=2.5,
            cal_rows=250,
            cal_cols=2048,
            cal_data=None,
        ),
        topo_hybrid,
    )
    assert argv_bundled[argv_bundled.index("-cc") + 1] == "4096"
    assert argv_bundled[argv_bundled.index("-cr") + 1] == "128"

    argv_explicit = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path / "in",
            work_dir=tmp_path / "work",
            out_dir=tmp_path / "out",
            target_bpw=2.5,
            cal_rows=250,
            cal_cols=2048,
            cal_data=custom_cal,
        ),
        topo_hybrid,
    )
    assert argv_explicit[argv_explicit.index("-cc") + 1] == "4096"
    assert argv_explicit[argv_explicit.index("-cr") + 1] == "250"

    # Dense non-hybrid model stays at 250 x 2048.
    dense_topo = inspect_model_topology(
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 256,
            "intermediate_size": 512,
            "vocab_size": 32000,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
        }
    )
    argv_dense = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path / "in",
            work_dir=tmp_path / "work",
            out_dir=tmp_path / "out",
            target_bpw=4.0,
            cal_rows=250,
            cal_cols=2048,
            cal_data=None,
        ),
        dense_topo,
    )
    assert argv_dense[argv_dense.index("-cc") + 1] == "2048"
    assert argv_dense[argv_dense.index("-cr") + 1] == "250"


# ---------------------------------------------------------------------------
# Gap 2: Fast header-first inspect_checkpoint + stratified MoE sampling
# ---------------------------------------------------------------------------


def test_inspect_checkpoint_fast_stratified_3000_key_moe(tmp_path: Path) -> None:
    cfg = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "text_config": {
            "num_hidden_layers": 10,
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "hybrid_layer_pattern": "M*EM*EM*EM*EM*E",
            "ffn_type": "squared_relu",
            "moe_num_experts": 100,
            "moe_num_experts_per_tok": 4,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {}
    # Backbone tensors (10 layers x 4 = 40 + 2 top-level = 42 tensors)
    tensors["model.language_model.embed_tokens.weight"] = torch.randn((32, 16), dtype=torch.float16)
    tensors["lm_head.weight"] = torch.randn((32, 16), dtype=torch.float16)
    for lyr in range(10):
        pfx = f"model.language_model.layers.{lyr}"
        tensors[f"{pfx}.mixer.q_proj.weight"] = torch.randn((16, 16), dtype=torch.float16)
        tensors[f"{pfx}.mixer.o_proj.weight"] = torch.randn((16, 16), dtype=torch.float16)
        tensors[f"{pfx}.ffn.shared_w1.weight"] = torch.randn((16, 16), dtype=torch.float16)
        tensors[f"{pfx}.attention_norm.weight"] = torch.ones((16,), dtype=torch.float16)
        # Add 1 qscale_weight metadata key per layer (10 total)
        tensors[f"{pfx}.mixer.q_proj.qscale_weight"] = torch.ones((1,), dtype=torch.float32)

    # Routed experts: 10 layers x 100 experts x 3 keys (w1 bf16, w2 bf16, w1.weight_scale uint8) = 3,000 keys
    # Total keys = 42 + 10 + 3000 = 3,052 keys (> 2,000 threshold).
    w_small = torch.randn((8, 8), dtype=torch.bfloat16)
    u8_scale = torch.ones((8, 1), dtype=torch.uint8)
    for lyr in range(10):
        for eid in range(100):
            epfx = f"model.language_model.layers.{lyr}.ffn.experts.{eid}"
            tensors[f"{epfx}.w1.weight"] = w_small.clone()
            tensors[f"{epfx}.w2.weight"] = w_small.clone()
            tensors[f"{epfx}.w1.weight_scale"] = u8_scale.clone()

    save_file(tensors, str(tmp_path / "model.safetensors"))

    t0 = time.perf_counter()
    summary: dict[str, int] = {}
    _topo, geoms = inspect_checkpoint(tmp_path, summary_out=summary)
    dt = time.perf_counter() - t0

    assert dt < 1.0, f"inspect_checkpoint took too long on 3k-key MoE: {dt:.3f}s"
    assert summary["total_tensors"] == 3052
    # 10 qscale_weight + 1000 uint8 weight_scale = 1010 metadata tensors skipped
    assert summary["skipped_metadata_tensors"] == 1010
    # 10 layers x 4 experts x 2 projs = 80 sampled expert tensors (<= 256 cap)
    assert summary["sampled_expert_tensors"] == 80
    assert len(geoms) == 42 + 80

    names = {g.name for g in geoms}
    assert "lm_head.weight" in names
    assert "model.language_model.layers.0.mixer.q_proj.weight" in names
    assert not any(n.endswith(".weight_scale") or n.endswith(".qscale_weight") for n in names)

    # Verify deterministic across repeated calls
    _, geoms2 = inspect_checkpoint(tmp_path)
    assert [g.name for g in geoms2] == [g.name for g in geoms]

    # Verify inspect_model exposes summary counts cleanly
    prof = inspect_model(tmp_path)
    assert prof["total_tensors"] == 3052
    assert prof["sampled_expert_tensors"] == 80
    assert prof["skipped_metadata_tensors"] == 1010
    assert prof["layers_scanned"] == 42 + 80


# ---------------------------------------------------------------------------
# Lightweight Mock exllamav3 Model for CPU Unit Tests (Gap 3 & Shaped Sens)
# ---------------------------------------------------------------------------


class _MockSTC:
    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


class _MockLinearInner:
    def __init__(self, weight_in_out: torch.Tensor, *, packed: bool = False) -> None:
        self._packed = packed
        if packed:
            self._w = weight_in_out.clone()
        else:
            self.weight = weight_in_out.clone()

    def get_weight_tensor(self) -> torch.Tensor:
        return self._w.clone() if self._packed else self.weight


class _MockLinear:
    def __init__(
        self,
        key: str,
        in_features: int,
        out_features: int,
        weight_in_out: torch.Tensor,
        *,
        qmap: str | None = "block",
        qbits_key: str = "bits",
        packed: bool = False,
    ) -> None:
        self.key = key
        self.in_features = in_features
        self.out_features = out_features
        self.qmap = qmap
        self.qbits_key = qbits_key
        self.pre_scale = 1.0
        self.post_scale = 1.0
        self.softcap = 0.0
        self.inner = _MockLinearInner(weight_in_out, packed=packed)
        self.modules: list[Any] = []
        self._loaded = False

    def load(self, device: Any) -> None:
        self._loaded = True
        if not self.inner._packed:
            self.inner.weight = self.inner.weight.to(device)
        else:
            self.inner._w = self.inner._w.to(device)

    def unload(self) -> None:
        self._loaded = False

    def prepare_for_device(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        return x

    def forward(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        w = self.inner.get_weight_tensor().to(device=x.device, dtype=x.dtype)
        return x @ w


class _MockRMSNorm:
    def __init__(self, key: str, dim: int, weight: torch.Tensor, eps: float = 1e-6) -> None:
        self.key = key
        self.weight = weight.clone()
        self.rms_norm_eps = eps
        self.constant_bias = 0.0
        self.modules: list[Any] = []
        self._loaded = False

    def load(self, device: Any) -> None:
        self._loaded = True
        self.weight = self.weight.to(device)

    def unload(self) -> None:
        self._loaded = False

    def prepare_for_device(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        return x

    def forward(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        return (xf * rms * self.weight.float()).to(x.dtype)


class _MockEmbedding:
    def __init__(self, key: str, vocab_size: int, hidden_size: int, weight: torch.Tensor) -> None:
        self.key = key
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.weight = weight.clone()
        self.modules: list[Any] = []

    def load(self, device: Any) -> None:
        self.weight = self.weight.to(device)

    def unload(self) -> None:
        return None

    def prepare_for_device(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        return x

    def forward(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        return F.embedding(x, self.weight)


class _MockAttention:
    def __init__(
        self,
        key: str,
        hidden: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        gen: torch.Generator,
    ) -> None:
        self.key = key
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        q_dim = num_q_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        self.q_proj = _MockLinear(f"{key}.q_proj", hidden, q_dim, torch.randn((hidden, q_dim), generator=gen) * 0.1, qmap="block.attn")
        self.k_proj = _MockLinear(f"{key}.k_proj", hidden, kv_dim, torch.randn((hidden, kv_dim), generator=gen) * 0.1, qmap="block.attn")
        self.v_proj = _MockLinear(f"{key}.v_proj", hidden, kv_dim, torch.randn((hidden, kv_dim), generator=gen) * 0.1, qmap="block.attn")
        self.o_proj = _MockLinear(f"{key}.o_proj", q_dim, hidden, torch.randn((q_dim, hidden), generator=gen) * 0.1, qmap="block.attn.o")
        self.modules = [self.q_proj, self.k_proj, self.v_proj, self.o_proj]

    def forward(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj.forward(x, params).view(b, t, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj.forward(x, params).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj.forward(x, params).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.num_q_heads // self.num_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = (q @ k.transpose(-1, -2)) / (self.head_dim**0.5)
        attn_w = F.softmax(scores, dim=-1)
        out = (attn_w @ v).transpose(1, 2).reshape(b, t, self.num_q_heads * self.head_dim)
        return self.o_proj.forward(out, params)


class _MockDenseMLP:
    def __init__(self, key: str, hidden: int, interm: int, gen: torch.Generator) -> None:
        self.key = key
        self.activation_fn = "clamped_relu2"
        self.act_limit = 16.0
        self.ups = [_MockLinear(f"{key}.shared_w1", hidden, interm, torch.randn((hidden, interm), generator=gen) * 0.1, qmap="block.mlp")]
        self.downs = [_MockLinear(f"{key}.shared_w2", interm, hidden, torch.randn((interm, hidden), generator=gen) * 0.1, qmap="block.mlp.down")]
        self.gates: list[Any] = []
        self.modules = self.ups + self.downs

    def forward(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        u = self.ups[0].forward(x, params)
        a = 16.0 * torch.tanh(F.relu(u).square() / 16.0)
        return self.downs[0].forward(a, params)


class _MockMoEMLP:
    """NemoChonk-style latent ungated MoE with packed (MXFP4-like) experts, shared expert, and a guaranteed cold expert."""

    def __init__(
        self,
        key: str,
        hidden: int,
        latent: int,
        interm: int,
        num_experts: int,
        gen: torch.Generator,
    ) -> None:
        self.key = key
        self.num_experts = num_experts
        self.num_experts_per_tok = 1
        self.activation_fn = "clamped_relu2"
        self.act_limit = 16.0
        # Router weights force expert 0..num_experts-2 to get tokens, while expert (num_experts-1) is strictly cold.
        w_gate = torch.randn((hidden, num_experts), generator=gen) * 0.1
        w_gate[:, -1] = -100.0
        self.gate = _MockLinear(f"{key}.gate", hidden, num_experts, w_gate, qmap=None)
        self.latent_in = _MockLinear(f"{key}.routed_expert_down_proj", hidden, latent, torch.randn((hidden, latent), generator=gen) * 0.1, qmap="block.moe")
        self.latent_out = _MockLinear(f"{key}.routed_expert_up_proj", latent, hidden, torch.randn((latent, hidden), generator=gen) * 0.1, qmap="block.moe.out")
        self.routed_latent_norm = _MockRMSNorm(f"{key}.routed_expert_norm", latent, torch.ones((latent,)))
        self.shared_experts = _MockDenseMLP(key, hidden, interm, gen)
        self.gates: list[Any] = []
        self.ups = [
            _MockLinear(
                f"{key}.experts.{e}.w1",
                latent,
                interm,
                torch.randn((latent, interm), generator=gen) * 0.1,
                qmap="block.moe.exp",
                packed=True,
            )
            for e in range(num_experts)
        ]
        self.downs = [
            _MockLinear(
                f"{key}.experts.{e}.w2",
                interm,
                latent,
                torch.randn((interm, latent), generator=gen) * 0.1,
                qmap="block.moe.exp.down",
                packed=True,
            )
            for e in range(num_experts)
        ]
        self.modules = [self.gate, self.latent_in, self.latent_out, self.shared_experts, *self.ups, *self.downs]

    def forward(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        y = self.shared_experts.forward(x, params)
        lat = self.routed_latent_norm.forward(self.latent_in.forward(x, params), params)
        r_idx = torch.argmax(self.gate.forward(x, params), dim=-1)
        out_lat = torch.zeros_like(lat)
        for e in range(self.num_experts):
            mask = r_idx == e
            if bool(mask.any().item()):
                xe = lat[mask]
                u = self.ups[e].forward(xe, params)
                a = 16.0 * torch.tanh(F.relu(u).square() / 16.0)
                out_lat[mask] = self.downs[e].forward(a, params)
        return y + self.latent_out.forward(out_lat, params)


class _MockBlock:
    def __init__(self, key: str, hidden: int, attn: Any, mlp: Any, tracker: dict[str, int]) -> None:
        self.key = key
        self.attn_norm = _MockRMSNorm(f"{key}.attention_norm", hidden, torch.ones((hidden,)))
        self.attn = attn
        self.mlp_norm = _MockRMSNorm(f"{key}.ffn_norm", hidden, torch.ones((hidden,)))
        self.mlp = mlp
        self.modules = [self.attn_norm, self.attn, self.mlp_norm, self.mlp]
        self._tracker = tracker

    def load(self, device: Any) -> None:
        self._tracker["live"] += 1
        self._tracker["max_live"] = max(self._tracker["max_live"], self._tracker["live"])

    def unload(self) -> None:
        self._tracker["live"] -= 1

    def prepare_for_device(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        return x

    def forward(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        h = x + self.attn.forward(self.attn_norm.forward(x, params), params)
        return h + self.mlp.forward(self.mlp_norm.forward(h, params), params)


def _build_mock_exl3_model() -> tuple[Any, Any, dict[str, int]]:
    gen = torch.Generator().manual_seed(42)
    hidden, vocab, head_dim = 16, 48, 4
    tracker = {"live": 0, "max_live": 0}

    emb = _MockEmbedding("model.language_model.embed_tokens", vocab, hidden, torch.randn((vocab, hidden), generator=gen) * 0.2)
    blk0 = _MockBlock(
        "model.language_model.layers.0",
        hidden,
        _MockAttention("model.language_model.layers.0.mixer", hidden, 4, 2, head_dim, gen),
        _MockMoEMLP("model.language_model.layers.0.ffn", hidden, latent=8, interm=12, num_experts=4, gen=gen),
        tracker,
    )
    # Give final norm and lm_head strong channel asymmetry so Fisher diagonal is unmistakably non-flat.
    norm_w = torch.linspace(0.5, 2.5, hidden)
    final_norm = _MockRMSNorm("model.language_model.norm", hidden, norm_w)

    w_head = torch.randn((hidden, vocab), generator=gen) * 0.15
    w_head[0, :] *= 6.0  # Channel 0 has ~36x higher logit Fisher energy than median channels.
    w_head[-1, :] *= 0.25
    lm_head = _MockLinear("lm_head", hidden, vocab, w_head, qmap="block", qbits_key="head_bits")

    cfg = types.SimpleNamespace(stc=_MockSTC())
    model = types.SimpleNamespace(
        fwd_modules=[(m, i) for i, m in enumerate([emb, blk0, final_norm, lm_head])],
        logit_layer_idx=3,
    )
    return cfg, model, tracker


# ---------------------------------------------------------------------------
# Gap 3: Native exllamav3 hout_diag & automatic fallback
# ---------------------------------------------------------------------------


def test_measure_hout_diag_exl3_native_matches_analytical_fisher_and_handles_cold_experts(
    tmp_path: Path,
) -> None:
    cfg, model, tracker = _build_mock_exl3_model()
    hout_dir = tmp_path / "hout_diag"
    batches = [torch.tensor([[1, 5, 9, 13, 17, 21]], dtype=torch.long)]

    groups = measure_hout_diag_exl3_native(
        tmp_path,
        batches,
        hout_dir=hout_dir,
        device="cpu",
        model_factory=lambda _d: (cfg, model),
    )

    # 1. Strictly 1 block loaded at a time and stc.close() called on unload.
    assert tracker["max_live"] == 1
    assert tracker["live"] == 0
    assert cfg.stc.close_calls >= 4

    # 2. All quantizable linears (attention, shared expert, latent_in/out, active + cold packed experts) written.
    expected_shapes = {
        "model.language_model.layers.0.mixer.q_proj": 16,
        "model.language_model.layers.0.mixer.k_proj": 8,
        "model.language_model.layers.0.mixer.v_proj": 8,
        "model.language_model.layers.0.mixer.o_proj": 16,
        "model.language_model.layers.0.ffn.shared_w1": 12,
        "model.language_model.layers.0.ffn.shared_w2": 16,
        "model.language_model.layers.0.ffn.routed_expert_down_proj": 8,
        "model.language_model.layers.0.ffn.routed_expert_up_proj": 16,
        "model.language_model.layers.0.ffn.experts.0.w1": 12,
        "model.language_model.layers.0.ffn.experts.0.w2": 8,
        "model.language_model.layers.0.ffn.experts.3.w1": 12,  # strictly cold expert
        "model.language_model.layers.0.ffn.experts.3.w2": 8,   # strictly cold expert
    }
    assert len(groups) >= len(expected_shapes)
    assert (hout_dir / "_fisher_sens.json").is_file()

    for key, out_f in expected_shapes.items():
        st_path = hout_dir / f"{key}.safetensors"
        assert st_path.is_file(), f"missing hout_diag file for {key}"
        loaded = load_file(str(st_path))
        assert "hout_diag" in loaded
        d = loaded["hout_diag"]
        assert d.dtype == torch.float32
        assert d.shape == (out_f,)
        assert bool(torch.isfinite(d).all().item())
        assert bool((d > 0.0).all().item())
        # Non-trivial per-channel differentiation (not flat constants).
        assert float((d.max() / d.min()).item()) > 1.05, f"expected channel differentiation for {key}"

    # 3. Verify exact analytical Fisher diagonal agreement at final norm -> o_proj / latent_out.
    emb = model.fwd_modules[0][0]
    blk0 = model.fwd_modules[1][0]
    final_norm = model.fwd_modules[2][0]
    lm_head = model.fwd_modules[3][0]
    h_post_blk = blk0.forward(emb.forward(batches[0], {}), {})
    h_norm = final_norm.forward(h_post_blk, {})
    g_h_exact, _ = _compute_exact_logit_fisher_diag(lm_head, [h_norm], torch.device("cpu"))
    # Direct manual formula check: sum_v p_v (W[j, v] - mu_j)^2
    w_h = lm_head.inner.weight.float()
    p = F.softmax(h_norm.reshape(-1, 16).float() @ w_h, dim=-1)
    mu = p @ w_h.T
    manual = ((p @ (w_h * w_h).T) - mu * mu).mean(dim=0)
    assert torch.allclose(g_h_exact, manual, rtol=1e-5, atol=1e-6)

    # Channel 0 had 6x head weight -> o_proj hout_diag[0] must be substantially larger than channel -1.
    d_o = load_file(str(hout_dir / "model.language_model.layers.0.mixer.o_proj.safetensors"))["hout_diag"]
    assert float(d_o[0].item()) > float(d_o[-1].item()) * 5.0


def test_runner_and_allocate_auto_fallback_to_native_hout_diag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, model, _ = _build_mock_exl3_model()
    hout_dir = tmp_path / "hout_fallback"
    batches = [torch.tensor([[1, 2, 3, 4]], dtype=torch.long)]
    called = {"native": 0}

    def _boom_hf(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError(
            "The checkpoint you are trying to load has model type 'nemochonk' "
            "but Transformers does not recognize this architecture."
        )

    real_native = measure_hout_diag_exl3_native

    def _wrapped_native(ref_dir: Any, input_batches: Any, **kwargs: Any) -> Any:
        called["native"] += 1
        return real_native(ref_dir, input_batches, model_factory=lambda _d: (cfg, model), **kwargs)

    monkeypatch.setattr(alloc_mod, "measure_adjoint_sensitivities_streamed", _boom_hf)
    monkeypatch.setattr(alloc_mod, "measure_hout_diag_exl3_native", _wrapped_native)

    # 1. runner._measure_hout_diag_with_fallback falls back cleanly.
    _measure_hout_diag_with_fallback(
        tmp_path,
        batches,
        hout_dir=hout_dir,
        export_full_hout=False,
        device="cpu",
        use_streamed=True,
    )
    assert called["native"] == 1
    assert any(hout_dir.glob("*.safetensors"))

    # 2. build_adjoint_milp_recipe_streamed also falls back cleanly and emits a valid YAML recipe.
    hout_dir2 = tmp_path / "hout_fallback2"
    rcp_out = tmp_path / "recipe.yaml"
    recipe, _sol = build_adjoint_milp_recipe_streamed(
        tmp_path,
        batches,
        target_bpw=3.0,
        head_bits=6,
        out_path=rcp_out,
        hout_dir=hout_dir2,
        device="cpu",
    )
    assert called["native"] == 2
    assert rcp_out.is_file()
    assert recipe["tensors"]


# ---------------------------------------------------------------------------
# Preserved fix: measure_shaped_noise_sensitivities streamed logit-KL & OOM fix
# ---------------------------------------------------------------------------


def test_measure_shaped_noise_sensitivities_streamed_kl_preserves_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify measure_shaped_noise_sensitivities streams logit KL with cal_batches=None and closes stc."""
    gen = torch.Generator().manual_seed(7)
    hidden, vocab = 16, 32

    # Build a lightweight mock exllamav3 module namespace so the test runs 100% on CPU without exllamav3 installed.
    class _FakeLinear(_MockLinear):
        pass

    class _FakeBlock:
        def __init__(self) -> None:
            self.key = "model.layers.0"
            self.lin = _FakeLinear(
                "model.layers.0.proj",
                hidden,
                hidden,
                torch.randn((hidden, hidden), generator=gen) * 0.2,
                qmap="block.attn",
            )
            self.modules = [self.lin]

        def load(self, device: Any) -> None:
            self.lin.load(device)

        def unload(self) -> None:
            self.lin.unload()

        def prepare_for_device(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
            return x + self.lin.forward(x, params)

    emb = _MockEmbedding("model.embed_tokens", vocab, hidden, torch.randn((vocab, hidden), generator=gen) * 0.2)
    blk = _FakeBlock()
    head = _FakeLinear("lm_head", hidden, vocab, torch.randn((hidden, vocab), generator=gen) * 0.2, qmap="block", qbits_key="head_bits")
    stc = _MockSTC()

    fake_cfg = types.SimpleNamespace(stc=stc)
    fake_model = types.SimpleNamespace(
        fwd_modules=[(emb, 0), (blk, 1), (head, 2)],
        logit_layer_idx=2,
    )

    exl3_pkg = types.ModuleType("exllamav3")
    exl3_pkg.Config = types.SimpleNamespace(from_directory=lambda _d: fake_cfg)  # type: ignore[attr-defined]
    exl3_pkg.Model = types.SimpleNamespace(from_config=lambda _c: fake_model)  # type: ignore[attr-defined]
    exl3_mods = types.ModuleType("exllamav3.modules")
    exl3_mods.Linear = _FakeLinear  # type: ignore[attr-defined]
    exl3_quant_pkg = types.ModuleType("exllamav3.modules.quant")
    exl3_lib_pkg = types.ModuleType("exllamav3.modules.quant.exl3_lib")
    exl3_q = types.ModuleType("exllamav3.modules.quant.exl3_lib.quantize")
    exl3_q.finalize_capture_H = lambda *_a, **_k: (True, None, None, None, None)  # type: ignore[attr-defined]
    exl3_q.get_hadamard_dt = lambda n, dev, dt, scale=1.0: torch.eye(n, device=dev, dtype=dt) * scale  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "exllamav3", exl3_pkg)
    monkeypatch.setitem(sys.modules, "exllamav3.modules", exl3_mods)
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant", exl3_quant_pkg)
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3_lib", exl3_lib_pkg)
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3_lib.quantize", exl3_q)

    out_json = tmp_path / "shaped_sens.json"
    eval_batches = [torch.tensor([[1, 3, 5, 7]], dtype=torch.long)]
    payload = measure_shaped_noise_sensitivities(
        tmp_path,
        eval_batches,
        cal_batches=None,
        out_path=out_json,
        devices="0",
        had_k=16,
    )

    assert out_json.is_file()
    assert payload["mode"] == "shaped"
    assert len(payload["results"]) == 2
    assert stc.close_calls >= 3
    for entry in payload["results"]:
        assert len(entry["levels"]) == 2
        for lvl in entry["levels"]:
            assert lvl["kld"] >= 0.0
            assert lvl["rfn_actual"] > 0.0
