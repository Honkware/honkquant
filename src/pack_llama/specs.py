"""Single source of truth for pack-llama hardware, topology, traits, planning, and diagnostic schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
from pathlib import Path
from typing import Any, Literal

MethodTag = Literal["pack_llama_v2", "honkquant_v1"]
AllocMode = Literal["auto", "sc", "flat"]
PolishMode = Literal["auto", "off", "ridge", "fast", "full", "deep"]


class ArchTrait(IntFlag):
    NONE = 0
    DENSE_GLOBAL_SLID = 1 << 0
    SPARSE_MOE = 1 << 1
    RECURRENT_SSM = 1 << 2
    MLA_DSA = 1 << 3
    SPIKY_VIT = 1 << 4
    SPECULATIVE_HEAD = 1 << 5
    HAS_ATTN_GATE = 1 << 6
    HAS_V_NORM = 1 << 7
    HAS_ONE_PLUS_W = 1 << 8
    HAS_THINK_TOKENS = 1 << 9


@dataclass(frozen=True, slots=True)
class LayerGeometry:
    name: str
    role: str
    layer_idx: int
    in_dim: int
    out_dim: int
    r_max: float = 1.0
    block_energy_ratio: float = 1.0
    diag_ratio: float = 0.0
    dead_frac: float = 0.0
    nsds: float = 0.0
    row_skew: float = 0.0
    force_bf16: bool = False


@dataclass(frozen=True, slots=True)
class GpuInfo:
    index: int
    name: str
    vram_gb: float
    compute_cap: str = ""
    numa_node: int = 0
    pci_bdf: str = ""
    peer_mask: int = 0
    tile_tps: float = 1.0
    vram_free_gb: float = 0.0


@dataclass(frozen=True, slots=True)
class HostProfile:
    gpus: tuple[GpuInfo, ...]
    ram_gb: float
    shm_free_gb: float
    disk_free_gb: float
    has_xet: bool = False
    ram_available_gb: float = 0.0

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    @property
    def max_vram_gb(self) -> float:
        return max((g.vram_gb for g in self.gpus), default=0.0)

    @property
    def is_heterogeneous(self) -> bool:
        if len(self.gpus) <= 1:
            return False
        names = {g.name for g in self.gpus}
        vrams = {round(g.vram_gb, 0) for g in self.gpus}
        return len(names) > 1 or len(vrams) > 1


@dataclass(frozen=True, slots=True)
class ModelTopology:
    arch: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    num_experts: int = 1
    num_experts_per_tok: int = 1
    has_shared_expert: bool = False
    has_qk_norm: bool = False
    has_v_norm: bool = False
    has_full_gate: bool = False
    has_headwise_gate: bool = False
    has_mla: bool = False
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    has_gdn_or_mamba: bool = False
    has_dflash2: bool = False
    is_dflash_draft: bool = False
    dflash_version: int = 0
    has_ple_or_attn_res: bool = False
    has_mhc: bool = False
    has_qsa_indexer: bool = False
    has_mtp: bool = False
    has_dfly_mtp: bool = False
    has_vision: bool = False
    num_vision_layers: int = 0
    has_think_tokens: bool = False
    has_one_plus_w: bool = False
    act_limit: float = 0.0
    activation_fn: str = "silu"
    nope_layers: tuple[int, ...] = ()
    sliding_layers: tuple[int, ...] = ()
    partial_rotary_factor: float = 1.0
    traits: ArchTrait = ArchTrait.NONE

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1

    @property
    def is_hybrid(self) -> bool:
        return bool(self.nope_layers) or self.has_gdn_or_mamba or (
            bool(self.sliding_layers) and len(self.sliding_layers) < self.num_layers
        )

    @property
    def gqa_ratio(self) -> int:
        return max(1, self.num_q_heads // max(1, self.num_kv_heads))


@dataclass(frozen=True, slots=True)
class RungPlan:
    bits: float
    alloc_mode: Literal["sc", "flat"]
    head_bits: int
    codebook: str = "mul1"
    use_h_ref: bool = False
    sigma_reg_floor: float = 0.025
    use_spinquant_r1: bool = False
    polish_mode: PolishMode = "off"
    recipe_path: Path | None = None
    polish_mask: tuple[str, ...] = ()
    predicted_sc_gain: float = 0.0
    snr_sc: float = 0.0


@dataclass(frozen=True, slots=True)
class Stage0Artifacts:
    cal_path: Path
    teacher_cache_path: Path
    signs_path: Path
    layer0_hess_path: Path
    h_ref_dir: Path | None = None
    spinquant_r1_path: Path | None = None
    side_cache_dir: Path | None = None
    needle_ref_path: Path | None = None
    wiki2_ref_path: Path | None = None


@dataclass(frozen=True, slots=True)
class DiagReport:
    bits: float
    chat_med_kl: float
    chat_p95_kl: float
    chat_p99_kl: float
    cvar90_kl: float
    flip_crit: float
    kld_crit: float
    delta_h_hi: float
    t_eff: float
    wiki2_mean_kl: float
    wiki2_med_kl: float
    wiki2_ppl: float
    needle_kld: float
    needle_flip: float
    needle_nll_delta: float
    max_attn_drift: float
    kv_q6_6_kl: float
    kv_q4_6_kl: float
    kv_q4_4_kl: float
    rho_kv_6_6: float
    rho_kv_4_4: float
    layer_rfn_spikes: tuple[int, ...] = ()
    q_fallback_tensors: tuple[str, ...] = ()
    self_heal_status: str = "clean"
    self_heal_note: str = "Verified clean (0 repairs)"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bits": self.bits,
            "chat_med_kl": self.chat_med_kl,
            "chat_p95_kl": self.chat_p95_kl,
            "chat_p99_kl": self.chat_p99_kl,
            "cvar90_kl": self.cvar90_kl,
            "flip_crit": self.flip_crit,
            "kld_crit": self.kld_crit,
            "delta_h_hi": self.delta_h_hi,
            "t_eff": self.t_eff,
            "wiki2_mean_kl": self.wiki2_mean_kl,
            "wiki2_med_kl": self.wiki2_med_kl,
            "wiki2_ppl": self.wiki2_ppl,
            "needle_kld": self.needle_kld,
            "needle_flip": self.needle_flip,
            "needle_nll_delta": self.needle_nll_delta,
            "max_attn_drift": self.max_attn_drift,
            "kv_q6_6_kl": self.kv_q6_6_kl,
            "kv_q4_6_kl": self.kv_q4_6_kl,
            "kv_q4_4_kl": self.kv_q4_4_kl,
            "rho_kv_6_6": self.rho_kv_6_6,
            "rho_kv_4_4": self.rho_kv_4_4,
            "layer_rfn_spikes": list(self.layer_rfn_spikes),
            "q_fallback_tensors": list(self.q_fallback_tensors),
            "self_heal_status": self.self_heal_status,
            "self_heal_note": self.self_heal_note,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True, slots=True)
class BenchRecord:
    label: str
    model: str
    bits: float
    baseline_s: float
    candidate_s: float
    speedup: float
    baseline_kl: float
    candidate_kl: float
    kl_ratio: float
    contract_ok: bool
    peak_rss_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "model": self.model,
            "bits": self.bits,
            "baseline_s": self.baseline_s,
            "candidate_s": self.candidate_s,
            "speedup": self.speedup,
            "baseline_kl": self.baseline_kl,
            "candidate_kl": self.candidate_kl,
            "kl_ratio": self.kl_ratio,
            "contract_ok": self.contract_ok,
            "peak_rss_mb": self.peak_rss_mb,
        }
