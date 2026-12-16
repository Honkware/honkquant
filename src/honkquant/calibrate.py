"""FR3a: SC-DOpt-Cover 128-row multi-scale calibration selector and Stage-0 compute-once cache."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


@dataclass(frozen=True, slots=True)
class CandidateRow:
    row_id: int
    tokens: tuple[int, ...]
    cov_sketch: np.ndarray  # [r, r] PSD CountSketched activation covariance
    outlier_peaks: np.ndarray  # [C] squared peak magnitudes on top outlier channels
    expert_counts: np.ndarray  # [E] routed expert hits (upweighted 5x on </think>/EOS)
    source_tag: str = "trace"


def _submodular_score(
    cov_sum: np.ndarray,
    peak_max: np.ndarray,
    expert_sum: np.ndarray,
    outlier_weights: np.ndarray,
    outlier_thresh: np.ndarray,
    beta: float,
    gamma: float,
) -> float:
    sign, logdet = np.linalg.slogdet(cov_sum)
    vol = float(logdet) if sign > 0 else -1e9
    cover = float(np.sum(outlier_weights * np.minimum(1.0, peak_max / np.maximum(outlier_thresh, 1e-12))))
    moe = float(np.sum(np.log1p(expert_sum))) if expert_sum.size else 0.0
    return vol + beta * cover + gamma * moe


def select_dopt_cover(
    candidates: list[CandidateRow],
    k: int = 128,
    *,
    lam: float = 1e-2,
    beta: float = 0.5,
    gamma: float = 0.25,
) -> list[int]:
    """Minoux lazy-greedy maximization of logdet(D-opt) + COVERCAL outliers + RTAQ MoE coverage."""
    n = len(candidates)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return [c.row_id for c in candidates]

    r = candidates[0].cov_sketch.shape[0]
    n_out = candidates[0].outlier_peaks.shape[0]
    n_exp = candidates[0].expert_counts.shape[0]

    all_peaks = np.stack([c.outlier_peaks for c in candidates], axis=0)
    outlier_weights = np.max(all_peaks, axis=0)
    w_sum = float(np.sum(outlier_weights))
    if w_sum > 0:
        outlier_weights = outlier_weights / w_sum
    outlier_thresh = np.maximum(np.percentile(all_peaks, 90, axis=0), 1e-8)

    cov_sum = lam * np.eye(r, dtype=np.float64)
    peak_max = np.zeros(n_out, dtype=np.float64)
    expert_sum = np.zeros(n_exp, dtype=np.float64)
    base_score = _submodular_score(
        cov_sum, peak_max, expert_sum, outlier_weights, outlier_thresh, beta, gamma
    )

    # Max-heap via negated marginal gain: (-gain, last_eval_step, idx).
    heap: list[tuple[float, int, int]] = []
    for idx, c in enumerate(candidates):
        sc = _submodular_score(
            cov_sum + c.cov_sketch,
            np.maximum(peak_max, c.outlier_peaks),
            expert_sum + c.expert_counts,
            outlier_weights,
            outlier_thresh,
            beta,
            gamma,
        )
        heapq.heappush(heap, (-(sc - base_score), 0, idx))

    selected: list[int] = []
    for step in range(1, k + 1):
        while heap:
            neg_gain, evaluated_at, idx = heapq.heappop(heap)
            if evaluated_at == step or not heap:
                c = candidates[idx]
                cov_sum = cov_sum + c.cov_sketch
                peak_max = np.maximum(peak_max, c.outlier_peaks)
                expert_sum = expert_sum + c.expert_counts
                base_score += -neg_gain
                selected.append(c.row_id)
                break
            c = candidates[idx]
            new_sc = _submodular_score(
                cov_sum + c.cov_sketch,
                np.maximum(peak_max, c.outlier_peaks),
                expert_sum + c.expert_counts,
                outlier_weights,
                outlier_thresh,
                beta,
                gamma,
            )
            gain = new_sc - base_score
            if gain >= -heap[0][0] - 1e-12:
                cov_sum = cov_sum + c.cov_sketch
                peak_max = np.maximum(peak_max, c.outlier_peaks)
                expert_sum = expert_sum + c.expert_counts
                base_score = new_sc
                selected.append(c.row_id)
                break
            heapq.heappush(heap, (-gain, step, idx))
    return selected


def write_multiscale_cal(
    out_path: Path | str,
    rows: list[list[int] | tuple[int, ...]],
    *,
    pad_token_id: int = 0,
    max_cols: int = 8192,
) -> Path:
    """Write stock exllamav3 v1.7.5 cal.safetensors with native variable-length 'lengths' tensor."""
    if not rows:
        raise ValueError("rows must be non-empty")
    trimmed = [list(r[:max_cols]) for r in rows]
    cols = max(len(r) for r in trimmed)
    ids = torch.full((len(trimmed), cols), pad_token_id, dtype=torch.int32)
    lengths = torch.empty((len(trimmed),), dtype=torch.int32)
    for i, r in enumerate(trimmed):
        lengths[i] = len(r)
        if r:
            ids[i, : len(r)] = torch.tensor(r, dtype=torch.int32)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": ids, "lengths": lengths}, str(path))
    return path


def pack_dual_tau_teacher(
    logits: torch.Tensor,
    *,
    top_k: int = 64,
    tau_hi: float = 1.5,
) -> dict[str, torch.Tensor]:
    """Pack un-renormalized Top-K log-probs + exact tail log-prob at tau=1.0 and tau=tau_hi."""
    x = logits.detach().to(torch.float32)
    vocab = x.shape[-1]
    k = min(top_k, vocab - 1) if vocab > 1 else 1
    top_vals, top_ids = torch.topk(x, k=k, dim=-1, largest=True, sorted=True)

    lse_t1 = torch.logsumexp(x, dim=-1)
    top_lp_t1 = top_vals - lse_t1.unsqueeze(-1)
    top_mass_t1 = torch.exp(top_lp_t1).sum(dim=-1).clamp(max=1.0 - 1e-7)
    tail_lp_t1 = torch.log1p(-top_mass_t1)

    # Exact tail LSE at tau_hi fixes naive top-K renormalization bias during temperature annealing.
    x_hi = x / tau_hi
    lse_hi = torch.logsumexp(x_hi, dim=-1)
    top_hi_lp = (top_vals / tau_hi) - lse_hi.unsqueeze(-1)
    top_hi_mass = torch.exp(top_hi_lp).sum(dim=-1).clamp(max=1.0 - 1e-7)
    tail_lp_hi = torch.log1p(-top_hi_mass)

    return {
        "topk_ids": top_ids.to(torch.int32).contiguous(),
        "topk_logprobs_t1": top_lp_t1.to(torch.float16).contiguous(),
        "tail_logprob_t1": tail_lp_t1.to(torch.float16).contiguous(),
        "tail_logprob_thi": tail_lp_hi.to(torch.float16).contiguous(),
        "lse_t1": lse_t1.to(torch.float16).contiguous(),
        "lse_thi": lse_hi.to(torch.float16).contiguous(),
        "tau_hi": torch.tensor([tau_hi], dtype=torch.float32),
    }


def pack_sign_masks(signs: dict[str, torch.Tensor], out_path: Path | str) -> Path:
    """Bit-pack +-1 sign vectors into 1-bit uint8 tensors for Stage-0 cross-rung sharing."""
    packed: dict[str, torch.Tensor] = {}
    for key, vec in signs.items():
        bits = (vec.detach().to("cpu").flatten() >= 0).numpy().astype(np.uint8)
        n = int(bits.size)
        arr = np.packbits(bits, bitorder="little")
        packed[f"{key}.bits"] = torch.from_numpy(arr.copy())
        packed[f"{key}.len"] = torch.tensor([n], dtype=torch.int32)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(packed, str(path))
    return path


def unpack_sign_masks(path: Path | str) -> dict[str, torch.Tensor]:
    raw = load_file(str(path))
    out: dict[str, torch.Tensor] = {}
    for key in list(raw.keys()):
        if not key.endswith(".bits"):
            continue
        base = key[: -len(".bits")]
        n = int(raw[f"{base}.len"].item())
        bits = np.unpackbits(raw[key].numpy(), bitorder="little")[:n]
        out[base] = torch.from_numpy(np.where(bits > 0, 1.0, -1.0).astype(np.float32))
    return out
