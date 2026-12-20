"""Tier 0: Zero-Gen multi-domain calibration builder, SC-DOpt-Cover selector, and Stage-0 cache utilities."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

DEFAULT_MULTI_DOMAIN_PROMPTS: tuple[list[dict[str, str]], ...] = (
    # 1. Diverse chat & analytical instruction following
    [
        {
            "role": "user",
            "content": (
                "Compare write-ahead logging (WAL) and copy-on-write B-trees for crash recovery "
                "in embedded storage engines. Highlight latency, write amplification, and fsync costs."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "Write-ahead logging appends sequential delta records before mutating pages in place, "
                "yielding low commit latency with a single sequential fsync per transaction group. "
                "Copy-on-write B-trees allocate new leaf-to-root paths on every update, avoiding "
                "in-place corruption and eliminating replay on restart, but paying higher write "
                "amplification proportional to tree height on small random writes."
            ),
        },
    ],
    # 2. Explicit <think> reasoning trace (math + logic)
    [
        {
            "role": "user",
            "content": (
                "A bag has 5 red and 7 blue marbles. Two marbles are drawn without replacement. "
                "What is the exact probability they are different colors?"
            ),
        },
        {
            "role": "assistant",
            "content": (
                "<think>\n"
                "Total marbles = 5 + 7 = 12.\n"
                "Total unordered pairs = C(12, 2) = 12 * 11 / 2 = 66.\n"
                "Pairs with one red and one blue = 5 * 7 = 35.\n"
                "Check: same color pairs = C(5, 2) + C(7, 2) = 10 + 21 = 31. 35 + 31 = 66.\n"
                "gcd(35, 66) = 1, so the fraction is already reduced.\n"
                "</think>\n"
                "The exact probability is 35/66 (approximately 0.5303)."
            ),
        },
    ],
    # 3. Python systems / numerical code
    [
        {
            "role": "user",
            "content": "Write a numerically stable Python function to compute log-sum-exp along the last axis.",
        },
        {
            "role": "assistant",
            "content": (
                "```python\n"
                "import numpy as np\n\n"
                "def logsumexp_last(x: np.ndarray) -> np.ndarray:\n"
                "    arr = np.asarray(x, dtype=np.float64)\n"
                "    m = np.max(arr, axis=-1, keepdims=True)\n"
                "    shifted = np.exp(arr - m)\n"
                "    return np.squeeze(m, axis=-1) + np.log(np.sum(shifted, axis=-1))\n"
                "```"
            ),
        },
    ],
    # 4. C++ low-level systems code
    [
        {
            "role": "user",
            "content": "Show a lock-free single-producer single-consumer ring buffer push in C++20.",
        },
        {
            "role": "assistant",
            "content": (
                "```cpp\n"
                "#include <atomic>\n"
                "#include <cstddef>\n\n"
                "template <typename T, std::size_t N>\n"
                "class SpscRing {\n"
                "    static_assert((N & (N - 1)) == 0, \"N must be a power of two\");\n"
                "    T buf_[N];\n"
                "    alignas(64) std::atomic<std::size_t> head_{0};\n"
                "    alignas(64) std::atomic<std::size_t> tail_{0};\n"
                "public:\n"
                "    bool try_push(const T& item) noexcept {\n"
                "        const auto t = tail_.load(std::memory_order_relaxed);\n"
                "        const auto next = (t + 1) & (N - 1);\n"
                "        if (next == head_.load(std::memory_order_acquire)) return false;\n"
                "        buf_[t] = item;\n"
                "        tail_.store(next, std::memory_order_release);\n"
                "        return true;\n"
                "    }\n"
                "};\n"
                "```"
            ),
        },
    ],
    # 5. Rust ownership & iterator code
    [
        {
            "role": "user",
            "content": "Implement a zero-copy line splitter in Rust that trims trailing CRLF.",
        },
        {
            "role": "assistant",
            "content": (
                "```rust\n"
                "pub fn clean_lines(input: &str) -> impl Iterator<Item = &str> {\n"
                "    input.split('\\n').map(|line| line.strip_suffix('\\r').unwrap_or(line))\n"
                "}\n"
                "```"
            ),
        },
    ],
    # 6. JSON tool-calling & structured schema output
    [
        {
            "role": "user",
            "content": (
                "Call the telemetry query tool to fetch p99 latency for service 'quant-worker' "
                "over the last 60 minutes and summarize the JSON response."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "```json\n"
                "{\n"
                "  \"tool_calls\": [\n"
                "    {\n"
                "      \"id\": \"call_01\",\n"
                "      \"type\": \"function\",\n"
                "      \"function\": {\n"
                "        \"name\": \"query_metrics\",\n"
                "        \"arguments\": {\n"
                "          \"service\": \"quant-worker\",\n"
                "          \"metric\": \"http_request_duration_ms\",\n"
                "          \"quantile\": 0.99,\n"
                "          \"window_minutes\": 60\n"
                "        }\n"
                "      }\n"
                "    }\n"
                "  ]\n"
                "}\n"
                "```\n"
                "Once the tool returns the series, report the peak bucket and any threshold breaches."
            ),
        },
    ],
    # 7. Technical prose (numerical linear algebra & quantization theory)
    [
        {
            "role": "user",
            "content": (
                "Explain why Kronecker-structured Hessian approximations improve block-level "
                "weight quantization compared to isotropic diagonal damping."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "In linear layers, activation covariance H_in captures strong cross-channel "
                "correlations induced by residual streams and attention projections, while "
                "output sensitivity H_out reflects downstream Jacobian curvature. Isotropic "
                "damping ignores off-diagonal error cancellation between correlated weights, "
                "whereas Cholesky-based LDLQ feedback propagates quantization error along "
                "correlated directions so residual distortion concentrates in low-curvature modes."
            ),
        },
    ],
    # 8. Multi-step <think> debugging & verification
    [
        {
            "role": "user",
            "content": (
                "Why might an FP16 matrix multiplication produce NaN even when all weights "
                "have magnitude below 1.0?"
            ),
        },
        {
            "role": "assistant",
            "content": (
                "<think>\n"
                "FP16 max finite value is 65504. Even if |W_ij| < 1.0, two things can overflow:\n"
                "1) Pre-scaling input activations by a large diagonal gauge |suh_i * x_i| > 65504.\n"
                "2) Accumulating a dot product of length d=8192 in FP16 without FP32 accumulation "
                "when activations have outlier channels of magnitude 100+.\n"
                "</think>\n"
                "FP16 overflows above 65504. Large diagonal input scales or outlier activations "
                "can exceed FP16 range before or during accumulation unless inputs are clamped "
                "and GEMM accumulation runs in FP32."
            ),
        },
    ],
)


def _format_prompt_for_tokenizer(
    tokenizer: Any,
    prompt: str | Sequence[dict[str, str]],
) -> str:
    """Format a prompt using tokenizer.apply_chat_template when available, with safe fallback."""
    if isinstance(prompt, str):
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        plain_fallback = prompt
    else:
        messages = [dict(m) for m in prompt]
        plain_fallback = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
        )

    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        has_tpl = getattr(tokenizer, "chat_template", None) is not None
        # Allow custom mock tokenizers that implement apply_chat_template without a chat_template attr.
        if has_tpl or not hasattr(tokenizer, "chat_template"):
            try:
                formatted = apply_fn(messages, tokenize=False, add_generation_prompt=False)
                if isinstance(formatted, str) and formatted:
                    return formatted
            except Exception:
                pass
    return plain_fallback


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            ids = encode_fn(text)
        return [int(t) for t in ids]
    if callable(tokenizer):
        out = tokenizer(text)
        if isinstance(out, dict) and "input_ids" in out:
            return [int(t) for t in out["input_ids"]]
    raise TypeError("tokenizer must provide an encode() method or return {'input_ids': ...}")


def _pack_stream_to_rows(
    stream: list[int],
    n_rows: int,
    seq_len: int,
    *,
    dtype: torch.dtype,
    offset: int = 0,
) -> torch.Tensor:
    """Pack a flat token stream into [n_rows, seq_len] with deterministic wrap-around."""
    if n_rows <= 0:
        return torch.empty((0, seq_len), dtype=dtype)
    if not stream:
        return torch.zeros((n_rows, seq_len), dtype=dtype)
    n_tok = len(stream)
    needed = n_rows * seq_len
    start = offset % n_tok
    buf: list[int] = []
    pos = start
    while len(buf) < needed:
        take = min(needed - len(buf), n_tok - pos)
        buf.extend(stream[pos : pos + take])
        pos = 0
    return torch.tensor(buf, dtype=dtype).view(n_rows, seq_len)


def build_default_calibration_tokens(
    tokenizer: Any,
    stock_wiki_ids: torch.Tensor,
    multi_domain_prompts: Sequence[str | Sequence[dict[str, str]]] | None = None,
    mix_ratio: float = 0.20,
    supp_pool_mult: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Synergy X4 default Zero-Gen calibration pack: 80% stock / 20% multi-domain + 3x supplemental pool."""
    if stock_wiki_ids.ndim == 1:
        wiki = stock_wiki_ids.unsqueeze(0)
    elif stock_wiki_ids.ndim == 2:
        wiki = stock_wiki_ids
    else:
        raise ValueError(f"stock_wiki_ids must be 1D or 2D, got shape {tuple(stock_wiki_ids.shape)}")

    n_rows, seq_len = int(wiki.shape[0]), int(wiki.shape[1])
    if n_rows == 0 or seq_len == 0:
        raise ValueError("stock_wiki_ids must be non-empty")

    ratio = float(min(max(mix_ratio, 0.0), 1.0))
    prompts: Sequence[str | Sequence[dict[str, str]]] = (
        DEFAULT_MULTI_DOMAIN_PROMPTS if multi_domain_prompts is None else multi_domain_prompts
    )

    eos_id = getattr(tokenizer, "eos_token_id", None)
    stream: list[int] = []
    for p in prompts:
        text = _format_prompt_for_tokenizer(tokenizer, p)
        toks = _encode_text(tokenizer, text)
        if toks:
            stream.extend(toks)
            if isinstance(eos_id, int):
                stream.append(eos_id)

    if not stream:
        # Fallback to stock tokens if prompts yielded empty stream.
        stream = wiki.detach().to("cpu").reshape(-1).tolist()

    if ratio <= 0.0:
        n_multi = 0
    elif ratio >= 1.0:
        n_multi = n_rows
    else:
        n_multi = max(1, min(n_rows, int(round(n_rows * ratio))))
    n_stock = n_rows - n_multi

    stock_part = wiki[:n_stock].detach().to("cpu").contiguous()
    multi_part = _pack_stream_to_rows(stream, n_multi, seq_len, dtype=wiki.dtype, offset=0)

    if n_stock > 0 and n_multi > 0:
        base_ids = torch.cat([stock_part, multi_part], dim=0)
    elif n_multi > 0:
        base_ids = multi_part
    else:
        base_ids = stock_part

    supp_rows = max(0, int(n_rows * supp_pool_mult))
    supp_offset = (n_multi * seq_len) % max(1, len(stream))
    supp_ids = _pack_stream_to_rows(
        stream, supp_rows, seq_len, dtype=wiki.dtype, offset=supp_offset
    )
    return base_ids, supp_ids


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
    cover = float(
        np.sum(outlier_weights * np.minimum(1.0, peak_max / np.maximum(outlier_thresh, 1e-12)))
    )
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
    """Write stock exllamav3 cal.safetensors with native variable-length 'lengths' tensor."""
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
    """Unpack 1-bit sign masks back to +-1.0 float32 tensors."""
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
