"""FR7b: Deterministic Xet shard planning, batched checkpoints, quality_panel.svg, and model cards."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from html import escape as _xml_escape
from pathlib import Path
from typing import Any

from .specs import DiagReport

_EMBED_PATTERNS = ("embed_tokens", "wte", "tok_embeddings")
_HEAD_PATTERNS = ("lm_head",)
_VISION_PATTERNS = ("vision_tower", "visual.", "vision_model")
_MTP_PATTERNS = (".mtp.", "mtp_")


def configure_xet_env(cache_bytes: int = 8 * 1024 ** 3) -> dict[str, str]:
    """Enable HF Xet high-performance CAS chunk dedup (never sets HF_HUB_DISABLE_XET=1)."""
    os.environ.pop("HF_HUB_DISABLE_XET", None)
    updates = {
        "HF_XET_HIGH_PERFORMANCE": "1",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES": str(int(cache_bytes)),
    }
    os.environ.update(updates)
    return updates


def _bucket_key(key: str) -> str:
    low = key.lower()
    if any(p in low for p in _EMBED_PATTERNS):
        return "embed"
    if any(p in low for p in _HEAD_PATTERNS):
        return "head"
    if any(p in low for p in _MTP_PATTERNS):
        return "mtp"
    if any(p in low for p in _VISION_PATTERNS):
        return "vision"
    return "body"


def build_deterministic_shard_plan(
    tensor_sizes: dict[str, int],
    *,
    max_shard_bytes: int = 6 * 1024 ** 3,
) -> dict[str, str]:
    """Isolate embed, lm_head, mtp, and vision into dedicated shards for 100% os.link + Xet dedup."""
    buckets: dict[str, list[tuple[str, int]]] = {
        "embed": [],
        "body": [],
        "head": [],
        "mtp": [],
        "vision": [],
    }
    for key in sorted(tensor_sizes.keys()):
        buckets[_bucket_key(key)].append((key, int(tensor_sizes[key])))

    shards: list[list[str]] = []
    if buckets["embed"]:
        shards.append([k for k, _ in buckets["embed"]])

    cur_shard: list[str] = []
    cur_bytes = 0
    for key, nbytes in buckets["body"]:
        if cur_shard and cur_bytes + nbytes > max_shard_bytes:
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append(key)
        cur_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

    for tail_bucket in ("head", "mtp", "vision"):
        if buckets[tail_bucket]:
            shards.append([k for k, _ in buckets[tail_bucket]])

    total = len(shards)
    mapping: dict[str, str] = {}
    for idx, keys in enumerate(shards, start=1):
        fname = (
            "model.safetensors"
            if total == 1
            else f"model-{idx:05d}-of-{total:05d}.safetensors"
        )
        for k in keys:
            mapping[k] = fname
    return mapping


def batched_checkpoint_commit(
    api: Any,
    repo_id: str,
    changed_files: list[tuple[Path, str]],
    commit_message: str,
    *,
    repo_type: str = "model",
) -> Any:
    """Push all changed checkpoint files in a single atomic commit to stay under HF rate limits."""
    from huggingface_hub import CommitOperationAdd

    ops = [
        CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path))
        for local_path, repo_path in changed_files
        if Path(local_path).exists()
    ]
    if not ops:
        return None
    return api.create_commit(
        repo_id=repo_id,
        repo_type=repo_type,
        operations=ops,
        commit_message=commit_message,
    )


def build_quality_panel_svg(
    ladder: list[DiagReport],
    active_bits: float,
    *,
    stock_ref: DiagReport | None = None,
) -> str:
    """Pure-stdlib dual-panel SVG: log-KL Pareto curve (left) + 4-axis stress bar vs Stock (right)."""
    rows = sorted(ladder, key=lambda r: r.bits)
    w, h = 720, 300
    bg = "#14120e"
    panel = "#1b1813"
    grid = "#2c2821"
    fg = "#e8e3d8"
    muted = "#9b9384"
    accent = "#d95d39"
    good = "#6b8a76"
    ring = "#d8d2c4"

    # Left panel: BPW vs log10(chat_med_kl) and log10(wiki2_med_kl).
    lx0, ly0, lw, lh = 56, 44, 300, 206
    bpws = [r.bits for r in rows] or [2.0, 6.0]
    b_min = min(bpws) - 0.25
    b_max = max(bpws) + 0.25
    all_kl = [max(r.chat_med_kl, 1e-5) for r in rows] + [max(r.wiki2_med_kl, 1e-5) for r in rows]
    log_min = math.floor(math.log10(min(all_kl))) - 0.2 if all_kl else -4.0
    log_max = math.ceil(math.log10(max(all_kl))) + 0.2 if all_kl else 0.0

    def map_x(b: float) -> float:
        return lx0 + lw * (b - b_min) / max(b_max - b_min, 1e-6)

    def map_y(kl: float) -> float:
        lv = math.log10(max(kl, 1e-5))
        return ly0 + lh * (1.0 - (lv - log_min) / max(log_max - log_min, 1e-6))

    chat_pts = " ".join(f"{map_x(r.bits):.1f},{map_y(r.chat_med_kl):.1f}" for r in rows)
    wiki_pts = " ".join(f"{map_x(r.bits):.1f},{map_y(r.wiki2_med_kl):.1f}" for r in rows)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" rx="8" fill="{bg}"/>',
        f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="6" fill="{panel}" stroke="{grid}"/>',
        f'<text x="{lx0}" y="26" fill="{fg}" font-family="monospace" font-size="13" font-weight="bold">HonkQuant KL vs BPW (log)</text>',
        f'<polyline fill="none" stroke="{accent}" stroke-width="2.2" points="{chat_pts}"/>',
        f'<polyline fill="none" stroke="{good}" stroke-width="1.8" stroke-dasharray="4,3" points="{wiki_pts}"/>',
    ]

    for r in rows:
        cx = map_x(r.bits)
        cy = map_y(r.chat_med_kl)
        if abs(r.bits - active_bits) < 1e-3:
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="none" stroke="{ring}" stroke-width="2"/>')
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{accent}"/>')
        parts.append(
            f'<text x="{cx:.1f}" y="{ly0 + lh + 16}" text-anchor="middle" fill="{muted}" font-family="monospace" font-size="10">{r.bits:g}</text>'
        )

    # Right panel: 4-axis normalized stress ratio (HonkQuant / Stock; < 1.0 = better).
    rx0, ry0, rw, rh = 396, 44, 296, 206
    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="6" fill="{panel}" stroke="{grid}"/>')
    parts.append(
        f'<text x="{rx0}" y="26" fill="{fg}" font-family="monospace" font-size="13" font-weight="bold">4-Axis Ratio vs Stock (&lt;1.0 better)</text>'
    )

    active = min(rows, key=lambda r: abs(r.bits - active_bits))
    if stock_ref is not None:
        bars = [
            ("Wiki2 KL", active.wiki2_med_kl / max(stock_ref.wiki2_med_kl, 1e-9)),
            ("CoT p99", active.chat_p99_kl / max(stock_ref.chat_p99_kl, 1e-9)),
            ("16K Needle", (active.needle_kld + 1e-5) / (stock_ref.needle_kld + 1e-5)),
            ("Q6_6 KV", active.kv_q6_6_kl / max(stock_ref.kv_q6_6_kl, 1e-9)),
        ]
    else:
        bars = [
            ("Wiki2 KL", min(1.2, active.wiki2_med_kl / max(active.chat_med_kl * 2.0, 1e-6))),
            ("CoT Flip", min(1.2, active.flip_crit / 0.05)),
            ("16K Needle", min(1.2, active.needle_flip / 0.10)),
            ("Q6_6 Rho", min(1.2, active.rho_kv_6_6)),
        ]

    ref_x = rx0 + 110 + int(150 * (1.0 / 1.3))
    parts.append(
        f'<line x1="{ref_x}" y1="{ry0 + 14}" x2="{ref_x}" y2="{ry0 + rh - 14}" stroke="{muted}" stroke-dasharray="3,3"/>'
    )
    for idx, (label, ratio) in enumerate(bars):
        by = ry0 + 30 + idx * 42
        clamped = max(0.05, min(1.3, ratio))
        bar_w = int(150 * (clamped / 1.3))
        color = good if ratio <= 1.0 else accent
        parts.append(
            f'<text x="{rx0 + 12}" y="{by + 14}" fill="{fg}" font-family="monospace" font-size="11">{label}</text>'
        )
        parts.append(
            f'<rect x="{rx0 + 110}" y="{by}" width="{bar_w}" height="18" rx="3" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{rx0 + 116 + bar_w}" y="{by + 13}" fill="{muted}" font-family="monospace" font-size="10">{ratio:.2f}x</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_model_card(
    base_model: str,
    repo_id: str,
    active: DiagReport,
    ladder: list[DiagReport],
    *,
    drafters: list[tuple[str, str, str]] | None = None,
) -> str:
    """Render concise 5-metric HonkQuant HuggingFace model card (100% stock exllamav3 v1.7.5)."""
    lines = [
        f"# {repo_id.split('/')[-1]}",
        "",
        f"Quantized from [{base_model}](https://huggingface.co/{base_model}) using **HonkQuant (`honkquant_v1`)**.",
        "100% compatible with stock `exllamav3 v1.7.5+` (zero fork, all fused kernels preserved).",
        "",
        "| BPW | Chat/CoT KL (med / p99) | Crit Flip | WikiText-2 KL (mean / med) | 16K Needle Flip | Q6_6 KV KL (rho) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sorted(ladder, key=lambda x: x.bits):
        mark = "**" if abs(r.bits - active.bits) < 1e-3 else ""
        lines.append(
            f"| {mark}{r.bits:g}{mark} "
            f"| {mark}{r.chat_med_kl:.4f} / {r.chat_p99_kl:.4f}{mark} "
            f"| {mark}{r.flip_crit * 100:.2f}%{mark} "
            f"| {mark}{r.wiki2_mean_kl:.4f} / {r.wiki2_med_kl:.4f}{mark} "
            f"| {mark}{r.needle_flip * 100:.2f}%{mark} "
            f"| {mark}{r.kv_q6_6_kl:.4f} ({r.rho_kv_6_6:.2f}x){mark} |"
        )

    lines.extend(["", "![HonkQuant quality panel](quality_panel.svg)", ""])

    if drafters:
        lines.extend(
            [
                "## Speculative Drafters (DFlash-2)",
                "",
                "| Drafter | Size | Notes |",
                "| :--- | :---: | :--- |",
            ]
        )
        for d_repo, d_size, d_note in drafters:
            lines.append(f"| [`{d_repo.split('/')[-1]}`](https://huggingface.co/{d_repo}) | {d_size} | {d_note} |")
        lines.append("")

    lines.extend(
        [
            "<details>",
            "<summary><b>HonkQuant Recipe &amp; Verification</b></summary>",
            "",
            "- Method: `honkquant_v1` (stock `exllamav3 v1.7.5`, codebook `mul1`)",
            f"- Active rung: `{active.bits:g} bpw` (Q4_6 KV KL `{active.kv_q4_6_kl:.4f}`, Q4_4 KV KL `{active.kv_q4_4_kl:.4f}`)",
            f"- Self-Heal: `{active.self_heal_note}`",
            "</details>",
            "",
        ]
    )
    return "\n".join(lines)


def ensure_collection_and_add_model(
    namespace: str,
    title: str,
    repo_id: str,
    *,
    description: str = "HonkQuant zero-fork EXL3 quantizations for consumer GPUs.",
    note: str | None = None,
    token: str | None = None,
) -> str:
    """Create or reuse a HuggingFace collection under namespace and attach repo_id; returns slug."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    existing = next((c for c in api.list_collections(owner=namespace) if c.title == title), None)
    if existing is None:
        col = api.create_collection(title=title, namespace=namespace, description=description, private=False)
        slug = str(col.slug)
    else:
        slug = str(existing.slug)

    api.add_collection_item(
        collection_slug=slug,
        item_id=repo_id,
        item_type="model",
        note=note,
        exists_ok=True,
    )
    return slug


@dataclass(frozen=True)
class BenchmarkVariant:
    """Single row in the HonkQuant Benchmarks hero table."""

    name: str
    vram_gib: float
    ppl: float
    top1_pct: float
    mean_kl: float | None = None
    p99_kl: float | None = None
    url: str | None = None
    is_bf16: bool = False
    is_active: bool = False


@dataclass(frozen=True)
class ParetoPoint:
    """Single VRAM vs KL / PPL coordinate for the 760x300 Honkware Pareto kl.svg."""

    vram_gib: float
    mean_kl: float
    ppl: float
    label: str = ""


@dataclass(frozen=True)
class CapabilityRow:
    """Single row in the Capabilities table with numeric values for true-winner bolding."""

    metric: str
    values: tuple[str, ...]
    scores: tuple[float | None, ...]
    lower_is_better: bool = False


def sort_variants_by_score(variants: list[BenchmarkVariant]) -> list[BenchmarkVariant]:
    """Order BF16 reference first, then quantized variants ascending by Mean KL (best to worst)."""
    refs = [v for v in variants if v.is_bf16]
    quants = sorted(
        (v for v in variants if not v.is_bf16),
        key=lambda v: (float("inf") if v.mean_kl is None else v.mean_kl, v.ppl, v.vram_gib),
    )
    return refs + quants


def _nice_ticks(lo: float, hi: float, count: int = 4) -> list[int]:
    span = max(hi - lo, 1.0)
    raw_step = span / max(count - 1, 1)
    step = next((s for s in (1, 2, 5, 10, 15, 20, 25, 50) if s >= raw_step), 50)
    start = math.ceil(lo / step) * step
    ticks: list[int] = []
    cur = start
    while cur <= hi + 1e-6:
        ticks.append(int(cur))
        cur += step
    return ticks or [int(round(lo)), int(round(hi))]


def build_pareto_kl_svg(
    title: str,
    bpw: float,
    stock_curve: list[ParetoPoint],
    hq_point: ParetoPoint,
    bf16_ppl: float,
    *,
    fp8_kl: float | None = None,
) -> str:
    """Render the unified 760x300 warm-obsidian Honkware 2-panel Pareto kl.svg."""
    w, h = 760, 300
    p1x, p2x, py0, pw, ph = 64, 434, 66, 294, 180
    curve = sorted(stock_curve, key=lambda d: d.vram_gib)
    all_vram = [d.vram_gib for d in curve] + [hq_point.vram_gib]
    x_min = min(all_vram) - max(1.2, (max(all_vram) - min(all_vram)) * 0.08)
    x_max = max(all_vram) + max(1.4, (max(all_vram) - min(all_vram)) * 0.10)

    raw_kl_max = max([d.mean_kl for d in curve] + [hq_point.mean_kl, fp8_kl or 0.0, 1e-4])
    kl_step = 0.02 if raw_kl_max <= 0.10 else round(raw_kl_max / 3.5, 2)
    kl_max = max(kl_step * 4, math.ceil((raw_kl_max * 1.12) / kl_step) * kl_step)

    ppls = [d.ppl for d in curve] + [hq_point.ppl, bf16_ppl]
    ppl_span = max(max(ppls) - min(ppls), 0.25)
    ppl_min = min(ppls) - ppl_span * 0.18
    ppl_max = max(ppls) + ppl_span * 0.12

    def px(v: float, x0: int) -> float:
        return x0 + (v - x_min) / max(x_max - x_min, 1e-6) * pw

    def py(v: float, lo: float, hi: float) -> float:
        return py0 + ph - (v - lo) / max(hi - lo, 1e-9) * ph

    kl_pts = " ".join(f"{px(d.vram_gib, p1x):.1f},{py(d.mean_kl, 0.0, kl_max):.1f}" for d in curve)
    ppl_pts = " ".join(f"{px(d.vram_gib, p2x):.1f},{py(d.ppl, ppl_min, ppl_max):.1f}" for d in curve)

    kl_grid: list[str] = []
    for idx in range(1, 5):
        val = kl_max * (idx / 4.0)
        y = py(val, 0.0, kl_max)
        kl_grid.append(f'<line x1="{p1x}" y1="{y:.1f}" x2="{p1x + pw}" y2="{y:.1f}" stroke="#26221b" stroke-width="1"/>')
        kl_grid.append(
            f'<text x="{p1x - 9}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10" fill="#8e8679">{val:.2f}</text>'
        )

    ppl_grid: list[str] = []
    for idx in range(4):
        val = ppl_min + (ppl_max - ppl_min) * (idx / 3.0)
        y = py(val, ppl_min, ppl_max)
        if idx > 0:
            ppl_grid.append(
                f'<line x1="{p2x}" y1="{y:.1f}" x2="{p2x + pw}" y2="{y:.1f}" stroke="#26221b" stroke-width="1"/>'
            )
        ppl_grid.append(
            f'<text x="{p2x - 9}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10" fill="#8e8679">{val:.2f}</text>'
        )

    x_ticks: list[str] = []
    for t in _nice_ticks(x_min, x_max):
        x1 = px(float(t), p1x)
        x2 = px(float(t), p2x)
        if p1x - 4 <= x1 <= p1x + pw + 4:
            x_ticks.append(
                f'<text x="{x1:.1f}" y="{py0 + ph + 18}" text-anchor="middle" '
                f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10" fill="#8e8679">{t}</text>'
            )
            x_ticks.append(
                f'<text x="{x2:.1f}" y="{py0 + ph + 18}" text-anchor="middle" '
                f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10" fill="#8e8679">{t}</text>'
            )

    stock_dots = "".join(
        f'<circle cx="{px(d.vram_gib, p1x):.1f}" cy="{py(d.mean_kl, 0.0, kl_max):.1f}" '
        f'r="3.5" fill="#191611" stroke="#6b8a76" stroke-width="2"/>'
        f'<circle cx="{px(d.vram_gib, p2x):.1f}" cy="{py(d.ppl, ppl_min, ppl_max):.1f}" '
        f'r="3.5" fill="#191611" stroke="#6b8a76" stroke-width="2"/>'
        for d in curve
    )

    fp8_svg = ""
    if fp8_kl is not None:
        fy = py(fp8_kl, 0.0, kl_max)
        fp8_svg = (
            f'<line x1="{p1x}" y1="{fy:.1f}" x2="{p1x + pw}" y2="{fy:.1f}" '
            f'stroke="#787166" stroke-dasharray="4,4" stroke-width="1.1"/>'
            f'<text x="{p1x + pw - 6}" y="{fy - 6:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="9.5" fill="#9b9487">FP8</text>'
        )

    ref_ppl_y = py(bf16_ppl, ppl_min, ppl_max)
    hx1, hy1 = px(hq_point.vram_gib, p1x), py(hq_point.mean_kl, 0.0, kl_max)
    hx2, hy2 = px(hq_point.vram_gib, p2x), py(hq_point.ppl, ppl_min, ppl_max)
    hq_lbl = _xml_escape(hq_point.label or f"HQ {bpw:.2f}")
    safe_title = _xml_escape(title)

    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            f'  <rect width="{w}" height="{h}" rx="10" fill="#14120e"/>',
            f'  <text x="24" y="30" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="13" font-weight="600" fill="#efeae0">{safe_title}</text>',
            '  <circle cx="526" cy="26" r="4" fill="#c63010"/>',
            f'  <text x="536" y="30" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="11.5" fill="#efeae0">HonkQuant {bpw:.2f}</text>',
            '  <circle cx="646" cy="26" r="3.5" fill="#14120e" stroke="#6b8a76" stroke-width="2"/>',
            '  <text x="656" y="30" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="11.5" fill="#9b9487">Stock EXL3</text>',
            f'  <text x="{p1x}" y="56" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="11.5" font-weight="500" fill="#b8b0a2">Mean KL vs VRAM</text>',
            f'  <text x="{p2x}" y="56" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="11.5" font-weight="500" fill="#b8b0a2">Perplexity vs VRAM</text>',
            f'  <rect x="{p1x}" y="{py0}" width="{pw}" height="{ph}" rx="4" fill="#191611" stroke="#2a261f"/>',
            f'  <rect x="{p2x}" y="{py0}" width="{pw}" height="{ph}" rx="4" fill="#191611" stroke="#2a261f"/>',
            *kl_grid,
            f'  <text x="{p1x - 9}" y="{py0 + ph + 3}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10" fill="#8e8679">0.00</text>',
            *ppl_grid,
            *x_ticks,
            fp8_svg,
            f'  <line x1="{p2x}" y1="{ref_ppl_y:.1f}" x2="{p2x + pw}" y2="{ref_ppl_y:.1f}" stroke="#787166" stroke-dasharray="4,4" stroke-width="1.1"/>',
            f'  <text x="{p2x + pw - 6}" y="{ref_ppl_y + 12:.1f}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="9.5" fill="#9b9487">BF16 {bf16_ppl:.2f}</text>',
            f'  <polyline fill="none" stroke="#6b8a76" stroke-width="2" points="{kl_pts}"/>',
            f'  <polyline fill="none" stroke="#6b8a76" stroke-width="2" points="{ppl_pts}"/>',
            f"  {stock_dots}",
            f'  <circle cx="{hx1:.1f}" cy="{hy1:.1f}" r="5" fill="#c63010"/>',
            f'  <text x="{hx1 + 10:.1f}" y="{hy1 + 3.5:.1f}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10.5" font-weight="700" fill="#efeae0">{hq_lbl}</text>',
            f'  <circle cx="{hx2:.1f}" cy="{hy2:.1f}" r="5" fill="#c63010"/>',
            f'  <text x="{hx2 + 10:.1f}" y="{hy2 + 3.5:.1f}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10.5" font-weight="700" fill="#efeae0">{hq_lbl}</text>',
            f'  <text x="{p1x + pw / 2:.1f}" y="{h - 12}" text-anchor="middle" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="10.5" fill="#8e8679">VRAM (GiB)</text>',
            f'  <text x="{p2x + pw / 2:.1f}" y="{h - 12}" text-anchor="middle" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="10.5" fill="#8e8679">VRAM (GiB)</text>',
            "</svg>",
        ]
    )


def render_honkware_model_card(
    *,
    title: str,
    repo_id: str,
    base_model: str,
    license_id: str,
    bpw: float,
    vram_gib: float,
    extras: str,
    variants: list[BenchmarkVariant],
    capability_cols: list[tuple[str, str | None, bool]],
    capability_rows: list[CapabilityRow],
    recipe_meta: list[tuple[str, str]],
    alloc_rows: list[tuple[str, int, float, str]],
    languages: list[str],
    tags: list[str],
    collection_url: str = "https://huggingface.co/collections/Honkware/honkquant",
    pipeline_tag: str = "image-text-to-text",
    include_chart: bool = False,
    min_exl3_version: str = "1.7.5",
    tabby_note: str = "OpenAI&#8209;compatible HTTP server with native MTP speculative decoding.",
) -> str:
    """Render the unified Honkware-style HonkQuant HuggingFace model card (score-ordered, zero em dashes)."""
    ordered = sort_variants_by_score(variants)
    repo_dir = repo_id.split("/")[-1]
    bpw_str = f"{bpw:.2f}"
    vram_str = f"{vram_gib:.1f}"

    hero_lines: list[str] = []
    for v in ordered:
        mk = "-" if v.mean_kl is None else f"{v.mean_kl:.4f}"
        pk = "-" if v.p99_kl is None else f"{v.p99_kl:.4f}"
        pp = f"{v.ppl:.2f}"
        t1 = f"{v.top1_pct:.1f}%"
        vr = f"{v.vram_gib:.1f}&nbsp;GiB"
        if v.is_active:
            hero_lines.append(
                f"| **{v.name}** <kbd>this repo</kbd> | **{vr}** | **{mk}** | **{pk}** | **{pp}** | **{t1}** |"
            )
        else:
            linked = f"[{v.name}]({v.url})" if v.url else v.name
            lbl = f"{linked} *(ref)*" if v.is_bf16 else linked
            hero_lines.append(f"| {lbl} | {vr} | {mk} | {pk} | {pp} | {t1} |")

    cap_hdr_cells = [
        f"**{lbl}**" if is_act else (f"[{lbl}]({url})" if url else lbl)
        for lbl, url, is_act in capability_cols
    ]
    cap_hdr = "| Benchmark | " + " | ".join(cap_hdr_cells) + " |"
    cap_align = "| :--- | " + " | ".join("---:" for _ in capability_cols) + " |"

    cap_lines: list[str] = []
    for row in capability_rows:
        # Bold the true winning quantized cell (columns index >= 1, skipping ref at index 0).
        quant_scored = [
            (i, s) for i, s in enumerate(row.scores) if i >= 1 and s is not None
        ]
        win_idx: int | None = None
        if quant_scored:
            win_idx = (
                min(quant_scored, key=lambda pair: pair[1])[0]
                if row.lower_is_better
                else max(quant_scored, key=lambda pair: pair[1])[0]
            )
        cells = [
            f"**{val}**" if idx == win_idx else val
            for idx, val in enumerate(row.values)
        ]
        cap_lines.append(f"| {row.metric} | " + " | ".join(cells) + " |")

    meta_lines = [f"| {k} | {val} |" for k, val in recipe_meta]
    alloc_lines = [f"| {grp} | {cnt} | {avg:.2f} | {rng} |" for grp, cnt, avg, rng in alloc_rows]
    lang_yaml = "\n".join(f"  - {lang}" for lang in languages)
    tags_yaml = "\n".join(f"  - {tag}" for tag in tags)
    chart_block = ["", "![KL and perplexity vs VRAM](kl.svg)"] if include_chart else []

    return "\n".join(
        [
            "---",
            f"license: {license_id}",
            f"base_model: {base_model}",
            "base_model_relation: quantized",
            "quantized_by: Honkware",
            "library_name: exllamav3",
            f"pipeline_tag: {pipeline_tag}",
            "language:",
            lang_yaml,
            "tags:",
            tags_yaml,
            "quantization_format: exl3",
            "inference: false",
            f"bits_per_weight: {bpw_str}",
            "---",
            "",
            '<div align="center">',
            "",
            f'<h1 align="center">{title}</h1>',
            "",
            f"<sub><code>EXL3</code> · <b>{bpw_str}&nbsp;bpw</b> · {vram_str}&nbsp;GiB&nbsp;VRAM · {extras}</sub>",
            "",
            "<br/>",
            "",
            f"[![format](https://img.shields.io/badge/format-EXL3-c63010?style=for-the-badge&labelColor=14120e)](https://github.com/turboderp-org/exllamav3) "
            f"[![bpw](https://img.shields.io/badge/bpw-{bpw_str}-6b8a76?style=for-the-badge&labelColor=14120e)](#benchmarks) "
            f"[![vram](https://img.shields.io/badge/vram-{vram_str}_GiB-6b8a76?style=for-the-badge&labelColor=14120e)](#benchmarks) "
            f"[![collection](https://img.shields.io/badge/HonkQuant-Collection-c63010?style=for-the-badge&labelColor=14120e)]({collection_url})",
            "",
            "</div>",
            "",
            "---",
            "",
            "## Benchmarks",
            "",
            '<div align="center">',
            "",
            "| Variant | VRAM | Mean KL ↓ | p99 KL ↓ | PPL ↓ | Top-1 ↑ |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            *hero_lines,
            *chart_block,
            "",
            "</div>",
            "",
            "## Capabilities",
            "",
            '<div align="center">',
            "",
            cap_hdr,
            cap_align,
            *cap_lines,
            "",
            "</div>",
            "",
            "## Inference",
            "",
            "<table>",
            "  <thead>",
            "    <tr>",
            '      <th align="left" width="32%">Loader</th>',
            '      <th align="left">Use it for</th>',
            "    </tr>",
            "  </thead>",
            "  <tbody>",
            "    <tr>",
            '      <td><a href="https://github.com/theroyallab/tabbyAPI"><b>TabbyAPI</b></a></td>',
            f"      <td>{tabby_note}</td>",
            "    </tr>",
            "    <tr>",
            '      <td><a href="https://github.com/oobabooga/text-generation-webui"><b>text&#8209;generation&#8209;webui</b></a></td>',
            "      <td>Local chat UI using the stock <i>ExLlamaV3</i> loader.</td>",
            "    </tr>",
            "    <tr>",
            '      <td><a href="https://github.com/turboderp-org/exllamav3"><b>ExLlamaV3</b></a></td>',
            f"      <td>Direct Python API (stock <code>exllamav3 &gt;= {min_exl3_version}</code>).</td>",
            "    </tr>",
            "  </tbody>",
            "</table>",
            "",
            "## Download",
            "",
            "```bash",
            "pip install -U huggingface_hub",
            "",
            f"hf download {repo_id} \\",
            f"  --local-dir ./{repo_dir}",
            "```",
            "",
            "<details>",
            "<summary><b>Quantization recipe</b> &nbsp;<sub>(embedded in <code>quantization_config.json</code>)</sub></summary>",
            "",
            "<br/>",
            "",
            "| Setting | Value |",
            "| :--- | :--- |",
            *meta_lines,
            "",
            "| Module group | Tensors | Avg BPW | Range |",
            "| :--- | ---: | ---: | :---: |",
            *alloc_lines,
            "",
            "</details>",
            "",
            "## License",
            "",
            "> [!IMPORTANT]",
            f"> Use and license **follow [`{base_model}`](https://huggingface.co/{base_model})**.",
            "> Quantization adds no additional restrictions.",
            "",
            "---",
            "",
            '<div align="center">',
            '  <sub><i>Quantized with <a href="https://github.com/Honkware/honkquant"><b>HonkQuant</b></a></i></sub>',
            "</div>",
            "",
        ]
    )


