"""Tier 5: Deterministic Xet shard planning, Hugging Face uploader, and pack-llama v2 model cards."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_HF_ORG = "PackLlama"

_EMBED_PATTERNS = ("embed_tokens", "wte", "tok_embeddings")
_HEAD_PATTERNS = ("lm_head",)
_VISION_PATTERNS = ("vision_tower", "visual.", "vision_model")
_MTP_PATTERNS = (".mtp.", "mtp_", ".dfly_layers.", "dfly_layers.", ".dfly.", "dfly_")

TEXT_CAPABILITY_BENCHMARKS: tuple[str, ...] = (
    "GPQA-Diamond",
    "LiveCodeBench v6",
    "MMLU-Pro",
    "IFEval (strict)",
)
VLM_EXTRA_BENCHMARK = "MMMU-Pro"


def default_capability_benchmarks(*, is_vlm: bool = False) -> tuple[str, ...]:
    """Return canonical Table 2 capability benchmarks (MMMU-Pro included only for VLMs)."""
    if is_vlm:
        return (*TEXT_CAPABILITY_BENCHMARKS, VLM_EXTRA_BENCHMARK)
    return TEXT_CAPABILITY_BENCHMARKS


def default_repo_id(model_name: str, bpw: float, *, org: str = DEFAULT_HF_ORG) -> str:
    """Build canonical Hugging Face repo ID (<org>/<Model>-EXL3-<bpw>bpw)."""
    clean_model = model_name.strip().split("/")[-1]
    clean_org = org.strip().strip("/") or DEFAULT_HF_ORG
    return f"{clean_org}/{clean_model}-EXL3-{bpw:.2f}bpw"


def configure_xet_env(cache_bytes: int = 8 * 1024**3) -> dict[str, str]:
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
    max_shard_bytes: int = 6 * 1024**3,
) -> dict[str, str]:
    """Isolate embed, lm_head, mtp, and vision into dedicated shards for os.link + Xet dedup."""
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


def ensure_collection_and_add_model(
    namespace: str,
    title: str,
    repo_id: str,
    *,
    description: str = "Stock-compatible EXL3 quantizations built with pack-llama v2.",
    note: str | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> str:
    """Create or reuse a Hugging Face collection under namespace and attach repo_id; returns slug."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
    existing = next((c for c in api.list_collections(owner=namespace) if c.title == title), None)
    if existing is None:
        col = api.create_collection(
            title=title,
            namespace=namespace,
            description=description,
            private=False,
        )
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


def publish_checkpoint(
    out_dir: Path | str,
    repo_id: str | None = None,
    *,
    model_name: str | None = None,
    bpw: float | None = None,
    org: str = DEFAULT_HF_ORG,
    collection: str | None = None,
    namespace: str | None = None,
    note: str | None = None,
    message: str = "Upload pack-llama v2 EXL3 checkpoint",
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Upload a verified EXL3 checkpoint directory to Hugging Face via Xet."""
    configure_xet_env()
    target_repo = repo_id
    if not target_repo:
        if not model_name or bpw is None:
            raise ValueError("either repo_id or both model_name and bpw must be provided")
        target_repo = default_repo_id(model_name, bpw, org=org)

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)

    api.create_repo(repo_id=target_repo, repo_type="model", exist_ok=True)
    root = Path(out_dir)
    files = [(p, str(p.relative_to(root))) for p in sorted(root.rglob("*")) if p.is_file()]
    batched_checkpoint_commit(api, target_repo, files, message)

    slug: str | None = None
    if collection:
        ns = namespace or target_repo.split("/")[0]
        slug = ensure_collection_and_add_model(
            ns,
            collection,
            target_repo,
            note=note,
            token=token,
            api=api,
        )
    return {
        "repo_id": target_repo,
        "files_uploaded": len(files),
        "collection_slug": slug,
    }


@dataclass(frozen=True, slots=True)
class FidelityVariant:
    """Single row in Table 1 (Quantization Fidelity)."""

    name: str
    vram_gib: float
    ppl: float | None = None
    mean_kld: float | None = None
    median_kld: float | None = None
    p99_kld: float | None = None
    top1_pct: float | None = None
    divergence64: float | str | None = None
    sw_gate: str | None = None
    tempquant: tuple[float, float] | None = None
    url: str | None = None
    is_bf16: bool = False
    is_active: bool = False


@dataclass(frozen=True, slots=True)
class CapabilityRow:
    """Single row in Table 2 (General Capabilities)."""

    benchmark: str
    values: tuple[str, ...]
    scores: tuple[float | None, ...]
    lower_is_better: bool = False


def sort_variants_by_score(variants: list[FidelityVariant]) -> list[FidelityVariant]:
    """Order BF16 reference first, then quantized variants ascending by Mean KLD."""
    refs = [v for v in variants if v.is_bf16]
    quants = sorted(
        (v for v in variants if not v.is_bf16),
        key=lambda v: (
            float("inf") if v.mean_kld is None else v.mean_kld,
            float("inf") if v.ppl is None else v.ppl,
            v.vram_gib,
        ),
    )
    return refs + quants


def _fmt_opt_float(val: float | None, fmt: str, *, default: str = "-") -> str:
    return default if val is None else format(val, fmt)


def _fmt_divergence64(val: float | str | None) -> str:
    if val is None:
        return "Pending"
    if isinstance(val, str):
        return val
    return f"{val:.4f}"


def _fmt_tempquant(val: tuple[float, float] | None, *, is_bf16: bool = False) -> str:
    if is_bf16:
        return "-"
    if val is None:
        return "Pending"
    t_cal, top_p_cal = val
    return f"T={t_cal:.2f}, top_p={top_p_cal:.2f}"


def _normalize_capability_rows(
    capability_rows: list[CapabilityRow] | None,
    num_cols: int,
    *,
    is_vlm: bool,
) -> list[CapabilityRow]:
    expected = default_capability_benchmarks(is_vlm=is_vlm)
    by_name = {row.benchmark: row for row in (capability_rows or ())}
    out: list[CapabilityRow] = []
    for bench in expected:
        if bench in by_name:
            out.append(by_name[bench])
        else:
            vals = tuple("-" if idx == 0 else "Pending" for idx in range(num_cols))
            scores = tuple(None for _ in range(num_cols))
            out.append(CapabilityRow(benchmark=bench, values=vals, scores=scores))
    for row in capability_rows or ():
        if row.benchmark not in expected and (is_vlm or row.benchmark != VLM_EXTRA_BENCHMARK):
            out.append(row)
    return out


def render_model_card(
    *,
    title: str,
    repo_id: str,
    base_model: str,
    license_id: str,
    bpw: float,
    vram_gib: float,
    variants: list[FidelityVariant],
    capability_cols: list[tuple[str, str | None, bool]],
    capability_rows: list[CapabilityRow] | None = None,
    is_vlm: bool = False,
    extras: str = "Stock EXL3 mul1",
    recipe_meta: list[tuple[str, str]] | None = None,
    alloc_rows: list[tuple[str, int, float, str]] | None = None,
    languages: list[str] | None = None,
    tags: list[str] | None = None,
    crayon_asset_path: str | None = None,
    min_exl3_version: str = "1.7.6",
) -> str:
    """Render the pack-llama v2 two-table Hugging Face model card.

    Table 1: Quantization Fidelity (qbench wiki2 32x2048, Divergence-64 @32, 2s SW Gate, Global TempQuant).
    Table 2: General Capabilities (GPQA-Diamond, LiveCodeBench v6, MMLU-Pro, IFEval (strict), plus MMMU-Pro for VLMs).
    Optional crayon chart is embedded only when crayon_asset_path is explicitly provided.
    """
    ordered = sort_variants_by_score(variants)
    repo_dir = repo_id.split("/")[-1]
    org = repo_id.split("/")[0] if "/" in repo_id else DEFAULT_HF_ORG
    bpw_str = f"{bpw:.2f}"
    vram_str = f"{vram_gib:.1f}"
    pipeline_tag = "image-text-to-text" if is_vlm else "text-generation"
    langs = languages or ["en"]
    card_tags = tags or ["exl3", "exllamav3", "pack-llama"]

    t1_lines: list[str] = []
    for v in ordered:
        vr = f"{v.vram_gib:.1f} GiB"
        ppl = _fmt_opt_float(v.ppl, ".2f")
        mk = _fmt_opt_float(v.mean_kld, ".4f")
        md = _fmt_opt_float(v.median_kld, ".4f")
        pk = _fmt_opt_float(v.p99_kld, ".4f")
        t1 = "-" if v.top1_pct is None else f"{v.top1_pct:.1f}%"
        d64 = "-" if v.is_bf16 else _fmt_divergence64(v.divergence64)
        sw = "-" if v.is_bf16 else (v.sw_gate or "Pending")
        tq = _fmt_tempquant(v.tempquant, is_bf16=v.is_bf16)
        if v.is_active:
            t1_lines.append(
                f"| **{v.name}** (this repo) | **{vr}** | **{ppl}** | **{mk}** | **{md}** "
                f"| **{pk}** | **{t1}** | **{d64}** | **{sw}** | **{tq}** |"
            )
        else:
            linked = f"[{v.name}]({v.url})" if v.url else v.name
            lbl = f"{linked} (ref)" if v.is_bf16 else linked
            t1_lines.append(
                f"| {lbl} | {vr} | {ppl} | {mk} | {md} | {pk} | {t1} | {d64} | {sw} | {tq} |"
            )

    cap_hdr_cells = [
        f"**{lbl}**" if is_act else (f"[{lbl}]({url})" if url else lbl)
        for lbl, url, is_act in capability_cols
    ]
    cap_hdr = "| Benchmark | " + " | ".join(cap_hdr_cells) + " |"
    cap_align = "| :--- | " + " | ".join("---:" for _ in capability_cols) + " |"

    norm_rows = _normalize_capability_rows(
        capability_rows, len(capability_cols), is_vlm=is_vlm
    )
    t2_lines: list[str] = []
    for row in norm_rows:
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
        t2_lines.append(f"| {row.benchmark} | " + " | ".join(cells) + " |")

    default_meta: list[tuple[str, str]] = [
        ("Method", "`pack_llama_v2`"),
        ("Format", "EXL3 (`mul1`, 100% unmodified stock `exllamav3` compatible)"),
        ("Minimum Loader", f"`exllamav3 >= {min_exl3_version}`"),
        ("Target Bitrate", f"`{bpw_str} bpw`"),
    ]
    meta_rows = recipe_meta if recipe_meta is not None else default_meta
    meta_lines = [f"| {k} | {val} |" for k, val in meta_rows]

    alloc_section: list[str] = []
    if alloc_rows:
        alloc_section = [
            "",
            "| Module Group | Tensors | Avg BPW | Range |",
            "| :--- | ---: | ---: | :---: |",
            *[f"| {grp} | {cnt} | {avg:.2f} | {rng} |" for grp, cnt, avg, rng in alloc_rows],
        ]

    chart_section: list[str] = []
    if crayon_asset_path:
        chart_section = ["", f"![Quantization fidelity chart]({crayon_asset_path})"]

    lang_yaml = "\n".join(f"  - {lang}" for lang in langs)
    tags_yaml = "\n".join(f"  - {tag}" for tag in card_tags)

    return "\n".join(
        [
            "---",
            f"license: {license_id}",
            f"base_model: {base_model}",
            "base_model_relation: quantized",
            f"quantized_by: {org}",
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
            f"# {title}",
            "",
            f"`EXL3` | `{bpw_str} bpw` | `{vram_str} GiB VRAM` | {extras}",
            "",
            f"Quantized from [{base_model}](https://huggingface.co/{base_model}) using `pack-llama` v2 (`pack_llama_v2`). "
            f"100% compatible with unmodified stock `exllamav3 >= {min_exl3_version}` (`mul1` codebook).",
            "",
            "## Table 1: Quantization Fidelity",
            "",
            "Evaluated with official `exllamav3/eval/qbench.py` (`wikitext-2-raw-v1`, 32 x 2048 tokens), "
            "`Divergence-64 @32`, 2s Super-Weight Gate, and `Global TempQuant` recommended sampler settings `(T_cal, top_p_cal)`.",
            "",
            "| Variant | VRAM | PPL | Mean KLD | Median KLD | p99 KLD | Top-1% | Divergence-64 @32 | 2s SW Gate | Global TempQuant |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
            *t1_lines,
            *chart_section,
            "",
            "## Table 2: General Capabilities",
            "",
            cap_hdr,
            cap_align,
            *t2_lines,
            "",
            "## Download",
            "",
            "```bash",
            "pip install -U huggingface_hub",
            f"hf download {repo_id} --local-dir ./{repo_dir}",
            "```",
            "",
            "<details>",
            "<summary>Architecture and Recipe Provenance</summary>",
            "",
            "| Setting | Value |",
            "| :--- | :--- |",
            *meta_lines,
            *alloc_section,
            "",
            "</details>",
            "",
            "## License",
            "",
            f"Use and license follow [{base_model}](https://huggingface.co/{base_model}). Quantization adds no additional restrictions.",
            "",
        ]
    )
