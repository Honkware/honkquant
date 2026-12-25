# pack-llama Guide

Practical reference for running `pack-llama` on any GPU without guessing flags. Requires `exllamav3 >= 1.7.6` for native DFly2 / DFly2-LC MTP support and the latest Muse-Glimmer / DFlash-2 fixes.

## 1. Which command should I use?

| Goal | Command |
| :--- | :--- |
| Best general quant from BF16 | `pack-llama quant -i <bf16> -w <work> -o <out> -b 3.5 -d 0` |
| Multi-bitrate ladder sharing caches | `pack-llama quant -i <bf16> -w <work> -o <out_base> -b 2.5,3.0,3.5,4.0 -d 0` |
| Collect 2-sided YAQA `H_out` Hessians | `pack-llama yaqa collect -i <bf16> -cd <cal.safetensors> -o <hout_dir> -d 0,1` |
| Blend two unweighted YAQA Hessian dirs | `pack-llama yaqa mix --a <dir_a> --wa 0.85 --b <dir_b> --wb 0.15 -o <out_hout>` |
| Stack on existing SC recipe + 2-sided YAQA | `pack-llama quant --config configs/sc_stack.yaml -i <bf16> -w <work> -o <out> -rcp sc.yaml -cd <cal.safetensors> -hess <hout_dir> -d 0` |
| Make an SC quant from scratch | `pack-llama sc -i <bf16> -w <work> -o <out> -b 3.5 -d 0` |
| Quantize a standalone DFlash-2 drafter | `pack-llama draft -i <draft_bf16> --target <target> -w <work> -o <out> -b 6.0 -d 0` |
| Optimize an embedded DFly2 / DFly2-LC MTP head | `pack-llama mtp -i <model_with_dfly> -w <work/mtp> -o <out/mtp.safetensors> -b 4.0` |
| Touch up an already-finished stock EXL3 quant | `pack-llama polish -o <quant> -i <bf16> -b 3.0 -d 0` |
| Convert consolidated Mistral NemoChonk to HF | `pack-llama convert-mistral -i <src> -o <out>` |
| Check flags & VRAM/RAM before running | Add `--dry-run` to `quant`, `sc`, `draft`, or `mtp` |

**Tip:** Passing `-rcp sc.yaml -cd cal_trace.safetensors -hess <hout_dir>` keeps your recipe's bitrates and `head_bits`, uses proven 2-sided YAQA defaults (`--out-scales auto -hreg 0.10`), runs Stage 4 acceleration hooks (`fast_2sided` ribbon LDLQ, sign search, Kronecker refit), and polishes on the same trace.

## 2. Effort profiles (`--effort`)

One knob picks the quality vs memory trade-off. Explicit flags (`-rcp`, `-hb`, `--polish`, `--out-scales`, `-hreg`) always override the preset.

| Profile | `cal_rows` | `kron_refit_rounds` | `sign_search` | Allocation & `auto_hout` | Polish (`--polish auto`) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `fast` | `128` | `1` | Off | Skips heuristic `hout_diag`; uses 0-VRAM MoE hybrid / launch recipe | Off (override with `--polish ridge`) |
| `standard` *(default)* | `250` | `2` | Off | Uses 2-sided `-hess` if provided; `auto_hout: false` (`--adjoint-alloc` to opt in) | `<= 3.0`: Stage 5 `fast` (ridge fallback); `> 3.0`: ridge |
| `max` *(alias `high`)* | `250` | `3` | On (`8` trials) | Enables Block-KL / shaped two-level MILP (`auto_hout: false`; pass `-hess` for 2-sided YAQA) | `<= 3.0`: Stage 5 `full`; `> 3.0`: ridge |

**Preflight guardrail:** Before loading weights, `pack-llama` reads safetensors headers (0 VRAM) and checks free GPU VRAM + available RAM. If the full BF16 checkpoint does not fit in GPU VRAM, allocation and measurement steps switch to layer-streamed mode (1 BF16 layer at a time on GPU, so 24 GB GPUs like an RTX 4090 can run 30B+ models). If even 1 layer + `lm_head` cannot fit, it prints a `[pack-llama] note:` line and degrades cleanly instead of OOMing mid-run.

## 3. Reusing `-w` safely across bitrates

You can point `2.5`, `3.0`, `3.5`, and `4.0 bpw` runs (or `-b 2.5,3.0,3.5,4.0`) at the same `-w ./work` folder:

- Per-bitrate `exllamav3` conversion scratch is isolated under `-w/convert_<bpw>bpw/`, so runs never collide on `args.json`. After a verified output checkpoint is written, `qtensors/`, `ckpt/`, and `ckpt_old/` scratch dirs are cleaned up automatically.
- Cached Engram tables (`ngram_K*.safetensors`) are hard-linked across bitrates sharing the same rounded `K` (for example, `3.5` and `4.0` both reuse `ngram_K4.safetensors`).
- Bitrate-invariant `L_out` Cholesky factors (`PACK_LLAMA_LOUT_CACHE` or `<prep_dir>/lout_cache`), vision caches (`PACK_LLAMA_VISION_CACHE` or `<prep_dir>/vision_cache`), and Stage 5 teacher logits (`PACK_LLAMA_TEACHER_CACHE`) are reused automatically across runs.
- `pack-llama sc` caches `cal_trace.safetensors` and `noise_attrib.json` under `-w/sc/` (or `--sc-dir`) and mixes in 15% general calibration by default (`--sc-general-mix`, disable with `--pure-sc`).

## 4. Configs and reproducibility

Every finished `pack-llama quant` and `pack-llama draft` run writes `out_dir/pack_llama_run.yaml` with the resolved settings (including `hessians_dir`, `out_scales`, `hessians_reg`, and `alloc_mode`), a copy-pasteable `# replay:` command, and the hook receipt.

Three presets ship in `configs/`, all aligned to the proven 2-sided YAQA defaults (`one_sided_hout: false`, `out_scales: auto`, `hessians_reg: 0.10`, `auto_hout: false`, `salience_suh: false`):

- `configs/glimmer_max.yaml`: max-quality preset (`effort: max`, `head_bits: 6`, `kron_refit_rounds: 3`, `sign_search: true`).
- `configs/sc_stack.yaml`: template for stacking on stock SC (`effort: max`, `head_bits: null` so the recipe's `head_bits` is preserved).
- `configs/low_vram_24gb.yaml`: single-24GB safe template (`effort: fast`, `polish.mode: ridge`).

Precedence is strictly: built-in defaults < `--effort` < `--config` < explicit CLI flags.

```bash
pack-llama quant --config configs/glimmer_max.yaml -i /path/to/model -w ./work -o ./out/3.5bpw -b 3.5 -d 0
```

## 5. Speculative drafters (`draft` and `mtp`)

- **Standalone DFlash-2 drafters (`pack-llama draft`)**: detects `DFlashDraftModel`, `DFlash2DraftModel`, `DFlashLagunaForCausalLM`, and `MuseGlimmerAssistantModel`, pins selector/norm/conv glue to 16-bit, builds a reusable target-coupled cache, applies post-RMSNorm subspace `.svh` ridge polish, and runs a live `tau` benchmark. Supports batch lists (`-b 3.0,4.0,6.0,8.0`) and `--dry-run`.
- **Embedded DFly2 / DFly2-LC MTP (`pack-llama mtp`)**: detects active `dfly_num_hidden_layers > 0` (respecting `dfly_num_hidden_layers: 0` disable flags), pins `final_norm`, `confidence_head`, and `slot_scale` to BF16, calibrates exact `H_in` and `logit_correction.down_proj` `H_out` over 24 held-out prompts, solves a marginal-KL integer recipe, and applies zero-regression gated `.svh` ridge polish. Requires `exllamav3 >= 1.7.6`.

## 6. Polishing an already-finished stock EXL3 quant

You cannot retroactively run Stage 4 encoder hooks on packed trellis weights, but you can recover quality with `pack-llama polish` using the BF16 base model as teacher:

```bash
# <= 3.0 bpw: Stage 5 autograd scale + norm polish (skewed FKL / top-K CAKLD, val-gated)
pack-llama polish -o /path/to/stock-3.0bpw -i /path/to/bf16 -b 3.0 --mode auto -d 0

# > 3.0 bpw: < 4 GB closed-form diagonal ridge svh polish (val-MSE gated)
pack-llama polish -o /path/to/stock-4.0bpw -i /path/to/bf16 -b 4.0 --mode ridge -d 0
```

Pass `-cd cal_trace.safetensors` to polish in the same domain as an SC checkpoint.

## 7. Reading the 1-line receipt

At the end of every run, `pack-llama` prints a receipt to `stderr` (keeping `stdout` pure JSON):

```text
[pack-llama] receipt: recipe=user hout_diag=0 eh14=0 kron=0+288 vo=52 polish=ridge(ridge_improved) warnings=0
```

- `recipe`: `user`, `two_level_milp`, `adjoint_milp`, `moe_hybrid_0vram`, or `static_fallback`.
- `hout_diag`: count of heuristic `hout_diag` files used when `--adjoint-alloc` is enabled (`0` by default with 2-sided `-hess`).
- `eh14`: tensors processed by Sinkhorn-Fisher `(e/h)^1/4` regularization (`0` when `salience_suh: false`).
- `kron`: `single+batch` tensors accepted by `H_out`-weighted Kronecker refit.
- `vo`: attention blocks balanced by diagonal `V <-> O`.
- `polish`: chosen mode and outcome (`ridge_improved`, `no_improving_blocks`, `disabled`, etc.).
- `warnings`: non-zero means a step was degraded or skipped; check `[pack-llama] WARNING:` lines above.

## 8. Quick troubleshooting

- **`yaqa collect` on tight host RAM (e.g. 64 to 70 GiB)**: `pack-llama yaqa collect` automatically reads `MemAvailable` and either lowers `flush_rows` or splits targets into multiple passes, skipping completed `.safetensors` files on resume. Override manually with `--max-ram-gb 48` or pass `--no-resume` to recompute.
- **2-sided YAQA flags**: prefer `--out-scales auto -hreg 0.10` with `-hess <hout_dir>`; only enable `--one-sided-hout` (`-h1`) if you explicitly want one-sided LDLQ.
- **OOM or tight RAM on a 30B+ model**: use `--effort fast --polish ridge` (or `--config configs/low_vram_24gb.yaml`).
- **`sc` cannot find `sc_trace.py`**: pass `--exllamav3-dir /path/to/exllamav3` (a cloned checkout, not just a wheel).
- **Resuming an interrupted run**: re-run the exact same command with `-r`.
- **Multi-GPU host where GPU 0 is busy**: pass `-d 1` (respected by `yaqa`, conversion, polish, and `sc_measure.py`).
