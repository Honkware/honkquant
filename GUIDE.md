# pack-llama Guide

Practical reference for running `pack-llama` on any GPU without guessing flags.

## 1. Which command should I use?

| Goal | Command |
| :--- | :--- |
| Best general quant from BF16 | `pack-llama quant -i <bf16> -w <work> -o <out> -b 3.5 -d 0` |
| Stack on existing stock SC files | `pack-llama quant -i <bf16> -w <work> -o <out> -rcp sc.yaml -cd cal_trace.safetensors -d 0` |
| Make an SC quant from scratch | `pack-llama sc -i <bf16> -w <work> -o <out> -b 3.5 -d 0` |
| Touch up an already-finished stock EXL3 quant | `pack-llama polish -o <quant> -i <bf16> -b 3.0 -d 0` |
| Check flags & VRAM/RAM before running | Add `--dry-run` to `quant` or `sc` |

**Tip:** Passing `-rcp sc.yaml -cd cal_trace.safetensors` to `quant` keeps your recipe's bitrates and `head_bits`, measures `hout_diag` in-domain on `cal_trace.safetensors` (respecting `lengths` so padding tokens never leak), runs all Stage 4 encoder hooks, and runs polish on the same trace.

## 2. Effort profiles (`--effort`)

One knob picks the quality vs memory trade-off. Explicit flags (`-rcp`, `-hb`, `--polish`, `--no-auto-hout`) always override the preset.

| Profile | Extra VRAM/RAM beyond stock | Allocation & `hout_diag` | Polish (`--polish auto`) |
| :--- | :--- | :--- | :--- |
| `fast` | None | Skips BF16 `hout_diag`; uses 0-VRAM MoE hybrid / launch recipe | Off (override with `--polish ridge`) |
| `standard` *(default)* | BF16 size + ~4 GB resident, or 1 layer + head (~8 GB VRAM, ~4 GB RAM) layer-streamed | 1-pass `hout_diag` + Fisher MILP (auto layer-streamed on 24 GB GPUs; keeps user `-rcp`) | `<= 3.0`: Stage 5 `fast` (ridge fallback); `> 3.0`: ridge |
| `max` *(alias `high`)* | BF16 size + ~4 GB resident, or 1 layer + head (~8 GB VRAM, ~4 GB RAM) layer-streamed | Auto-builds `probe_2.5bpw` + `block_kl.json` + `hout_diag` once (auto layer-streamed on 24 GB GPUs; reused across bitrates) for two-level MILP; keeps user `-rcp` if passed | `<= 3.0`: Stage 5 `full` (128 steps); `> 3.0`: ridge |

**Preflight guardrail:** Before loading weights, `pack-llama` reads safetensors headers (0 VRAM) and checks free GPU VRAM + available RAM. If the full BF16 checkpoint does not fit in GPU VRAM, `standard` and `max` automatically switch to exact layer-streamed `hout_diag` and `block_kl` (streaming 1 BF16 layer at a time onto the GPU, enabling full `standard`/`max` runs on 24 GB GPUs such as an RTX 4090 for 30B-70B models). If even 1 layer + `lm_head` cannot fit, it prints a `[pack-llama] note:` line and degrades cleanly instead of OOMing mid-run.

## 3. Reusing `-w` safely across bitrates

You can point `2.5`, `3.0`, `3.5`, and `4.0 bpw` runs at the same `-w ./work` folder:

- Per-bitrate `exllamav3` conversion scratch is isolated under `-w/convert_<bpw>bpw/`, so runs do not collide on `args.json`. (Existing legacy `-w/args.json` jobs still resume cleanly.)
- `hout_diag/` is tagged with `_meta.json` recording the calibration source (`stock` vs exact `cal_data` file), so a stock cache is never silently reused on an SC run.
- `pack-llama sc` caches `cal_trace.safetensors` and `noise_attrib.json` under `-w/sc/` (or `--sc-dir`), so extra bitrates only re-run the 2-second `sc_optimize.py` step + conversion.

## 4. Configs and reproducibility

Every finished `pack-llama quant` run writes `out_dir/pack_llama_run.yaml` with the resolved settings, replay command, and hook receipt.

Three presets ship in `configs/`:

- `configs/glimmer_max.yaml`: settings for our max-quality Glimmer profile (`effort: max`, `head_bits: 6`, full hooks).
- `configs/low_vram_24gb.yaml`: single-24GB safe template (`effort: fast`, `polish.mode: ridge`).
- `configs/sc_stack.yaml`: template for stacking on stock SC (`head_bits: null` so the recipe's `head_bits` is preserved).

Precedence is strictly: built-in defaults < `--effort` < `--config` < explicit CLI flags.

```bash
pack-llama quant --config configs/glimmer_max.yaml -i /path/to/model -w ./work -o ./out/3.5bpw -b 3.5 -d 0
```

## 5. Polishing an already-finished stock EXL3 quant

You cannot retroactively run Stage 4 encoder hooks on packed trellis weights, but you can recover quality with `pack-llama polish` using the BF16 base model as teacher:

```bash
# <= 3.0 bpw: Stage 5 autograd scale + norm polish (skewed FKL, val-gated)
pack-llama polish -o /path/to/stock-3.0bpw -i /path/to/bf16 -b 3.0 --mode auto -d 0

# > 3.0 bpw: < 4 GB closed-form diagonal ridge svh polish (val-MSE gated)
pack-llama polish -o /path/to/stock-4.0bpw -i /path/to/bf16 -b 4.0 --mode ridge -d 0
```

Pass `-cd cal_trace.safetensors` to polish in the same domain as an SC checkpoint.

## 6. Reading the 1-line receipt

At the end of every run, `pack-llama` prints a receipt to `stderr` (keeping `stdout` pure JSON):

```text
[pack-llama] receipt: recipe=user hout_diag=416 eh14=128 kron=0+288 vo=52 polish=ridge(ridge_improved) warnings=0
```

- `recipe`: `user`, `two_level_milp`, `adjoint_milp`, `moe_hybrid_0vram`, or `static_fallback`.
- `hout_diag`: count of `.safetensors` files used by YAQA (`-h1 --out_scales yaqa`).
- `eh14`: tensors processed by Sinkhorn-Fisher `(e/h)^1/4` regularization.
- `kron`: `single+batch` tensors accepted by `H_out`-weighted Kronecker refit.
- `vo`: attention blocks balanced by diagonal `V <-> O`.
- `polish`: chosen mode and outcome (`ridge_improved`, `no_improving_blocks`, `disabled`, etc.).
- `warnings`: non-zero means a step was degraded or skipped; check `[pack-llama] WARNING:` lines above.

## 7. Quick troubleshooting

- **OOM or tight RAM on a 30B+ model**: use `--effort fast --polish ridge` (or `--config configs/low_vram_24gb.yaml`).
- **`sc` cannot find `sc_trace.py`**: pass `--exllamav3-dir /path/to/exllamav3` (a cloned checkout, not just a wheel).
- **Resuming an interrupted run**: re-run the exact same command with `-r`.
- **Multi-GPU host where GPU 0 is busy**: pass `-d 1` (respected by `hout_diag`, conversion, polish, and `sc_measure.py`).
