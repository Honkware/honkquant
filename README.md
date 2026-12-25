# pack-llama

`pack-llama` hooks into [ExLlamaV3](https://github.com/turboderp-org/exllamav3) conversion to push low-bitrate quality further while still exporting unmodified stock `mul1` checkpoints. Every model loads directly in stock `exllamav3 >= 1.7.6`, TabbyAPI, and text-generation-webui with the same VRAM and native inference speed.

## What it changes

- **Bit allocation & SC**: solves a two-level Block-KL / shaped Fisher HiGHS MILP under the target bitrate (with SwiGLU `K_gate == K_up` lockstep, GDP3 split coupling, uniform MoE expert coupling, and NoPE floors), plus cached `pack-llama sc` using an 85/15 SC + general calibration mix.
- **2-sided YAQA & encoder hooks**: accelerates two-sided LDLQ with bit-exact ribbon-buffered 2-factor kernels (`fast_2sided`), provides RAM-auto-batched `pack-llama yaqa` Hessian collection and blending (`--out-scales auto -hreg 0.10`), and runs low-kurtosis sign search, trait-gated diagonal `V <-> O` whitening, `H_out`-weighted Kronecker scale refit, and FP16 gauge balancing during `convert.py`.
- **Post-quant polish**: runs softcap-aware skewed-FKL / top-K CAKLD autograd scale polish (with optional disk teacher cache) at `<= 3.0 bpw` and `< 4 GB` closed-form block ridge `.svh` polish at `> 3.0 bpw`, strictly gated on held-out validation loss.
- **Speculative drafters (`draft` & `mtp`)**: quantizes standalone DFlash-2 drafters (`pack-llama draft`, target-coupled cache, 16-bit selector/conv glue, post-RMSNorm subspace `.svh` polish, live `tau` bench) and embedded DFly2 / DFly2-LC MTP heads (`pack-llama mtp`, native in `exllamav3 >= 1.7.6`).
- **Multi-bitrate ladders & preflight**: supports `-b 2.5,3.0,3.5,4.0` batch ladders sharing cached Engram tables (`ngram_K*.safetensors`), `L_out`/vision caches, and auto scratch cleanup, with 0-VRAM safetensors header preflight, reproducible `pack_llama_run.yaml`, a 1-line hook receipt, and `mul1` contract verification.

## Muse-Glimmer-1.5-30B

| BPW | VRAM | wiki2 mean KL (vs stock) | self-gen mean KL (vs stock) |
| :---: | :---: | :--- | :--- |
| 2.5 | 8.3 GiB | 0.0655 vs 0.0850 (-22.9%) | 0.1461 vs 0.1852 (-21.1%) |
| 3.0 | 9.7 GiB | 0.0331 vs 0.0431 (-23.3%) | 0.0765 vs 0.0942 (-18.8%) |
| 3.5 | 11.5 GiB | 0.0187 vs 0.0230 (-18.8%) | 0.0409 vs 0.0483 (-15.2%) |
| 4.0 | 13.0 GiB | 0.0103 vs 0.0122 (-15.3%) | 0.0233 vs 0.0265 (-11.9%) |

Stock baselines use unmodified `exllamav3 1.7.5` (`-hb 6 -cr 250 --out_scales auto -cb mul1`). `wiki2`: `32x2048` vs BF16 (PPL `6.56`); `self-gen`: `qbench_prompts.py` BF16 trace (`14` rows, `25,204` output tokens, general + literature + tools, PPL `1.59`).

## Quickstart

```bash
pip install -e ".[adjoint]"
```

```bash
# Default standalone quant (or pass -b 2.5,3.0,3.5,4.0 for a shared-cache ladder)
pack-llama quant -i /path/to/model -w ./work -o ./out/model-3.5bpw -b 3.5 -d 0

# Preview the preflight plan without touching the GPU
pack-llama quant -i /path/to/model -w ./work -o ./out/model-3.5bpw -b 3.5 -d 0 --dry-run

# Collect 2-sided YAQA Hessians (auto-batched to host RAM) and stack on an SC recipe
pack-llama yaqa collect -i /path/to/model -cd cal_trace.safetensors -o ./work/hout -d 0,1
pack-llama quant --config configs/sc_stack.yaml -i /path/to/model -w ./work -o ./out/model-sc -rcp sc.yaml -cd cal_trace.safetensors -hess ./work/hout -d 0

# Full SC from scratch (caches trace + sensitivity in ./work/sc/ across bitrates)
pack-llama sc -i /path/to/model -w ./work -o ./out/model-sc-3.5bpw -b 3.5 -d 0

# Standalone DFlash-2 drafter quantization and embedded DFly2-LC MTP optimization
pack-llama draft -i /path/to/drafter --target /path/to/target -w ./work -o ./out/draft-6bpw -b 6.0 -d 0
pack-llama mtp -i /path/to/model_with_dfly -w ./work/mtp -o ./out/mtp.safetensors -b 4.0

# Reproducible Glimmer max profile
pack-llama quant --config configs/glimmer_max.yaml -i /path/to/model -w ./work -o ./out/glimmer-3.5bpw -b 3.5 -d 0
```

See [GUIDE.md](GUIDE.md) for `--effort` profiles, hardware sizing, YAQA Hessian collection/blending, speculative drafters, polishing existing stock quants, and reading the feature receipt. Presets live in [configs/](configs/).

## Tests

```bash
pytest -q && ruff check src tests
```

## Attribution

If you publish quants built with `pack-llama`, feel free to add a badge to your model card:

[![pack-llama](https://img.shields.io/badge/quantized_with-pack--llama-c63010?style=for-the-badge&labelColor=14120e)](https://github.com/Honkware/pack-llama) [![pack-llama](https://img.shields.io/badge/quantized_with-pack--llama-c63010?style=flat-square&labelColor=14120e)](https://github.com/Honkware/pack-llama)

```markdown
<!-- Header / full-size badge -->
[![pack-llama](https://img.shields.io/badge/quantized_with-pack--llama-c63010?style=for-the-badge&labelColor=14120e)](https://github.com/Honkware/pack-llama)

<!-- Compact badge -->
[![pack-llama](https://img.shields.io/badge/quantized_with-pack--llama-c63010?style=flat-square&labelColor=14120e)](https://github.com/Honkware/pack-llama)
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
