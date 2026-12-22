# pack-llama

`pack-llama` hooks into [ExLlamaV3](https://github.com/turboderp-org/exllamav3) conversion to push low-bitrate quality further while still exporting unmodified stock `mul1` checkpoints. Every model loads directly in stock `exllamav3`, TabbyAPI, and text-generation-webui with the same VRAM and native inference speed.

## What it changes

- **Bit allocation**: measures block-level KL and `H_in * W^2 * H_out` Fisher sensitivity across decoder linears, then solves a discrete HiGHS MILP under the target bitrate with SwiGLU `K_gate == K_up` lockstep.
- **Encoder hooks**: applies pre-Hadamard Sinkhorn-Fisher `(e/h)^1/4` channel scaling, trait-gated diagonal `V <-> O` whitening, `H_out`-weighted Kronecker scale refit, and FP16 gauge balancing during `convert.py`.
- **Post-quant polish**: tunes `suh`/`svh` and RMSNorm scales against the BF16 teacher using softcap-aware skewed forward KL (log-Huber + confidence weighting) and gradient-guided FP16 ULP snapping, gated strictly on held-out validation KL.
- **Stock contract check**: verifies `mul1` codebook layout, fused-kernel lockstep, and shard integrity before publishing.

## Muse-Glimmer-1.5-30B

| BPW | VRAM | wiki2 mean KL (vs stock) | self-gen mean KL (vs stock) |
| :---: | :---: | :--- | :--- |
| 2.5 | 8.3 GiB | 0.0655 vs 0.0850 (-22.9%) | 0.1461 vs 0.1852 (-21.1%) |
| 3.0 | 9.7 GiB | 0.0331 vs 0.0431 (-23.3%) | 0.0765 vs 0.0942 (-18.8%) |
| 3.5 | 11.5 GiB | 0.0187 vs 0.0230 (-18.8%) | 0.0409 vs 0.0483 (-15.2%) |
| 4.0 | 13.0 GiB | 0.0103 vs 0.0122 (-15.3%) | 0.0233 vs 0.0265 (-11.9%) |

Stock baselines use unmodified `exllamav3 1.7.5` (`-hb 6 -cr 250 --out_scales auto -cb mul1`). `wiki2`: `32x2048` vs BF16 (PPL `6.56`); `self-gen`: `qbench_prompts.py` BF16 trace (`14` rows, `25,204` output tokens, general + literature + tools, PPL `1.59`). Calibrated with `standard_cal_data` + `FineWeb-Edu` held-out gates.

## Usage

```bash
pip install -e .
```

```bash
# Drop-in standalone (auto hout_diag + MILP recipe + auto polish + feature receipt)
pack-llama quant -i /path/to/model -w ./work -o ./out/model-3.5bpw -b 3.5 -d 0

# Stack cleanly on an existing SC recipe and trace (preserves recipe head_bits)
pack-llama quant -i /path/to/model -w ./work -o ./out/model-sc -rcp sc.yaml -cd sc_trace.safetensors -d 0

# Optional overrides: --no-auto-hout, --polish off|ridge|fast|full|deep, -hb 6
pack-llama doctor
pack-llama polish --out-dir ./out/model-3.0bpw --bits 3.0 --mode fast
pack-llama eval ./out/model-3.5bpw --base-config /path/to/model/config.json
```

## Tests

```bash
pytest -q && ruff check src tests
```

## License

MIT.
