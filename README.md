# pack-llama v2.0

Post-training EXL3 quantization toolkit that hooks into `exllamav3` conversion while exporting unmodified stock `exllamav3` (`mul1`) checkpoints. Exported models load directly in stock `exllamav3`, TabbyAPI, and text-generation-webui with no custom fork or runtime kernels required.

## 6-Stage Pipeline

| Stage | Modules | Function |
| :--- | :--- | :--- |
| 1. Inspect | `traits.py`, `geometry.py` | Detects architectural traits and streaming weight geometry at 0 VRAM, auto-pinning sensitive layers to BF16/FP32. |
| 2. Allocate | `allocate.py` | Solves joint HiGHS MILP bit allocation with SwiGLU `K_gate == K_up` lockstep, GA-EB calibration anchoring, and bitrate-calibrated structural floors. |
| 3. Capture | `hessian.py`, `calibrate.py` | Builds packed FP32 Hessians with Ledoit-Wolf QIS / Kish-OAS shrinkage, `EB_Shared` shrinkage on MoE `gate_proj`/`up_proj`, and Kronecker-CoreQ coupling (`<= 3.5 bpw`). |
| 4. Encode | `encode.py`, `cuda_patch.py` | Applies trait-gated `V <-> O` whitening, Cauchy-Schwarz `suh` init, pre-LDL Block-16 `hot_first` ordering, 2-sided Kronecker Viterbi v2, and 2-round `H_out`-coupled `su`/`sv` refit. |
| 5. Polish | `polish.py` | Opt-in post-refit scale polish (`D-Fisher TR` + RoCo router invariance + held-out `qbench` rollback gate), strictly gated to `bpw < 3.5`. |
| 6. Verify & Publish | `contract.py`, `verify.py`, `publish.py` | Validates the stock `exllamav3` binary contract, runs diagnostic and super-weight gates, renders two-table model cards, and uploads via Xet. |

Default calibration uses the Zero-Gen `80/20` static multi-domain pack with a decoupled cold-expert supplemental pass (`--stock-cal` forces pure stock calibration).

## Installation

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[xet,dev]"
```

## CLI Quickstart

```bash
# Inspect host GPUs, RAM, /dev/shm, exllamav3, and Xet readiness
pack-llama doctor

# Stage 1: inspect model traits and weight geometry (0 VRAM)
pack-llama inspect --model /path/to/base-model --out profile.json

# Stages 2-4 + contract check (default Zero-Gen 80/20 + cold-expert calibration)
pack-llama quant \
  --model /path/to/base-model \
  --work-dir ./work \
  --out-dir ./out/Model-EXL3-4.00bpw \
  --bits 4.0 \
  --devices 0

# Force pure stock calibration
pack-llama quant \
  --model /path/to/base-model \
  --work-dir ./work \
  --out-dir ./out/Model-EXL3-4.00bpw \
  --bits 4.0 \
  --stock-cal

# Stage 5: opt-in polish for sub-3.5 bpw checkpoints
pack-llama polish --out-dir ./out/Model-EXL3-3.00bpw --bits 3.0 --mode fast

# Stage 6: verify stock exllamav3 export contract and diagnostics
pack-llama eval ./out/Model-EXL3-4.00bpw --base-config /path/to/base-model/config.json

# Upload to Hugging Face (defaults to PackLlama/<Model>-EXL3-<bpw>bpw)
pack-llama publish \
  --out-dir ./out/Model-EXL3-4.00bpw \
  --model-name MyModel \
  --bits 4.0
```

## Stock `exllamav3` Compatibility

Every exported checkpoint is verified against the unmodified stock `exllamav3` contract:

- Uses the standard `mul1` EXL3 codebook and binary safetensors layout.
- Enforces `MultiLinear` lockstep (`K_gate == K_up`, matching Q/K/V groups) so fused CUDA kernels stay active.
- Rejects illegal synthetic `.bias` tensors on fused projections and routed MoE experts.
- Stamps `pack_llama_v2` provenance into `quantization_config.json` without altering stock loader fields.

## Development

```bash
ruff check src tests
pytest -q
```

## License

MIT.
