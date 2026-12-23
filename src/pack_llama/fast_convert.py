"""Drop-in accelerated wrapper around ExLlamaV3 `convert_model` with bit-exact 2-sided YAQA hooks.

Usage:
    python -m pack_llama.fast_convert -i <model> -w <work> -o <out> [convert.py args...]

Environment variables:
    PACK_LLAMA_RIBBON_M       Ribbon width in 16-row tiles (default: 16)
    PACK_LLAMA_LOUT_CACHE     Optional directory for cross-bitrate packed L_out caching
    PACK_LLAMA_REFIT_CHUNK    Chunk width for refit_scales (default: 32768)
"""

from __future__ import annotations

import os
import sys

from pack_llama.fast_2sided import install_fast_2sided_hooks, remove_fast_2sided_hooks


def main() -> None:
    from exllamav3.conversion import convert_model
    from exllamav3.modules.quant.exl3_lib import quantize as exl3_quant_mod

    ribbon_m = int(os.environ.get("PACK_LLAMA_RIBBON_M", "16"))
    lout_cache = os.environ.get("PACK_LLAMA_LOUT_CACHE") or None
    vision_cache = os.environ.get("PACK_LLAMA_VISION_CACHE") or None
    refit_chunk = int(os.environ.get("PACK_LLAMA_REFIT_CHUNK", "32768"))

    handle = install_fast_2sided_hooks(
        exl3_quant_mod,
        convert_model,
        ribbon_width=ribbon_m,
        lout_cache_dir=lout_cache,
        vision_cache_dir=vision_cache,
        refit_chunk=refit_chunk,
    )
    print(
        f" -- [pack-llama] fast_2sided hooks active (ribbon_M={ribbon_m}, "
        f"refit_chunk={refit_chunk}, lout_cache={lout_cache or 'off'}, "
        f"vision_cache={vision_cache or 'off'})",
        flush=True,
    )
    try:
        parsed = convert_model.parser.parse_args(sys.argv[1:])
        in_args, job_state, ok, err = convert_model.prepare(parsed)
        if not ok:
            print(f" !! Error: {err}", file=sys.stderr, flush=True)
            sys.exit(1)
        convert_model.main(in_args, job_state)
    finally:
        remove_fast_2sided_hooks(handle)


if __name__ == "__main__":
    sys.exit(main())
