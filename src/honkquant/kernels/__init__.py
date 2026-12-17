"""FR5: Mojo 1.3 NVIDIA GPU kernel suite with transparent stock-CUDA / PyTorch fallback."""

from .dispatch import (
    backend_info,
    exl3_bwd_dx_dsuh_dsvh,
    fwht_2d_128,
    fwht_128,
    fwht_sign_search,
    pcg_solve,
    syrk_upper,
)

__all__ = [
    "backend_info",
    "exl3_bwd_dx_dsuh_dsvh",
    "fwht_128",
    "fwht_2d_128",
    "fwht_sign_search",
    "pcg_solve",
    "syrk_upper",
]
