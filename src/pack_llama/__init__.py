"""pack-llama: stock-compatible EXL3 quantization, optimal bit allocation, and verification."""

from .specs import (
    ArchTrait,
    DiagReport,
    GpuInfo,
    HostProfile,
    LayerGeometry,
    ModelTopology,
    RungPlan,
)

__version__ = "2.1.0"
__all__ = [
    "ArchTrait",
    "DiagReport",
    "GpuInfo",
    "HostProfile",
    "LayerGeometry",
    "ModelTopology",
    "RungPlan",
    "__version__",
]
