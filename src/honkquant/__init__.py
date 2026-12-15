"""HonkQuant: zero-fork EXL3 quantization, minimax Auto-SC, PV-EXL3 polish, and verification."""

from .specs import DiagReport, GpuInfo, HostProfile, ModelTopology, RungPlan

__version__ = "0.1.0"
__all__ = ["DiagReport", "GpuInfo", "HostProfile", "ModelTopology", "RungPlan", "__version__"]
