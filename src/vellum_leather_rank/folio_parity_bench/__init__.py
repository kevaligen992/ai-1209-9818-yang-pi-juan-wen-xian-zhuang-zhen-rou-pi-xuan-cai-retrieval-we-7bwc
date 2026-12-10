"""Parity verifier across partition regimes and tracemalloc linear-memory bench."""

from .contracts import (
    BenchMetrics,
    DeliveryOverheadReport,
    FolioParityError,
    MemoryProbeReport,
    ParityModeResult,
    ParityVerificationReport,
)
from .service import (
    FolioParityBenchService,
    generate_synthetic_pool,
)

__all__ = [
    "BenchMetrics",
    "DeliveryOverheadReport",
    "FolioParityBenchService",
    "FolioParityError",
    "MemoryProbeReport",
    "ParityModeResult",
    "ParityVerificationReport",
    "generate_synthetic_pool",
]
