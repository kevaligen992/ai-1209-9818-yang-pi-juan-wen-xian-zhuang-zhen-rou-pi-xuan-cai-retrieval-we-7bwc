"""Offset-shifted centered feature alignment and mismatch confidence scaling."""

from .contracts import (
    CohortStats,
    FeatureMoment,
    NormalizedHideFeature,
    TannageNormConfig,
    TannageNormError,
)
from .service import (
    FEATURE_NAMES,
    FEATURE_TOLERANCES,
    TannageFeatNormService,
    safe_mismatch_confidence,
)

__all__ = [
    "CohortStats",
    "FEATURE_NAMES",
    "FEATURE_TOLERANCES",
    "FeatureMoment",
    "NormalizedHideFeature",
    "TannageFeatNormService",
    "TannageNormConfig",
    "TannageNormError",
    "safe_mismatch_confidence",
]
