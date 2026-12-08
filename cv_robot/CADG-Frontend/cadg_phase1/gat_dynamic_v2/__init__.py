"""Format-v7 fast/slow temporal motion head."""

__version__ = "3.0.0-pipeline-rc1"

from .model import FastSlowTemporalMotionGAT
from .temporal_features import (
    FAST_TEMPORAL_FEATURE_NAMES,
    TEMPORAL_FEATURE_NAMES,
    MotionLabel,
    TemporalObservation,
    build_fast_temporal_features,
    build_motion_label,
    build_temporal_features,
)

__all__ = [
    "FastSlowTemporalMotionGAT",
    "FAST_TEMPORAL_FEATURE_NAMES",
    "TEMPORAL_FEATURE_NAMES",
    "MotionLabel",
    "TemporalObservation",
    "build_fast_temporal_features",
    "build_motion_label",
    "build_temporal_features",
    "__version__",
]
