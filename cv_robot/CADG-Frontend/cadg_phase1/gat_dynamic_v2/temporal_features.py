"""Runtime-computable temporal features and frame-wise motion labels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


TEMPORAL_FEATURE_NAMES = (
    "log_delta_time_s",
    "image_velocity_u_normalized",
    "image_velocity_v_normalized",
    "depth_velocity_mps",
    "world_velocity_x_mps",
    "world_velocity_y_mps",
    "world_velocity_z_mps",
    "world_speed_mps",
    "direction_coherence",
    "log_temporal_support",
    "association_confidence",
    "temporal_missing",
)


FAST_TEMPORAL_FEATURE_NAMES = (
    "fast_log_delta_time_s",
    "fast_image_velocity_u_normalized",
    "fast_image_velocity_v_normalized",
    "fast_depth_velocity_mps",
    "fast_world_velocity_x_mps",
    "fast_world_velocity_y_mps",
    "fast_world_velocity_z_mps",
    "fast_world_speed_mps",
    "fast_association_confidence",
    "fast_temporal_missing",
    "fast_to_slow_speed_log_ratio",
    "fast_to_slow_direction_cosine",
)

TRANSITION_NONE = 0
TRANSITION_RESTART = 1
TRANSITION_REVERSAL = 2


@dataclass(frozen=True)
class TemporalObservation:
    timestamp: float
    pixel_u: float
    pixel_v: float
    depth_m: float
    world_xyz: tuple[float, float, float]
    association_confidence: float


@dataclass(frozen=True)
class MotionLabel:
    moving_label: float
    moving_label_valid: bool
    reason: str


def build_temporal_features(
    current: TemporalObservation,
    history: Sequence[TemporalObservation],
    *,
    image_width: float = 640.0,
    image_height: float = 480.0,
    maximum_history: int = 4,
) -> np.ndarray:
    samples = []
    for previous in list(history)[-maximum_history:]:
        dt = float(current.timestamp - previous.timestamp)
        if not math.isfinite(dt) or dt <= 1e-6:
            continue
        world_velocity = (
            np.asarray(current.world_xyz, dtype=np.float64)
            - np.asarray(previous.world_xyz, dtype=np.float64)
        ) / dt
        samples.append((
            dt,
            (current.pixel_u - previous.pixel_u) / (image_width * dt),
            (current.pixel_v - previous.pixel_v) / (image_height * dt),
            (current.depth_m - previous.depth_m) / dt,
            *world_velocity.tolist(),
            float(np.linalg.norm(world_velocity)),
            min(current.association_confidence, previous.association_confidence),
        ))
    if not samples:
        result = np.zeros(len(TEMPORAL_FEATURE_NAMES), dtype=np.float32)
        result[-1] = 1.0
        return result
    matrix = np.asarray(samples, dtype=np.float64)
    median = np.median(matrix, axis=0)
    velocities = matrix[:, 4:7]
    speeds = np.linalg.norm(velocities, axis=1)
    moving = speeds > 1e-8
    if np.any(moving):
        directions = velocities[moving] / speeds[moving, None]
        coherence = float(np.linalg.norm(np.mean(directions, axis=0)))
    else:
        coherence = 0.0
    return np.asarray([
        math.log1p(max(0.0, float(median[0]))),
        median[1], median[2], median[3],
        median[4], median[5], median[6], median[7],
        coherence,
        math.log1p(len(samples)),
        float(np.median(matrix[:, 8])),
        0.0,
    ], dtype=np.float32)


def build_fast_temporal_features(
    current: TemporalObservation,
    history: Sequence[TemporalObservation],
    slow_features: np.ndarray,
    *,
    image_width: float = 640.0,
    image_height: float = 480.0,
) -> np.ndarray:
    """Build an adjacent-frame motion residual that is not coherence-gated.

    The slow feature contract deliberately remains unchanged.  This fast contract
    uses only the most recent observation, so a direction reversal or restart is
    visible before a four-frame robust window has settled.
    """
    result = np.zeros(len(FAST_TEMPORAL_FEATURE_NAMES), dtype=np.float32)
    if not history:
        result[9] = 1.0
        return result
    previous = history[-1]
    dt = float(current.timestamp - previous.timestamp)
    if not math.isfinite(dt) or dt <= 1e-6:
        result[9] = 1.0
        return result
    fast_velocity = (
        np.asarray(current.world_xyz, dtype=np.float64)
        - np.asarray(previous.world_xyz, dtype=np.float64)
    ) / dt
    fast_speed = float(np.linalg.norm(fast_velocity))
    slow_velocity = np.asarray(slow_features[4:7], dtype=np.float64)
    slow_speed = float(np.linalg.norm(slow_velocity))
    direction_cosine = 0.0
    if fast_speed > 1e-8 and slow_speed > 1e-8:
        direction_cosine = float(np.dot(fast_velocity, slow_velocity) / (fast_speed * slow_speed))
        direction_cosine = float(np.clip(direction_cosine, -1.0, 1.0))
    result[:] = np.asarray([
        math.log1p(dt),
        (current.pixel_u - previous.pixel_u) / (image_width * dt),
        (current.pixel_v - previous.pixel_v) / (image_height * dt),
        (current.depth_m - previous.depth_m) / dt,
        *fast_velocity.tolist(),
        fast_speed,
        min(current.association_confidence, previous.association_confidence),
        0.0,
        math.log1p(fast_speed / max(0.01, slow_speed)),
        direction_cosine,
    ], dtype=np.float32)
    return result


def classify_motion_transition(
    *,
    previous_state: str | None,
    current_velocity: Sequence[float],
    recent_confirmed_velocity: Sequence[float] | None,
    positive_speed_mps: float = 0.02,
    reversal_cosine_threshold: float = -0.25,
) -> int:
    """Classify the first confirmed frame of a restart or direction reversal."""
    current = np.asarray(current_velocity, dtype=np.float64)
    current_speed = float(np.linalg.norm(current))
    if current_speed < positive_speed_mps:
        return TRANSITION_NONE
    if previous_state == "paused":
        return TRANSITION_RESTART
    if recent_confirmed_velocity is None:
        return TRANSITION_NONE
    recent = np.asarray(recent_confirmed_velocity, dtype=np.float64)
    recent_speed = float(np.linalg.norm(recent))
    if recent_speed < positive_speed_mps:
        return TRANSITION_NONE
    cosine = float(np.dot(current, recent) / (current_speed * recent_speed))
    if cosine <= reversal_cosine_threshold:
        return TRANSITION_REVERSAL
    return TRANSITION_NONE


def build_motion_label(
    *,
    schedule_motion_enabled: bool,
    schedule_state: str,
    physical_speed_mps: float,
    positive_speed_mps: float = 0.02,
) -> MotionLabel:
    if not schedule_motion_enabled:
        return MotionLabel(0.0, True, "temporarily_stationary_foreground")
    if schedule_state == "paused":
        return MotionLabel(0.0, True, "scheduled_pause")
    if schedule_state != "moving":
        return MotionLabel(0.0, False, "unknown_schedule_state")
    if physical_speed_mps >= positive_speed_mps:
        return MotionLabel(1.0, True, "confirmed_motion")
    return MotionLabel(0.0, False, "natural_turnaround_ambiguous")
