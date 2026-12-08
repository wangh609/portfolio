"""Causal motion semantics for movable foreground object beliefs.

Every predicted foreground object is treated as movable by ontology. The
learned head therefore answers only whether the object is moving *now*; it does
not assign a permanent static/dynamic identity. Persistent instance identity
is owned exclusively by ``ObjectBeliefManager``.

Only direct track-to-object provenance contributes evidence. Expensive AABB
geometry fallback is intentionally absent from the real-time path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Hashable, Mapping, Sequence

import numpy as np


class MotionState(str, Enum):
    UNKNOWN = "unknown"
    TEMPORARILY_STATIONARY = "temporarily_stationary"
    MOVING = "moving"
    RESTARTING = "restarting"
    REVERSING = "reversing"
    UNCERTAIN = "uncertain"
    OCCLUDED = "occluded"


@dataclass(frozen=True)
class MotionSample:
    motion_probability: float
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    weight: float = 1.0
    source: str = "track"


@dataclass(frozen=True)
class SemanticMotionConfig:
    # Validation-calibrated provisional threshold. It stays frozen in C1.
    motion_on_threshold: float = 0.5671071672594058
    motion_off_threshold: float = 0.45
    temporary_stationary_confirmation_frames: int = 4
    minimum_support: int = 3
    minimum_speed_mps: float = 0.02
    reversal_cosine_threshold: float = -0.25

    def validate(self) -> None:
        values = (self.motion_on_threshold, self.motion_off_threshold)
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            raise ValueError("Probability thresholds must be finite values in [0, 1]")
        if self.motion_off_threshold >= self.motion_on_threshold:
            raise ValueError("motion_off_threshold must be lower than motion_on_threshold")
        if self.temporary_stationary_confirmation_frames < 1 or self.minimum_support < 1:
            raise ValueError("Frame and support counts must be positive")
        if self.minimum_speed_mps < 0.0:
            raise ValueError("minimum_speed_mps must be non-negative")
        if not -1.0 <= self.reversal_cosine_threshold <= 1.0:
            raise ValueError("reversal_cosine_threshold must be in [-1, 1]")


@dataclass(frozen=True)
class AggregatedMotionEvidence:
    object_id: Hashable
    frame_id: int
    support: int
    motion_probability: float
    object_is_movable: bool
    ever_observed_moving: bool
    motion_state: MotionState
    last_observed_state: MotionState
    evidence_available: bool
    evidence_source: str
    uncertainty: float
    velocity: tuple[float, float, float]
    direction_cosine: float | None
    state_changed: bool

    @property
    def dynamic_probability(self) -> float:
        """Compatibility alias: this is current motion, never object identity."""
        return self.motion_probability

    @property
    def window_speed_mps(self) -> float:
        return float(np.linalg.norm(np.asarray(self.velocity, np.float64)))

    @property
    def confidence(self) -> float:
        if not self.evidence_available:
            return 0.0
        return min(1.0, self.support / 12.0)


@dataclass
class _MotionMemory:
    physical_state: MotionState = MotionState.UNKNOWN
    last_observed_state: MotionState = MotionState.UNKNOWN
    ever_observed_moving: bool = False
    low_motion_frames: int = 0
    last_motion_probability: float = 0.5
    last_velocity: np.ndarray | None = None


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    data = np.asarray(values, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if data.ndim != 1 or mass.shape != data.shape or not len(data):
        raise ValueError("weighted_median expects non-empty one-dimensional arrays")
    valid = np.isfinite(data) & np.isfinite(mass) & (mass > 0.0)
    if not np.any(valid):
        raise ValueError("weighted_median has no finite positive-weight samples")
    data, mass = data[valid], mass[valid]
    order = np.argsort(data, kind="stable")
    data, mass = data[order], mass[order]
    cutoff = 0.5 * float(np.sum(mass))
    index = int(np.searchsorted(np.cumsum(mass), cutoff, side="left"))
    return float(data[min(index, len(data) - 1)])


class SemanticMotionAdapter:
    """Aggregate motion evidence without creating a permanent motion identity."""

    def __init__(self, config: SemanticMotionConfig | None = None):
        self.config = config or SemanticMotionConfig()
        self.config.validate()
        self._memory: dict[Hashable, _MotionMemory] = {}

    def reset(self, object_id: Hashable | None = None) -> None:
        if object_id is None:
            self._memory.clear()
        else:
            self._memory.pop(object_id, None)

    @staticmethod
    def _valid_samples(samples: Sequence[MotionSample]) -> list[MotionSample]:
        result = []
        for sample in samples:
            velocity = np.asarray(sample.velocity, dtype=np.float64)
            if (
                math.isfinite(sample.motion_probability)
                and math.isfinite(sample.weight)
                and sample.weight > 0.0
                and velocity.shape == (3,)
                and np.isfinite(velocity).all()
                and sample.source == "track"
            ):
                result.append(sample)
        return result

    def _unmeasured(
        self,
        object_id: Hashable,
        frame_id: int,
        memory: _MotionMemory,
        *,
        visible: bool,
        support: int,
    ) -> AggregatedMotionEvidence:
        state = MotionState.UNCERTAIN if visible else MotionState.OCCLUDED
        if memory.last_observed_state == MotionState.UNKNOWN and visible:
            state = MotionState.UNKNOWN
        previous = memory.physical_state
        memory.physical_state = state
        return AggregatedMotionEvidence(
            object_id=object_id,
            frame_id=int(frame_id),
            support=int(support),
            motion_probability=memory.last_motion_probability,
            object_is_movable=True,
            ever_observed_moving=memory.ever_observed_moving,
            motion_state=state,
            last_observed_state=memory.last_observed_state,
            evidence_available=False,
            evidence_source="prediction" if memory.last_observed_state != MotionState.UNKNOWN else "none",
            uncertainty=1.0,
            velocity=(0.0, 0.0, 0.0),
            direction_cosine=None,
            state_changed=state != previous,
        )

    def update(
        self,
        object_id: Hashable,
        frame_id: int,
        samples: Sequence[MotionSample],
        *,
        visible: bool = True,
    ) -> AggregatedMotionEvidence:
        memory = self._memory.setdefault(object_id, _MotionMemory())
        valid = self._valid_samples(samples)
        if not visible or len(valid) < self.config.minimum_support:
            return self._unmeasured(
                object_id, frame_id, memory, visible=visible, support=len(valid)
            )

        weights = [sample.weight for sample in valid]
        motion_probability = weighted_median(
            [np.clip(sample.motion_probability, 0.0, 1.0) for sample in valid],
            weights,
        )
        velocity = np.asarray([
            weighted_median([sample.velocity[axis] for sample in valid], weights)
            for axis in range(3)
        ], dtype=np.float64)

        previous_state = memory.physical_state
        previous_observed = memory.last_observed_state
        previous_base = (
            MotionState.MOVING
            if previous_observed in (MotionState.RESTARTING, MotionState.REVERSING)
            else previous_observed
        )
        direction_cosine = None
        speed = float(np.linalg.norm(velocity))
        if memory.last_velocity is not None:
            old_speed = float(np.linalg.norm(memory.last_velocity))
            if speed >= self.config.minimum_speed_mps and old_speed >= self.config.minimum_speed_mps:
                direction_cosine = float(
                    np.dot(velocity, memory.last_velocity) / (speed * old_speed)
                )

        if motion_probability >= self.config.motion_on_threshold:
            memory.low_motion_frames = 0
            memory.ever_observed_moving = True
            if previous_base == MotionState.TEMPORARILY_STATIONARY:
                new_state = MotionState.RESTARTING
            elif (
                previous_base == MotionState.MOVING
                and direction_cosine is not None
                and direction_cosine <= self.config.reversal_cosine_threshold
            ):
                new_state = MotionState.REVERSING
            else:
                new_state = MotionState.MOVING
        elif motion_probability <= self.config.motion_off_threshold:
            memory.low_motion_frames += 1
            if (
                memory.low_motion_frames
                >= self.config.temporary_stationary_confirmation_frames
            ):
                new_state = MotionState.TEMPORARILY_STATIONARY
            elif previous_base == MotionState.UNKNOWN:
                new_state = MotionState.UNKNOWN
            else:
                new_state = MotionState.UNCERTAIN
        else:
            memory.low_motion_frames = 0
            new_state = (
                previous_base
                if previous_base in (
                    MotionState.MOVING, MotionState.TEMPORARILY_STATIONARY
                )
                else MotionState.UNCERTAIN
            )

        memory.physical_state = new_state
        memory.last_observed_state = new_state
        memory.last_motion_probability = motion_probability
        if speed >= self.config.minimum_speed_mps:
            memory.last_velocity = velocity.copy()
        return AggregatedMotionEvidence(
            object_id=object_id,
            frame_id=int(frame_id),
            support=len(valid),
            motion_probability=motion_probability,
            object_is_movable=True,
            ever_observed_moving=memory.ever_observed_moving,
            motion_state=new_state,
            last_observed_state=new_state,
            evidence_available=True,
            evidence_source="track",
            uncertainty=max(0.0, 1.0 - min(1.0, len(valid) / 12.0)),
            velocity=tuple(float(value) for value in velocity),
            direction_cosine=direction_cosine,
            state_changed=new_state != previous_state,
        )


class ObjectSemanticMotion:
    """Attach direct tracked motion evidence to persistent ObjectBelief IDs."""

    def __init__(self, config: SemanticMotionConfig | None = None):
        self.config = config or SemanticMotionConfig()
        self.adapter = SemanticMotionAdapter(self.config)
        self.latest: dict[int, AggregatedMotionEvidence] = {}
        self.history: list[dict] = []
        self.source_totals = {"track": 0}

    def reset(self) -> None:
        self.adapter.reset()
        self.latest = {}
        self.history = []
        self.source_totals = {"track": 0}

    def update(
        self,
        frame_id: int,
        observations: Sequence[object],
        track_objects: Mapping[int, tuple[int, float, float]],
        object_beliefs: Mapping[int, object],
    ) -> dict[int, AggregatedMotionEvidence]:
        grouped: dict[int, list[MotionSample]] = {}
        source_counts: dict[int, int] = {}
        for observation in observations:
            mapping = track_objects.get(int(observation.track_id))
            if mapping is None:
                continue
            object_id, track_weight, _ = mapping
            if int(object_id) not in object_beliefs:
                continue
            motion = float(getattr(observation, "gat_dynamic_probability", -1.0))
            if motion < 0.0:
                continue
            velocity = tuple(float(value) for value in observation.world_velocity_mps)
            grouped.setdefault(int(object_id), []).append(MotionSample(
                motion_probability=motion,
                velocity=velocity,
                weight=max(
                    1e-4,
                    float(observation.association_probability) * float(track_weight),
                ),
                source="track",
            ))
            source_counts[int(object_id)] = source_counts.get(int(object_id), 0) + 1
            self.source_totals["track"] += 1

        estimates = {}
        for object_id, belief in sorted(object_beliefs.items()):
            visible = getattr(belief.visibility_state, "value", belief.visibility_state) == "visible"
            estimate = self.adapter.update(
                int(object_id), int(frame_id), grouped.get(int(object_id), ()), visible=visible
            )
            estimates[int(object_id)] = estimate
            self.history.append({
                "frame_id": int(frame_id),
                "object_id": int(object_id),
                "support": estimate.support,
                "track_support": source_counts.get(int(object_id), 0),
                "object_is_movable": 1,
                "ever_observed_moving": int(estimate.ever_observed_moving),
                "instantaneous_motion_probability": estimate.motion_probability,
                "motion_state": estimate.motion_state.value,
                "last_observed_state": estimate.last_observed_state.value,
                "evidence_available": int(estimate.evidence_available),
                "evidence_source": estimate.evidence_source,
                "uncertainty": estimate.uncertainty,
                "velocity_x_mps": estimate.velocity[0],
                "velocity_y_mps": estimate.velocity[1],
                "velocity_z_mps": estimate.velocity[2],
                "direction_cosine": estimate.direction_cosine,
                "state_changed": int(estimate.state_changed),
            })
        self.latest = estimates
        return estimates

    def export(self, output) -> None:
        if not self.history:
            return
        import csv
        from pathlib import Path
        path = Path(output) / "object_semantic_motion.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)

    def report(self) -> dict:
        return {
            "enabled": True,
            "semantic_contract": "movable_object_current_motion_v2",
            "grouping": "predicted_object_belief_id_direct_track_only",
            "motion_on_threshold": self.config.motion_on_threshold,
            "motion_off_threshold": self.config.motion_off_threshold,
            "temporary_stationary_confirmation_frames": (
                self.config.temporary_stationary_confirmation_frames
            ),
            "minimum_support": self.config.minimum_support,
            "geometry_fallback_enabled": False,
            "legacy_identity_output_used": False,
            "source_totals": dict(self.source_totals),
            "history_rows": len(self.history),
        }
