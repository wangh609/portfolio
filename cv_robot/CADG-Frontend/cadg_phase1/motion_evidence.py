from __future__ import annotations

import csv
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .types import Observation


@dataclass
class ObjectMotionEvidenceConfig:
    enabled: bool = True
    window_frames: int = 8
    minimum_window_support: int = 4
    minimum_features_per_object: int = 3
    minimum_track_weight: float = 0.20
    track_mapping_lifetime_seconds: float = 1.10
    target_feature_support: int = 12
    evidence_center_mps: float = 0.0038
    evidence_scale_mps: float = 0.00075
    maximum_abs_evidence: float = 2.5
    memory_decay: float = 0.50
    missing_decay: float = 0.99
    initial_dynamic_probability: float = 0.10
    classification_probability: float = 0.45


@dataclass(frozen=True)
class ObjectMotionEstimate:
    object_id: int
    frame_id: int
    timestamp: float
    instantaneous_speed_mps: float
    window_speed_mps: float
    velocity_x_mps: float
    velocity_y_mps: float
    velocity_z_mps: float
    direction_coherence: float
    feature_support: int
    window_support: int
    dynamic_probability: float
    confidence: float
    evidence_available: bool


@dataclass(frozen=True)
class _TrackSample:
    frame_id: int
    timestamp: float
    position: np.ndarray
    object_id: int


class ObjectMotionEvidence:
    """Robust multi-scale motion evidence attached to inferred object IDs."""

    def __init__(self, config: ObjectMotionEvidenceConfig | None = None):
        self.config = config or ObjectMotionEvidenceConfig()
        self.config.window_frames = max(1, int(self.config.window_frames))
        self.config.minimum_window_support = max(
            1, min(
                self.config.window_frames,
                int(self.config.minimum_window_support),
            ),
        )
        self.config.minimum_features_per_object = max(
            1, int(self.config.minimum_features_per_object)
        )
        self.config.target_feature_support = max(
            self.config.minimum_features_per_object,
            int(self.config.target_feature_support),
        )
        self.config.evidence_scale_mps = max(
            1e-6, float(self.config.evidence_scale_mps)
        )
        self.config.maximum_abs_evidence = max(
            0.1, float(self.config.maximum_abs_evidence)
        )
        self.config.memory_decay = float(np.clip(self.config.memory_decay, 0.0, 1.0))
        self.config.missing_decay = float(np.clip(self.config.missing_decay, 0.0, 1.0))
        self.config.initial_dynamic_probability = float(np.clip(
            self.config.initial_dynamic_probability, 1e-4, 1.0 - 1e-4
        ))
        self.config.classification_probability = float(np.clip(
            self.config.classification_probability, 1e-4, 1.0 - 1e-4
        ))
        self.reset()

    @staticmethod
    def _logit(probability: float) -> float:
        value = float(np.clip(probability, 1e-4, 1.0 - 1e-4))
        return math.log(value) - math.log1p(-value)

    @staticmethod
    def _sigmoid(value: float) -> float:
        value = float(np.clip(value, -30.0, 30.0))
        return 1.0 / (1.0 + math.exp(-value))

    def reset(self) -> None:
        self.previous_tracks: dict[int, _TrackSample] = {}
        self.velocity_windows: dict[
            int, deque[tuple[int, np.ndarray, int]]
        ] = {}
        self.state_log_odds: dict[int, float] = {}
        self.latest: dict[int, ObjectMotionEstimate] = {}
        self.history: list[dict] = []

    def _mapped_object(
        self,
        track_id: int,
        timestamp: float,
        track_objects: dict[int, tuple[int, float, float]],
    ) -> int:
        mapping = track_objects.get(int(track_id))
        if mapping is None:
            return 0
        object_id, weight, evidence_time = mapping
        if weight < self.config.minimum_track_weight or (
            timestamp - evidence_time > self.config.track_mapping_lifetime_seconds
        ):
            return 0
        return int(object_id)

    def update(
        self,
        frame_id: int,
        timestamp: float,
        observations: list[Observation],
        track_objects: dict[int, tuple[int, float, float]],
        active_object_ids: set[int],
        visible_object_ids: set[int],
    ) -> dict[int, ObjectMotionEstimate]:
        if not self.config.enabled:
            self.latest = {}
            return {}
        vectors: dict[int, list[np.ndarray]] = defaultdict(list)
        current_tracks: dict[int, _TrackSample] = {}
        for observation in observations:
            object_id = self._mapped_object(
                observation.track_id, timestamp, track_objects
            )
            sample = _TrackSample(
                frame_id=int(frame_id), timestamp=float(timestamp),
                position=observation.world_point.copy(), object_id=object_id,
            )
            current_tracks[int(observation.track_id)] = sample
            previous = self.previous_tracks.get(int(observation.track_id))
            if (
                object_id <= 0
                or observation.gat_dynamic_probability < 0.0
                or previous is None
                or previous.frame_id != frame_id - 1
                or previous.object_id != object_id
            ):
                continue
            elapsed = timestamp - previous.timestamp
            if elapsed <= 0.0:
                continue
            vectors[object_id].append(
                (observation.world_point - previous.position) / elapsed
            )
        self.previous_tracks = current_tracks

        initial_log_odds = self._logit(
            self.config.initial_dynamic_probability
        )
        estimates: dict[int, ObjectMotionEstimate] = {}
        all_objects = set(active_object_ids)
        inactive = set(self.state_log_odds) - all_objects
        for object_id in inactive:
            self.state_log_odds.pop(object_id, None)
            self.velocity_windows.pop(object_id, None)
        for object_id in sorted(all_objects):
            object_vectors = vectors.get(object_id, [])
            instantaneous_speed = 0.0
            feature_support = len(object_vectors)
            if feature_support >= self.config.minimum_features_per_object:
                robust_velocity = np.median(
                    np.asarray(object_vectors, np.float64), axis=0
                )
                instantaneous_speed = float(np.linalg.norm(robust_velocity))
                window = self.velocity_windows.setdefault(
                    object_id, deque(maxlen=self.config.window_frames)
                )
                window.append((frame_id, robust_velocity, feature_support))
            window = self.velocity_windows.get(object_id, deque())
            while window and window[0][0] < frame_id - self.config.window_frames + 1:
                window.popleft()
            available = (
                object_id in visible_object_ids
                and len(window) >= self.config.minimum_window_support
            )
            window_velocity = np.zeros(3, np.float64)
            direction_coherence = 0.0
            window_speed = 0.0
            if available:
                velocities = np.asarray([value[1] for value in window], np.float64)
                speeds = np.linalg.norm(velocities, axis=1)
                window_velocity = np.mean(velocities, axis=0)
                mean_speed = float(np.mean(speeds))
                direction_coherence = (
                    float(np.linalg.norm(window_velocity)) / mean_speed
                    if mean_speed > 1e-12 else 0.0
                )
                direction_coherence = float(np.clip(
                    direction_coherence, 0.0, 1.0
                ))
                window_speed = float(np.median(speeds)) * direction_coherence
            window_support = len(window)
            support = sum(value[2] for value in window)
            target = self.config.target_feature_support * max(1, window_support)
            confidence = (
                min(1.0, support / target)
                * min(1.0, window_support / self.config.window_frames)
                if available else 0.0
            )
            prior = self.state_log_odds.get(object_id, initial_log_odds)
            if available:
                evidence = (
                    window_speed - self.config.evidence_center_mps
                ) / self.config.evidence_scale_mps
                evidence = float(np.clip(
                    evidence,
                    -self.config.maximum_abs_evidence,
                    self.config.maximum_abs_evidence,
                ))
                calibrated = self._logit(
                    self.config.classification_probability
                ) + evidence
                # Support gates decide whether a measurement exists.  Applying
                # confidence again here double-attenuated valid evidence in
                # v1.5.1, especially for fast objects with short tracks.
                measurement = calibrated
                posterior = (
                    self.config.memory_decay * prior
                    + (1.0 - self.config.memory_decay) * measurement
                )
            else:
                posterior = (
                    self.config.missing_decay * prior
                    + (1.0 - self.config.missing_decay) * initial_log_odds
                )
            posterior = float(np.clip(posterior, -12.0, 12.0))
            self.state_log_odds[object_id] = posterior
            estimate = ObjectMotionEstimate(
                object_id=object_id, frame_id=frame_id, timestamp=timestamp,
                instantaneous_speed_mps=instantaneous_speed,
                window_speed_mps=window_speed,
                velocity_x_mps=float(window_velocity[0]),
                velocity_y_mps=float(window_velocity[1]),
                velocity_z_mps=float(window_velocity[2]),
                direction_coherence=direction_coherence,
                feature_support=feature_support,
                window_support=window_support,
                dynamic_probability=self._sigmoid(posterior),
                confidence=confidence,
                evidence_available=available,
            )
            estimates[object_id] = estimate
            self.history.append({
                "frame_id": frame_id, "timestamp": timestamp,
                "object_id": object_id,
                "instantaneous_speed_mps": instantaneous_speed,
                "window_speed_mps": window_speed,
                "velocity_x_mps": estimate.velocity_x_mps,
                "velocity_y_mps": estimate.velocity_y_mps,
                "velocity_z_mps": estimate.velocity_z_mps,
                "direction_coherence": direction_coherence,
                "feature_support": feature_support,
                "window_support": window_support,
                "dynamic_probability": estimate.dynamic_probability,
                "confidence": confidence,
                "evidence_available": int(available),
            })
        self.latest = estimates
        return estimates

    def report(self) -> dict:
        available = [value for value in self.latest.values() if value.evidence_available]
        return {
            "enabled": self.config.enabled,
            "method": "object_velocity_coherence_with_confirming_probability_memory",
            "window_frames": self.config.window_frames,
            "minimum_window_support": self.config.minimum_window_support,
            "minimum_features_per_object": self.config.minimum_features_per_object,
            "evidence_center_mps": self.config.evidence_center_mps,
            "classification_probability": self.config.classification_probability,
            "probability_calibration": "direct_measurement_no_confidence_attenuation",
            "objects_with_current_evidence": len(available),
            "history_rows": len(self.history),
        }

    def export(self, output: Path) -> None:
        if not self.history:
            return
        path = output / "object_motion_evidence.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)
