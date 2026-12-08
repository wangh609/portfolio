from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np


class MotionState(IntEnum):
    STATIC = 0
    MOVING = 1
    TEMPORARILY_STOPPED = 2
    UNKNOWN = 3
    DISAPPEARED = 4


@dataclass
class Evidence:
    track_id: int
    timestamp: float
    association_probability: float = 0.5
    gat_dynamic_probability: float = -1.0
    motion_probability: float = 0.5
    neighborhood_risk_probability: float = 0.5
    visibility_quality: float = 1.0
    depth_quality: float = 1.0


@dataclass
class Estimate:
    track_id: int
    timestamp: float
    state_probability: np.ndarray = field(
        default_factory=lambda: np.asarray((0.7, 0.05, 0.05, 0.2, 0.0), np.float64)
    )
    dynamic_probability: float = 0.1
    confidence: float = 0.0
    state: MotionState = MotionState.UNKNOWN


@dataclass
class UPRMConfig:
    gat_weight: float = 1.0
    motion_weight: float = 0.8
    neighborhood_weight: float = 0.25
    minimum_reliability: float = 0.1
    maximum_abs_log_likelihood: float = 4.0
    static_threshold: float = 0.20
    dynamic_threshold: float = 0.45
    disappear_after_visible_misses: int = 4


TRANSITION = np.asarray((
    (0.982, 0.005, 0.003, 0.010, 0.000),
    (0.010, 0.820, 0.120, 0.050, 0.000),
    (0.055, 0.140, 0.770, 0.035, 0.000),
    (0.180, 0.180, 0.040, 0.590, 0.010),
    (0.000, 0.000, 0.000, 0.080, 0.920),
), np.float64)


class UPRM:
    """Five-state Bayesian memory, ported from models/uprm_v2."""

    def __init__(self, config: UPRMConfig | None = None):
        self.config = config or UPRMConfig()
        self.config.minimum_reliability = min(1.0, max(0.0, self.config.minimum_reliability))
        self.config.maximum_abs_log_likelihood = max(
            0.25, self.config.maximum_abs_log_likelihood
        )
        self.config.disappear_after_visible_misses = max(
            1, self.config.disappear_after_visible_misses
        )
        self.entries: dict[int, tuple[Estimate, int]] = {}

    @staticmethod
    def _clamp(value: float) -> float:
        return min(1.0 - 1e-4, max(1e-4, value if math.isfinite(value) else 0.5))

    @classmethod
    def _logit(cls, value: float) -> float:
        probability = cls._clamp(value)
        return math.log(probability) - math.log(1.0 - probability)

    @staticmethod
    def _normalize(probability: np.ndarray) -> np.ndarray:
        probability = np.maximum(0.0, probability)
        total = float(np.sum(probability))
        if total <= 1e-12:
            return np.asarray((0.25, 0.15, 0.10, 0.50, 0.0), np.float64)
        return probability / total

    def _predict(self, estimate: Estimate, timestamp: float) -> Estimate:
        probability = self._normalize(estimate.state_probability @ TRANSITION)
        return Estimate(
            track_id=estimate.track_id,
            timestamp=timestamp,
            state_probability=probability,
            dynamic_probability=estimate.dynamic_probability,
            confidence=estimate.confidence,
            state=estimate.state,
        )

    def update(self, evidence: Evidence) -> Estimate:
        if evidence.track_id in self.entries:
            prior, _ = self.entries[evidence.track_id]
        else:
            prior = Estimate(evidence.track_id, evidence.timestamp)
        posterior = self._predict(prior, evidence.timestamp)
        association = self._clamp(evidence.association_probability)
        quality = math.sqrt(
            self._clamp(evidence.visibility_quality) * self._clamp(evidence.depth_quality)
        )
        reliability = max(self.config.minimum_reliability, association * quality)
        llr = self.config.motion_weight * self._logit(evidence.motion_probability)
        if evidence.gat_dynamic_probability >= 0.0:
            llr += self.config.gat_weight * self._logit(evidence.gat_dynamic_probability)
        llr += self.config.neighborhood_weight * self._logit(
            evidence.neighborhood_risk_probability
        )
        llr = reliability * min(
            self.config.maximum_abs_log_likelihood,
            max(-self.config.maximum_abs_log_likelihood, llr),
        )
        probability = posterior.state_probability.copy()
        probability[0] *= math.exp(-0.65 * llr)
        probability[1] *= math.exp(0.85 * llr)
        probability[2] *= math.exp(0.20 * abs(llr))
        probability[3] *= math.exp(-0.15 * abs(llr))
        probability[4] = 0.0
        probability = self._normalize(probability)
        posterior.state_probability = probability
        posterior.dynamic_probability = float(np.clip(probability[1] + probability[2], 0.0, 1.0))
        posterior.confidence = float(np.clip(reliability * (1.0 - probability[3]), 0.0, 1.0))
        posterior.state = MotionState(int(np.argmax(probability)))
        self.entries[evidence.track_id] = (posterior, 0)
        return posterior

    def mark_missed(self, track_id: int, timestamp: float, expected_visible: bool) -> Estimate:
        if track_id not in self.entries:
            return self.update(Evidence(track_id, timestamp))
        prior, misses = self.entries[track_id]
        posterior = self._predict(prior, timestamp)
        if expected_visible:
            misses += 1
            if misses >= self.config.disappear_after_visible_misses:
                probability = posterior.state_probability.copy()
                probability[4] += 0.65
                probability[:3] *= 0.35
                posterior.state_probability = self._normalize(probability)
        posterior.dynamic_probability = min(
            1.0, float(posterior.state_probability[1] + posterior.state_probability[2])
        )
        posterior.state = MotionState(int(np.argmax(posterior.state_probability)))
        self.entries[track_id] = (posterior, misses)
        return posterior

    def get(self, track_id: int) -> Estimate | None:
        entry = self.entries.get(track_id)
        return entry[0] if entry else None

    def reset(self) -> None:
        self.entries.clear()

