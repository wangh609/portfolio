from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .types import (
    CameraIntrinsics,
    LifecycleState,
    ObjectBelief,
    Primitive,
    PrimitiveBelief,
    RgbdFrame,
)


@dataclass
class AnalyticDualLoopConfig:
    """Configuration for the model-prediction/visual-correction observer."""

    # Opt in explicitly so pre-v1.6 configurations preserve their behaviour.
    enabled: bool = False
    maximum_prediction_seconds: float = 0.50
    depth_patch_radius_pixels: int = 3
    occlusion_depth_margin_m: float = 0.030
    maximum_depth_residual_m: float = 0.080
    residual_huber_m: float = 0.025
    maximum_translation_correction_m: float = 0.060
    colour_scale: float = 80.0
    normal_scale_degrees: float = 45.0
    minimum_object_support: int = 1
    minimum_correction_gain: float = 0.25
    maximum_correction_gain: float = 0.90
    velocity_update_gain: float = 0.45
    adaptive_innovation_start_m: float = 0.006
    adaptive_innovation_full_m: float = 0.014
    fast_motion_start_mps: float = 0.030
    fast_motion_full_mps: float = 0.100
    visible_measurement_passthrough: bool = True
    prediction_velocity_retention: float = 0.50
    nominal_frame_period_seconds: float = 1.0 / 15.0
    uncertainty_floor_m: float = 0.005
    uncertainty_ceiling_m: float = 0.30


@dataclass
class PrimitivePrediction:
    primitive_id: int
    object_id: int
    prior_centroid: np.ndarray
    prior_minimum: np.ndarray
    prior_maximum: np.ndarray
    prior_velocity: np.ndarray
    prior_normal: np.ndarray
    prior_rgb: np.ndarray
    predicted_centroid: np.ndarray
    projected_pixel: tuple[float, float] | None
    predicted_depth: float
    observed_depth: float
    depth_residual: float
    in_view: bool
    occluded: bool


@dataclass
class ObjectPrediction:
    object_id: int
    prior_position: np.ndarray
    predicted_position: np.ndarray
    prior_velocity: np.ndarray
    prior_uncertainty: float
    prior_dynamic_probability: float
    prior_motion_speed_mps: float
    prior_motion_confidence: float
    elapsed: float


@dataclass
class DualLoopPrediction:
    frame_id: int
    timestamp: float
    elapsed: float
    primitives: dict[int, PrimitivePrediction] = field(default_factory=dict)
    objects: dict[int, ObjectPrediction] = field(default_factory=dict)


@dataclass
class DualLoopObjectEstimate:
    frame_id: int
    timestamp: float
    object_id: int
    prior_position: np.ndarray
    predicted_position: np.ndarray
    measured_position: np.ndarray
    corrected_position: np.ndarray
    innovation: np.ndarray
    corrected_velocity: np.ndarray
    corrected_uncertainty: float
    correction_gain: float
    adaptive_gain_factor: float
    confidence: float
    residual_direction_coherence: float
    primitive_support: int
    projected_support: int
    reprojection_rmse_pixels: float
    depth_rmse_m: float
    surface_angle_mean_degrees: float
    evidence_available: bool
    state_source: str
    prediction_velocity_retention: float
    corrected_primitive_positions: dict[int, np.ndarray] = field(default_factory=dict)


class AnalyticDualLoop:
    """Known-pose forward prediction plus measured-surface correction.

    The module never consumes simulator labels.  It predicts persistent object
    and primitive state in the world frame, projects that state through the
    measured camera pose, and robustly fuses current same-identity primitive
    measurements.  It deliberately outputs state corrections instead of robot
    actions.
    """

    def __init__(
        self,
        camera: CameraIntrinsics,
        config: AnalyticDualLoopConfig | None = None,
    ):
        self.camera = camera
        self.config = config or AnalyticDualLoopConfig()
        self.last_timestamp: float | None = None
        self.history: list[dict] = []
        self.latest: dict[int, DualLoopObjectEstimate] = {}
        self.total_primitive_predictions = 0
        self.total_primitive_matches = 0
        self.total_projected_predictions = 0

    def reset(self) -> None:
        self.__init__(self.camera, self.config)

    @staticmethod
    def _copy_vector(value: np.ndarray) -> np.ndarray:
        return np.asarray(value, np.float64).reshape(3).copy()

    def _depth_metres(self, frame: RgbdFrame) -> np.ndarray:
        depth = frame.depth.astype(np.float64, copy=False)
        if frame.depth.dtype == np.uint16:
            depth = depth / self.camera.depth_scale
        return depth

    def _project(
        self, frame: RgbdFrame, world_point: np.ndarray
    ) -> tuple[tuple[float, float] | None, float]:
        camera_from_world = np.linalg.inv(frame.world_from_camera)
        camera = camera_from_world @ np.append(world_point, 1.0)
        if not np.isfinite(camera).all() or camera[2] <= 1e-6:
            return None, float("nan")
        pixel = (
            self.camera.fx * camera[0] / camera[2] + self.camera.cx,
            self.camera.fy * camera[1] / camera[2] + self.camera.cy,
        )
        height, width = frame.depth.shape
        if not (0.0 <= pixel[0] < width and 0.0 <= pixel[1] < height):
            return None, float(camera[2])
        return (float(pixel[0]), float(pixel[1])), float(camera[2])

    def _depth_at(
        self, frame: RgbdFrame, depth_metres: np.ndarray,
        pixel: tuple[float, float] | None,
    ) -> float:
        if pixel is None:
            return float("nan")
        height, width = depth_metres.shape
        x = int(np.clip(round(pixel[0]), 0, width - 1))
        y = int(np.clip(round(pixel[1]), 0, height - 1))
        radius = max(0, int(self.config.depth_patch_radius_pixels))
        patch = depth_metres[
            max(0, y - radius):min(height, y + radius + 1),
            max(0, x - radius):min(width, x + radius + 1),
        ]
        valid = patch[
            np.isfinite(patch)
            & (patch >= self.camera.minimum_depth)
            & (patch <= self.camera.maximum_depth)
        ]
        return float(np.median(valid)) if len(valid) else float("nan")

    def predict(
        self,
        frame: RgbdFrame,
        primitive_beliefs: dict[int, PrimitiveBelief],
        object_beliefs: dict[int, ObjectBelief],
    ) -> DualLoopPrediction:
        timestamp = float(frame.timestamp)
        raw_elapsed = (
            max(0.0, timestamp - self.last_timestamp)
            if self.last_timestamp is not None else 0.0
        )
        elapsed = min(raw_elapsed, max(0.0, self.config.maximum_prediction_seconds))
        self.last_timestamp = timestamp
        result = DualLoopPrediction(frame.frame_id, timestamp, elapsed)
        if not self.config.enabled:
            return result

        depth_metres = self._depth_metres(frame)
        for object_id, belief in object_beliefs.items():
            if not belief.primitive_ids:
                continue
            observer_prior = self.latest.get(int(object_id))
            prior_position = self._copy_vector(
                observer_prior.corrected_position
                if observer_prior is not None else belief.pose[:3, 3]
            )
            prior_velocity = self._copy_vector(
                observer_prior.corrected_velocity
                if observer_prior is not None else belief.velocity
            )
            prior_uncertainty = float(
                observer_prior.corrected_uncertainty
                if observer_prior is not None else belief.uncertainty
            )
            result.objects[int(object_id)] = ObjectPrediction(
                object_id=int(object_id),
                prior_position=prior_position,
                predicted_position=prior_position + prior_velocity * elapsed,
                prior_velocity=prior_velocity,
                prior_uncertainty=prior_uncertainty,
                prior_dynamic_probability=float(belief.dynamic_probability),
                prior_motion_speed_mps=float(belief.motion_speed_mps),
                prior_motion_confidence=float(belief.motion_confidence),
                elapsed=elapsed,
            )

        for primitive_id, belief in primitive_beliefs.items():
            if belief.lifecycle_state == LifecycleState.REMOVED:
                continue
            object_prediction = result.objects.get(int(belief.object_id))
            displacement = (
                object_prediction.predicted_position - object_prediction.prior_position
                if object_prediction is not None
                else self._copy_vector(belief.velocity) * elapsed
            )
            predicted_centroid = self._copy_vector(belief.centroid) + displacement
            pixel, predicted_depth = self._project(frame, predicted_centroid)
            observed_depth = self._depth_at(frame, depth_metres, pixel)
            depth_residual = (
                observed_depth - predicted_depth
                if np.isfinite(observed_depth) and np.isfinite(predicted_depth)
                else float("nan")
            )
            occluded = bool(
                np.isfinite(depth_residual)
                and depth_residual < -self.config.occlusion_depth_margin_m
            )
            result.primitives[int(primitive_id)] = PrimitivePrediction(
                primitive_id=int(primitive_id),
                object_id=int(belief.object_id),
                prior_centroid=self._copy_vector(belief.centroid),
                prior_minimum=self._copy_vector(belief.minimum),
                prior_maximum=self._copy_vector(belief.maximum),
                prior_velocity=self._copy_vector(belief.velocity),
                prior_normal=self._copy_vector(belief.mean_normal),
                prior_rgb=self._copy_vector(belief.mean_rgb),
                predicted_centroid=predicted_centroid,
                projected_pixel=pixel,
                predicted_depth=predicted_depth,
                observed_depth=observed_depth,
                depth_residual=depth_residual,
                in_view=pixel is not None,
                occluded=occluded,
            )
        self.total_primitive_predictions += len(result.primitives)
        self.total_projected_predictions += sum(
            value.in_view for value in result.primitives.values()
        )
        return result

    @staticmethod
    def _normal_angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
        first_norm = float(np.linalg.norm(first))
        second_norm = float(np.linalg.norm(second))
        if first_norm <= 1e-9 or second_norm <= 1e-9:
            return 0.0
        cosine = float(np.clip(
            abs(float(np.dot(first, second))) / (first_norm * second_norm),
            0.0, 1.0,
        ))
        return float(np.degrees(np.arccos(cosine)))

    @staticmethod
    def _weighted_mean(values: list[np.ndarray], weights: list[float]) -> np.ndarray:
        array = np.asarray(values, np.float64)
        weight = np.asarray(weights, np.float64)
        if not len(array) or float(np.sum(weight)) <= 1e-12:
            return np.zeros(3, np.float64)
        return np.average(array, axis=0, weights=weight)

    @staticmethod
    def _clip_vector(value: np.ndarray, maximum_norm: float) -> np.ndarray:
        result = np.asarray(value, np.float64).copy()
        norm = float(np.linalg.norm(result))
        if maximum_norm > 0.0 and norm > maximum_norm:
            result *= maximum_norm / norm
        return result

    def _missing_velocity_retention(self, elapsed: float) -> float:
        """Convert per-frame damping to a sampling-rate-independent factor."""
        per_frame = float(np.clip(
            self.config.prediction_velocity_retention, 0.0, 1.0
        ))
        nominal = max(1e-6, float(self.config.nominal_frame_period_seconds))
        return float(per_frame ** (max(0.0, elapsed) / nominal))

    def correct(
        self,
        frame: RgbdFrame,
        current_primitives: list[Primitive],
        prediction: DualLoopPrediction,
        current_objects: dict[int, ObjectBelief],
    ) -> dict[int, DualLoopObjectEstimate]:
        if not self.config.enabled:
            self.latest = {}
            return {}

        current_by_id = {
            int(value.primitive_id): value for value in current_primitives
        }
        residuals: dict[int, list[np.ndarray]] = defaultdict(list)
        weights: dict[int, list[float]] = defaultdict(list)
        reprojections: dict[int, list[float]] = defaultdict(list)
        depths: dict[int, list[float]] = defaultdict(list)
        angles: dict[int, list[float]] = defaultdict(list)
        projected_support: dict[int, int] = defaultdict(int)

        for primitive_id, prior in prediction.primitives.items():
            object_id = int(prior.object_id)
            if object_id <= 0 or object_id not in prediction.objects:
                continue
            if prior.in_view:
                projected_support[object_id] += 1
            current = current_by_id.get(primitive_id)
            if current is None:
                continue
            residual = self._copy_vector(current.centroid) - prior.predicted_centroid
            residual_norm = float(np.linalg.norm(residual))
            huber_weight = (
                min(1.0, self.config.residual_huber_m / residual_norm)
                if residual_norm > 1e-12 else 1.0
            )
            colour_distance = float(np.linalg.norm(current.mean_rgb - prior.prior_rgb))
            colour_weight = math.exp(-0.5 * (
                colour_distance / max(1e-6, self.config.colour_scale)
            ) ** 2)
            angle = self._normal_angle_degrees(current.mean_normal, prior.prior_normal)
            normal_weight = math.exp(-0.5 * (
                angle / max(1e-6, self.config.normal_scale_degrees)
            ) ** 2)
            association = max(
                0.20,
                float(np.clip(
                    max(current.association_confidence, current.confidence),
                    0.0, 1.0,
                )),
            )
            depth_weight = 0.5
            if np.isfinite(prior.depth_residual):
                depth_weight = math.exp(-0.5 * (
                    abs(prior.depth_residual)
                    / max(1e-6, self.config.maximum_depth_residual_m)
                ) ** 2)
                depths[object_id].append(abs(prior.depth_residual))
            if prior.occluded:
                depth_weight *= 0.25
            weight = max(
                1e-6,
                association * colour_weight * normal_weight
                * (0.5 + 0.5 * depth_weight) * huber_weight,
            )
            residuals[object_id].append(residual)
            weights[object_id].append(weight)
            angles[object_id].append(angle)
            current_pixel, _ = self._project(frame, current.centroid)
            if prior.projected_pixel is not None and current_pixel is not None:
                reprojections[object_id].append(float(np.linalg.norm(
                    np.asarray(current_pixel) - np.asarray(prior.projected_pixel)
                )))
            self.total_primitive_matches += 1

        estimates: dict[int, DualLoopObjectEstimate] = {}
        for object_id, prior in prediction.objects.items():
            measured = current_objects.get(object_id)
            measured_position = (
                self._copy_vector(measured.pose[:3, 3])
                if measured is not None else prior.predicted_position.copy()
            )
            object_residual = measured_position - prior.predicted_position
            object_residual = self._clip_vector(
                object_residual, self.config.maximum_translation_correction_m
            )
            local_residuals = residuals.get(object_id, [])
            local_weights = weights.get(object_id, [])
            support = len(local_residuals)
            if local_residuals:
                primitive_residual = self._weighted_mean(local_residuals, local_weights)
                primitive_residual = self._clip_vector(
                    primitive_residual,
                    self.config.maximum_translation_correction_m,
                )
                innovation = 0.5 * object_residual + 0.5 * primitive_residual
                quality = float(np.mean(local_weights))
                residual_magnitudes = np.asarray([
                    np.linalg.norm(value) for value in local_residuals
                ], np.float64)
                mean_residual_magnitude = float(np.average(
                    residual_magnitudes,
                    weights=np.asarray(local_weights, np.float64),
                ))
                residual_coherence = float(np.clip(
                    np.linalg.norm(primitive_residual)
                    / max(1e-9, mean_residual_magnitude),
                    0.0, 1.0,
                ))
            else:
                innovation = object_residual
                quality = 0.0
                residual_coherence = 0.0
            innovation = self._clip_vector(
                innovation, self.config.maximum_translation_correction_m
            )
            support_factor = min(
                1.0,
                support / max(1, self.config.minimum_object_support),
            )
            confidence = float(np.clip(quality * support_factor, 0.0, 1.0))
            evidence_available = bool(
                measured is not None
                and support >= self.config.minimum_object_support
            )
            gain = 0.0
            adaptive_factor = 0.0
            if evidence_available:
                gain = self.config.minimum_correction_gain + confidence * (
                    self.config.maximum_correction_gain
                    - self.config.minimum_correction_gain
                )
                innovation_factor = float(np.clip(
                    (
                        float(np.linalg.norm(innovation))
                        - self.config.adaptive_innovation_start_m
                    ) / max(
                        1e-9,
                        self.config.adaptive_innovation_full_m
                        - self.config.adaptive_innovation_start_m,
                    ),
                    0.0, 1.0,
                ))
                speed_factor = float(np.clip(
                    (
                        prior.prior_motion_speed_mps
                        - self.config.fast_motion_start_mps
                    ) / max(
                        1e-9,
                        self.config.fast_motion_full_mps
                        - self.config.fast_motion_start_mps,
                    ),
                    0.0, 1.0,
                ))
                motion_reliability = float(np.clip(max(
                    prior.prior_dynamic_probability,
                    prior.prior_motion_confidence,
                ), 0.0, 1.0))
                adaptive_factor = max(
                    innovation_factor * residual_coherence * support_factor,
                    speed_factor * motion_reliability,
                )
                gain = gain + adaptive_factor * (
                    self.config.maximum_correction_gain - gain
                )
                gain = float(np.clip(gain, 0.0, 1.0))
            corrected_position = prior.predicted_position + gain * innovation
            measured_velocity = (
                self._copy_vector(measured.velocity)
                if measured is not None else prior.prior_velocity.copy()
            )
            base_velocity_gain = self.config.velocity_update_gain * confidence
            velocity_gain = float(np.clip(
                base_velocity_gain
                + adaptive_factor * (1.0 - base_velocity_gain),
                0.0, 1.0,
            )) if evidence_available else 0.0
            corrected_velocity = (
                (1.0 - velocity_gain) * prior.prior_velocity
                + velocity_gain * measured_velocity
            )
            state_source = "predicted"
            prediction_velocity_retention = self._missing_velocity_retention(
                prior.elapsed
            )
            if not evidence_available:
                # A stale noisy velocity must not be integrated indefinitely.
                # Damping is expressed per nominal frame but normalized by
                # elapsed time so replay and live sampling rates agree.
                corrected_velocity = (
                    prior.prior_velocity * prediction_velocity_retention
                )
            if (
                evidence_available
                and self.config.visible_measurement_passthrough
                and measured is not None
            ):
                # Keep the observer closed through its own `latest` state, but
                # reset a visible object to the direct multi-primitive RGB-D
                # measurement. Prediction is used only across missing evidence.
                corrected_position = measured_position.copy()
                corrected_velocity = measured_velocity.copy()
                gain = 1.0
                velocity_gain = 1.0
                state_source = "measured"
                prediction_velocity_retention = 1.0
            residual_norm = float(np.linalg.norm(innovation))
            if evidence_available:
                uncertainty = math.sqrt(
                    max(0.0, (1.0 - gain) * prior.prior_uncertainty ** 2)
                    + gain * residual_norm ** 2
                )
            else:
                uncertainty = prior.prior_uncertainty + 0.01 * prior.elapsed
            uncertainty = float(np.clip(
                uncertainty,
                self.config.uncertainty_floor_m,
                self.config.uncertainty_ceiling_m,
            ))
            if state_source == "measured" and measured is not None:
                uncertainty = float(np.clip(
                    measured.uncertainty,
                    self.config.uncertainty_floor_m,
                    self.config.uncertainty_ceiling_m,
                ))
            corrected_primitives = {
                primitive_id: value.prior_centroid
                + (corrected_position - prior.prior_position)
                for primitive_id, value in prediction.primitives.items()
                if value.object_id == object_id
            }
            reprojection = reprojections.get(object_id, [])
            depth_values = depths.get(object_id, [])
            surface_angles = angles.get(object_id, [])
            estimate = DualLoopObjectEstimate(
                frame_id=int(frame.frame_id), timestamp=float(frame.timestamp),
                object_id=object_id,
                prior_position=prior.prior_position.copy(),
                predicted_position=prior.predicted_position.copy(),
                measured_position=measured_position,
                corrected_position=corrected_position,
                innovation=innovation,
                corrected_velocity=corrected_velocity,
                corrected_uncertainty=uncertainty,
                correction_gain=gain,
                adaptive_gain_factor=adaptive_factor,
                confidence=confidence,
                residual_direction_coherence=residual_coherence,
                primitive_support=support,
                projected_support=int(projected_support.get(object_id, 0)),
                reprojection_rmse_pixels=(
                    math.sqrt(float(np.mean(np.square(reprojection))))
                    if reprojection else 0.0
                ),
                depth_rmse_m=(
                    math.sqrt(float(np.mean(np.square(depth_values))))
                    if depth_values else 0.0
                ),
                surface_angle_mean_degrees=(
                    float(np.mean(surface_angles)) if surface_angles else 0.0
                ),
                evidence_available=evidence_available,
                state_source=state_source,
                prediction_velocity_retention=prediction_velocity_retention,
                corrected_primitive_positions=corrected_primitives,
            )
            estimates[object_id] = estimate
            self.history.append({
                "frame_id": estimate.frame_id,
                "timestamp": estimate.timestamp,
                "object_id": estimate.object_id,
                "evidence_available": int(estimate.evidence_available),
                "state_source": estimate.state_source,
                "prediction_velocity_retention": (
                    estimate.prediction_velocity_retention
                ),
                "primitive_support": estimate.primitive_support,
                "projected_support": estimate.projected_support,
                "correction_gain": estimate.correction_gain,
                "adaptive_gain_factor": estimate.adaptive_gain_factor,
                "confidence": estimate.confidence,
                "residual_direction_coherence": (
                    estimate.residual_direction_coherence
                ),
                "prior_x": estimate.prior_position[0],
                "prior_y": estimate.prior_position[1],
                "prior_z": estimate.prior_position[2],
                "predicted_x": estimate.predicted_position[0],
                "predicted_y": estimate.predicted_position[1],
                "predicted_z": estimate.predicted_position[2],
                "measured_x": estimate.measured_position[0],
                "measured_y": estimate.measured_position[1],
                "measured_z": estimate.measured_position[2],
                "corrected_x": estimate.corrected_position[0],
                "corrected_y": estimate.corrected_position[1],
                "corrected_z": estimate.corrected_position[2],
                "innovation_x": estimate.innovation[0],
                "innovation_y": estimate.innovation[1],
                "innovation_z": estimate.innovation[2],
                "innovation_norm_m": float(np.linalg.norm(estimate.innovation)),
                "velocity_x": estimate.corrected_velocity[0],
                "velocity_y": estimate.corrected_velocity[1],
                "velocity_z": estimate.corrected_velocity[2],
                "uncertainty_m": estimate.corrected_uncertainty,
                "reprojection_rmse_pixels": estimate.reprojection_rmse_pixels,
                "depth_rmse_m": estimate.depth_rmse_m,
                "surface_angle_mean_degrees": estimate.surface_angle_mean_degrees,
            })
        self.latest = estimates
        return estimates

    def export(self, output: Path) -> None:
        if not self.history:
            return
        path = output / "analytic_dual_loop.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)

    def report(self) -> dict:
        available = [row for row in self.history if row["evidence_available"]]
        measured = [row for row in self.history if row["state_source"] == "measured"]
        predicted = [row for row in self.history if row["state_source"] == "predicted"]
        return {
            "enabled": bool(self.config.enabled),
            "object_state_rows": len(self.history),
            "evidence_rows": len(available),
            "measured_state_rows": len(measured),
            "prediction_only_rows": len(predicted),
            "state_isolated_from_object_lifecycle": True,
            "primitive_predictions": self.total_primitive_predictions,
            "projected_primitive_predictions": self.total_projected_predictions,
            "matched_primitive_predictions": self.total_primitive_matches,
            "mean_correction_gain": (
                float(np.mean([row["correction_gain"] for row in available]))
                if available else 0.0
            ),
            "mean_adaptive_gain_factor": (
                float(np.mean([
                    row["adaptive_gain_factor"] for row in available
                ])) if available else 0.0
            ),
            "mean_prediction_velocity_retention": (
                float(np.mean([
                    row["prediction_velocity_retention"] for row in predicted
                ])) if predicted else 1.0
            ),
            "mean_residual_direction_coherence": (
                float(np.mean([
                    row["residual_direction_coherence"] for row in available
                ])) if available else 0.0
            ),
            "mean_innovation_m": (
                float(np.mean([row["innovation_norm_m"] for row in available]))
                if available else 0.0
            ),
            "mean_reprojection_rmse_pixels": (
                float(np.mean([
                    row["reprojection_rmse_pixels"] for row in available
                ])) if available else 0.0
            ),
            "mean_depth_rmse_m": (
                float(np.mean([row["depth_rmse_m"] for row in available]))
                if available else 0.0
            ),
        }
