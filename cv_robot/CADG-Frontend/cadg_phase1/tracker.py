from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass

import cv2
import numpy as np

from .gat import FrozenDualHeadGAT
from .dynamic_head_v3_runtime import DynamicHeadV3Runtime
from .gat_dynamic_v2.temporal_features import TemporalObservation
from .types import CameraIntrinsics, Candidate, Observation, RgbdFrame


@dataclass
class PreviousFeature:
    pixel: tuple[float, float]
    angle: float
    world_point: np.ndarray
    track_id: int
    track_length: int


class TemporalGatTracker:
    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        gat: FrozenDualHeadGAT,
        association_gate: float = 0.22,
        maximum_candidates: int = 5,
        orb_features: int = 1200,
        dynamic_head_v2: DynamicHeadV3Runtime | None = None,
    ):
        self.intrinsics = intrinsics
        self.gat = gat
        self.association_gate = float(np.clip(association_gate, 0.0, 1.0))
        self.maximum_candidates = max(1, int(maximum_candidates))
        self.dynamic_head_v2 = dynamic_head_v2
        self.orb = cv2.ORB_create(nfeatures=max(100, int(orb_features)))
        self.reset()

    def reset(self) -> None:
        self.previous_features: list[PreviousFeature] = []
        self.previous_descriptors: np.ndarray | None = None
        self.next_track_id = 1
        self.temporal_histories: dict[int, deque[TemporalObservation]] = defaultdict(
            lambda: deque(maxlen=4)
        )
        self.last_timing = {
            "orb": 0.0, "candidate_build": 0.0,
            "gat": 0.0, "assignment_export": 0.0,
        }

    def _depth_at(self, depth: np.ndarray, pixel: tuple[float, float]) -> float:
        x, y = int(round(pixel[0])), int(round(pixel[1]))
        if x < 0 or y < 0 or y >= depth.shape[0] or x >= depth.shape[1]:
            return 0.0
        value = float(depth[y, x])
        metres = value / self.intrinsics.depth_scale if depth.dtype == np.uint16 else value
        if not math.isfinite(metres) or not (
            self.intrinsics.minimum_depth <= metres <= self.intrinsics.maximum_depth
        ):
            return 0.0
        return metres

    def _camera_point(self, pixel: tuple[float, float], depth: float) -> np.ndarray:
        return np.asarray((
            (pixel[0] - self.intrinsics.cx) * depth / self.intrinsics.fx,
            (pixel[1] - self.intrinsics.cy) * depth / self.intrinsics.fy,
            depth,
        ), np.float64)

    @staticmethod
    def _transform(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
        return (transform @ np.append(point, 1.0))[:3]

    @staticmethod
    def _motion_probability(reprojection_error: float, depth_error: float) -> float:
        reprojection = min(10.0, max(0.0, reprojection_error)) / 3.0
        depth = min(0.30, max(0.0, depth_error)) / 0.05
        energy = reprojection * reprojection + depth * depth
        return min(1.0 - 1e-4, max(1e-4, 1.0 - math.exp(-0.5 * energy)))

    def process(self, frame: RgbdFrame) -> list[Observation]:
        started = time.perf_counter()
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_BGR2GRAY) if frame.rgb.ndim == 3 else frame.rgb
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        self.last_timing = {
            "orb": time.perf_counter() - started, "candidate_build": 0.0,
            "gat": 0.0, "assignment_export": 0.0,
        }
        if descriptors is None or not keypoints:
            return []
        count = len(keypoints)
        assigned_track = np.zeros(count, np.int64)
        assigned_length = np.ones(count, np.int64)
        assigned_association = np.full(count, 0.5, np.float64)
        assigned_dynamic = np.full(count, -1.0, np.float64)
        assigned_identity = np.full(count, -1.0, np.float64)
        assigned_motion = np.full(count, 0.5, np.float64)
        assigned_velocity = np.zeros((count, 3), np.float64)
        candidates: list[Candidate] = []
        metadata: list[tuple[int, int, float, float]] = []
        grouped: dict[int, list[int]] = {}

        if self.previous_descriptors is not None and self.previous_features:
            stage = time.perf_counter()
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            k = min(self.maximum_candidates, len(self.previous_descriptors))
            matches = matcher.knnMatch(descriptors, self.previous_descriptors, k=k)
            camera_from_world = np.linalg.inv(frame.world_from_camera)
            for current, candidate_matches in enumerate(matches):
                pixel = tuple(float(value) for value in keypoints[current].pt)
                current_depth = self._depth_at(frame.depth, pixel)
                if current_depth <= 0.0:
                    continue
                for match in candidate_matches:
                    if not (0 <= match.trainIdx < len(self.previous_features)):
                        continue
                    previous = self.previous_features[match.trainIdx]
                    predicted = self._transform(camera_from_world, previous.world_point)
                    if predicted[2] <= 1e-5:
                        continue
                    projected = np.asarray((
                        self.intrinsics.fx * predicted[0] / predicted[2] + self.intrinsics.cx,
                        self.intrinsics.fy * predicted[1] / predicted[2] + self.intrinsics.cy,
                    ))
                    reprojection = float(np.linalg.norm(projected - np.asarray(pixel)))
                    depth_error = abs(float(predicted[2]) - current_depth)
                    candidates.append(Candidate(
                        feature_id=current,
                        descriptor_distance=int(round(match.distance)),
                        reprojection_error=reprojection,
                        depth_error=depth_error,
                        scale_level=int(keypoints[current].octave),
                        orientation=float(keypoints[current].angle - previous.angle),
                        track_length=previous.track_length,
                        keyframe_count=1,
                        feature_u=pixel[0],
                        feature_v=pixel[1],
                        feature_depth=current_depth,
                        candidate_count=len(candidate_matches),
                        source="last_frame_projection",
                    ))
                    metadata.append((current, match.trainIdx, reprojection, depth_error))
            self.last_timing["candidate_build"] = time.perf_counter() - stage
            stage = time.perf_counter()
            association, dynamic = self.gat.compute(candidates)
            self.last_timing["gat"] = time.perf_counter() - stage
            stage = time.perf_counter()
            for index, meta in enumerate(metadata):
                grouped.setdefault(meta[0], []).append(index)
            used_tracks: set[int] = set()
            for current in sorted(grouped):
                best = max(grouped[current], key=lambda index: association[index])
                _, previous_index, reprojection, depth_error = metadata[best]
                previous = self.previous_features[previous_index]
                if association[best] >= self.association_gate and previous.track_id not in used_tracks:
                    used_tracks.add(previous.track_id)
                    assigned_track[current] = previous.track_id
                    assigned_length[current] = previous.track_length + 1
                    assigned_association[current] = association[best]
                    if self.dynamic_head_v2 is None:
                        assigned_dynamic[current] = dynamic[best]
                    assigned_motion[current] = self._motion_probability(reprojection, depth_error)
            self.last_timing["assignment_export"] += time.perf_counter() - stage

        stage = time.perf_counter()
        current_depths: dict[int, float] = {}
        current_world_points: dict[int, np.ndarray] = {}
        for index, keypoint in enumerate(keypoints):
            pixel = tuple(float(value) for value in keypoint.pt)
            depth = self._depth_at(frame.depth, pixel)
            if depth <= 0.0:
                continue
            if assigned_track[index] == 0:
                assigned_track[index] = self.next_track_id
                self.next_track_id += 1
            world_point = self._transform(
                frame.world_from_camera, self._camera_point(pixel, depth)
            )
            current_depths[index] = depth
            current_world_points[index] = world_point

        if self.dynamic_head_v2 is not None and grouped:
            stage_v2 = time.perf_counter()
            temporal_current: dict[int, TemporalObservation] = {}
            valid_groups: dict[int, list[int]] = {}
            for current, indices in grouped.items():
                if current not in current_depths or assigned_track[current] == 0:
                    continue
                pixel = tuple(float(value) for value in keypoints[current].pt)
                track_id = int(assigned_track[current])
                temporal_current[current] = TemporalObservation(
                    timestamp=float(frame.timestamp),
                    pixel_u=pixel[0],
                    pixel_v=pixel[1],
                    depth_m=float(current_depths[current]),
                    world_xyz=tuple(float(value) for value in current_world_points[current]),
                    association_confidence=float(assigned_association[current]),
                )
                valid_groups[current] = indices
            if valid_groups:
                ordered_currents = sorted(valid_groups)
                results = self.dynamic_head_v2.infer(
                    candidate_groups=[
                        [candidates[index] for index in valid_groups[current]]
                        for current in ordered_currents
                    ],
                    observations=[temporal_current[current] for current in ordered_currents],
                    histories=[
                        tuple(self.temporal_histories[int(assigned_track[current])])
                        for current in ordered_currents
                    ],
                )
                for row, current in enumerate(ordered_currents):
                    assigned_dynamic[current] = results.motion_probability[row]
                    # The format-v6 checkpoint still carries its historical identity
                    # output, but C1 must not turn it into object ontology.
                    assigned_identity[current] = -1.0
                    assigned_velocity[current] = results.world_velocity_mps[row]
            self.last_timing["gat"] += time.perf_counter() - stage_v2

        observations: list[Observation] = []
        next_features: list[PreviousFeature] = []
        next_descriptors: list[np.ndarray] = []
        active_tracks: set[int] = set()
        for index, keypoint in enumerate(keypoints):
            if index not in current_depths:
                continue
            pixel = tuple(float(value) for value in keypoint.pt)
            depth = current_depths[index]
            world_point = current_world_points[index]
            track_id = int(assigned_track[index])
            observations.append(Observation(
                track_id=track_id, feature_id=index, pixel=pixel,
                world_point=world_point, depth=depth,
                association_probability=float(assigned_association[index]),
                gat_dynamic_probability=float(assigned_dynamic[index]),
                dynamic_identity_probability=float(assigned_identity[index]),
                motion_probability=float(assigned_motion[index]),
                world_velocity_mps=assigned_velocity[index].copy(),
            ))
            next_features.append(PreviousFeature(
                pixel=pixel, angle=float(keypoint.angle), world_point=world_point,
                track_id=track_id, track_length=int(assigned_length[index]),
            ))
            next_descriptors.append(descriptors[index].copy())
            active_tracks.add(track_id)
            self.temporal_histories[track_id].append(TemporalObservation(
                timestamp=float(frame.timestamp),
                pixel_u=pixel[0],
                pixel_v=pixel[1],
                depth_m=float(depth),
                world_xyz=tuple(float(value) for value in world_point),
                association_confidence=float(assigned_association[index]),
            ))
        for track_id in tuple(self.temporal_histories):
            if track_id not in active_tracks:
                del self.temporal_histories[track_id]
        self.previous_features = next_features
        self.previous_descriptors = (
            np.asarray(next_descriptors, dtype=np.uint8) if next_descriptors else None
        )
        self.last_timing["assignment_export"] += time.perf_counter() - stage
        return observations
