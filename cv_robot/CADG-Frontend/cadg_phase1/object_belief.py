from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .lifecycle import SlidingSupport, missed_state, observed_state
from .types import (
    LifecycleState,
    ObjectBelief,
    Primitive,
    PrimitiveBelief,
    RgbdFrame,
    VisibilityState,
)


@dataclass
class ObjectBeliefConfig:
    enabled: bool = True
    export_frame_labels: bool = True
    window_duration_seconds: float = 0.55
    confirmation_minimum_observations: int = 3
    candidate_timeout_seconds: float = 0.75
    stale_after_seconds: float = 1.10
    remove_after_seconds: float = 2.20
    contact_gap_m: float = 0.020
    contact_colour_distance: float = 70.0
    near_gap_m: float = 0.060
    near_colour_distance: float = 20.0
    maximum_dynamic_gap: float = 0.15
    maximum_object_extent_m: float = 0.30
    pair_support_minimum: int = 2
    track_vote_minimum: float = 0.20
    track_evidence_lifetime_seconds: float = 1.10
    occlusion_depth_margin_m: float = 0.030
    projection_margin_pixels: float = 4.0
    uncertainty_initial_m: float = 0.010
    uncertainty_observed_decay: float = 0.70
    uncertainty_growth_m_per_second: float = 0.035
    uncertainty_maximum_m: float = 0.30
    velocity_smoothing: float = 0.50
    target_absence_window_count: int = 3


class ObjectBeliefManager:
    """Persistent primitive/object beliefs without simulator-label input."""

    def __init__(self, config: ObjectBeliefConfig | None = None):
        self.config = config or ObjectBeliefConfig()
        self.primitive_beliefs: dict[int, PrimitiveBelief] = {}
        self.object_beliefs: dict[int, ObjectBelief] = {}
        self.next_object_id = 1
        self.target_object_id: int | None = None
        self.support: dict[int, SlidingSupport] = {}
        self.pair_support: dict[tuple[int, int], SlidingSupport] = {}
        self.track_objects: dict[int, tuple[int, float, float]] = {}
        self.object_reference_points: dict[int, dict[int, np.ndarray]] = {}
        self.primitive_history: list[dict] = []
        self.object_history: list[dict] = []
        self.last_timestamp: float | None = None

    def reset(self) -> None:
        self.__init__(self.config)

    def lock_target(self, object_id: int) -> None:
        object_id = int(object_id)
        if object_id not in self.object_beliefs:
            raise KeyError(f"Unknown object_id: {object_id}")
        self.target_object_id = object_id
        for belief in self.object_beliefs.values():
            belief.target_locked = belief.object_id == object_id
        if self.last_timestamp is not None:
            for row in reversed(self.object_history):
                if row["timestamp"] != self.last_timestamp:
                    break
                row["target_locked"] = int(row["object_id"] == object_id)

    def unlock_target(self) -> None:
        self.target_object_id = None
        for belief in self.object_beliefs.values():
            belief.target_locked = False

    def set_object_semantic_label(self, object_id: int, label: str) -> None:
        """Attach task semantics after an external language/targeting decision."""
        if object_id not in self.object_beliefs:
            raise KeyError(f"Unknown object_id: {object_id}")
        clean = str(label).strip()
        self.object_beliefs[object_id].semantic_label = clean
        for primitive in self.primitive_beliefs.values():
            if primitive.object_id == object_id:
                primitive.semantic_label = clean

    @staticmethod
    def _aabb_gap(first: Primitive, second: Primitive) -> float:
        separation = np.maximum(
            0.0, np.maximum(first.minimum, second.minimum)
            - np.minimum(first.maximum, second.maximum),
        )
        return float(np.linalg.norm(separation))

    def _compatible_pair(self, first: Primitive, second: Primitive) -> bool:
        if abs(first.dynamic_probability - second.dynamic_probability) > (
            self.config.maximum_dynamic_gap
        ):
            return False
        combined_extent = np.maximum(first.maximum, second.maximum) - np.minimum(
            first.minimum, second.minimum
        )
        if np.any(combined_extent > self.config.maximum_object_extent_m):
            return False
        gap = self._aabb_gap(first, second)
        colour = float(np.linalg.norm(first.mean_rgb - second.mean_rgb))
        return (
            gap <= self.config.contact_gap_m
            and colour <= self.config.contact_colour_distance
        ) or (
            gap <= self.config.near_gap_m
            and colour <= self.config.near_colour_distance
        )

    def _record_pair_support(self, primitives: list[Primitive], timestamp: float) -> None:
        for first, second in combinations(primitives, 2):
            if not self._compatible_pair(first, second):
                continue
            pair = tuple(sorted((first.primitive_id, second.primitive_id)))
            support = self.pair_support.setdefault(
                pair, SlidingSupport(self.config.window_duration_seconds)
            )
            support.add(timestamp)
        for support in self.pair_support.values():
            support.prune(timestamp)

    def _track_votes(self, primitive: Primitive, timestamp: float) -> dict[int, float]:
        votes: dict[int, float] = defaultdict(float)
        for track_id, weight in primitive.track_votes.items():
            evidence = self.track_objects.get(track_id)
            if evidence is None:
                continue
            object_id, confidence, last_seen = evidence
            if timestamp - last_seen > self.config.track_evidence_lifetime_seconds:
                continue
            votes[object_id] += weight * confidence
        return votes

    def _neighbour_votes(
        self, primitive: Primitive, primitives: list[Primitive], timestamp: float
    ) -> dict[int, float]:
        votes: dict[int, float] = defaultdict(float)
        for neighbour in primitives:
            if neighbour.primitive_id == primitive.primitive_id:
                continue
            belief = self.primitive_beliefs.get(neighbour.primitive_id)
            if belief is None or belief.object_id <= 0:
                continue
            pair = tuple(sorted((primitive.primitive_id, neighbour.primitive_id)))
            support = self.pair_support.get(pair)
            count = support.count(timestamp) if support is not None else 0
            if count >= self.config.pair_support_minimum:
                votes[belief.object_id] += float(count)
        return votes

    def _assign_object(
        self, primitive: Primitive, primitives: list[Primitive], timestamp: float
    ) -> int:
        votes = self._neighbour_votes(primitive, primitives, timestamp)
        for object_id, weight in self._track_votes(primitive, timestamp).items():
            votes[object_id] += 2.0 * weight
        if votes:
            return min(votes, key=lambda value: (-votes[value], value))
        object_id = self.next_object_id
        self.next_object_id += 1
        return object_id

    def _assign_confirmed_groups(
        self, primitives: list[Primitive], timestamp: float
    ) -> None:
        """Assign newly confirmed connected primitive groups as one object.

        Existing conflicting positive object IDs are never merged here. The
        grouped initialization only removes ordering dependence when several
        local patches become confirmed in the same frame.
        """
        current = {value.primitive_id: value for value in primitives}
        confirmed = {
            identifier for identifier in current
            if self.primitive_beliefs[identifier].lifecycle_state
            == LifecycleState.CONFIRMED
        }
        # A measured RGB-D surface component is strong same-surface evidence.
        # If previously fragmented object IDs are simultaneously observed on
        # that exact conservative component, canonicalize them before assigning
        # newly confirmed patches. Frame-local component numbers are never used
        # as persistent identities.
        by_surface: dict[int, list[int]] = defaultdict(list)
        for identifier in confirmed:
            component = int(current[identifier].surface_component_id)
            if component > 0:
                by_surface[component].append(identifier)
        for identifiers in by_surface.values():
            object_ids = {
                self.primitive_beliefs[identifier].object_id
                for identifier in identifiers
                if self.primitive_beliefs[identifier].object_id > 0
            }
            if len(object_ids) > 1:
                self._merge_object_ids(object_ids)

        adjacency: dict[int, set[int]] = {identifier: set() for identifier in confirmed}
        for first, second in combinations(sorted(confirmed), 2):
            same_surface = (
                current[first].surface_component_id > 0
                and current[first].surface_component_id
                == current[second].surface_component_id
            )
            support = self.pair_support.get((first, second))
            supported_pair = (
                support is not None
                and support.count(timestamp) >= self.config.pair_support_minimum
            )
            if not same_surface and not supported_pair:
                continue
            adjacency[first].add(second)
            adjacency[second].add(first)

        visited: set[int] = set()
        for start in sorted(confirmed):
            if start in visited:
                continue
            stack = [start]
            component: list[int] = []
            while stack:
                identifier = stack.pop()
                if identifier in visited:
                    continue
                visited.add(identifier)
                component.append(identifier)
                stack.extend(adjacency[identifier] - visited)
            unassigned = [
                identifier for identifier in component
                if self.primitive_beliefs[identifier].object_id <= 0
            ]
            if not unassigned:
                continue
            existing = {
                self.primitive_beliefs[identifier].object_id
                for identifier in component
                if self.primitive_beliefs[identifier].object_id > 0
            }
            if len(existing) == 1:
                chosen = next(iter(existing))
            elif not existing:
                votes: dict[int, float] = defaultdict(float)
                for identifier in component:
                    for object_id, weight in self._track_votes(
                        current[identifier], timestamp
                    ).items():
                        votes[object_id] += weight
                if votes:
                    chosen = min(votes, key=lambda value: (-votes[value], value))
                else:
                    chosen = self.next_object_id
                    self.next_object_id += 1
            else:
                # A component bridging established identities is ambiguous. Do
                # not merge them; use the original conservative local vote.
                for identifier in unassigned:
                    self.primitive_beliefs[identifier].object_id = self._assign_object(
                        current[identifier], primitives, timestamp
                    )
                continue
            for identifier in unassigned:
                self.primitive_beliefs[identifier].object_id = chosen

    def _merge_object_ids(self, object_ids: set[int]) -> int:
        """Merge aliases backed by one current measured surface component."""
        positive = {int(value) for value in object_ids if int(value) > 0}
        if not positive:
            return 0
        chosen = (
            int(self.target_object_id)
            if self.target_object_id in positive
            else min(positive)
        )
        removed = positive - {chosen}
        if not removed:
            return chosen
        for belief in self.primitive_beliefs.values():
            if belief.object_id in removed:
                belief.object_id = chosen
        for track_id, (object_id, confidence, timestamp) in list(
            self.track_objects.items()
        ):
            if object_id in removed:
                self.track_objects[track_id] = (chosen, confidence, timestamp)
        self.object_reference_points.setdefault(chosen, {})
        for object_id in removed:
            # Alias-local reference coordinates use a different object origin.
            # Drop them; _estimate_pose reconstructs missing references from
            # the current measured centroid in the surviving object's frame.
            self.object_reference_points.pop(object_id, None)
            self.object_beliefs.pop(object_id, None)
        if self.target_object_id in removed:
            self.target_object_id = chosen
        return chosen

    def _miss_visibility(
        self, frame: RgbdFrame, belief: PrimitiveBelief
    ) -> VisibilityState:
        camera_from_world = np.linalg.inv(frame.world_from_camera)
        camera = camera_from_world @ np.append(belief.centroid, 1.0)
        if not np.isfinite(camera).all() or camera[2] <= 1e-5:
            return VisibilityState.OUT_OF_VIEW
        height, width = frame.depth.shape
        # Intrinsics are reconstructed from the measured frame projection stored
        # on the manager by update(); no held-out mask is consulted.
        fx, fy, cx, cy = self._intrinsics
        u = fx * camera[0] / camera[2] + cx
        v = fy * camera[1] / camera[2] + cy
        margin = self.config.projection_margin_pixels
        if u < -margin or v < -margin or u >= width + margin or v >= height + margin:
            return VisibilityState.OUT_OF_VIEW
        x = int(np.clip(round(u), 0, width - 1))
        y = int(np.clip(round(v), 0, height - 1))
        radius = 3
        patch = frame.depth[
            max(0, y - radius):min(height, y + radius + 1),
            max(0, x - radius):min(width, x + radius + 1),
        ].astype(np.float64)
        if frame.depth.dtype == np.uint16:
            patch /= self._depth_scale
        valid = patch[np.isfinite(patch) & (patch > 0.0)]
        if len(valid) and float(np.median(valid)) < (
            camera[2] - self.config.occlusion_depth_margin_m
        ):
            return VisibilityState.OCCLUDED
        return VisibilityState.MISSING

    def _update_observed(self, primitive: Primitive, timestamp: float) -> None:
        support = self.support.setdefault(
            primitive.primitive_id,
            SlidingSupport(self.config.window_duration_seconds),
        )
        support.add(timestamp)
        count = support.count(timestamp)
        previous = self.primitive_beliefs.get(primitive.primitive_id)
        if previous is None:
            belief = PrimitiveBelief(
                primitive_id=primitive.primitive_id, object_id=0,
                semantic_label=primitive.semantic_label,
                centroid=primitive.centroid.copy(), minimum=primitive.minimum.copy(),
                maximum=primitive.maximum.copy(), mean_rgb=primitive.mean_rgb.copy(),
                dynamic_probability=primitive.dynamic_probability,
                point_count=primitive.point_count,
                velocity=np.zeros(3, np.float64),
                association_confidence=primitive.association_confidence,
                first_seen=timestamp, last_seen=timestamp, window_support=count,
                uncertainty=self.config.uncertainty_initial_m,
                last_frame_id=primitive.frame_id,
                seed_kind=primitive.seed_kind,
                seed_track_id=primitive.seed_track_id,
                seed_association_probability=primitive.seed_association_probability,
                surface_component_id=primitive.surface_component_id,
                mean_normal=primitive.mean_normal.copy(),
                normal_variation=primitive.normal_variation,
                principal_axes=primitive.principal_axes.copy(),
                dynamic_identity_probability=primitive.dynamic_identity_probability,
                instantaneous_motion_probability=primitive.instantaneous_motion_probability,
                motion_state=primitive.motion_state,
            )
            self.primitive_beliefs[primitive.primitive_id] = belief
        else:
            if previous.lifecycle_state == LifecycleState.REMOVED:
                previous.object_id = 0
                previous.first_seen = timestamp
                previous.velocity = np.zeros(3, np.float64)
            elapsed = max(1e-6, timestamp - previous.last_seen)
            measured_velocity = (primitive.centroid - previous.centroid) / elapsed
            alpha = float(np.clip(self.config.velocity_smoothing, 0.0, 1.0))
            previous.velocity = (1.0 - alpha) * previous.velocity + alpha * measured_velocity
            previous.centroid = primitive.centroid.copy()
            previous.minimum = primitive.minimum.copy()
            previous.maximum = primitive.maximum.copy()
            previous.mean_rgb = primitive.mean_rgb.copy()
            previous.dynamic_probability = primitive.dynamic_probability
            previous.dynamic_identity_probability = primitive.dynamic_identity_probability
            previous.instantaneous_motion_probability = primitive.instantaneous_motion_probability
            previous.motion_state = primitive.motion_state
            previous.point_count = primitive.point_count
            previous.association_confidence = primitive.association_confidence
            previous.seed_kind = primitive.seed_kind
            previous.seed_track_id = primitive.seed_track_id
            previous.seed_association_probability = primitive.seed_association_probability
            previous.surface_component_id = primitive.surface_component_id
            previous.mean_normal = primitive.mean_normal.copy()
            previous.normal_variation = primitive.normal_variation
            previous.principal_axes = primitive.principal_axes.copy()
            previous.semantic_label = primitive.semantic_label or previous.semantic_label
            previous.last_seen = timestamp
            previous.last_frame_id = primitive.frame_id
            previous.window_support = count
            previous.uncertainty = max(
                self.config.uncertainty_initial_m,
                previous.uncertainty * self.config.uncertainty_observed_decay
                + (1.0 - primitive.association_confidence) * 0.002,
            )
            belief = previous
        belief.lifecycle_state = observed_state(
            belief.lifecycle_state, count,
            self.config.confirmation_minimum_observations,
        )
        belief.visibility_state = VisibilityState.VISIBLE

    def _update_missed(self, frame: RgbdFrame, timestamp: float, elapsed: float) -> None:
        for belief in self.primitive_beliefs.values():
            if belief.last_frame_id == frame.frame_id or (
                belief.lifecycle_state == LifecycleState.REMOVED
            ):
                continue
            visibility = self._miss_visibility(frame, belief)
            belief.visibility_state = visibility
            locked = belief.object_id > 0 and belief.object_id == self.target_object_id
            belief.lifecycle_state = missed_state(
                belief.lifecycle_state, visibility, timestamp - belief.last_seen,
                self.config.candidate_timeout_seconds,
                self.config.stale_after_seconds,
                self.config.remove_after_seconds, locked,
            )
            belief.window_support = self.support[belief.primitive_id].count(timestamp)
            belief.uncertainty = min(
                self.config.uncertainty_maximum_m,
                belief.uncertainty
                + self.config.uncertainty_growth_m_per_second * elapsed,
            )

    def _estimate_pose(
        self,
        object_id: int,
        visible: list[PrimitiveBelief],
        prior: ObjectBelief | None,
        elapsed: float,
    ) -> tuple[np.ndarray, float]:
        if not visible:
            pose = np.eye(4, dtype=np.float64) if prior is None else prior.pose.copy()
            if prior is not None:
                pose[:3, 3] += prior.velocity * elapsed
            return pose, 0.0
        references = self.object_reference_points.setdefault(object_id, {})
        weights = np.asarray([max(1, value.point_count) for value in visible], np.float64)
        current = np.stack([value.centroid for value in visible])
        if prior is None:
            origin = np.average(current, axis=0, weights=weights)
            pose = np.eye(4, dtype=np.float64)
            pose[:3, 3] = origin
            for value in visible:
                references[value.primitive_id] = value.centroid - origin
            return pose, 0.0
        rotation = prior.pose[:3, :3].copy()
        known = [value for value in visible if value.primitive_id in references]
        if len(known) >= 3:
            reference = np.stack([references[value.primitive_id] for value in known])
            measured = np.stack([value.centroid for value in known])
            known_weights = np.asarray([max(1, value.point_count) for value in known], np.float64)
            reference_mean = np.average(reference, axis=0, weights=known_weights)
            measured_mean = np.average(measured, axis=0, weights=known_weights)
            covariance = (
                (reference - reference_mean).T
                * known_weights
            ) @ (measured - measured_mean)
            left, _, right = np.linalg.svd(covariance)
            candidate = right.T @ left.T
            if np.linalg.det(candidate) < 0.0:
                right[-1, :] *= -1.0
                candidate = right.T @ left.T
            if np.linalg.matrix_rank(reference - reference_mean) >= 2:
                rotation = candidate
        known_or_visible = known or visible
        local = np.stack([
            references.get(
                value.primitive_id,
                prior.pose[:3, :3].T @ (value.centroid - prior.pose[:3, 3]),
            )
            for value in known_or_visible
        ])
        measured = np.stack([value.centroid for value in known_or_visible])
        local_weights = np.asarray(
            [max(1, value.point_count) for value in known_or_visible], np.float64
        )
        translation = np.average(measured - local @ rotation.T, axis=0, weights=local_weights)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation
        for value in visible:
            references.setdefault(
                value.primitive_id,
                rotation.T @ (value.centroid - translation),
            )
        residual = measured - (local @ rotation.T + translation)
        rms = math.sqrt(float(np.average(np.sum(residual * residual, axis=1), weights=local_weights)))
        return pose, rms

    def _refresh_objects(self, frame_id: int, timestamp: float, elapsed: float) -> None:
        grouped: dict[int, list[PrimitiveBelief]] = defaultdict(list)
        for primitive in self.primitive_beliefs.values():
            if primitive.object_id > 0 and primitive.lifecycle_state != LifecycleState.REMOVED:
                grouped[primitive.object_id].append(primitive)
        refreshed: dict[int, ObjectBelief] = {}
        for object_id, members in grouped.items():
            prior = self.object_beliefs.get(object_id)
            visible = [value for value in members if value.last_frame_id == frame_id]
            pose, pose_residual = self._estimate_pose(
                object_id, visible, prior, elapsed
            )
            previous_position = pose[:3, 3].copy()
            if prior is not None:
                previous_position = prior.pose[:3, 3]
            measured_velocity = (
                (pose[:3, 3] - previous_position) / max(1e-6, elapsed)
                if prior is not None and visible and elapsed > 0.0 else np.zeros(3)
            )
            velocity = measured_velocity if prior is None else (
                (1.0 - self.config.velocity_smoothing) * prior.velocity
                + self.config.velocity_smoothing * measured_velocity
            )
            uncertainty = max(
                max(value.uncertainty for value in members), pose_residual
            )
            covariance = np.eye(6, dtype=np.float64) * uncertainty * uncertainty
            if visible:
                visibility = VisibilityState.VISIBLE
            elif any(value.visibility_state == VisibilityState.OCCLUDED for value in members):
                visibility = VisibilityState.OCCLUDED
            elif all(value.visibility_state == VisibilityState.OUT_OF_VIEW for value in members):
                visibility = VisibilityState.OUT_OF_VIEW
            else:
                visibility = VisibilityState.MISSING
            last_seen = max(value.last_seen for value in members)
            first_seen = min(value.first_seen for value in members)
            reliable_times = [
                value.last_seen for value in members
                if value.association_confidence >= self.config.track_vote_minimum
            ]
            last_reliable = max(reliable_times) if reliable_times else (
                prior.last_reliable_observation if prior else last_seen
            )
            absence = 0.0
            if visibility == VisibilityState.MISSING:
                absence = max(0.0, timestamp - last_seen) / self.config.window_duration_seconds
            refreshed[object_id] = ObjectBelief(
                object_id=object_id,
                primitive_ids=tuple(sorted(value.primitive_id for value in members)),
                semantic_label=next((value.semantic_label for value in members if value.semantic_label), ""),
                pose=pose, velocity=velocity, pose_covariance=covariance,
                visibility_state=visibility, occluded_by=(),
                target_locked=object_id == self.target_object_id,
                first_seen=first_seen, last_seen=last_seen,
                last_reliable_observation=last_reliable,
                uncertainty=uncertainty,
                disappearance_evidence=absence,
                dynamic_probability=(
                    prior.dynamic_probability if prior is not None
                    else float(np.average(
                        [value.dynamic_probability for value in members],
                        weights=[max(1, value.point_count) for value in members],
                    ))
                ),
                motion_speed_mps=(prior.motion_speed_mps if prior is not None else 0.0),
                motion_confidence=(prior.motion_confidence if prior is not None else 0.0),
                dynamic_identity_probability=(
                    prior.dynamic_identity_probability if prior is not None
                    else float(np.average(
                        [value.dynamic_identity_probability for value in members],
                        weights=[max(1, value.point_count) for value in members],
                    ))
                ),
                instantaneous_motion_probability=(
                    prior.instantaneous_motion_probability if prior is not None
                    else float(np.average(
                        [value.instantaneous_motion_probability for value in members],
                        weights=[max(1, value.point_count) for value in members],
                    ))
                ),
                motion_state=(prior.motion_state if prior is not None else "unknown"),
                object_is_movable=True,
                ever_observed_moving=(
                    prior.ever_observed_moving if prior is not None else any(
                        value.ever_observed_moving for value in members
                    )
                ),
                motion_evidence_available=(
                    prior.motion_evidence_available if prior is not None else False
                ),
            )
        self.object_beliefs = refreshed

    def apply_motion_evidence(self, frame_id: int, estimates: dict[int, object]) -> None:
        """Attach post-grouping physical motion evidence to object/primitive labels."""
        for object_id, estimate in estimates.items():
            belief = self.object_beliefs.get(int(object_id))
            if belief is None:
                continue
            belief.dynamic_probability = float(np.clip(
                estimate.dynamic_probability, 0.0, 1.0
            ))
            belief.motion_speed_mps = float(max(0.0, estimate.window_speed_mps))
            belief.motion_confidence = float(np.clip(estimate.confidence, 0.0, 1.0))
            for primitive in self.primitive_beliefs.values():
                if primitive.object_id != object_id:
                    continue
                primitive.dynamic_probability = max(
                    primitive.dynamic_probability, belief.dynamic_probability
                )
                primitive.motion_speed_mps = belief.motion_speed_mps
                primitive.motion_confidence = belief.motion_confidence
        for row in reversed(self.primitive_history):
            if int(row["frame_id"]) != int(frame_id):
                break
            primitive = self.primitive_beliefs.get(int(row["primitive_id"]))
            if primitive is not None:
                row["dynamic_probability"] = primitive.dynamic_probability
                row["motion_speed_mps"] = primitive.motion_speed_mps
                row["motion_confidence"] = primitive.motion_confidence
        for row in reversed(self.object_history):
            if int(row["frame_id"]) != int(frame_id):
                break
            belief = self.object_beliefs.get(int(row["object_id"]))
            if belief is not None:
                row["dynamic_probability"] = belief.dynamic_probability
                row["motion_speed_mps"] = belief.motion_speed_mps
                row["motion_confidence"] = belief.motion_confidence

    def apply_semantic_motion(self, frame_id: int, estimates: dict[int, object]) -> None:
        """Attach C1 current-motion semantics after predicted object grouping."""
        for object_id, estimate in estimates.items():
            belief = self.object_beliefs.get(int(object_id))
            if belief is None:
                continue
            motion = float(np.clip(estimate.motion_probability, 0.0, 1.0))
            state = getattr(estimate.motion_state, "value", str(estimate.motion_state))
            belief.dynamic_identity_probability = -1.0
            belief.instantaneous_motion_probability = motion
            belief.motion_state = state
            belief.object_is_movable = True
            belief.ever_observed_moving = bool(estimate.ever_observed_moving)
            belief.motion_evidence_available = bool(estimate.evidence_available)
            # The legacy field is retained for file compatibility but now means
            # current motion risk, never a permanent object identity.
            belief.dynamic_probability = motion
            for primitive in self.primitive_beliefs.values():
                if primitive.object_id != object_id:
                    continue
                primitive.dynamic_identity_probability = -1.0
                primitive.instantaneous_motion_probability = motion
                primitive.motion_state = state
                primitive.object_is_movable = True
                primitive.ever_observed_moving = bool(estimate.ever_observed_moving)
                primitive.motion_evidence_available = bool(estimate.evidence_available)
                primitive.dynamic_probability = motion
        for rows, id_key, beliefs in (
            (self.primitive_history, "primitive_id", self.primitive_beliefs),
            (self.object_history, "object_id", self.object_beliefs),
        ):
            for row in reversed(rows):
                if int(row["frame_id"]) != int(frame_id):
                    break
                value = beliefs.get(int(row[id_key]))
                if value is None:
                    continue
                row["dynamic_probability"] = value.dynamic_probability
                row["dynamic_identity_probability"] = value.dynamic_identity_probability
                row["instantaneous_motion_probability"] = value.instantaneous_motion_probability
                row["motion_state"] = value.motion_state
                row["object_is_movable"] = int(value.object_is_movable)
                row["ever_observed_moving"] = int(value.ever_observed_moving)
                row["motion_evidence_available"] = int(value.motion_evidence_available)

    def apply_geometric_corrections(
        self, frame_id: int, estimates: dict[int, object]
    ) -> None:
        """Apply analytic prediction/correction output to persistent state.

        Visible primitive geometry remains the measured RGB-D surface.  Only
        unobserved members are propagated with the corrected object motion, so
        a temporary occlusion does not leave their projection frozen at the
        last visible frame.
        """
        for object_id, estimate in estimates.items():
            belief = self.object_beliefs.get(int(object_id))
            if belief is None:
                continue
            belief.pose[:3, 3] = np.asarray(
                estimate.corrected_position, np.float64
            )
            belief.velocity = np.asarray(
                estimate.corrected_velocity, np.float64
            )
            belief.uncertainty = float(estimate.corrected_uncertainty)
            belief.pose_covariance = np.eye(6, dtype=np.float64) * (
                belief.uncertainty * belief.uncertainty
            )
            for primitive_id, corrected in (
                estimate.corrected_primitive_positions.items()
            ):
                primitive = self.primitive_beliefs.get(int(primitive_id))
                if primitive is None or primitive.last_frame_id == frame_id:
                    continue
                corrected = np.asarray(corrected, np.float64)
                shift = corrected - primitive.centroid
                primitive.centroid = corrected
                primitive.minimum = primitive.minimum + shift
                primitive.maximum = primitive.maximum + shift
                primitive.velocity = belief.velocity.copy()
                primitive.uncertainty = max(
                    primitive.uncertainty, belief.uncertainty
                )

        for row in reversed(self.object_history):
            if int(row["frame_id"]) != int(frame_id):
                break
            belief = self.object_beliefs.get(int(row["object_id"]))
            if belief is None:
                continue
            row["uncertainty"] = belief.uncertainty
            row["position_x"] = belief.pose[0, 3]
            row["position_y"] = belief.pose[1, 3]
            row["position_z"] = belief.pose[2, 3]
            row["velocity_x"] = belief.velocity[0]
            row["velocity_y"] = belief.velocity[1]
            row["velocity_z"] = belief.velocity[2]
            row["covariance_diagonal"] = ";".join(
                f"{number:.9g}" for number in np.diag(belief.pose_covariance)
            )
        for row in reversed(self.primitive_history):
            if int(row["frame_id"]) != int(frame_id):
                break
            primitive = self.primitive_beliefs.get(int(row["primitive_id"]))
            if primitive is None:
                continue
            row["uncertainty"] = primitive.uncertainty
            row["centroid_x"] = primitive.centroid[0]
            row["centroid_y"] = primitive.centroid[1]
            row["centroid_z"] = primitive.centroid[2]
            row["velocity_x"] = primitive.velocity[0]
            row["velocity_y"] = primitive.velocity[1]
            row["velocity_z"] = primitive.velocity[2]

    def update(
        self,
        frame: RgbdFrame,
        primitives: list[Primitive],
        intrinsics: tuple[float, float, float, float, float],
    ) -> dict[int, int]:
        """Update all beliefs and return primitive_id -> object_id assignments."""
        if not self.config.enabled:
            return {}
        self._intrinsics = intrinsics[:4]
        self._depth_scale = intrinsics[4]
        timestamp = float(frame.timestamp)
        elapsed = max(0.0, timestamp - self.last_timestamp) if self.last_timestamp is not None else 0.0
        self.last_timestamp = timestamp
        self._record_pair_support(primitives, timestamp)
        for primitive in primitives:
            self._update_observed(primitive, timestamp)
        # Object IDs are assigned only after confirmation. Newly confirmed
        # adjacent patches are initialized as one group so the result does not
        # depend on primitive iteration order.
        self._assign_confirmed_groups(primitives, timestamp)
        for primitive in primitives:
            primitive.object_id = self.primitive_beliefs[primitive.primitive_id].object_id
        # Publish track-to-object evidence only from confirmed assignments.
        for primitive in primitives:
            object_id = self.primitive_beliefs[primitive.primitive_id].object_id
            if object_id <= 0:
                continue
            for track_id, weight in primitive.track_votes.items():
                if weight >= self.config.track_vote_minimum:
                    self.track_objects[track_id] = (object_id, min(1.0, weight), timestamp)
        self._update_missed(frame, timestamp, elapsed)
        self._refresh_objects(frame.frame_id, timestamp, elapsed)
        self._record_history(frame.frame_id, timestamp)
        return {
            value.primitive_id: value.object_id
            for value in self.primitive_beliefs.values()
            if value.lifecycle_state != LifecycleState.REMOVED
        }

    def _record_history(self, frame_id: int, timestamp: float) -> None:
        for value in sorted(self.primitive_beliefs.values(), key=lambda item: item.primitive_id):
            self.primitive_history.append({
                "frame_id": frame_id, "timestamp": timestamp,
                "primitive_id": value.primitive_id, "object_id": value.object_id,
                "semantic_label": value.semantic_label,
                "lifecycle_state": value.lifecycle_state.value,
                "visibility_state": value.visibility_state.value,
                "first_seen": value.first_seen, "last_seen": value.last_seen,
                "window_support": value.window_support,
                "uncertainty": value.uncertainty,
                "association_confidence": value.association_confidence,
                "dynamic_probability": value.dynamic_probability,
                "dynamic_identity_probability": value.dynamic_identity_probability,
                "instantaneous_motion_probability": value.instantaneous_motion_probability,
                "motion_state": value.motion_state,
                "object_is_movable": int(value.object_is_movable),
                "ever_observed_moving": int(value.ever_observed_moving),
                "motion_evidence_available": int(value.motion_evidence_available),
                "motion_speed_mps": value.motion_speed_mps,
                "motion_confidence": value.motion_confidence,
                "seed_kind": value.seed_kind,
                "seed_track_id": value.seed_track_id,
                "seed_association_probability": value.seed_association_probability,
                "surface_component_id": value.surface_component_id,
                "centroid_x": value.centroid[0], "centroid_y": value.centroid[1],
                "centroid_z": value.centroid[2],
                "mean_normal_x": value.mean_normal[0],
                "mean_normal_y": value.mean_normal[1],
                "mean_normal_z": value.mean_normal[2],
                "normal_variation": value.normal_variation,
                "principal_axes": ";".join(
                    f"{number:.9g}" for number in value.principal_axes.reshape(-1)
                ),
                "velocity_x": value.velocity[0], "velocity_y": value.velocity[1],
                "velocity_z": value.velocity[2],
            })
        for value in sorted(self.object_beliefs.values(), key=lambda item: item.object_id):
            self.object_history.append({
                "frame_id": frame_id, "timestamp": timestamp,
                "object_id": value.object_id,
                "primitive_ids": ";".join(str(item) for item in value.primitive_ids),
                "semantic_label": value.semantic_label,
                "visibility_state": value.visibility_state.value,
                "target_locked": int(value.target_locked),
                "first_seen": value.first_seen, "last_seen": value.last_seen,
                "last_reliable_observation": value.last_reliable_observation,
                "uncertainty": value.uncertainty,
                "disappearance_evidence": value.disappearance_evidence,
                "dynamic_probability": value.dynamic_probability,
                "dynamic_identity_probability": value.dynamic_identity_probability,
                "instantaneous_motion_probability": value.instantaneous_motion_probability,
                "motion_state": value.motion_state,
                "object_is_movable": int(value.object_is_movable),
                "ever_observed_moving": int(value.ever_observed_moving),
                "motion_evidence_available": int(value.motion_evidence_available),
                "motion_speed_mps": value.motion_speed_mps,
                "motion_confidence": value.motion_confidence,
                "position_x": value.pose[0, 3], "position_y": value.pose[1, 3],
                "position_z": value.pose[2, 3],
                "velocity_x": value.velocity[0], "velocity_y": value.velocity[1],
                "velocity_z": value.velocity[2],
                "covariance_diagonal": ";".join(
                    f"{number:.9g}" for number in np.diag(value.pose_covariance)
                ),
            })

    @staticmethod
    def _write_rows(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def export(self, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        self._write_rows(output / "primitive_beliefs.csv", self.primitive_history)
        self._write_rows(output / "object_beliefs.csv", self.object_history)

    def summary(self) -> dict:
        active = [
            value for value in self.object_beliefs.values()
            if value.primitive_ids
        ]
        target = self.object_beliefs.get(self.target_object_id) if self.target_object_id else None
        return {
            "active_objects": len(active),
            "visible_objects": sum(
                value.visibility_state == VisibilityState.VISIBLE for value in active
            ),
            "locked_object_id": self.target_object_id,
            "target_disappearance_candidate": bool(
                target is not None
                and target.disappearance_evidence
                >= self.config.target_absence_window_count
            ),
            "candidate_primitives": sum(
                value.lifecycle_state == LifecycleState.CANDIDATE
                for value in self.primitive_beliefs.values()
            ),
            "confirmed_primitives": sum(
                value.lifecycle_state == LifecycleState.CONFIRMED
                for value in self.primitive_beliefs.values()
            ),
            "stale_primitives": sum(
                value.lifecycle_state == LifecycleState.STALE
                for value in self.primitive_beliefs.values()
            ),
            "removed_primitives": sum(
                value.lifecycle_state == LifecycleState.REMOVED
                for value in self.primitive_beliefs.values()
            ),
            "dynamic_objects": sum(
                value.dynamic_probability >= 0.45 for value in active
            ),
            "current_motion_objects": sum(
                value.instantaneous_motion_probability >= 0.45 for value in active
            ),
            "movable_foreground_objects": len(active),
            "mean_object_dynamic_probability": (
                float(np.mean([value.dynamic_probability for value in active]))
                if active else 0.0
            ),
            "motion_state_counts": {
                state: sum(value.motion_state == state for value in active)
                for state in (
                    "unknown", "temporarily_stationary", "moving",
                    "restarting", "reversing", "uncertain", "occluded",
                )
            },
        }
