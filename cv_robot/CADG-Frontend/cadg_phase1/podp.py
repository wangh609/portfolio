from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .io import write_ascii_ply
from .seeded_growth import SeededSurfaceGrower, SurfaceSeed
from .types import CameraIntrinsics, Observation, Primitive, RgbdFrame


@dataclass
class PODPConfig:
    enabled: bool = True
    segmentation_mode: str = "connected_surface"
    depth_stride: int = 3
    probability_radius: int = 12
    minimum_points: int = 15
    maximum_depth_jump: float = 0.025
    maximum_point_gap: float = 0.030
    maximum_colour_distance: float = 70.0
    maximum_dynamic_gap: float = 0.55
    maximum_normal_angle_degrees: float = 35.0
    seed_association_threshold: float = 0.70
    seed_minimum_confidence: float = 0.20
    seed_nms_radius_pixels: float = 18.0
    seed_snap_radius_pixels: float = 9.0
    bootstrap_seed_spacing_pixels: float = 42.0
    maximum_seeds_per_component: int = 64
    maximum_geodesic_radius_m: float = 0.085
    maximum_uncovered_seed_rounds: int = 8
    growth_colour_weight: float = 0.30
    growth_normal_weight: float = 0.45
    growth_dynamic_weight: float = 0.20
    # Legacy option name retained for existing configurations. In v1.3 this is
    # strictly local surface-fragment deduplication, never object inference.
    object_merge_enabled: bool = True
    merge_minimum_boundary_contacts: int = 2
    merge_maximum_depth_jump: float = 0.045
    merge_maximum_point_gap: float = 0.045
    merge_maximum_colour_distance: float = 180.0
    merge_maximum_dynamic_gap: float = 0.15
    merge_maximum_extent: float = 0.18
    association_distance: float = 0.10
    identity_maximum_colour_distance: float = 45.0
    maximum_missed_frames: int = 5
    workspace_min_x: float = -0.40
    workspace_max_x: float = 0.00
    workspace_min_y: float = -0.40
    workspace_max_y: float = 0.40
    workspace_min_z: float = 0.758
    workspace_max_z: float = 1.20


@dataclass
class Track:
    primitive_id: int
    centroid: np.ndarray
    mean_rgb: np.ndarray
    missed_frames: int = 0


class PODPBuilder:
    """Conservative visible-surface primitive builder for phase 1."""

    def __init__(self, camera: CameraIntrinsics, config: PODPConfig):
        self.camera = camera
        self.config = config
        self.next_primitive_id = 1
        self.tracks: list[Track] = []
        self.history: list[Primitive] = []
        self.latest = self._empty_points()
        self.latest_primitives: list[Primitive] = []
        self.latest_initial_component_count = 0
        self.latest_merge_count = 0
        self.latest_seed_count = 0
        self.latest_seed_kind_counts: dict[str, int] = {}
        self.latest_seeds: list[SurfaceSeed] = []
        self.track_to_primitive: dict[int, int] = {}
        self.seeded_grower = SeededSurfaceGrower(camera, config)

    @staticmethod
    def _empty_points():
        return {
            "position": np.empty((0, 3), np.float64),
            "rgb": np.empty((0, 3), np.uint8),
            "probability": np.empty(0, np.float32),
            "confidence": np.empty(0, np.float32),
            "primitive_id": np.empty(0, np.uint32),
            "object_id": np.empty(0, np.uint32),
            "pixel_x": np.empty(0, np.uint16),
            "pixel_y": np.empty(0, np.uint16),
            "normal": np.empty((0, 3), np.float32),
        }

    def _probability_maps(
        self, shape: tuple[int, int], observations: list[Observation]
    ) -> tuple[np.ndarray, np.ndarray]:
        probability = np.full(shape, 0.10, np.float32)
        confidence = np.zeros(shape, np.float32)
        radius = max(1, self.config.probability_radius)
        for observation in observations:
            x, y = (int(round(observation.pixel[0])), int(round(observation.pixel[1])))
            x0, x1 = max(0, x - radius), min(shape[1], x + radius + 1)
            y0, y1 = max(0, y - radius), min(shape[0], y + radius + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
            local_confidence = confidence[y0:y1, x0:x1]
            replace = mask & (observation.refinement_confidence >= local_confidence)
            local_confidence[replace] = observation.refinement_confidence
            probability[y0:y1, x0:x1][replace] = np.clip(
                observation.refined_dynamic_probability, 0.0, 1.0
            )
        return probability, confidence

    def _sample(self, frame: RgbdFrame, probability: np.ndarray, confidence: np.ndarray):
        stride = max(1, self.config.depth_stride)
        ys = np.arange(0, frame.depth.shape[0], stride)
        xs = np.arange(0, frame.depth.shape[1], stride)
        xx, yy = np.meshgrid(xs, ys)
        depth = frame.depth[yy, xx].astype(np.float64)
        if frame.depth.dtype == np.uint16:
            depth /= self.camera.depth_scale
        camera_points = np.stack((
            (xx - self.camera.cx) * depth / self.camera.fx,
            (yy - self.camera.cy) * depth / self.camera.fy,
            depth,
        ), axis=-1)
        world = camera_points @ frame.world_from_camera[:3, :3].T + frame.world_from_camera[:3, 3]
        valid = (
            np.isfinite(depth)
            & (depth >= self.camera.minimum_depth)
            & (depth <= self.camera.maximum_depth)
            & (world[..., 0] >= self.config.workspace_min_x)
            & (world[..., 0] <= self.config.workspace_max_x)
            & (world[..., 1] >= self.config.workspace_min_y)
            & (world[..., 1] <= self.config.workspace_max_y)
            & (world[..., 2] >= self.config.workspace_min_z)
            & (world[..., 2] <= self.config.workspace_max_z)
        )
        return (
            xx, yy, depth, world, frame.rgb[yy, xx, ::-1].copy(),
            probability[yy, xx], confidence[yy, xx], valid,
        )

    def _edges(
        self, depth: np.ndarray, world: np.ndarray, rgb: np.ndarray,
        probability: np.ndarray, valid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        def compatible(a, b, va, vb):
            return (
                va & vb
                & (np.abs(depth[a] - depth[b]) <= self.config.maximum_depth_jump)
                & (np.linalg.norm(world[a] - world[b], axis=-1) <= self.config.maximum_point_gap)
                & (np.linalg.norm(rgb[a].astype(np.float32) - rgb[b].astype(np.float32), axis=-1)
                   <= self.config.maximum_colour_distance)
                & (np.abs(probability[a] - probability[b]) <= self.config.maximum_dynamic_gap)
            )
        horizontal = compatible(
            (slice(None), slice(None, -1)), (slice(None), slice(1, None)),
            valid[:, :-1], valid[:, 1:],
        )
        vertical = compatible(
            (slice(None, -1), slice(None)), (slice(1, None), slice(None)),
            valid[:-1, :], valid[1:, :],
        )
        return horizontal, vertical

    def _components(
        self, valid: np.ndarray, horizontal: np.ndarray, vertical: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        height, width = valid.shape
        if height == 0 or width == 0 or not np.any(valid):
            return []
        # Encode the exact 4-neighbour graph as a binary image: original samples
        # occupy even/even pixels and compatible edges occupy the pixels between
        # them. OpenCV then computes the same graph components in compiled code.
        graph = np.zeros((2 * height - 1, 2 * width - 1), np.uint8)
        graph[::2, ::2] = valid
        graph[::2, 1::2] = horizontal
        graph[1::2, ::2] = vertical
        count, labels = cv2.connectedComponents(graph, connectivity=4)
        node_labels = labels[::2, ::2]
        sizes = np.bincount(node_labels.ravel(), minlength=count)
        components = []
        for label in np.flatnonzero(sizes[1:] >= self.config.minimum_points) + 1:
            rows, columns = np.where(node_labels == label)
            components.append((rows, columns))
        return components

    def _merge_components(
        self, members: list[tuple[np.ndarray, np.ndarray]], depth: np.ndarray,
        world: np.ndarray, rgb: np.ndarray, probability: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Deduplicate touching measurements of one local surface region.

        This is deliberately not object inference. Multiple returned primitives
        may later share one object_id in the object-belief layer. Only measured
        neighbouring samples are used; no simulator labels or completion enter.
        """
        if not self.config.object_merge_enabled or len(members) < 2:
            return members
        labels = np.full(depth.shape, -1, np.int32)
        for component, (rows, columns) in enumerate(members):
            labels[rows, columns] = component
        contacts: dict[tuple[int, int], int] = {}

        def accumulate(a, b):
            left, right = labels[a], labels[b]
            different = (left >= 0) & (right >= 0) & (left != right)
            if not np.any(different):
                return
            compatible = (
                different
                & (np.abs(depth[a] - depth[b]) <= self.config.merge_maximum_depth_jump)
                & (np.linalg.norm(world[a] - world[b], axis=-1)
                   <= self.config.merge_maximum_point_gap)
                & (np.linalg.norm(
                    rgb[a].astype(np.float32) - rgb[b].astype(np.float32), axis=-1
                ) <= self.config.merge_maximum_colour_distance)
                & (np.abs(probability[a] - probability[b])
                   <= self.config.merge_maximum_dynamic_gap)
            )
            first = left[compatible]
            second = right[compatible]
            for one, two in zip(first.tolist(), second.tolist()):
                pair = (one, two) if one < two else (two, one)
                contacts[pair] = contacts.get(pair, 0) + 1

        accumulate(
            (slice(None), slice(None, -1)), (slice(None), slice(1, None))
        )
        accumulate(
            (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        )
        parent = list(range(len(members)))
        bounds_min = [np.min(world[rows, columns], axis=0) for rows, columns in members]
        bounds_max = [np.max(world[rows, columns], axis=0) for rows, columns in members]

        def root(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        minimum_contacts = max(1, self.config.merge_minimum_boundary_contacts)
        for (one, two), count in sorted(contacts.items(), key=lambda item: -item[1]):
            if count < minimum_contacts:
                continue
            first, second = root(one), root(two)
            if first == second:
                continue
            combined_minimum = np.minimum(bounds_min[first], bounds_min[second])
            combined_maximum = np.maximum(bounds_max[first], bounds_max[second])
            if np.any(
                combined_maximum - combined_minimum > self.config.merge_maximum_extent
            ):
                continue
            parent[second] = first
            bounds_min[first] = combined_minimum
            bounds_max[first] = combined_maximum

        grouped: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for index, member in enumerate(members):
            grouped.setdefault(root(index), []).append(member)
        merged = []
        for group in grouped.values():
            merged.append((
                np.concatenate([value[0] for value in group]),
                np.concatenate([value[1] for value in group]),
            ))
        return merged

    def _assign_ids(
        self, primitives: list[Primitive], seeds: list[SurfaceSeed | None] | None = None
    ) -> None:
        def compatible_identity(primitive: Primitive, track: Track) -> bool:
            distance = float(np.linalg.norm(primitive.centroid - track.centroid))
            colour = float(np.linalg.norm(primitive.mean_rgb - track.mean_rgb))
            return (
                distance <= self.config.association_distance
                and colour <= self.config.identity_maximum_colour_distance
            )

        used: set[int] = set()
        used_ids: set[int] = set()
        next_tracks: list[Track] = []
        seed_by_primitive = {
            id(primitive): seed
            for primitive, seed in zip(primitives, seeds or [None] * len(primitives))
        }
        for primitive in sorted(primitives, key=lambda value: value.point_count, reverse=True):
            best_index, best_cost = None, float("inf")
            seed = seed_by_primitive.get(id(primitive))
            preferred_id = 0
            if seed is not None:
                preferred_id = int(seed.prior_primitive_id)
                if preferred_id <= 0 and seed.track_id > 0:
                    preferred_id = int(self.track_to_primitive.get(seed.track_id, 0))
            if preferred_id > 0 and preferred_id not in used_ids:
                preferred_index = next((
                    index for index, track in enumerate(self.tracks)
                    if index not in used and track.primitive_id == preferred_id
                    and compatible_identity(primitive, track)
                ), None)
                if preferred_index is not None:
                    primitive.primitive_id = preferred_id
                    used_ids.add(preferred_id)
                    used.add(preferred_index)
                    next_tracks.append(Track(
                        primitive.primitive_id, primitive.centroid.copy(),
                        primitive.mean_rgb.copy(),
                    ))
                    continue
            for index, track in enumerate(self.tracks):
                if index in used:
                    continue
                if track.primitive_id in used_ids:
                    continue
                distance = float(np.linalg.norm(primitive.centroid - track.centroid))
                if not compatible_identity(primitive, track):
                    continue
                colour = float(np.linalg.norm(primitive.mean_rgb - track.mean_rgb)) / 255.0
                cost = distance + 0.025 * colour
                if cost < best_cost:
                    best_index, best_cost = index, cost
            if best_index is None:
                primitive.primitive_id = self.next_primitive_id
                self.next_primitive_id += 1
            else:
                primitive.primitive_id = self.tracks[best_index].primitive_id
                used.add(best_index)
            used_ids.add(primitive.primitive_id)
            next_tracks.append(Track(
                primitive.primitive_id, primitive.centroid.copy(), primitive.mean_rgb.copy()
            ))
        for index, track in enumerate(self.tracks):
            if index in used:
                continue
            track.missed_frames += 1
            if track.missed_frames <= self.config.maximum_missed_frames:
                next_tracks.append(track)
        self.tracks = next_tracks

    @staticmethod
    def _surface_geometry(
        points: np.ndarray, normals: np.ndarray
    ) -> tuple[np.ndarray, float, np.ndarray]:
        known = normals[np.linalg.norm(normals, axis=1) > 0.5]
        if len(known):
            mean_normal = np.mean(known, axis=0)
            length = float(np.linalg.norm(mean_normal))
            if length > 1e-10:
                mean_normal /= length
            normal_variation = float(np.mean(
                1.0 - np.abs(np.clip(known @ mean_normal, -1.0, 1.0))
            ))
        else:
            mean_normal = np.zeros(3, np.float64)
            normal_variation = 1.0
        centred = points - np.mean(points, axis=0)
        covariance = centred.T @ centred / max(1, len(points))
        _, axes = np.linalg.eigh(covariance)
        axes = axes[:, ::-1]
        if np.linalg.det(axes) < 0.0:
            axes[:, -1] *= -1.0
        return mean_normal, normal_variation, axes

    def integrate(self, frame: RgbdFrame, observations: list[Observation]) -> int:
        self.latest = self._empty_points()
        self.latest_primitives = []
        self.latest_initial_component_count = 0
        self.latest_merge_count = 0
        self.latest_seed_count = 0
        self.latest_seed_kind_counts = {}
        self.latest_seeds = []
        if not self.config.enabled:
            return 0
        probability_map, confidence_map = self._probability_maps(frame.depth.shape, observations)
        xx, yy, depth, world, rgb, probability, confidence, valid = self._sample(
            frame, probability_map, confidence_map
        )
        seed_records: list[SurfaceSeed | None]
        surface_component_ids: list[int]
        normals = np.zeros_like(world, np.float64)
        if self.config.segmentation_mode == "seeded_surface":
            partition = self.seeded_grower.partition(
                frame, observations, list(self.tracks), self.track_to_primitive,
                xx, yy, depth, world, rgb, probability, valid,
            )
            members = partition.members
            seed_records = list(partition.seeds)
            surface_component_ids = list(partition.component_ids)
            normals = partition.normals
            self.latest_initial_component_count = partition.measured_component_count
            self.latest_seed_count = partition.selected_seed_count
            self.latest_seed_kind_counts = partition.seed_kind_counts
        elif self.config.segmentation_mode == "connected_surface":
            horizontal, vertical = self._edges(depth, world, rgb, probability, valid)
            members = self._components(valid, horizontal, vertical)
            self.latest_initial_component_count = len(members)
            members = self._merge_components(
                members, depth, world, rgb, probability
            )
            self.latest_merge_count = self.latest_initial_component_count - len(members)
            seed_records = [None] * len(members)
            surface_component_ids = list(range(1, len(members) + 1))
        else:
            raise ValueError(
                f"Unknown PODP segmentation_mode: {self.config.segmentation_mode}"
            )
        retained_members: list[tuple[np.ndarray, np.ndarray]] = []
        retained_seeds: list[SurfaceSeed | None] = []
        retained_component_ids: list[int] = []
        for (rows, columns), seed, component_id in zip(
            members, seed_records, surface_component_ids
        ):
            if len(rows) < self.config.minimum_points:
                continue
            points = world[rows, columns]
            colours = rgb[rows, columns]
            mean_normal, normal_variation, principal_axes = self._surface_geometry(
                points, normals[rows, columns]
            )
            primitive = Primitive(
                primitive_id=0, frame_id=frame.frame_id, timestamp=frame.timestamp,
                centroid=np.mean(points, axis=0), minimum=np.min(points, axis=0),
                maximum=np.max(points, axis=0), mean_rgb=np.mean(colours, axis=0),
                dynamic_probability=float(np.mean(probability[rows, columns])),
                confidence=float(np.mean(confidence[rows, columns])), point_count=len(rows),
                dynamic_identity_probability=-1.0,
                instantaneous_motion_probability=float(
                    np.mean(probability[rows, columns])
                ),
                motion_state="unknown",
                seed_kind=seed.kind if seed is not None else "legacy",
                seed_pixel=(
                    (int(xx[seed.row, seed.column]), int(yy[seed.row, seed.column]))
                    if seed is not None else (-1, -1)
                ),
                seed_track_id=seed.track_id if seed is not None else 0,
                seed_association_probability=(
                    seed.association_probability if seed is not None else 0.0
                ),
                surface_component_id=int(component_id),
                mean_normal=mean_normal, normal_variation=normal_variation,
                principal_axes=principal_axes,
            )
            self.latest_primitives.append(primitive)
            retained_members.append((rows, columns))
            retained_seeds.append(seed)
            retained_component_ids.append(int(component_id))
        members = retained_members
        seed_records = retained_seeds
        surface_component_ids = retained_component_ids
        self._assign_ids(self.latest_primitives, seed_records)
        self.latest_seeds = [
            seed for seed in seed_records if seed is not None
        ]
        positions, colours, probabilities, confidences, ids, point_normals = [], [], [], [], [], []
        pixel_x, pixel_y = [], []
        for primitive, (rows, columns) in zip(self.latest_primitives, members):
            count = len(rows)
            positions.append(world[rows, columns])
            colours.append(rgb[rows, columns])
            probabilities.append(probability[rows, columns])
            confidences.append(confidence[rows, columns])
            ids.append(np.full(count, primitive.primitive_id, np.uint32))
            point_normals.append(normals[rows, columns].astype(np.float32))
            pixel_x.append(xx[rows, columns].astype(np.uint16))
            pixel_y.append(yy[rows, columns].astype(np.uint16))
            self.history.append(primitive)
        if positions:
            self.latest = {
                "position": np.concatenate(positions), "rgb": np.concatenate(colours),
                "probability": np.concatenate(probabilities),
                "confidence": np.concatenate(confidences),
                "primitive_id": np.concatenate(ids),
                "object_id": np.zeros(sum(len(value) for value in ids), np.uint32),
                "pixel_x": np.concatenate(pixel_x), "pixel_y": np.concatenate(pixel_y),
                "normal": np.concatenate(point_normals),
            }
            self._attach_track_votes(observations)
            self.track_to_primitive = {
                int(track_id): int(primitive.primitive_id)
                for primitive in self.latest_primitives
                for track_id in primitive.track_votes
            }
        return len(self.latest_primitives)

    def _attach_track_votes(self, observations: list[Observation]) -> None:
        """Attach sparse GAT-track evidence to measured primitives."""
        if not observations or not len(self.latest["primitive_id"]):
            return
        pixels = np.stack((self.latest["pixel_x"], self.latest["pixel_y"]), axis=1)
        primitive_ids = self.latest["primitive_id"]
        for observation in observations:
            distances = np.sum(
                (pixels.astype(np.float64) - np.asarray(observation.pixel)[None, :]) ** 2,
                axis=1,
            )
            nearest = int(np.argmin(distances))
            if distances[nearest] > float(self.config.probability_radius ** 2):
                continue
            primitive_id = int(primitive_ids[nearest])
            primitive = next(
                value for value in self.latest_primitives
                if value.primitive_id == primitive_id
            )
            weight = float(np.clip(
                observation.association_probability
                * max(0.10, observation.refinement_confidence), 0.0, 1.0
            ))
            primitive.track_votes[observation.track_id] = (
                primitive.track_votes.get(observation.track_id, 0.0) + weight
            )
        for primitive in self.latest_primitives:
            total = sum(primitive.track_votes.values())
            primitive.association_confidence = (
                max(primitive.track_votes.values()) / total if total > 0.0 else 0.0
            )

    def assign_object_ids(self, assignments: dict[int, int]) -> None:
        """Apply object-layer assignments without changing primitive boundaries."""
        for primitive in self.latest_primitives:
            primitive.object_id = int(assignments.get(primitive.primitive_id, 0))
        if len(self.latest["primitive_id"]):
            self.latest["object_id"] = np.asarray([
                assignments.get(int(identifier), 0)
                for identifier in self.latest["primitive_id"]
            ], np.uint32)

    def apply_object_motion(self, estimates: dict[int, object]) -> None:
        """Fuse post-grouping object motion into exported primitive labels."""
        for primitive in self.latest_primitives:
            estimate = estimates.get(int(primitive.object_id))
            if estimate is None:
                continue
            primitive.dynamic_probability = max(
                primitive.dynamic_probability,
                float(np.clip(estimate.dynamic_probability, 0.0, 1.0)),
            )
            primitive.confidence = max(
                primitive.confidence,
                float(np.clip(estimate.confidence, 0.0, 1.0)),
            )
        for object_id, estimate in estimates.items():
            mask = self.latest["object_id"] == int(object_id)
            if not np.any(mask):
                continue
            self.latest["probability"][mask] = np.maximum(
                self.latest["probability"][mask],
                float(np.clip(estimate.dynamic_probability, 0.0, 1.0)),
            )
            self.latest["confidence"][mask] = np.maximum(
                self.latest["confidence"][mask],
                float(np.clip(estimate.confidence, 0.0, 1.0)),
            )

    def export_frame_labels(self, output: Path, frame_id: int) -> Path:
        """Save inference labels for exact offline evaluation against held-out GT."""
        target = output / "podp_labels" / f"{frame_id:06d}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            pixel_x=self.latest["pixel_x"], pixel_y=self.latest["pixel_y"],
            position=self.latest["position"].astype(np.float32),
            primitive_id=self.latest["primitive_id"], object_id=self.latest["object_id"],
            dynamic_probability=self.latest["probability"],
            confidence=self.latest["confidence"],
            normal=self.latest["normal"],
            seed_primitive_id=np.asarray([
                primitive.primitive_id for primitive in self.latest_primitives
            ], np.uint32),
            seed_pixel_x=np.asarray([
                primitive.seed_pixel[0] for primitive in self.latest_primitives
            ], np.int32),
            seed_pixel_y=np.asarray([
                primitive.seed_pixel[1] for primitive in self.latest_primitives
            ], np.int32),
            seed_kind=np.asarray([
                primitive.seed_kind for primitive in self.latest_primitives
            ], dtype="U24"),
            seed_track_id=np.asarray([
                primitive.seed_track_id for primitive in self.latest_primitives
            ], np.int64),
            seed_association_probability=np.asarray([
                primitive.seed_association_probability
                for primitive in self.latest_primitives
            ], np.float32),
            seed_surface_component_id=np.asarray([
                primitive.surface_component_id
                for primitive in self.latest_primitives
            ], np.int32),
        )
        return target

    @staticmethod
    def _stable_colours(ids: np.ndarray) -> np.ndarray:
        output = np.empty((len(ids), 3), np.uint8)
        for index, identifier in enumerate(ids.astype(np.uint64)):
            value = (int(identifier) * 2654435761) ^ (int(identifier) >> 17)
            output[index] = (
                64 + (value & 0x9F), 64 + ((value >> 8) & 0x9F),
                64 + ((value >> 16) & 0x9F),
            )
        return output

    @staticmethod
    def _probability_colours(probability: np.ndarray) -> np.ndarray:
        p = np.clip(probability, 0.0, 1.0)
        output = np.zeros((len(p), 3), np.uint8)
        low = p <= 0.5
        alpha = p[low] * 2.0
        output[low] = np.stack((255 * alpha, 255 * alpha, 255 * (1 - alpha)), axis=1)
        alpha = (p[~low] - 0.5) * 2.0
        output[~low] = np.stack((np.full_like(alpha, 255), 255 * (1 - alpha), np.zeros_like(alpha)), axis=1)
        return output

    def export(self, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        points = self.latest
        write_ascii_ply(
            output / "podp_primitives.ply", points["position"],
            self._stable_colours(points["primitive_id"]), points["probability"],
            points["primitive_id"], "primitive_id",
            {"object_id": points["object_id"]},
        )
        write_ascii_ply(
            output / "podp_probability.ply", points["position"],
            self._probability_colours(points["probability"]), points["probability"],
            points["primitive_id"], "primitive_id",
        )
        write_ascii_ply(
            output / "podp_objects.ply", points["position"],
            self._stable_colours(points["object_id"]), points["probability"],
            points["object_id"], "object_id",
            {"primitive_id": points["primitive_id"]},
        )
        with (output / "podp_primitives.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "frame_id", "timestamp", "primitive_id", "point_count", "centroid_x",
                "centroid_y", "centroid_z", "min_x", "min_y", "min_z", "max_x",
                "max_y", "max_z", "mean_red", "mean_green", "mean_blue",
                "dynamic_probability", "confidence", "object_id", "semantic_label",
                "association_confidence", "seed_kind", "seed_pixel_x", "seed_pixel_y",
                "seed_track_id", "seed_association_probability",
                "surface_component_id",
                "mean_normal_x", "mean_normal_y", "mean_normal_z", "normal_variation",
                "axis_00", "axis_01", "axis_02", "axis_10", "axis_11", "axis_12",
                "axis_20", "axis_21", "axis_22",
            ))
            for primitive in self.history:
                writer.writerow((
                    primitive.frame_id, primitive.timestamp, primitive.primitive_id,
                    primitive.point_count, *primitive.centroid, *primitive.minimum,
                    *primitive.maximum, *primitive.mean_rgb,
                    primitive.dynamic_probability, primitive.confidence,
                    primitive.object_id, primitive.semantic_label,
                    primitive.association_confidence,
                    primitive.seed_kind, *primitive.seed_pixel,
                    primitive.seed_track_id, primitive.seed_association_probability,
                    primitive.surface_component_id,
                    *primitive.mean_normal, primitive.normal_variation,
                    *primitive.principal_axes.reshape(-1),
                ))
