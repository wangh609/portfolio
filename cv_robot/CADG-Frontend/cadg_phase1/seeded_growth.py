from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Iterable

import cv2
import numpy as np

from .types import CameraIntrinsics, Observation, RgbdFrame


@dataclass(frozen=True)
class SurfaceSeed:
    row: int
    column: int
    kind: str
    track_id: int = 0
    association_probability: float = 0.0
    prior_primitive_id: int = 0


@dataclass
class SeededPartition:
    members: list[tuple[np.ndarray, np.ndarray]]
    seeds: list[SurfaceSeed]
    component_ids: list[int]
    normals: np.ndarray
    measured_component_count: int
    selected_seed_count: int
    seed_kind_counts: dict[str, int]


class SeededSurfaceGrower:
    """Partition an organized measured surface by bounded multi-source growth."""

    def __init__(self, camera: CameraIntrinsics, config: Any):
        self.camera = camera
        self.config = config

    @staticmethod
    def _normals(world: np.ndarray, valid: np.ndarray) -> np.ndarray:
        normals = np.zeros_like(world, dtype=np.float64)
        if world.shape[0] < 3 or world.shape[1] < 3:
            return normals
        dx = world[1:-1, 2:] - world[1:-1, :-2]
        dy = world[2:, 1:-1] - world[:-2, 1:-1]
        centre_valid = (
            valid[1:-1, 1:-1]
            & valid[1:-1, 2:] & valid[1:-1, :-2]
            & valid[2:, 1:-1] & valid[:-2, 1:-1]
        )
        normal = np.cross(dx, dy)
        length = np.linalg.norm(normal, axis=-1)
        good = centre_valid & np.isfinite(length) & (length > 1e-10)
        normal[good] /= length[good, None]
        normal[~good] = 0.0
        normals[1:-1, 1:-1] = normal
        return normals

    def _edges_and_costs(
        self,
        depth: np.ndarray,
        world: np.ndarray,
        rgb: np.ndarray,
        probability: np.ndarray,
        valid: np.ndarray,
        normals: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cosine_limit = math.cos(math.radians(self.config.maximum_normal_angle_degrees))

        def evaluate(a, b, valid_a, valid_b):
            depth_gap = np.abs(depth[a] - depth[b])
            point_gap = np.linalg.norm(world[a] - world[b], axis=-1)
            colour_gap = np.linalg.norm(
                rgb[a].astype(np.float32) - rgb[b].astype(np.float32), axis=-1
            )
            dynamic_gap = np.abs(probability[a] - probability[b])
            first_normal = normals[a]
            second_normal = normals[b]
            first_length = np.linalg.norm(first_normal, axis=-1)
            second_length = np.linalg.norm(second_normal, axis=-1)
            normal_known = (first_length > 0.5) & (second_length > 0.5)
            normal_dot = np.sum(first_normal * second_normal, axis=-1)
            normal_ok = (~normal_known) | (normal_dot >= cosine_limit)
            compatible = (
                valid_a & valid_b
                & (depth_gap <= self.config.maximum_depth_jump)
                & (point_gap <= self.config.maximum_point_gap)
                & (colour_gap <= self.config.maximum_colour_distance)
                & (dynamic_gap <= self.config.maximum_dynamic_gap)
                & normal_ok
            )
            normal_penalty = np.zeros_like(point_gap)
            denominator = max(1e-6, 1.0 - cosine_limit)
            normal_penalty[normal_known] = np.clip(
                (1.0 - normal_dot[normal_known]) / denominator, 0.0, 1.0
            )
            cost = point_gap * (
                1.0
                + self.config.growth_colour_weight * np.clip(
                    colour_gap / max(1e-6, self.config.maximum_colour_distance), 0.0, 1.0
                )
                + self.config.growth_normal_weight * normal_penalty
                + self.config.growth_dynamic_weight * np.clip(
                    dynamic_gap / max(1e-6, self.config.maximum_dynamic_gap), 0.0, 1.0
                )
            )
            cost[~compatible] = np.inf
            return compatible, cost

        horizontal, horizontal_cost = evaluate(
            (slice(None), slice(None, -1)), (slice(None), slice(1, None)),
            valid[:, :-1], valid[:, 1:],
        )
        vertical, vertical_cost = evaluate(
            (slice(None, -1), slice(None)), (slice(1, None), slice(None)),
            valid[:-1, :], valid[1:, :],
        )
        return horizontal, vertical, horizontal_cost, vertical_cost

    @staticmethod
    def _component_labels(
        valid: np.ndarray, horizontal: np.ndarray, vertical: np.ndarray
    ) -> tuple[int, np.ndarray]:
        height, width = valid.shape
        if height == 0 or width == 0 or not np.any(valid):
            return 0, np.zeros(valid.shape, np.int32)
        graph = np.zeros((2 * height - 1, 2 * width - 1), np.uint8)
        graph[::2, ::2] = valid
        graph[::2, 1::2] = horizontal
        graph[1::2, ::2] = vertical
        count, labels = cv2.connectedComponents(graph, connectivity=4)
        return count - 1, labels[::2, ::2]

    @staticmethod
    def _project(
        frame: RgbdFrame, camera: CameraIntrinsics, world_point: np.ndarray
    ) -> tuple[float, float, float] | None:
        camera_from_world = np.linalg.inv(frame.world_from_camera)
        point = camera_from_world @ np.append(world_point, 1.0)
        if not np.isfinite(point).all() or point[2] <= 1e-6:
            return None
        return (
            camera.fx * point[0] / point[2] + camera.cx,
            camera.fy * point[1] / point[2] + camera.cy,
            point[2],
        )

    def _snap(
        self,
        x: float,
        y: float,
        expected_depth: float,
        xx: np.ndarray,
        yy: np.ndarray,
        depth: np.ndarray,
        valid: np.ndarray,
    ) -> tuple[int, int] | None:
        radius = max(1.0, float(self.config.seed_snap_radius_pixels))
        candidates = np.argwhere(
            valid
            & ((xx.astype(np.float64) - x) ** 2 + (yy.astype(np.float64) - y) ** 2
               <= radius * radius)
        )
        if not len(candidates):
            return None
        rows, columns = candidates[:, 0], candidates[:, 1]
        pixel_cost = (
            (xx[rows, columns].astype(np.float64) - x) ** 2
            + (yy[rows, columns].astype(np.float64) - y) ** 2
        ) / (radius * radius)
        depth_cost = np.zeros_like(pixel_cost)
        if expected_depth > 0.0 and np.isfinite(expected_depth):
            depth_cost = np.abs(depth[rows, columns] - expected_depth) / max(
                1e-6, self.config.maximum_depth_jump
            )
        best = int(np.argmin(pixel_cost + depth_cost))
        return int(rows[best]), int(columns[best])

    def _select_seeds(
        self,
        frame: RgbdFrame,
        observations: list[Observation],
        prior_tracks: Iterable[Any],
        track_to_primitive: dict[int, int],
        xx: np.ndarray,
        yy: np.ndarray,
        depth: np.ndarray,
        valid: np.ndarray,
        component_labels: np.ndarray,
    ) -> list[SurfaceSeed]:
        seeds: list[SurfaceSeed] = []
        occupied: set[tuple[int, int]] = set()
        minimum_spacing_squared = float(self.config.seed_nms_radius_pixels) ** 2

        def add(seed: SurfaceSeed, enforce_spacing: bool = True) -> bool:
            if (seed.row, seed.column) in occupied:
                return False
            if enforce_spacing:
                x = float(xx[seed.row, seed.column])
                y = float(yy[seed.row, seed.column])
                for current in seeds:
                    if component_labels[current.row, current.column] != component_labels[
                        seed.row, seed.column
                    ]:
                        continue
                    dx = float(xx[current.row, current.column]) - x
                    dy = float(yy[current.row, current.column]) - y
                    if dx * dx + dy * dy < minimum_spacing_squared:
                        return False
            seeds.append(seed)
            occupied.add((seed.row, seed.column))
            return True

        reliable = sorted(
            (
                value for value in observations
                if value.association_probability >= self.config.seed_association_threshold
                and value.refinement_confidence >= self.config.seed_minimum_confidence
            ),
            key=lambda value: (
                value.association_probability * value.refinement_confidence,
                value.association_probability,
            ),
            reverse=True,
        )
        for observation in reliable:
            snapped = self._snap(
                observation.pixel[0], observation.pixel[1], observation.depth,
                xx, yy, depth, valid,
            )
            if snapped is None:
                continue
            add(SurfaceSeed(
                snapped[0], snapped[1], "gat", observation.track_id,
                observation.association_probability,
                track_to_primitive.get(observation.track_id, 0),
            ))

        for track in prior_tracks:
            projected = self._project(frame, self.camera, track.centroid)
            if projected is None:
                continue
            snapped = self._snap(
                projected[0], projected[1], projected[2], xx, yy, depth, valid
            )
            if snapped is None:
                continue
            add(SurfaceSeed(
                snapped[0], snapped[1], "track_projection", 0, 0.5,
                int(track.primitive_id),
            ))

        spacing_squared = float(self.config.bootstrap_seed_spacing_pixels) ** 2
        labels = sorted(int(value) for value in np.unique(component_labels) if value > 0)
        for label in labels:
            points = np.argwhere(component_labels == label)
            if not len(points):
                continue
            component_seeds = [
                seed for seed in seeds
                if component_labels[seed.row, seed.column] == label
            ]
            coordinates = np.stack((
                xx[points[:, 0], points[:, 1]],
                yy[points[:, 0], points[:, 1]],
            ), axis=1).astype(np.float64)
            if component_seeds:
                seed_coordinates = np.asarray([
                    (xx[seed.row, seed.column], yy[seed.row, seed.column])
                    for seed in component_seeds
                ], np.float64)
                minimum_distance = np.min(
                    np.sum((coordinates[:, None] - seed_coordinates[None]) ** 2, axis=2),
                    axis=1,
                )
            else:
                centre = np.mean(coordinates, axis=0)
                first = int(np.argmin(np.sum((coordinates - centre) ** 2, axis=1)))
                row, column = (int(value) for value in points[first])
                add(SurfaceSeed(row, column, "bootstrap"), enforce_spacing=False)
                component_seeds.append(seeds[-1])
                minimum_distance = np.sum((coordinates - coordinates[first]) ** 2, axis=1)
            while (
                len(component_seeds) < self.config.maximum_seeds_per_component
                and float(np.max(minimum_distance)) > spacing_squared
            ):
                farthest = int(np.argmax(minimum_distance))
                row, column = (int(value) for value in points[farthest])
                seed = SurfaceSeed(row, column, "bootstrap")
                if not add(seed, enforce_spacing=False):
                    minimum_distance[farthest] = 0.0
                    continue
                component_seeds.append(seed)
                distance = np.sum((coordinates - coordinates[farthest]) ** 2, axis=1)
                minimum_distance = np.minimum(minimum_distance, distance)
        return seeds

    def _grow(
        self,
        seeds: list[SurfaceSeed],
        valid: np.ndarray,
        horizontal: np.ndarray,
        vertical: np.ndarray,
        horizontal_cost: np.ndarray,
        vertical_cost: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        height, width = valid.shape
        owner = np.full((height, width), -1, np.int32)
        distance = np.full((height, width), np.inf, np.float64)
        queue: list[tuple[float, int, int, int]] = []
        for index, seed in enumerate(seeds):
            owner[seed.row, seed.column] = index
            distance[seed.row, seed.column] = 0.0
            heapq.heappush(queue, (0.0, index, seed.row, seed.column))

        maximum = float(self.config.maximum_geodesic_radius_m)
        while queue:
            current_distance, seed_index, row, column = heapq.heappop(queue)
            if owner[row, column] != seed_index or current_distance > distance[row, column] + 1e-12:
                continue
            neighbours = []
            if column > 0 and horizontal[row, column - 1]:
                neighbours.append((row, column - 1, horizontal_cost[row, column - 1]))
            if column + 1 < width and horizontal[row, column]:
                neighbours.append((row, column + 1, horizontal_cost[row, column]))
            if row > 0 and vertical[row - 1, column]:
                neighbours.append((row - 1, column, vertical_cost[row - 1, column]))
            if row + 1 < height and vertical[row, column]:
                neighbours.append((row + 1, column, vertical_cost[row, column]))
            for next_row, next_column, edge_cost in neighbours:
                candidate = current_distance + float(edge_cost)
                if candidate > maximum:
                    continue
                old = distance[next_row, next_column]
                old_owner = owner[next_row, next_column]
                if candidate < old - 1e-12 or (
                    abs(candidate - old) <= 1e-12 and seed_index < old_owner
                ):
                    distance[next_row, next_column] = candidate
                    owner[next_row, next_column] = seed_index
                    heapq.heappush(
                        queue, (candidate, seed_index, next_row, next_column)
                    )
        owner[~valid] = -1
        return owner, distance

    def partition(
        self,
        frame: RgbdFrame,
        observations: list[Observation],
        prior_tracks: Iterable[Any],
        track_to_primitive: dict[int, int],
        xx: np.ndarray,
        yy: np.ndarray,
        depth: np.ndarray,
        world: np.ndarray,
        rgb: np.ndarray,
        probability: np.ndarray,
        valid: np.ndarray,
    ) -> SeededPartition:
        normals = self._normals(world, valid)
        horizontal, vertical, horizontal_cost, vertical_cost = self._edges_and_costs(
            depth, world, rgb, probability, valid, normals
        )
        component_count, component_labels = self._component_labels(
            valid, horizontal, vertical
        )
        seeds = self._select_seeds(
            frame, observations, prior_tracks, track_to_primitive,
            xx, yy, depth, valid, component_labels,
        )
        owner, _ = self._grow(
            seeds, valid, horizontal, vertical, horizontal_cost, vertical_cost
        )

        # A bounded primitive must not expand indefinitely.  If the initial seed
        # cover leaves a measured region beyond the geodesic radius, create a
        # geometry seed there and repartition.  This is deterministic and uses no
        # evaluation labels.
        for _ in range(int(self.config.maximum_uncovered_seed_rounds)):
            uncovered = valid & (owner < 0)
            if not np.any(uncovered):
                break
            labels = np.unique(component_labels[uncovered])
            added = False
            for label in labels:
                points = np.argwhere(uncovered & (component_labels == label))
                if not len(points):
                    continue
                centre = np.mean(points, axis=0)
                selected = int(np.argmin(np.sum((points - centre) ** 2, axis=1)))
                row, column = (int(value) for value in points[selected])
                seeds.append(SurfaceSeed(row, column, "bootstrap"))
                added = True
            if not added:
                break
            owner, _ = self._grow(
                seeds, valid, horizontal, vertical, horizontal_cost, vertical_cost
            )

        members: list[tuple[np.ndarray, np.ndarray]] = []
        retained_seeds: list[SurfaceSeed] = []
        retained_component_ids: list[int] = []
        for index, seed in enumerate(seeds):
            rows, columns = np.where(owner == index)
            if len(rows) < self.config.minimum_points:
                continue
            members.append((rows, columns))
            retained_seeds.append(seed)
            retained_component_ids.append(
                int(component_labels[seed.row, seed.column])
            )
        kind_counts: dict[str, int] = {}
        for seed in retained_seeds:
            kind_counts[seed.kind] = kind_counts.get(seed.kind, 0) + 1
        return SeededPartition(
            members=members,
            seeds=retained_seeds,
            component_ids=retained_component_ids,
            normals=normals,
            measured_component_count=component_count,
            selected_seed_count=len(retained_seeds),
            seed_kind_counts=kind_counts,
        )
