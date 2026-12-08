from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .io import write_ascii_ply
from .types import CameraIntrinsics, Observation, RgbdFrame


@dataclass
class PointMapConfig:
    voxel_size: float = 0.01
    depth_stride: int = 3
    probability_radius: int = 12
    static_threshold: float = 0.20
    dynamic_threshold: float = 0.45


class PointCloudMap:
    def __init__(self, camera: CameraIntrinsics, config: PointMapConfig):
        self.camera = camera
        self.config = config
        self.static_voxels: dict[tuple[int, int, int], list] = {}
        self.current_dynamic = (
            np.empty((0, 3)), np.empty((0, 3), np.uint8),
            np.empty(0), np.empty(0, np.uint32),
        )

    def _sample(self, frame: RgbdFrame):
        stride = max(1, self.config.depth_stride)
        ys = np.arange(0, frame.depth.shape[0], stride)
        xs = np.arange(0, frame.depth.shape[1], stride)
        xx, yy = np.meshgrid(xs, ys)
        raw = frame.depth[yy, xx]
        depth = raw.astype(np.float64)
        if frame.depth.dtype == np.uint16:
            depth /= self.camera.depth_scale
        valid = np.isfinite(depth) & (depth >= self.camera.minimum_depth) & (
            depth <= self.camera.maximum_depth
        )
        camera_points = np.stack((
            (xx - self.camera.cx) * depth / self.camera.fx,
            (yy - self.camera.cy) * depth / self.camera.fy,
            depth,
        ), axis=-1)
        world = camera_points @ frame.world_from_camera[:3, :3].T + frame.world_from_camera[:3, 3]
        rgb = frame.rgb[yy, xx, ::-1]
        return xx, yy, world, rgb, valid

    def integrate(self, frame: RgbdFrame, observations: list[Observation]) -> tuple[int, int]:
        probability = np.full(frame.depth.shape, 0.10, np.float32)
        for observation in observations:
            radius = self.config.probability_radius
            x, y = int(round(observation.pixel[0])), int(round(observation.pixel[1]))
            x0, x1 = max(0, x - radius), min(frame.depth.shape[1], x + radius + 1)
            y0, y1 = max(0, y - radius), min(frame.depth.shape[0], y + radius + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
            patch = probability[y0:y1, x0:x1]
            patch[mask] = np.maximum(
                patch[mask], float(observation.refined_dynamic_probability)
            )
        xx, yy, world, rgb, valid = self._sample(frame)
        sampled_probability = probability[yy, xx]
        static_mask = valid & (sampled_probability <= self.config.static_threshold)
        dynamic_mask = valid & (sampled_probability >= self.config.dynamic_threshold)
        static_points = world[static_mask]
        static_colours = rgb[static_mask].astype(np.float64)
        static_risk = sampled_probability[static_mask].astype(np.float64)
        if len(static_points):
            keys = np.floor(static_points / self.config.voxel_size).astype(np.int64)
            unique, inverse, counts = np.unique(
                keys, axis=0, return_inverse=True, return_counts=True
            )
            position_sum = np.stack([
                np.bincount(inverse, weights=static_points[:, axis], minlength=len(unique))
                for axis in range(3)
            ], axis=1)
            colour_sum = np.stack([
                np.bincount(inverse, weights=static_colours[:, axis], minlength=len(unique))
                for axis in range(3)
            ], axis=1)
            risk_sum = np.bincount(inverse, weights=static_risk, minlength=len(unique))
            for key, point_sum, rgb_sum, probability_sum, count in zip(
                unique, position_sum, colour_sum, risk_sum, counts
            ):
                key_tuple = tuple(int(value) for value in key)
                entry = self.static_voxels.setdefault(
                    key_tuple,
                    [np.zeros(3, np.float64), np.zeros(3, np.float64), 0.0, 0],
                )
                entry[0] += point_sum
                entry[1] += rgb_sum
                entry[2] += float(probability_sum)
                entry[3] += int(count)
        dynamic_points = world[dynamic_mask]
        dynamic_probability = sampled_probability[dynamic_mask]
        dynamic_colours = np.stack((
            np.full(len(dynamic_points), 255),
            np.clip(255.0 * (1.0 - dynamic_probability), 0, 255).astype(np.uint8),
            np.zeros(len(dynamic_points), np.uint8),
        ), axis=1) if len(dynamic_points) else np.empty((0, 3), np.uint8)
        track_ids = np.zeros(len(dynamic_points), np.uint32)
        if observations and len(dynamic_points):
            dynamic_pixels = np.stack((xx[dynamic_mask], yy[dynamic_mask]), axis=1)
            observation_pixels = np.asarray([value.pixel for value in observations])
            observation_tracks = np.asarray([value.track_id for value in observations])
            for begin in range(0, len(dynamic_pixels), 4096):
                block = dynamic_pixels[begin:begin + 4096]
                distances = np.sum((block[:, None, :] - observation_pixels[None, :, :]) ** 2, axis=2)
                track_ids[begin:begin + len(block)] = observation_tracks[np.argmin(distances, axis=1)]
        self.current_dynamic = (
            dynamic_points, dynamic_colours, dynamic_probability, track_ids
        )
        return int(np.sum(static_mask)), int(np.sum(dynamic_mask))

    def export(self, output: Path) -> None:
        points, colours, probability = [], [], []
        for position_sum, colour_sum, probability_sum, count in self.static_voxels.values():
            points.append(position_sum / count)
            colours.append(np.clip(colour_sum / count, 0, 255).astype(np.uint8))
            probability.append(probability_sum / count)
        static_points = np.asarray(points).reshape(-1, 3)
        static_colours = np.asarray(colours, np.uint8).reshape(-1, 3)
        static_probability = np.asarray(probability, np.float32)
        static_ids = np.zeros(len(static_points), np.uint32)
        write_ascii_ply(
            output / "static_map.ply", static_points, static_colours,
            static_probability, static_ids, "track_id",
        )
        dynamic_points, dynamic_colours, dynamic_probability, dynamic_ids = self.current_dynamic
        write_ascii_ply(
            output / "dynamic_risk_map.ply", dynamic_points, dynamic_colours,
            dynamic_probability, dynamic_ids, "track_id",
        )
        write_ascii_ply(
            output / "combined_risk_map.ply",
            np.concatenate((static_points, dynamic_points), axis=0),
            np.concatenate((static_colours, dynamic_colours), axis=0),
            np.concatenate((static_probability, dynamic_probability), axis=0),
            np.concatenate((static_ids, dynamic_ids), axis=0), "track_id",
        )
