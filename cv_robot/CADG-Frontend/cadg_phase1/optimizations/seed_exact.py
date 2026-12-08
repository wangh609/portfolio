"""Step 1 only: exact seed search and identical bounded Dijkstra semantics.

No thresholds, seeds, radius, coverage, fallback rounds or model are changed.
The frozen source is imported, never rewritten. Caches last one method/partition.
"""
from __future__ import annotations

import heapq
import numpy as np

SOURCE_SHA256 = "ae9f90cdd29e77b81a8ea70417aed35ea630f69d7b4cc9c588dedd7d5d8216d2"


def optimized_class(base):
    class ExactGrower(base):
        def _select_seeds(self, frame, observations, prior_tracks, track_to_primitive,
                          xx, yy, depth, valid, component_labels):
            # Validate separability once, not for each candidate. Irregular grids
            # continue through the authoritative implementation.
            rect = (xx.ndim == 2 and xx.shape == yy.shape and xx.size > 0
                    and np.array_equal(xx, np.broadcast_to(xx[:1, :], xx.shape))
                    and np.array_equal(yy, np.broadcast_to(yy[:, :1], yy.shape)))
            axes = None
            if rect:
                xs, ys = xx[0].astype(np.float64), yy[:, 0].astype(np.float64)
                if (np.isfinite(xs).all() and np.isfinite(ys).all()
                        and np.all(np.diff(xs) > 0) and np.all(np.diff(ys) > 0)):
                    axes = (xx, yy, xs, ys)
            self._selection_cache = {"axes": axes, "inverse": None}
            try:
                return super()._select_seeds(frame, observations, prior_tracks,
                    track_to_primitive, xx, yy, depth, valid, component_labels)
            finally:
                del self._selection_cache

        def _project(self, frame, camera, world_point):
            cache = getattr(self, "_selection_cache", None)
            if cache is None:
                return base._project(frame, camera, world_point)
            if cache["inverse"] is None:
                cache["inverse"] = np.linalg.inv(frame.world_from_camera)
            point = cache["inverse"] @ np.append(world_point, 1.0)
            if not np.isfinite(point).all() or point[2] <= 1e-6:
                return None
            return (camera.fx * point[0] / point[2] + camera.cx,
                    camera.fy * point[1] / point[2] + camera.cy, point[2])

        def _snap(self, x, y, expected_depth, xx, yy, depth, valid):
            axes = getattr(self, "_selection_cache", {}).get("axes")
            radius = max(1.0, float(self.config.seed_snap_radius_pixels))
            if (axes is None or axes[0] is not xx or axes[1] is not yy
                    or not np.isfinite([x, y, radius]).all()):
                return super()._snap(x, y, expected_depth, xx, yy, depth, valid)
            xs, ys = axes[2:]
            # One extra grid row/column preserves boundary inclusion under FP
            # rounding; the original circular test below is authoritative.
            c0 = max(0, int(np.searchsorted(xs, x-radius, side="left"))-1)
            c1 = min(len(xs), int(np.searchsorted(xs, x+radius, side="right"))+1)
            r0 = max(0, int(np.searchsorted(ys, y-radius, side="left"))-1)
            r1 = min(len(ys), int(np.searchsorted(ys, y+radius, side="right"))+1)
            local = np.argwhere(valid[r0:r1, c0:c1] & (
                (xx[r0:r1, c0:c1].astype(np.float64)-x)**2
                + (yy[r0:r1, c0:c1].astype(np.float64)-y)**2 <= radius*radius))
            if not len(local):
                return None
            rows, columns = local[:, 0]+r0, local[:, 1]+c0
            pixel_cost = ((xx[rows, columns].astype(np.float64)-x)**2
                          + (yy[rows, columns].astype(np.float64)-y)**2)/(radius*radius)
            depth_cost = np.zeros_like(pixel_cost)
            if expected_depth > 0.0 and np.isfinite(expected_depth):
                depth_cost = np.abs(depth[rows, columns]-expected_depth)/max(
                    1e-6, self.config.maximum_depth_jump)
            best = int(np.argmin(pixel_cost+depth_cost))
            return int(rows[best]), int(columns[best])

        @staticmethod
        def _adjacency(valid, horizontal, vertical, horizontal_cost, vertical_cost):
            height, width = valid.shape
            adjacency = [[] for _ in range(height*width)]
            # Append L, R, U, D in exactly the legacy visitation order.
            for delta, edge, costs, shift in (
                    (-1, horizontal, horizontal_cost, 1),
                    (1, horizontal, horizontal_cost, 0),
                    (-width, vertical, vertical_cost, width),
                    (width, vertical, vertical_cost, 0)):
                rr, cc = np.nonzero(edge)
                nodes = rr*width+cc+shift
                values = costs[rr, cc].astype(np.float64).tolist()
                for node, value in zip(nodes.tolist(), values):
                    adjacency[node].append((node+delta, value))
            return adjacency

        def _grow(self, seeds, valid, horizontal, vertical, horizontal_cost, vertical_cost):
            arrays = (valid, horizontal, vertical, horizontal_cost, vertical_cost)
            cached = getattr(self, "_growth_cache", None)
            if cached is not None and all(a is b for a, b in zip(arrays, cached[0])):
                adjacency = cached[1]
            else:
                adjacency = self._adjacency(*arrays)
                if getattr(self, "_in_partition", False):
                    self._growth_cache = (arrays, adjacency)
            height, width = valid.shape
            owner = [-1]*(height*width)
            distance = [float("inf")]*len(owner)
            queue = []
            for index, seed in enumerate(seeds):
                node = seed.row*width+seed.column
                owner[node], distance[node] = index, 0.0
                heapq.heappush(queue, (0.0, index, node))
            maximum = float(self.config.maximum_geodesic_radius_m)
            push, pop = heapq.heappush, heapq.heappop
            while queue:
                current, seed_index, node = pop(queue)
                if owner[node] != seed_index or current > distance[node]+1e-12:
                    continue
                for neighbour, cost in adjacency[node]:
                    candidate = current+cost
                    if candidate > maximum:
                        continue
                    old, old_owner = distance[neighbour], owner[neighbour]
                    if candidate < old-1e-12 or (
                            abs(candidate-old) <= 1e-12 and seed_index < old_owner):
                        distance[neighbour], owner[neighbour] = candidate, seed_index
                        # Flat row-major index has the same ordering as (row,col).
                        push(queue, (candidate, seed_index, neighbour))
            owner = np.asarray(owner, dtype=np.int32).reshape(height, width)
            owner[~valid] = -1
            return owner, np.asarray(distance, dtype=np.float64).reshape(height, width)

        def partition(self, *args, **kwargs):
            self._in_partition = True
            self._growth_cache = None
            try:
                return super().partition(*args, **kwargs)
            finally:
                self._growth_cache = None
                self._in_partition = False

    return ExactGrower


def install(builder):
    """Isolated instance only; authoritative module/classes remain untouched."""
    base = type(builder.seeded_grower)
    import hashlib
    import inspect
    from pathlib import Path
    source = Path(inspect.getfile(base))
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Frozen seeded_growth.py differs; do not apply blindly")
    builder.seeded_grower = optimized_class(base)(builder.camera, builder.config)
