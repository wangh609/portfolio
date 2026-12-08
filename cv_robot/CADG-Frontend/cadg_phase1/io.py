from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .types import FrameRecord, RgbdFrame


class FrameManifest:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.records: list[FrameRecord] = []
        with self.path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                self.records.append(FrameRecord(
                    frame_id=int(row["frame_id"]), timestamp=float(row["timestamp"]),
                    rgb_path=self._resolve(row["rgb_path"]),
                    depth_path=self._resolve(row["depth_path"]),
                    pose_path=self._resolve(row["pose_path"]),
                ))
        if not self.records:
            raise RuntimeError(f"Frame manifest contains no records: {self.path}")

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.path.parent / path).resolve()

    @staticmethod
    def _pose(path: Path) -> np.ndarray:
        values = np.fromstring(path.read_text(encoding="utf-8"), sep=" ", dtype=np.float64)
        if values.size != 16:
            raise RuntimeError(f"Pose must contain 16 row-major values: {path}")
        pose = values.reshape(4, 4)
        if not np.allclose(pose[3], (0.0, 0.0, 0.0, 1.0), atol=1e-3):
            raise RuntimeError(f"Pose is not homogeneous T_world_camera: {path}")
        return pose

    def load(self, index: int) -> RgbdFrame:
        import cv2

        record = self.records[index]
        rgb = cv2.imread(str(record.rgb_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(record.depth_path), cv2.IMREAD_UNCHANGED)
        if rgb is None:
            raise RuntimeError(f"Cannot load RGB image: {record.rgb_path}")
        if depth is None:
            raise RuntimeError(f"Cannot load depth image: {record.depth_path}")
        if rgb.shape[:2] != depth.shape[:2]:
            raise RuntimeError(f"RGB/depth dimensions differ at frame {record.frame_id}")
        if depth.dtype not in (np.uint16, np.float32):
            raise RuntimeError(f"Depth must be uint16 or float32, got {depth.dtype}")
        return RgbdFrame(
            record.frame_id, record.timestamp, rgb, depth, self._pose(record.pose_path)
        )


def write_ascii_ply(
    path: str | Path,
    positions: np.ndarray,
    colours: np.ndarray,
    probabilities: np.ndarray,
    identifiers: np.ndarray,
    identifier_name: str,
    extra_identifiers: dict[str, np.ndarray] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    positions = np.asarray(positions).reshape(-1, 3)
    colours = np.asarray(colours).reshape(-1, 3)
    probabilities = np.asarray(probabilities).reshape(-1)
    identifiers = np.asarray(identifiers).reshape(-1)
    extras = {
        name: np.asarray(values).reshape(-1)
        for name, values in (extra_identifiers or {}).items()
    }
    if not (
        len(positions) == len(colours) == len(probabilities) == len(identifiers)
        and all(len(values) == len(positions) for values in extras.values())
    ):
        raise ValueError("PLY field lengths differ")
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(
            "ply\nformat ascii 1.0\n"
            f"element vertex {len(positions)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "property float dynamic_probability\n"
            f"property uint {identifier_name}\n"
        )
        for name in extras:
            stream.write(f"property uint {name}\n")
        stream.write("end_header\n")
        for index, (point, colour, probability, identifier) in enumerate(zip(
            positions, colours, probabilities, identifiers
        )):
            extra_values = "".join(
                f" {int(values[index])}" for values in extras.values()
            )
            stream.write(
                f"{point[0]:.8g} {point[1]:.8g} {point[2]:.8g} "
                f"{int(colour[0])} {int(colour[1])} {int(colour[2])} "
                f"{float(probability):.8g} {int(identifier)}{extra_values}\n"
            )
