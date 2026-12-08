"""Format-v7 motion runtime with reference and accepted pinned-I/O executors."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .gat_dynamic_v2.model import FastSlowTemporalMotionGAT
from .gat_dynamic_v2.temporal_features import (
    TemporalObservation,
    build_fast_temporal_features,
    build_temporal_features,
)
from .types import Candidate


EXPECTED_CHECKPOINT_SHA256 = "ea39fd4598f44e58347306153cd92c7f34fcb04754634a68aeffbfecd979ba17"
EXECUTION_MODES = ("reference", "pinned_async")
MAXIMUM_CANDIDATES = 5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class DynamicHeadV3Result:
    motion_probability: np.ndarray
    dynamic_identity_probability: np.ndarray
    transition_gate_mean: np.ndarray
    world_velocity_mps: np.ndarray


class DynamicHeadV3Runtime:
    """Run the frozen format-v7 head without changing its numerical operations."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        feature_oracle,
        *,
        execution_mode: str = "reference",
        device: str = "auto",
        strict_hash: bool = True,
    ):
        self.path = Path(checkpoint_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.sha256 = _sha256(self.path)
        if strict_hash and self.sha256 != EXPECTED_CHECKPOINT_SHA256:
            raise RuntimeError(
                f"Dynamic-head-v3 SHA-256 mismatch: expected "
                f"{EXPECTED_CHECKPOINT_SHA256}, got {self.sha256}"
            )
        if execution_mode not in EXECUTION_MODES:
            raise ValueError(f"Unknown execution mode: {execution_mode}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if execution_mode == "pinned_async" and device != "cuda":
            raise RuntimeError("pinned_async requires CUDA")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.device = torch.device(device)
        self.execution_mode = execution_mode
        try:
            checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(self.path, map_location="cpu")
        if (
            checkpoint.get("format_version") != 7
            or checkpoint.get("model_type") != "FastSlowTemporalMotionGAT"
            or abs(float(checkpoint.get("association_gate", -1.0)) - 0.93) > 1e-12
        ):
            raise RuntimeError("Dynamic-head-v3 checkpoint metadata is invalid")
        self.model = FastSlowTemporalMotionGAT(dropout=0.0)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.freeze_association()
        self.model.to(self.device).eval()
        self.dynamic_temperature = float(checkpoint["dynamic_temperature"])
        self.dynamic_calibration_bias = float(checkpoint["dynamic_calibration_bias"])
        self.training_threshold = float(checkpoint["dynamic_threshold"])
        self.feature_oracle = feature_oracle
        self.capacity = 0
        self.host_buffers: dict[str, torch.Tensor] = {}
        self.device_buffers: dict[str, torch.Tensor] = {}
        self.output_buffers: dict[str, torch.Tensor] = {}
        self.last_timing = {}
        self.timing_totals = {
            "calls": 0,
            "samples": 0,
            "feature_build_seconds": 0.0,
            "cpu_stage_seconds": 0.0,
            "host_to_device_seconds": 0.0,
            "model_seconds": 0.0,
            "postprocess_seconds": 0.0,
            "total_seconds": 0.0,
        }

    def _node_features(
        self, observation: TemporalObservation, candidate_count: int
    ) -> np.ndarray:
        raw = np.asarray((
            max(0.0, observation.pixel_u) / 640.0,
            max(0.0, observation.pixel_v) / 480.0,
            np.log1p(max(0.0, observation.depth_m)),
            0.0 if observation.depth_m > 0.0 else 1.0,
            np.log1p(max(0, candidate_count)),
        ), np.float32)
        return (
            (raw - self.feature_oracle._vector("node_input_mean"))
            / self.feature_oracle._vector("node_input_std")
        ).astype(np.float32)

    def _ensure_capacity(self, requested: int) -> None:
        if self.execution_mode != "pinned_async" or requested <= self.capacity:
            return
        capacity = 1
        while capacity < requested:
            capacity *= 2
        shapes = {
            "edge_features": (capacity, MAXIMUM_CANDIDATES, 24),
            "valid_edges": (capacity, MAXIMUM_CANDIDATES),
            "baseline": (capacity, MAXIMUM_CANDIDATES),
            "node_features": (capacity, 5),
            "temporal_features": (capacity, 12),
            "fast_temporal_features": (capacity, 12),
        }
        self.host_buffers = {}
        self.device_buffers = {}
        for name, shape in shapes.items():
            dtype = torch.bool if name == "valid_edges" else torch.float32
            self.host_buffers[name] = torch.empty(
                shape, dtype=dtype, device="cpu", pin_memory=True
            )
            self.device_buffers[name] = torch.empty(
                shape, dtype=dtype, device=self.device
            )
        self.output_buffers = {
            "motion": torch.empty(
                (capacity,), dtype=torch.float32, device="cpu", pin_memory=True
            ),
            "transition": torch.empty(
                (capacity,), dtype=torch.float32, device="cpu", pin_memory=True
            ),
        }
        self.capacity = capacity

    def _execute_reference(self, arrays: dict[str, np.ndarray]):
        timing = {"cpu_stage_seconds": 0.0}
        stage = time.perf_counter()
        host = {name: torch.from_numpy(value) for name, value in arrays.items()}
        timing["cpu_stage_seconds"] = time.perf_counter() - stage
        _synchronize(self.device)
        stage = time.perf_counter()
        tensors = {name: value.to(self.device) for name, value in host.items()}
        _synchronize(self.device)
        timing["host_to_device_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        with torch.no_grad():
            _, logits, diagnostics = self.model(
                tensors["edge_features"], tensors["valid_edges"],
                tensors["baseline"], tensors["node_features"],
                tensors["temporal_features"], tensors["fast_temporal_features"],
                return_diagnostics=True,
            )
        _synchronize(self.device)
        timing["model_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        motion = torch.sigmoid(
            logits / self.dynamic_temperature + self.dynamic_calibration_bias
        ).detach().cpu().numpy()
        transition = diagnostics["transition_gate_mean"].detach().cpu().numpy()
        _synchronize(self.device)
        timing["postprocess_seconds"] = time.perf_counter() - stage
        return motion, transition, timing

    def _execute_pinned(self, arrays: dict[str, np.ndarray]):
        count = int(arrays["node_features"].shape[0])
        self._ensure_capacity(count)
        timing = {}
        stage = time.perf_counter()
        host = {}
        for name, source_array in arrays.items():
            destination = self.host_buffers[name][:count]
            destination.copy_(torch.from_numpy(source_array), non_blocking=False)
            host[name] = destination
        timing["cpu_stage_seconds"] = time.perf_counter() - stage
        _synchronize(self.device)
        stage = time.perf_counter()
        tensors = {}
        for name, source in host.items():
            destination = self.device_buffers[name][:count]
            destination.copy_(source, non_blocking=True)
            tensors[name] = destination
        _synchronize(self.device)
        timing["host_to_device_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        with torch.inference_mode():
            _, logits, diagnostics = self.model(
                tensors["edge_features"], tensors["valid_edges"],
                tensors["baseline"], tensors["node_features"],
                tensors["temporal_features"], tensors["fast_temporal_features"],
                return_diagnostics=True,
            )
        _synchronize(self.device)
        timing["model_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        probability = torch.sigmoid(
            logits / self.dynamic_temperature + self.dynamic_calibration_bias
        )
        transition = diagnostics["transition_gate_mean"]
        self.output_buffers["motion"][:count].copy_(probability, non_blocking=True)
        self.output_buffers["transition"][:count].copy_(transition, non_blocking=True)
        _synchronize(self.device)
        timing["postprocess_seconds"] = time.perf_counter() - stage
        return (
            self.output_buffers["motion"][:count].numpy(),
            self.output_buffers["transition"][:count].numpy(),
            timing,
        )

    def infer(
        self,
        candidate_groups: Sequence[Sequence[Candidate]],
        observations: Sequence[TemporalObservation],
        histories: Sequence[Sequence[TemporalObservation]],
    ) -> DynamicHeadV3Result:
        started = time.perf_counter()
        if not (len(candidate_groups) == len(observations) == len(histories)):
            raise ValueError("Dynamic-head-v3 batch inputs have inconsistent lengths")
        batch = len(candidate_groups)
        if batch == 0:
            empty = np.empty(0, np.float32)
            return DynamicHeadV3Result(empty, empty, empty, np.empty((0, 3), np.float32))
        feature_started = time.perf_counter()
        edge = np.zeros((batch, MAXIMUM_CANDIDATES, 24), np.float32)
        valid = np.zeros((batch, MAXIMUM_CANDIDATES), bool)
        baseline = np.full((batch, MAXIMUM_CANDIDATES), 0.5, np.float32)
        node = np.empty((batch, 5), np.float32)
        temporal = np.empty((batch, 12), np.float32)
        fast = np.empty((batch, 12), np.float32)
        world_velocity = np.empty((batch, 3), np.float32)
        for row, (group_value, observation, history) in enumerate(
            zip(candidate_groups, observations, histories)
        ):
            group = list(group_value)
            count = len(group)
            if not 1 <= count <= MAXIMUM_CANDIDATES:
                raise ValueError(f"Invalid candidate count: {count}")
            edge[row, :count] = self.feature_oracle._build_features(group)
            valid[row, :count] = True
            baseline[row, :count] = [
                self.feature_oracle._baseline(value) for value in group
            ]
            node[row] = self._node_features(observation, count)
            slow = build_temporal_features(observation, history)
            rapid = build_fast_temporal_features(observation, history, slow)
            slow[1:8] = np.clip(slow[1:8], -2.0, 2.0)
            rapid[1:8] = np.clip(rapid[1:8], -2.0, 2.0)
            rapid[10] = np.clip(rapid[10], 0.0, 4.0)
            temporal[row] = slow
            fast[row] = rapid
            world_velocity[row] = slow[4:7]
        feature_seconds = time.perf_counter() - feature_started
        arrays = {
            "edge_features": edge,
            "valid_edges": valid,
            "baseline": baseline,
            "node_features": node,
            "temporal_features": temporal,
            "fast_temporal_features": fast,
        }
        if self.execution_mode == "reference":
            motion, transition, timing = self._execute_reference(arrays)
        else:
            motion, transition, timing = self._execute_pinned(arrays)
        total_seconds = time.perf_counter() - started
        self.last_timing = {
            "feature_build_seconds": feature_seconds,
            **timing,
            "total_seconds": total_seconds,
            "samples": batch,
        }
        self.timing_totals["calls"] += 1
        self.timing_totals["samples"] += batch
        for name in (
            "feature_build_seconds", "cpu_stage_seconds",
            "host_to_device_seconds", "model_seconds",
            "postprocess_seconds", "total_seconds",
        ):
            self.timing_totals[name] += float(self.last_timing[name])
        identity = np.full(batch, -1.0, np.float32)
        return DynamicHeadV3Result(
            np.asarray(motion, np.float32), identity,
            np.asarray(transition, np.float32), world_velocity,
        )

    def report(self) -> dict:
        calls = max(1, int(self.timing_totals["calls"]))
        means = {
            name.replace("_seconds", "_seconds_per_call"):
                float(self.timing_totals[name]) / calls
            for name in (
                "feature_build_seconds", "cpu_stage_seconds",
                "host_to_device_seconds", "model_seconds",
                "postprocess_seconds", "total_seconds",
            )
        }
        return {
            "status": "PASS",
            "enabled": True,
            "model_type": "FastSlowTemporalMotionGAT",
            "format_version": 7,
            "checkpoint": str(self.path),
            "sha256": self.sha256,
            "device": str(self.device),
            "execution_mode": self.execution_mode,
            "training_threshold": self.training_threshold,
            "semantic_outputs": ["instantaneous_motion_probability"],
            "object_identity_owner": "ObjectBeliefManager",
            "buffer_capacity": self.capacity,
            "timing_totals": self.timing_totals,
            "mean_timing": means,
        }
