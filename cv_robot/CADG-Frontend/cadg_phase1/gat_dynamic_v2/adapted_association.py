"""Adapter that replays a trained association head through the legacy oracle API."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .model import FastSlowTemporalMotionGAT


CHECKPOINT_FORMAT = "cadg_association_adapter_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class AdaptedAssociationOracle:
    """Expose the adapted PyTorch association head as ``FrozenDualHeadGAT.compute``.

    Candidate construction, handcrafted edge features and baseline probabilities
    remain authoritative in the deployed NumPy implementation.  Only the learned
    association residual and its calibration are replaced by the trained adapter.
    """

    def __init__(
        self,
        weights_path: str | Path,
        checkpoint_path: str | Path,
        *,
        expected_checkpoint_sha256: str | None = None,
        device: str | None = None,
        batch_size: int = 4096,
    ):
        from cadg_phase1.gat import FrozenDualHeadGAT

        self.weights_path = Path(weights_path).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        self.checkpoint_sha256 = sha256(self.checkpoint_path)
        if (
            expected_checkpoint_sha256 is not None
            and self.checkpoint_sha256 != expected_checkpoint_sha256
        ):
            raise RuntimeError(
                "Association checkpoint SHA-256 mismatch: "
                f"expected {expected_checkpoint_sha256}, got {self.checkpoint_sha256}"
            )
        self._feature_oracle = FrozenDualHeadGAT(self.weights_path, strict_hash=True)
        self.input_dimension = self._feature_oracle.input_dimension
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        try:
            payload = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=True
            )
        except TypeError:
            payload = torch.load(self.checkpoint_path, map_location="cpu")
        if payload.get("format") != CHECKPOINT_FORMAT:
            raise RuntimeError(f"Unsupported checkpoint format: {payload.get('format')}")
        if payload.get("legacy_weights_sha256") != sha256(self.weights_path):
            raise RuntimeError("Checkpoint was not trained from the deployed legacy weights")
        self.selected_gate = float(payload["selected_gate"])
        if not 0.0 < self.selected_gate < 1.0:
            raise RuntimeError("Checkpoint selected_gate is invalid")
        self.dataset_manifest_sha256 = str(payload["dataset_manifest_sha256"])
        self.best_epoch = int(payload["best_epoch"])
        self.model = FastSlowTemporalMotionGAT(dropout=0.0)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.to(self.device).eval()

    def _build_features(self, candidate):
        return self._feature_oracle._build_features(candidate)

    def _baseline(self, candidate):
        return self._feature_oracle._baseline(candidate)

    def _vector(self, name: str):
        """Delegate normalization vectors required by the dataset builder."""
        return self._feature_oracle._vector(name)

    @property
    def temperature(self) -> float:
        return float(self.model.association_temperature.detach().cpu().item())

    @property
    def calibration_bias(self) -> float:
        return float(self.model.association_calibration_bias.detach().cpu().item())

    def compute(self, candidates):
        if not candidates:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty.copy()
        grouped: dict[int, list[int]] = defaultdict(list)
        for index, candidate in enumerate(candidates):
            grouped[int(candidate.feature_id)].append(index)
        group_indices = list(grouped.values())
        maximum_candidates = max(len(indices) for indices in group_indices)
        if maximum_candidates > 5:
            raise RuntimeError(
                f"Checkpoint supports at most 5 candidates, got {maximum_candidates}"
            )
        count = len(group_indices)
        edge = np.zeros((count, 5, self.input_dimension), dtype=np.float32)
        valid = np.zeros((count, 5), dtype=bool)
        baseline = np.full((count, 5), 0.5, dtype=np.float32)
        for row, indices in enumerate(group_indices):
            group_candidates = [candidates[original] for original in indices]
            group_features = self._build_features(group_candidates)
            for column, original in enumerate(indices):
                candidate = candidates[original]
                edge[row, column] = group_features[column]
                baseline[row, column] = self._baseline(candidate)
                valid[row, column] = True
        result = np.zeros(len(candidates), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, count, self.batch_size):
                stop = min(start + self.batch_size, count)
                edge_tensor = torch.from_numpy(edge[start:stop]).to(self.device)
                valid_tensor = torch.from_numpy(valid[start:stop]).to(self.device)
                baseline_tensor = torch.from_numpy(baseline[start:stop]).to(self.device)
                logits, _ = self.model._association_forward(
                    edge_tensor, valid_tensor, baseline_tensor
                )
                probabilities = torch.sigmoid(
                    logits / self.model.association_temperature
                    + self.model.association_calibration_bias
                ).cpu().numpy()
                for local_row, indices in enumerate(group_indices[start:stop]):
                    for column, original in enumerate(indices):
                        result[original] = probabilities[local_row, column]
        # Dynamic output is deliberately unavailable: this stage replays only the
        # association path and must not silently train or deploy the dynamic head.
        return result, np.zeros_like(result)

    def report(self) -> dict:
        return {
            "type": "adapted_pytorch_association_oracle",
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_format": CHECKPOINT_FORMAT,
            "selected_gate": self.selected_gate,
            "best_epoch": self.best_epoch,
            "training_dataset_manifest_sha256": self.dataset_manifest_sha256,
            "device": str(self.device),
            "temperature": self.temperature,
            "calibration_bias": self.calibration_bias,
            "legacy_feature_and_baseline_oracle": str(self.weights_path),
        }
