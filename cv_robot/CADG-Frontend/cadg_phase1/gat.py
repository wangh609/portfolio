from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .types import Candidate


EXPECTED_WEIGHT_SHA256 = "6484577eebdad74eca42db4fc7f48439fa296b677f27e563868b669067bc99f3"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _elu(values: np.ndarray) -> np.ndarray:
    output = values.astype(np.float32, copy=True)
    negative = output < 0.0
    output[negative] = np.exp(output[negative]) - 1.0
    return output


def _sigmoid(value: float) -> float:
    value = max(-80.0, min(80.0, float(value)))
    return 1.0 / (1.0 + math.exp(-value))


class FrozenDualHeadGAT:
    """Numerically faithful NumPy port of the validated C++ inference path."""

    MATRIX_KEYS = (
        "input_mean", "input_std", "node_input_mean", "node_input_std",
        "input_encoder_weight", "input_encoder_bias", "input_refine_weight",
        "input_refine_bias", "block1_attention_weight", "block1_attention_bias",
        "block1_attention_source", "block1_attention_destination",
        "block1_edge_attention_weight", "block1_edge_attention_bias",
        "block1_output_weight", "block1_output_bias", "block2_attention_weight",
        "block2_attention_bias", "block2_attention_source",
        "block2_attention_destination", "block2_edge_attention_weight",
        "block2_edge_attention_bias", "block2_output_weight", "block2_output_bias",
        "classifier_hidden_weight", "classifier_hidden_bias",
        "classifier_output_weight", "classifier_output_bias", "node_encoder_weight",
        "node_encoder_bias", "dynamic_hidden_weight", "dynamic_hidden_bias",
        "dynamic_output_weight", "dynamic_output_bias",
    )

    BASE_FEATURES = (
        "descriptor_distance", "descriptor_distance_sq_norm",
        "log_reprojection_error", "reprojection_error_sq_norm",
        "log_depth_error", "depth_error_sq_norm", "depth_missing", "scale_level",
        "orientation_sin", "orientation_cos", "log_track_length",
        "log_keyframe_count", "log_candidate_count", "descriptor_delta_to_best",
        "reprojection_delta_to_best", "depth_delta_to_best",
        "descriptor_rank_fraction", "reprojection_rank_fraction",
        "depth_rank_fraction",
    )

    def __init__(self, weights_path: str | Path, strict_hash: bool = True):
        self.path = Path(weights_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.sha256 = _sha256(self.path)
        if strict_hash and self.sha256 != EXPECTED_WEIGHT_SHA256:
            raise RuntimeError(
                f"Frozen GAT SHA-256 mismatch: expected {EXPECTED_WEIGHT_SHA256}, "
                f"got {self.sha256}"
            )
        self._load()
        self._validate()

    @staticmethod
    def _sequence(node, strings: bool) -> list:
        if node.empty() or not node.isSeq():
            raise RuntimeError("Expected an OpenCV YAML sequence")
        return [node.at(i).string() if strings else int(node.at(i).real())
                for i in range(node.size())]

    @staticmethod
    def _scalar(storage, key: str, integer: bool = False):
        node = storage.getNode(key)
        if node.empty():
            raise RuntimeError(f"Missing GAT scalar: {key}")
        value = node.real()
        return int(value) if integer else float(value)

    def _load(self) -> None:
        storage = cv2.FileStorage(str(self.path), cv2.FILE_STORAGE_READ)
        if not storage.isOpened():
            raise RuntimeError(f"Cannot open GAT weights: {self.path}")
        try:
            self.format_version = self._scalar(storage, "format_version", True)
            self.model_type = storage.getNode("model_type").string()
            self.input_dimension = self._scalar(storage, "input_dimension", True)
            self.node_input_dimension = self._scalar(storage, "node_input_dimension", True)
            self.model_dimension = self._scalar(storage, "model_dimension", True)
            self.attention_heads = self._scalar(storage, "attention_heads", True)
            self.attention_head_dimension = self._scalar(
                storage, "attention_head_dimension", True
            )
            self.temperature = self._scalar(storage, "temperature")
            self.calibration_bias = self._scalar(storage, "calibration_bias")
            self.dynamic_temperature = self._scalar(storage, "dynamic_temperature")
            self.dynamic_calibration_bias = self._scalar(
                storage, "dynamic_calibration_bias"
            )
            self.dynamic_threshold = self._scalar(storage, "dynamic_threshold")
            self.baseline_residual_logit_scale = self._scalar(
                storage, "baseline_residual_logit_scale"
            )
            self.edge_feature_indices = self._sequence(
                storage.getNode("edge_feature_indices"), False
            )
            self.feature_names = self._sequence(storage.getNode("feature_names"), True)
            self.source_names = self._sequence(storage.getNode("source_names"), True)
            self.node_feature_names = self._sequence(
                storage.getNode("node_feature_names"), True
            )
            self.matrices: dict[str, np.ndarray] = {}
            for key in self.MATRIX_KEYS:
                matrix = storage.getNode(key).mat()
                if matrix is None or matrix.size == 0:
                    raise RuntimeError(f"Missing GAT matrix: {key}")
                self.matrices[key] = np.asarray(matrix, dtype=np.float32)
        finally:
            storage.release()

    def _validate(self) -> None:
        if self.format_version != 4 or self.model_type != "DualHeadAssociationDynamicGAT":
            raise RuntimeError(
                f"Expected dual-head format 4, got {self.format_version}/{self.model_type}"
            )
        if tuple(self.feature_names[:19]) != self.BASE_FEATURES:
            raise RuntimeError("GAT feature ordering differs from the validated model")
        expected_names = list(self.BASE_FEATURES) + [f"source_{v}" for v in self.source_names]
        if self.feature_names != expected_names or "unknown" not in self.source_names:
            raise RuntimeError("GAT source feature schema is invalid")
        if self.input_dimension != len(self.feature_names):
            raise RuntimeError("GAT input dimension does not match feature names")
        if self.model_dimension != self.attention_heads * self.attention_head_dimension:
            raise RuntimeError("GAT attention dimensions are inconsistent")
        if self.node_input_dimension != 5:
            raise RuntimeError("Dual-head GAT node input dimension must be five")
        expected_node_names = [
            "feature_u_normalized", "feature_v_normalized", "log_depth",
            "depth_missing", "log_candidate_count",
        ]
        if self.node_feature_names != expected_node_names:
            raise RuntimeError("GAT node feature ordering is invalid")
        md, ind, heads, hd = (
            self.model_dimension, self.input_dimension,
            self.attention_heads, self.attention_head_dimension,
        )
        expected_shapes = {
            "input_encoder_weight": (md, ind), "input_refine_weight": (md, md),
            "block1_attention_weight": (md, md), "block1_attention_source": (heads, hd),
            "block1_attention_destination": (heads, hd),
            "block1_edge_attention_weight": (heads, len(self.edge_feature_indices)),
            "block1_output_weight": (md, md), "block2_attention_weight": (md, md),
            "block2_attention_source": (heads, hd),
            "block2_attention_destination": (heads, hd),
            "block2_edge_attention_weight": (heads, len(self.edge_feature_indices)),
            "block2_output_weight": (md, md), "classifier_hidden_weight": (md, 4 * md),
            "classifier_output_weight": (1, md),
            "node_encoder_weight": (md, self.node_input_dimension),
            "dynamic_hidden_weight": (md, 4 * md), "dynamic_output_weight": (1, md),
        }
        for key, shape in expected_shapes.items():
            if self.matrices[key].shape != shape:
                raise RuntimeError(
                    f"GAT matrix {key} has shape {self.matrices[key].shape}, expected {shape}"
                )
        for key in (
            "input_encoder_bias", "input_refine_bias", "block1_attention_bias",
            "block1_output_bias", "block2_attention_bias", "block2_output_bias",
            "classifier_hidden_bias", "node_encoder_bias", "dynamic_hidden_bias",
        ):
            if self.matrices[key].size != md:
                raise RuntimeError(f"GAT vector {key} has invalid length")
        for key in ("classifier_output_bias", "dynamic_output_bias"):
            if self.matrices[key].size != 1:
                raise RuntimeError(f"GAT scalar vector {key} has invalid length")
        if self._vector("input_mean").size != ind or self._vector("input_std").size != ind:
            raise RuntimeError("GAT edge normalization vectors have invalid length")
        if (self._vector("node_input_mean").size != self.node_input_dimension or
                self._vector("node_input_std").size != self.node_input_dimension):
            raise RuntimeError("GAT node normalization vectors have invalid length")
        for key in ("block1_edge_attention_bias", "block2_edge_attention_bias"):
            if self.matrices[key].size != heads:
                raise RuntimeError(f"GAT attention vector {key} has invalid length")
        for key, matrix in self.matrices.items():
            if not np.all(np.isfinite(matrix)):
                raise RuntimeError(f"Non-finite values in GAT matrix {key}")
        if np.any(np.abs(self._vector("input_std")) < 1e-6) or np.any(
            np.abs(self._vector("node_input_std")) < 1e-6
        ):
            raise RuntimeError("GAT normalization standard deviation is invalid")
        if self.temperature <= 1e-4 or self.dynamic_temperature <= 1e-4:
            raise RuntimeError("GAT calibration temperatures are invalid")

    def report(self) -> dict:
        return {
            "status": "PASS",
            "network": "dual_head_gat",
            "format_version": self.format_version,
            "model_type": self.model_type,
            "weight": str(self.path),
            "sha256": self.sha256,
            "input_dimension": self.input_dimension,
            "node_input_dimension": self.node_input_dimension,
            "model_dimension": self.model_dimension,
            "attention_heads": self.attention_heads,
            "dynamic_threshold": self.dynamic_threshold,
            "inference_mode": "exact_batched_by_candidate_count",
        }

    def _vector(self, key: str) -> np.ndarray:
        return self.matrices[key].reshape(-1)

    def _linear(self, inputs: np.ndarray, weight: str, bias: str) -> np.ndarray:
        return (inputs @ self.matrices[weight].T + self._vector(bias)).astype(np.float32)

    @staticmethod
    def _baseline(candidate: Candidate) -> float:
        descriptor = max(0, candidate.descriptor_distance) / 100.0
        energy = descriptor * descriptor
        if math.isfinite(candidate.reprojection_error) and candidate.reprojection_error >= 0:
            energy += 0.05 * candidate.reprojection_error ** 2
        probability = math.exp(-energy)
        if math.isfinite(candidate.depth_error) and candidate.depth_error >= 0:
            probability *= math.exp(-4.0 * candidate.depth_error ** 2)
        else:
            probability *= 0.5
        return max(0.0, min(1.0, probability))

    def _build_features(self, candidates: list[Candidate]) -> np.ndarray:
        count = len(candidates)
        descriptor = np.asarray(
            [max(0, value.descriptor_distance) for value in candidates], np.float32
        )
        reprojection = np.asarray(
            [value.reprojection_error if math.isfinite(value.reprojection_error)
             and value.reprojection_error >= 0 else 0.0 for value in candidates], np.float32
        )
        depth_valid = np.asarray(
            [math.isfinite(value.depth_error) and value.depth_error >= 0
             for value in candidates], bool
        )
        depth = np.asarray(
            [value.depth_error if valid else 0.0
             for value, valid in zip(candidates, depth_valid)], np.float32
        )
        depth_min = float(np.min(depth[depth_valid])) if np.any(depth_valid) else 0.0
        denominator = float(max(1, count - 1))
        features = np.zeros((count, self.input_dimension), np.float32)
        for node, candidate in enumerate(candidates):
            radians = candidate.orientation * 0.017453292519943295
            features[node, :19] = (
                descriptor[node], (descriptor[node] / 100.0) ** 2,
                math.log1p(reprojection[node]), (min(reprojection[node], 50.0) / 10.0) ** 2,
                math.log1p(depth[node]), min(depth[node], 2.0) ** 2,
                0.0 if depth_valid[node] else 1.0, float(candidate.scale_level),
                math.sin(radians), math.cos(radians),
                math.log1p(max(0, candidate.track_length)),
                math.log1p(max(0, candidate.keyframe_count)), math.log1p(count),
                descriptor[node] - float(np.min(descriptor)),
                reprojection[node] - float(np.min(reprojection)),
                depth[node] - depth_min if depth_valid[node] else 0.0,
                float(np.sum(descriptor < descriptor[node])) / denominator,
                float(np.sum(reprojection < reprojection[node])) / denominator,
                (float(np.sum(depth_valid & (depth < depth[node]))) if depth_valid[node]
                 else float(np.sum(depth_valid))) / denominator,
            )
            source = candidate.source if candidate.source in self.source_names else "unknown"
            features[node, 19 + self.source_names.index(source)] = 1.0
        return ((features - self._vector("input_mean")) /
                self._vector("input_std")).astype(np.float32)

    def _gat_layer(
        self, inputs: np.ndarray, edge_source: np.ndarray, prefix: str
    ) -> np.ndarray:
        projected = self._linear(inputs, f"{prefix}_attention_weight", f"{prefix}_attention_bias")
        count = projected.shape[0]
        result = np.zeros((count, self.model_dimension), np.float32)
        edge_values = edge_source[:, self.edge_feature_indices]
        edge_difference = np.abs(edge_values[:, None, :] - edge_values[None, :, :])
        for head in range(self.attention_heads):
            begin = head * self.attention_head_dimension
            end = begin + self.attention_head_dimension
            hidden = projected[:, begin:end]
            source = hidden @ self.matrices[f"{prefix}_attention_source"][head]
            destination = hidden @ self.matrices[f"{prefix}_attention_destination"][head]
            edge_score = (
                edge_difference @ self.matrices[f"{prefix}_edge_attention_weight"][head]
                + self._vector(f"{prefix}_edge_attention_bias")[head]
            )
            scores = source[:, None] + destination[None, :] + np.tanh(edge_score)
            scores = np.where(scores >= 0.0, scores, 0.2 * scores)
            scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            scores /= np.sum(scores, axis=1, keepdims=True)
            result[:, begin:end] = scores @ hidden
        return result

    def _residual(self, inputs: np.ndarray, edge_source: np.ndarray, prefix: str) -> np.ndarray:
        context = _elu(self._gat_layer(inputs, edge_source, prefix))
        context = self._linear(context, f"{prefix}_output_weight", f"{prefix}_output_bias")
        return _elu(inputs + context)

    def _group_reference(
        self, candidates: list[Candidate], baselines: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Original one-graph inference retained as a strict test oracle."""
        features = self._build_features(candidates)
        self_evidence = _elu(
            self._linear(features, "input_encoder_weight", "input_encoder_bias")
        )
        refined = self._linear(
            self_evidence, "input_refine_weight", "input_refine_bias"
        )
        self_evidence = _elu(self_evidence + _elu(refined))
        context = self._residual(self_evidence, features, "block1")
        context = self._residual(context, features, "block2")
        fusion = np.concatenate(
            (self_evidence, context, context - self_evidence, context * self_evidence),
            axis=1,
        )
        hidden = _elu(
            self._linear(fusion, "classifier_hidden_weight", "classifier_hidden_bias")
        )
        logits = self._linear(
            hidden, "classifier_output_weight", "classifier_output_bias"
        ).reshape(-1)
        association = np.empty(len(candidates), np.float32)
        for index, (baseline, logit) in enumerate(zip(baselines, logits)):
            baseline = max(1e-5, min(1.0 - 1e-5, float(baseline)))
            baseline_logit = math.log(baseline) - math.log(1.0 - baseline)
            residual = self.baseline_residual_logit_scale * math.tanh(float(logit))
            association[index] = _sigmoid(
                (baseline_logit + residual) / self.temperature
                + self.calibration_bias
            )
        first = candidates[0]
        has_depth = math.isfinite(first.feature_depth) and first.feature_depth > 0.0
        node_input = np.asarray((
            max(0.0, first.feature_u) / 640.0,
            max(0.0, first.feature_v) / 480.0,
            math.log1p(first.feature_depth if has_depth else 0.0),
            0.0 if has_depth else 1.0,
            math.log1p(max(0, first.candidate_count)),
        ), np.float32)
        node_input = (
            node_input - self._vector("node_input_mean")
        ) / self._vector("node_input_std")
        node_context = _elu(
            self._linear(
                node_input[None, :], "node_encoder_weight", "node_encoder_bias"
            )
        )
        mean_context = np.mean(context, axis=0)
        max_context = np.max(context, axis=0)
        dynamic_fusion = np.concatenate((
            mean_context, max_context, node_context[0],
            mean_context * node_context[0],
        ))[None, :]
        dynamic_hidden = _elu(
            self._linear(
                dynamic_fusion, "dynamic_hidden_weight", "dynamic_hidden_bias"
            )
        )
        dynamic_logit = self._linear(
            dynamic_hidden, "dynamic_output_weight", "dynamic_output_bias"
        ).reshape(-1)[0]
        dynamic = _sigmoid(
            float(dynamic_logit) / self.dynamic_temperature
            + self.dynamic_calibration_bias
        )
        return association, dynamic

    def _gat_layer_batched(
        self, inputs: np.ndarray, edge_source: np.ndarray, prefix: str
    ) -> np.ndarray:
        """Evaluate equally-sized complete candidate graphs in one NumPy call."""
        projected = self._linear(
            inputs, f"{prefix}_attention_weight", f"{prefix}_attention_bias"
        )
        batch, count = projected.shape[:2]
        result = np.zeros((batch, count, self.model_dimension), np.float32)
        edge_values = edge_source[:, :, self.edge_feature_indices]
        edge_difference = np.abs(
            edge_values[:, :, None, :] - edge_values[:, None, :, :]
        )
        for head in range(self.attention_heads):
            begin = head * self.attention_head_dimension
            end = begin + self.attention_head_dimension
            hidden = projected[:, :, begin:end]
            source = hidden @ self.matrices[f"{prefix}_attention_source"][head]
            destination = hidden @ self.matrices[f"{prefix}_attention_destination"][head]
            edge_score = (
                edge_difference @ self.matrices[f"{prefix}_edge_attention_weight"][head]
                + self._vector(f"{prefix}_edge_attention_bias")[head]
            )
            scores = source[:, :, None] + destination[:, None, :] + np.tanh(edge_score)
            scores = np.where(scores >= 0.0, scores, 0.2 * scores)
            scores = np.exp(scores - np.max(scores, axis=2, keepdims=True))
            scores /= np.sum(scores, axis=2, keepdims=True)
            result[:, :, begin:end] = np.matmul(scores, hidden)
        return result

    def _residual_batched(
        self, inputs: np.ndarray, edge_source: np.ndarray, prefix: str
    ) -> np.ndarray:
        context = _elu(self._gat_layer_batched(inputs, edge_source, prefix))
        context = self._linear(
            context, f"{prefix}_output_weight", f"{prefix}_output_bias"
        )
        return _elu(inputs + context)

    def _groups(
        self, groups: list[list[Candidate]], baselines: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run a batch whose graphs all contain the same number of candidates."""
        features = np.stack([self._build_features(group) for group in groups])
        self_evidence = _elu(
            self._linear(features, "input_encoder_weight", "input_encoder_bias")
        )
        refined = self._linear(
            self_evidence, "input_refine_weight", "input_refine_bias"
        )
        self_evidence = _elu(self_evidence + _elu(refined))
        context = self._residual_batched(self_evidence, features, "block1")
        context = self._residual_batched(context, features, "block2")
        fusion = np.concatenate(
            (self_evidence, context, context - self_evidence, context * self_evidence),
            axis=2,
        )
        hidden = _elu(
            self._linear(fusion, "classifier_hidden_weight", "classifier_hidden_bias")
        )
        logits = self._linear(
            hidden, "classifier_output_weight", "classifier_output_bias"
        )[:, :, 0]
        clipped = np.clip(baselines.astype(np.float64), 1e-5, 1.0 - 1e-5)
        baseline_logits = np.log(clipped) - np.log1p(-clipped)
        residual = self.baseline_residual_logit_scale * np.tanh(logits.astype(np.float64))
        association_logits = (
            (baseline_logits + residual) / self.temperature + self.calibration_bias
        )
        association = 1.0 / (1.0 + np.exp(-np.clip(association_logits, -80.0, 80.0)))

        node_inputs = np.empty((len(groups), self.node_input_dimension), np.float32)
        for index, group in enumerate(groups):
            first = group[0]
            has_depth = math.isfinite(first.feature_depth) and first.feature_depth > 0.0
            node_inputs[index] = (
                max(0.0, first.feature_u) / 640.0,
                max(0.0, first.feature_v) / 480.0,
                math.log1p(first.feature_depth if has_depth else 0.0),
                0.0 if has_depth else 1.0,
                math.log1p(max(0, first.candidate_count)),
            )
        node_inputs = (
            node_inputs - self._vector("node_input_mean")
        ) / self._vector("node_input_std")
        node_context = _elu(
            self._linear(node_inputs, "node_encoder_weight", "node_encoder_bias")
        )
        mean_context = np.mean(context, axis=1)
        max_context = np.max(context, axis=1)
        dynamic_fusion = np.concatenate(
            (mean_context, max_context, node_context, mean_context * node_context), axis=1
        )
        dynamic_hidden = _elu(
            self._linear(
                dynamic_fusion, "dynamic_hidden_weight", "dynamic_hidden_bias"
            )
        )
        dynamic_logits = self._linear(
            dynamic_hidden, "dynamic_output_weight", "dynamic_output_bias"
        )[:, 0].astype(np.float64)
        dynamic_logits = (
            dynamic_logits / self.dynamic_temperature + self.dynamic_calibration_bias
        )
        dynamic = 1.0 / (1.0 + np.exp(-np.clip(dynamic_logits, -80.0, 80.0)))
        return association.astype(np.float32), dynamic.astype(np.float32)

    def _group(self, candidates: list[Candidate], baselines: np.ndarray) -> tuple[np.ndarray, float]:
        association, dynamic = self._groups([candidates], baselines[None, :])
        return association[0], float(dynamic[0])

    def compute(self, candidates: list[Candidate]) -> tuple[list[float], list[float]]:
        association = np.asarray([self._baseline(value) for value in candidates], np.float32)
        dynamic = np.full(len(candidates), -1.0, np.float32)
        groups: dict[int, list[int]] = defaultdict(list)
        for index, candidate in enumerate(candidates):
            groups[candidate.feature_id].append(index)
        by_size: dict[int, list[list[int]]] = defaultdict(list)
        for feature_id in sorted(groups):
            indices = groups[feature_id]
            by_size[len(indices)].append(indices)
        # Bounding each batch keeps peak memory predictable for later, denser inputs.
        for size in sorted(by_size):
            sized_groups = by_size[size]
            for begin in range(0, len(sized_groups), 512):
                index_groups = sized_groups[begin:begin + 512]
                value_groups = [
                    [candidates[index] for index in indices] for indices in index_groups
                ]
                baseline_batch = np.stack(
                    [association[indices] for indices in index_groups]
                )
                batch_association, batch_dynamic = self._groups(
                    value_groups, baseline_batch
                )
                for row, indices in enumerate(index_groups):
                    association[indices] = batch_association[row]
                    dynamic[indices] = batch_dynamic[row]
        return association.astype(float).tolist(), dynamic.astype(float).tolist()
