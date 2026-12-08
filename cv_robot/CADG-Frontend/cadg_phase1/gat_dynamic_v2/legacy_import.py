"""Import the deployed OpenCV-YAML association path into the PyTorch model."""

from __future__ import annotations

from pathlib import Path

import torch

from .model import FastSlowTemporalMotionGAT


MATRIX_TO_STATE = {
    "input_encoder_weight": "input_encoder.weight",
    "input_encoder_bias": "input_encoder.bias",
    "input_refine_weight": "input_refine.weight",
    "input_refine_bias": "input_refine.bias",
    "block1_attention_weight": "block1.attention.linear.weight",
    "block1_attention_bias": "block1.attention.linear.bias",
    "block1_attention_source": "block1.attention.attention_source",
    "block1_attention_destination": "block1.attention.attention_destination",
    "block1_edge_attention_weight": "block1.attention.edge_attention.weight",
    "block1_edge_attention_bias": "block1.attention.edge_attention.bias",
    "block1_output_weight": "block1.output.weight",
    "block1_output_bias": "block1.output.bias",
    "block2_attention_weight": "block2.attention.linear.weight",
    "block2_attention_bias": "block2.attention.linear.bias",
    "block2_attention_source": "block2.attention.attention_source",
    "block2_attention_destination": "block2.attention.attention_destination",
    "block2_edge_attention_weight": "block2.attention.edge_attention.weight",
    "block2_edge_attention_bias": "block2.attention.edge_attention.bias",
    "block2_output_weight": "block2.output.weight",
    "block2_output_bias": "block2.output.bias",
    "classifier_hidden_weight": "association_hidden.weight",
    "classifier_hidden_bias": "association_hidden.bias",
    "classifier_output_weight": "association_output.weight",
    "classifier_output_bias": "association_output.bias",
}


def load_deployed_association(
    model: FastSlowTemporalMotionGAT,
    weights_path: str | Path,
    *,
    strict_hash: bool = True,
):
    """Load only the validated association path; return its NumPy oracle."""
    try:
        from cadg_phase1.gat import FrozenDualHeadGAT
    except ImportError as error:
        raise RuntimeError(
            "cadg_phase1 must be importable before loading deployed weights"
        ) from error
    frozen = FrozenDualHeadGAT(weights_path, strict_hash=strict_hash)
    state = {}
    for source, destination in MATRIX_TO_STATE.items():
        value = frozen.matrices[source].copy()
        if destination.endswith(".bias"):
            value = value.reshape(-1)
        state[destination] = torch.from_numpy(value)
    model.load_legacy_association_state_dict(state)
    with torch.no_grad():
        model.association_temperature.fill_(float(frozen.temperature))
        model.association_calibration_bias.fill_(float(frozen.calibration_bias))
    return frozen
