"""Format-v7 GAT with frozen association and one motion-only temporal head."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as functional

from .association_model import ResidualGATBlock
from .temporal_features import FAST_TEMPORAL_FEATURE_NAMES, TEMPORAL_FEATURE_NAMES


ASSOCIATION_MODULES = (
    "input_encoder",
    "input_refine",
    "block1",
    "block2",
    "association_hidden",
    "association_output",
)


class FastSlowTemporalMotionGAT(nn.Module):
    """Preserve format-v4 association logits and predict instantaneous motion."""

    format_version = 7

    def __init__(
        self,
        edge_input_dim: int = 24,
        node_input_dim: int = 5,
        temporal_input_dim: int = len(TEMPORAL_FEATURE_NAMES),
        fast_temporal_input_dim: int = len(FAST_TEMPORAL_FEATURE_NAMES),
        hidden_dim: int = 96,
        heads: int = 4,
        dropout: float = 0.10,
        detach_association_context: bool = True,
        association_temperature: float = 1.0,
        association_calibration_bias: float = 0.0,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if temporal_input_dim != len(TEMPORAL_FEATURE_NAMES):
            raise ValueError("Temporal feature contract dimension mismatch")
        if fast_temporal_input_dim != len(FAST_TEMPORAL_FEATURE_NAMES):
            raise ValueError("Fast temporal feature contract dimension mismatch")
        self.edge_input_dim = edge_input_dim
        self.node_input_dim = node_input_dim
        self.temporal_input_dim = temporal_input_dim
        self.fast_temporal_input_dim = fast_temporal_input_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.dropout = dropout
        self.detach_association_context = detach_association_context
        self._association_frozen = False
        if association_temperature <= 1e-4:
            raise ValueError("association_temperature must be positive")
        self.register_buffer(
            "association_temperature",
            torch.tensor(float(association_temperature), dtype=torch.float32),
        )
        self.register_buffer(
            "association_calibration_bias",
            torch.tensor(float(association_calibration_bias), dtype=torch.float32),
        )

        # Names and operations intentionally match the deployed format-v4 path.
        self.input_encoder = nn.Linear(edge_input_dim, hidden_dim)
        self.input_refine = nn.Linear(hidden_dim, hidden_dim)
        self.block1 = ResidualGATBlock(hidden_dim, heads, dropout)
        self.block2 = ResidualGATBlock(hidden_dim, heads, dropout)
        self.association_hidden = nn.Linear(hidden_dim * 4, hidden_dim)
        self.association_output = nn.Linear(hidden_dim, 1)

        # The validated Task-2.2 fast/slow motion path is migrated unchanged.
        self.spatial_encoder = nn.Linear(hidden_dim * 2, 48)
        self.observation_encoder = nn.Linear(node_input_dim, 16)
        self.temporal_encoder1 = nn.Linear(temporal_input_dim, 32)
        self.temporal_encoder2 = nn.Linear(32, 32)
        self.temporal_gate = nn.Linear(4, 32)
        # A small adjacent-frame residual bypasses direction-coherence suppression.
        self.fast_temporal_encoder1 = nn.Linear(fast_temporal_input_dim, 16)
        self.fast_temporal_encoder2 = nn.Linear(16, 16)
        self.fast_temporal_gate = nn.Linear(2, 16)
        self.fast_to_slow = nn.Linear(16, 32)
        self.transition_gate = nn.Linear(4, 32)
        self.temporal_projection = nn.Linear(32, 48)
        self.dynamic_fusion = nn.Linear(48 + 16 + 32 + 48, 48)
        self.dynamic_output = nn.Linear(48, 1)
        nn.init.constant_(self.transition_gate.bias, -2.0)

    def _association_forward(self, edge_features, valid_edges, baseline_probabilities):
        self_evidence = functional.elu(self.input_encoder(edge_features))
        self_evidence = functional.elu(
            self_evidence + functional.elu(self.input_refine(self_evidence))
        )
        self_evidence = self_evidence * valid_edges[:, :, None]
        context = self.block1(self_evidence, valid_edges, edge_features)
        context = self.block2(context, valid_edges, edge_features)
        fusion = torch.cat(
            [self_evidence, context, context - self_evidence, context * self_evidence],
            dim=-1,
        )
        hidden = functional.elu(self.association_hidden(fusion))
        hidden = functional.dropout(
            hidden, p=self.dropout,
            training=self.training and not self._association_frozen,
        )
        residual = 4.0 * torch.tanh(self.association_output(hidden).squeeze(-1))
        baseline = torch.clamp(baseline_probabilities, 1e-5, 1.0 - 1e-5)
        logits = torch.log(baseline) - torch.log1p(-baseline) + residual
        return logits.masked_fill(~valid_edges, 0.0), context

    def forward(
        self,
        edge_features: torch.Tensor,
        valid_edges: torch.Tensor,
        baseline_probabilities: torch.Tensor,
        node_features: torch.Tensor,
        temporal_features: torch.Tensor,
        fast_temporal_features: torch.Tensor,
        return_diagnostics: bool = False,
    ):
        association_logits, context = self._association_forward(
            edge_features, valid_edges, baseline_probabilities
        )
        if self.detach_association_context:
            context = context.detach()
            association_for_pooling = association_logits.detach()
        else:
            association_for_pooling = association_logits
        mask = valid_edges[:, :, None]
        calibrated_association = (
            association_for_pooling / self.association_temperature
            + self.association_calibration_bias
        )
        probabilities = torch.sigmoid(calibrated_association).masked_fill(
            ~valid_edges, 0.0
        )
        weights = probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-6)
        weighted_context = (context * weights[:, :, None]).sum(dim=1)
        max_context = context.masked_fill(~mask, -1.0e4).max(dim=1).values
        spatial = functional.elu(
            self.spatial_encoder(torch.cat([weighted_context, max_context], dim=-1))
        )
        observation = functional.elu(self.observation_encoder(node_features))
        temporal = functional.elu(self.temporal_encoder1(temporal_features))
        temporal = functional.elu(
            temporal + functional.elu(self.temporal_encoder2(temporal))
        )
        quality = temporal_features[:, [8, 9, 10, 11]]
        temporal_available = (1.0 - temporal_features[:, 11:12]).clamp(0.0, 1.0)
        gate = torch.sigmoid(self.temporal_gate(quality)) * temporal_available
        gated_temporal = gate * temporal
        fast_temporal = functional.elu(
            self.fast_temporal_encoder1(fast_temporal_features)
        )
        fast_temporal = functional.elu(
            fast_temporal
            + functional.elu(self.fast_temporal_encoder2(fast_temporal))
        )
        fast_quality = fast_temporal_features[:, [8, 9]]
        fast_available = (1.0 - fast_temporal_features[:, 9:10]).clamp(0.0, 1.0)
        fast_gate = torch.sigmoid(self.fast_temporal_gate(fast_quality)) * fast_available
        gated_fast = fast_gate * fast_temporal
        fast_residual = functional.elu(self.fast_to_slow(gated_fast))
        transition_quality = torch.stack(
            [
                fast_temporal_features[:, 7],
                fast_temporal_features[:, 10],
                fast_temporal_features[:, 11],
                temporal_features[:, 8],
            ],
            dim=-1,
        )
        transition_gate = (
            torch.sigmoid(self.transition_gate(transition_quality)) * fast_available
        )
        combined_temporal = gated_temporal + transition_gate * fast_residual
        projected_temporal = functional.elu(
            self.temporal_projection(combined_temporal)
        )
        interaction = spatial * projected_temporal
        dynamic = torch.cat(
            [spatial, observation, combined_temporal, interaction], dim=-1
        )
        dynamic = functional.elu(self.dynamic_fusion(dynamic))
        dynamic = functional.dropout(
            dynamic, p=self.dropout, training=self.training
        )
        dynamic_logits = self.dynamic_output(dynamic).squeeze(-1)
        if return_diagnostics:
            return association_logits, dynamic_logits, {
                "slow_gate_mean": gate.mean(dim=-1),
                "fast_gate_mean": fast_gate.mean(dim=-1),
                "transition_gate_mean": transition_gate.mean(dim=-1),
                "association_pool_weight_max": weights.max(dim=-1).values,
            }
        return association_logits, dynamic_logits

    def freeze_association(self) -> None:
        for module_name in ASSOCIATION_MODULES:
            for parameter in getattr(self, module_name).parameters():
                parameter.requires_grad = False
            getattr(self, module_name).eval()
        self.detach_association_context = True
        self._association_frozen = True

    def train(self, mode: bool = True):
        super().train(mode)
        if self._association_frozen:
            for module_name in ASSOCIATION_MODULES:
                getattr(self, module_name).eval()
        return self

    def unfreeze_last_shared_block(self) -> None:
        for parameter in self.block2.parameters():
            parameter.requires_grad = True
        self.detach_association_context = False
        self._association_frozen = False

    def load_legacy_association_state_dict(
        self, legacy_state: Mapping[str, torch.Tensor]
    ) -> None:
        own = self.state_dict()
        copied = []
        with torch.no_grad():
            for module_name in ASSOCIATION_MODULES:
                prefix = module_name + "."
                for key, value in legacy_state.items():
                    if key.startswith(prefix):
                        if key not in own or own[key].shape != value.shape:
                            raise ValueError(f"Legacy association tensor mismatch: {key}")
                        own[key].copy_(value)
                        copied.append(key)
        expected = [
            key for key in own
            if any(key.startswith(name + ".") for name in ASSOCIATION_MODULES)
        ]
        if set(copied) != set(expected):
            missing = sorted(set(expected) - set(copied))
            raise ValueError(f"Legacy association state is incomplete: {missing}")

    def parameter_report(self) -> dict[str, int]:
        association = sum(
            parameter.numel()
            for name in ASSOCIATION_MODULES
            for parameter in getattr(self, name).parameters()
        )
        total = sum(parameter.numel() for parameter in self.parameters())
        return {
            "total": total,
            "association_path": association,
            "dynamic_branch": total - association,
            "trainable": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
        }
