"""Frozen reference implementation of the deployed format-v4 model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional

from .association_model import ResidualGATBlock


class LegacyDualHeadGAT(nn.Module):
    def __init__(self, edge_input_dim=24, node_input_dim=5, hidden_dim=96, heads=4, dropout=0.10):
        super().__init__()
        self.input_encoder = nn.Linear(edge_input_dim, hidden_dim)
        self.input_refine = nn.Linear(hidden_dim, hidden_dim)
        self.block1 = ResidualGATBlock(hidden_dim, heads, dropout)
        self.block2 = ResidualGATBlock(hidden_dim, heads, dropout)
        self.association_hidden = nn.Linear(hidden_dim * 4, hidden_dim)
        self.association_output = nn.Linear(hidden_dim, 1)
        self.node_encoder = nn.Linear(node_input_dim, hidden_dim)
        self.dynamic_hidden = nn.Linear(hidden_dim * 4, hidden_dim)
        self.dynamic_output = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, edge_features, valid_edges, baseline_probabilities, node_features):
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
        hidden = functional.dropout(hidden, p=self.dropout, training=self.training)
        residual = 4.0 * torch.tanh(self.association_output(hidden).squeeze(-1))
        baseline = torch.clamp(baseline_probabilities, 1e-5, 1.0 - 1e-5)
        association_logits = torch.log(baseline) - torch.log1p(-baseline) + residual
        association_logits = association_logits.masked_fill(~valid_edges, 0.0)

        mask = valid_edges[:, :, None].to(context.dtype)
        denominator = mask.sum(dim=1).clamp_min(1.0)
        mean_context = (context * mask).sum(dim=1) / denominator
        max_context = context.masked_fill(
            ~valid_edges[:, :, None], -1.0e4
        ).max(dim=1).values
        node_context = functional.elu(self.node_encoder(node_features))
        dynamic_fusion = torch.cat(
            [mean_context, max_context, node_context, mean_context * node_context],
            dim=-1,
        )
        dynamic_hidden = functional.elu(self.dynamic_hidden(dynamic_fusion))
        dynamic_hidden = functional.dropout(
            dynamic_hidden, p=self.dropout, training=self.training
        )
        dynamic_logits = self.dynamic_output(dynamic_hidden).squeeze(-1)
        return association_logits, dynamic_logits
