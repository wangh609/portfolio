"""Dense residual GAT blocks shared with the deployed association head."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional


EDGE_FEATURE_INDICES = (0, 2, 4, 7, 8, 9)


class DenseGATLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, heads: int, dropout: float):
        super().__init__()
        self.output_dim = output_dim
        self.heads = heads
        self.dropout = dropout
        self.linear = nn.Linear(input_dim, heads * output_dim, bias=True)
        self.attention_source = nn.Parameter(torch.empty(heads, output_dim))
        self.attention_destination = nn.Parameter(torch.empty(heads, output_dim))
        self.edge_attention = nn.Linear(len(EDGE_FEATURE_INDICES), heads)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        nn.init.xavier_uniform_(self.attention_source)
        nn.init.xavier_uniform_(self.attention_destination)
        nn.init.xavier_uniform_(self.edge_attention.weight)
        nn.init.zeros_(self.edge_attention.bias)

    def forward(self, features, valid, edge_source):
        batch, nodes, _ = features.shape
        projected = self.linear(features).view(
            batch, nodes, self.heads, self.output_dim
        )
        source_score = (projected * self.attention_source).sum(dim=-1)
        destination_score = (projected * self.attention_destination).sum(dim=-1)
        edge = torch.abs(
            edge_source[:, :, None, EDGE_FEATURE_INDICES]
            - edge_source[:, None, :, EDGE_FEATURE_INDICES]
        )
        edge_score = torch.tanh(self.edge_attention(edge))
        scores = functional.leaky_relu(
            source_score.unsqueeze(2)
            + destination_score.unsqueeze(1)
            + edge_score,
            negative_slope=0.2,
        )
        scores = scores.masked_fill(~valid[:, None, :, None], -1.0e4)
        attention = torch.softmax(scores, dim=2)
        attention = functional.dropout(
            attention, p=self.dropout, training=self.training
        )
        aggregated = torch.einsum("bijh,bjhd->bihd", attention, projected)
        aggregated = aggregated * valid[:, :, None, None]
        return aggregated.reshape(batch, nodes, self.heads * self.output_dim)


class ResidualGATBlock(nn.Module):
    def __init__(self, model_dim: int, heads: int, dropout: float):
        super().__init__()
        if model_dim % heads:
            raise ValueError("model_dim must be divisible by heads")
        self.attention = DenseGATLayer(
            model_dim, model_dim // heads, heads, dropout
        )
        self.output = nn.Linear(model_dim, model_dim)
        self.dropout = dropout

    def forward(self, features, valid, edge_source):
        context = functional.elu(self.attention(features, valid, edge_source))
        context = self.output(context)
        context = functional.dropout(
            context, p=self.dropout, training=self.training
        )
        return functional.elu(features + context) * valid[:, :, None]
