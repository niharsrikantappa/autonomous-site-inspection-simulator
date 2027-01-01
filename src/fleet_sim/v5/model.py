"""Action-conditioned MLP for V5."""
from __future__ import annotations

import torch
from torch import nn


class AutonomyValueModel(nn.Module):
    def __init__(self, input_dim: int, hidden1: int = 256,
                 hidden2: int = 256, hidden3: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.LayerNorm(hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, hidden3), nn.ReLU(),
            nn.Linear(hidden3, 1))

    def forward(self, features):
        return self.network(features).squeeze(-1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
