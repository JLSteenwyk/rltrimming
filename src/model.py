"""
Policy and value networks for the MSA trimming agent.

Architecture: 1D CNN over per-column features → per-column binary logits.

We wrap this as a custom SB3 feature extractor + action distribution so
that Stable-Baselines3's PPO can drive training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from config import NUM_FEATURES
from src.environment import MAX_COLS


class ColumnCNN(BaseFeaturesExtractor):
    """1D CNN that reads (batch, MAX_COLS, NUM_FEATURES) and outputs
    (batch, features_dim) — a per-column hidden representation flattened
    isn't feasible at 2048 columns, so we use global pooling + per-column
    branch.

    We output a single feature vector (for the value head) by global pooling,
    AND store per-column hidden states for the policy head.
    """

    def __init__(self, observation_space: spaces.Dict, hidden: int = 128):
        # features_dim is used by SB3 for the value head
        super().__init__(observation_space, features_dim=hidden)

        self.conv = nn.Sequential(
            # (B, NUM_FEATURES, MAX_COLS)
            nn.Conv1d(NUM_FEATURES, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(128, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        # Global average pool → (B, hidden) for value head
        self.pool = nn.AdaptiveAvgPool1d(1)
        self._hidden = hidden

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        feats = observations["features"]       # (B, MAX_COLS, NUM_FEATURES)
        mask = observations["valid_mask"]       # (B, MAX_COLS)

        x = feats.permute(0, 2, 1)             # (B, NUM_FEATURES, MAX_COLS)
        h = self.conv(x)                        # (B, hidden, MAX_COLS)

        # Mask invalid positions before pooling
        m = mask.unsqueeze(1).float()           # (B, 1, MAX_COLS)
        h_masked = h * m

        # Store per-column hidden states for the policy head
        self._col_hidden = h_masked             # (B, hidden, MAX_COLS)

        pooled = self.pool(h_masked).squeeze(-1)  # (B, hidden)
        return pooled


class TrimmingPolicy(nn.Module):
    """Per-column binary policy head.

    Takes the per-column hidden states from ColumnCNN and outputs
    independent Bernoulli logits for each column.
    """

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv1d(hidden, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(64, 1, kernel_size=1),
        )

    def forward(self, col_hidden: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        col_hidden : (B, hidden, MAX_COLS) from ColumnCNN
        valid_mask : (B, MAX_COLS)

        Returns
        -------
        logits : (B, MAX_COLS) — Bernoulli logits per column
        """
        logits = self.head(col_hidden).squeeze(1)   # (B, MAX_COLS)
        # Set invalid columns to large negative logit (always trim padding)
        logits = logits.masked_fill(valid_mask == 0, -1e8)
        return logits
