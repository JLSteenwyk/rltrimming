"""
Gymnasium environment for MSA column trimming.

Observation : (MAX_COLS, NUM_FEATURES) padded feature matrix  +  a valid-column mask
Action      : MultiBinary(MAX_COLS) — 1 = keep, 0 = trim
Reward      : F_beta score of the trimmed alignment vs. BAliBASE reference
Episode     : single alignment — one step per episode (bandit-style)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from Bio import AlignIO
from Bio.Align import MultipleSeqAlignment

from src.features import extract_features
from src.scoring import compute_f_beta, _parse_core_blocks
from config import NUM_FEATURES, REWARD_BETA


MAX_COLS = 4096  # padded width — covers all BAliBASE alignments


class MSATrimmingEnv(gym.Env):
    """One-step (bandit) environment for column trimming.

    Each reset() samples a random (alignment, reference) pair from the
    provided dataset.  The agent sees per-column features and outputs a
    binary keep/trim mask.  The reward is the F_beta score.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset: list[dict],
        beta: float = REWARD_BETA,
        max_cols: int = MAX_COLS,
    ):
        """
        Parameters
        ----------
        dataset : list of dicts, each with keys:
            - 'test_aln': MultipleSeqAlignment (aligner output)
            - 'ref_aln' : MultipleSeqAlignment (BAliBASE reference)
            - 'ref_col_mask': optional np.ndarray (core-block mask)
        beta : F_beta weighting parameter
        max_cols : fixed observation width (alignments are padded / truncated)
        """
        super().__init__()
        self.dataset = dataset
        self.beta = beta
        self.max_cols = max_cols

        self.observation_space = spaces.Dict({
            "features": spaces.Box(
                low=0.0, high=1.0,
                shape=(max_cols, NUM_FEATURES),
                dtype=np.float32,
            ),
            "valid_mask": spaces.MultiBinary(max_cols),
        })
        self.action_space = spaces.MultiBinary(max_cols)

        # current episode state
        self._current: Optional[dict] = None
        self._features: Optional[np.ndarray] = None
        self._real_width: int = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._current = random.choice(self.dataset)
        test_aln = self._current["test_aln"]
        self._real_width = test_aln.get_alignment_length()

        raw_feats = extract_features(test_aln)  # (real_width, NUM_FEATURES)

        # Pad / truncate to fixed width
        padded = np.zeros((self.max_cols, NUM_FEATURES), dtype=np.float32)
        w = min(self._real_width, self.max_cols)
        padded[:w] = raw_feats[:w]
        self._features = padded

        valid = np.zeros(self.max_cols, dtype=np.int8)
        valid[:w] = 1

        obs = {"features": padded, "valid_mask": valid}
        return obs, {}

    def step(self, action: np.ndarray):
        assert self._current is not None, "Call reset() first."

        # Build the boolean column mask (only over real columns)
        w = min(self._real_width, self.max_cols)
        col_mask = action[:w].astype(bool)

        # If agent trims everything, give zero reward
        if not col_mask.any():
            return self._obs(), -0.1, True, False, {"f_beta": 0.0, "precision": 0.0, "recall": 0.0, "kept_frac": 0.0}

        result = compute_f_beta(
            ref_aln=self._current["ref_aln"],
            test_aln=self._current["test_aln"],
            test_col_mask=col_mask,
            ref_col_mask=self._current.get("ref_col_mask"),
            beta=self.beta,
        )

        reward = result["f_beta"]
        info = {
            "f_beta": result["f_beta"],
            "precision": result["precision"],
            "recall": result["recall"],
            "kept_frac": col_mask.sum() / w,
        }

        # Episode is always done after one step
        return self._obs(), reward, True, False, info

    def _obs(self):
        valid = np.zeros(self.max_cols, dtype=np.int8)
        w = min(self._real_width, self.max_cols)
        valid[:w] = 1
        return {"features": self._features, "valid_mask": valid}
