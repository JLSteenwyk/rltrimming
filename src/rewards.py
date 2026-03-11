"""
Composite reward for the MSA trimming agent.

Combines:
  - F_beta:  alignment quality (fast, dense signal)
  - nRF:     phylogenetic accuracy (slow, direct objective)

The composite reward is:
  R = w_f1 * F_beta + w_nrf * (1 - nRF)

where nRF is inverted so higher = better across both terms.
"""

from __future__ import annotations

import numpy as np
from Bio.Align import MultipleSeqAlignment

from src.scoring import compute_f_beta
from src.phylo import build_tree_fasttree, apply_mask, robinson_foulds


# ── Reference tree cache ──────────────────────────────────────────────────

_ref_tree_cache: dict[str, str] = {}


def get_ref_tree(ref_aln: MultipleSeqAlignment, family: str) -> str:
    """Build and cache reference tree (only needs to be done once per family)."""
    if family not in _ref_tree_cache:
        _ref_tree_cache[family] = build_tree_fasttree(ref_aln)
    return _ref_tree_cache[family]


# ── Composite reward ──────────────────────────────────────────────────────

def compute_composite_reward(
    ref_aln: MultipleSeqAlignment,
    test_aln: MultipleSeqAlignment,
    col_mask: np.ndarray,
    ref_col_mask: np.ndarray | None,
    family: str,
    beta: float = 1.0,
    w_f1: float = 0.4,
    w_nrf: float = 0.6,
) -> dict:
    """Compute composite reward: w_f1 * F_beta + w_nrf * (1 - nRF).

    Returns dict with individual components and the combined reward.
    """
    # F_beta (fast)
    fb_result = compute_f_beta(ref_aln, test_aln, col_mask, ref_col_mask, beta)
    f_beta = fb_result["f_beta"]

    # nRF (slow — requires tree building)
    nrf = 0.0
    try:
        trimmed_aln = apply_mask(test_aln, col_mask)
        if trimmed_aln.get_alignment_length() >= 10:
            ref_tree_nwk = get_ref_tree(ref_aln, family)
            test_tree_nwk = build_tree_fasttree(trimmed_aln)
            rf_result = robinson_foulds(ref_tree_nwk, test_tree_nwk)
            nrf = rf_result["nrf"]
        else:
            nrf = 1.0  # penalty for trimming too much
    except Exception:
        nrf = 0.5  # neutral on failure

    reward = w_f1 * f_beta + w_nrf * (1.0 - nrf)

    return {
        "reward": reward,
        "f_beta": f_beta,
        "nrf": nrf,
        "precision": fb_result["precision"],
        "recall": fb_result["recall"],
    }
