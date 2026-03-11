"""Extract per-column features from an MSA for the RL agent.

Each column is described by a fixed-size feature vector:
  0  gap_fraction      – fraction of sequences with a gap in this column
  1  shannon_entropy   – entropy of the AA distribution (normalised 0-1)
  2  mean_pairwise_id  – average pairwise identity among non-gap residues
  3  occupancy         – 1 - gap_fraction (convenience / signal strength)
  4  stereochem_groups – number of distinct stereochemical groups present
  5  conservation      – most-frequent-AA fraction (simple conservation)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from Bio.Align import MultipleSeqAlignment

from config import NUM_FEATURES

# Standard amino acid alphabet
AA_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")

# Stereochemical grouping (Taylor 1986-style, simplified)
_STEREO = {
    "G": 0, "A": 0, "V": 1, "L": 1, "I": 1, "M": 1,
    "F": 2, "W": 2, "Y": 2, "P": 3,
    "S": 4, "T": 4, "C": 4,
    "N": 5, "Q": 5, "H": 5,
    "D": 6, "E": 6, "K": 7, "R": 7,
}
MAX_ENTROPY = math.log2(20)  # max possible for 20 AA


def extract_features(aln: MultipleSeqAlignment) -> np.ndarray:
    """Return (width, NUM_FEATURES) float32 array of per-column features."""
    nseq = len(aln)
    width = aln.get_alignment_length()

    # Convert to numpy byte array for fully vectorised ops
    arr = np.array([list(str(rec.seq).upper()) for rec in aln])  # (nseq, width)

    features = np.zeros((width, NUM_FEATURES), dtype=np.float32)

    # Gap mask: (nseq, width)
    is_gap = (arr == "-") | (arr == ".") | (arr == "X")
    n_gaps = is_gap.sum(axis=0)  # (width,)
    n_res = nseq - n_gaps  # (width,)
    has_res = n_res > 0

    # 0: gap fraction
    features[:, 0] = n_gaps / nseq

    # 3: occupancy
    features[:, 3] = 1.0 - features[:, 0]

    # Build per-column AA frequency table for all 26 letters
    # Encode residues as integers 0-25 (A=0, ..., Z=25), gaps as -1
    char_codes = np.frombuffer(arr.tobytes(), dtype="U1").view(np.int32).reshape(arr.shape)
    # Shift so A=0, B=1, ..., Z=25
    shifted = char_codes - ord("A")  # (nseq, width)

    # For each column, count occurrences of each of 26 letters (ignoring gaps)
    gap_int = is_gap.astype(np.int32)
    # Use vectorized bincount per column
    # We'll process all columns at once using advanced indexing
    col_idx = np.broadcast_to(np.arange(width), (nseq, width))
    # Flatten and filter non-gaps
    non_gap_mask = ~is_gap
    flat_cols = col_idx[non_gap_mask]
    flat_aas = shifted[non_gap_mask]
    # Clip to valid range
    flat_aas = np.clip(flat_aas, 0, 25)

    # 2D histogram: (width, 26)
    aa_counts = np.zeros((width, 26), dtype=np.int32)
    np.add.at(aa_counts, (flat_cols, flat_aas), 1)

    # Only standard AAs (indices for ACDEFGHIKLMNPQRSTVWY)
    std_aa_indices = np.array([ord(c) - ord("A") for c in "ACDEFGHIKLMNPQRSTVWY"])
    std_counts = aa_counts[:, std_aa_indices]  # (width, 20)

    # Safe frequency computation
    n_res_safe = np.maximum(n_res, 1)  # avoid div by zero
    freqs = std_counts / n_res_safe[:, None]  # (width, 20)

    # 1: Shannon entropy (normalised)
    log_freqs = np.log2(np.clip(freqs, 1e-12, None))
    entropy = -np.sum(freqs * log_freqs, axis=1)
    features[:, 1] = np.clip(entropy / MAX_ENTROPY, 0.0, 1.0)
    features[~has_res, 1] = 0.0

    # 2: mean pairwise identity = sum(f_i^2)
    features[:, 2] = np.sum(freqs ** 2, axis=1)
    features[~has_res, 2] = 0.0

    # 5: conservation (max freq)
    features[:, 5] = freqs.max(axis=1)
    features[~has_res, 5] = 0.0

    # 4: stereochemical diversity (normalised by 8 groups)
    # Map each of 20 standard AAs to its stereo group
    stereo_map = np.array([_STEREO.get(c, -1) for c in "ACDEFGHIKLMNPQRSTVWY"])
    present = std_counts > 0  # (width, 20)
    # Build (width, 8) group-present matrix
    group_present = np.zeros((width, 8), dtype=bool)
    for g in range(8):
        aa_in_group = stereo_map == g
        group_present[:, g] = present[:, aa_in_group].any(axis=1)
    features[:, 4] = group_present.sum(axis=1) / 8.0
    features[~has_res, 4] = 0.0

    return features
