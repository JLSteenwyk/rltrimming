"""
BAliBASE TC / SOP scoring + F-beta reward for the RL trimming agent.

Scoring logic
-------------
A "residue pair" is (seq_i, seq_j) aligned at the same column.
We compare these pairs between a reference alignment and a test alignment.

For the trimming agent:
* **Precision**: correct_pairs_in_test / total_pairs_in_test
* **Recall**:    correct_pairs_in_test / total_pairs_in_reference
* **F_beta**:    weighted harmonic mean

The `precompute_pair_stats` function allows O(w) F1 evaluation for any column
mask after a one-time O(n^2*w) precomputation per alignment.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
from Bio import AlignIO
from Bio.Align import MultipleSeqAlignment


# ── helpers ────────────────────────────────────────────────────────────────

def _res_indices(aln: MultipleSeqAlignment) -> np.ndarray:
    """Return (nseq, width) array of 1-based residue positions (0 = gap)."""
    nseq = len(aln)
    width = aln.get_alignment_length()
    res = np.zeros((nseq, width), dtype=np.int32)
    for s, record in enumerate(aln):
        seq = str(record.seq)
        pos = 0
        for c, ch in enumerate(seq):
            if ch not in ("-", "."):
                pos += 1
                res[s, c] = pos
    return res


def _build_pair_set(aln: MultipleSeqAlignment, col_mask: Optional[np.ndarray] = None):
    """Return set of (name_i, name_j, res_i, res_j) tuples aligned together."""
    nseq = len(aln)
    width = aln.get_alignment_length()
    res = _res_indices(aln)
    names = [rec.id for rec in aln]

    pairs = set()
    for c in range(width):
        if col_mask is not None and not col_mask[c]:
            continue
        for i in range(nseq):
            if res[i, c] == 0:
                continue
            for j in range(i + 1, nseq):
                if res[j, c] == 0:
                    continue
                pairs.add((names[i], names[j], res[i, c], res[j, c]))
    return pairs


def precompute_pair_stats(
    ref_aln: MultipleSeqAlignment,
    test_aln: MultipleSeqAlignment,
    ref_col_mask: Optional[np.ndarray] = None,
) -> dict:
    """Precompute per-column pair statistics for fast F1 evaluation.

    After precomputation, evaluating F1 for any test column mask is O(w).

    Returns dict with:
        'per_col_total': (test_width,) int array — pairs per test column
        'per_col_correct': (test_width,) int array — correct pairs per test column
        'n_ref_pairs': total reference pairs
    """
    test_width = test_aln.get_alignment_length()
    ref_width = ref_aln.get_alignment_length()

    # Map sequence names
    test_names = [rec.id for rec in test_aln]
    ref_names = [rec.id for rec in ref_aln]
    test_name_to_idx = {name: i for i, name in enumerate(test_names)}

    # Find common sequences
    common_ref_idxs = []
    common_test_idxs = []
    for ri, name in enumerate(ref_names):
        if name in test_name_to_idx:
            common_ref_idxs.append(ri)
            common_test_idxs.append(test_name_to_idx[name])

    if len(common_ref_idxs) < 2:
        return {
            "per_col_total": np.zeros(test_width, dtype=np.int64),
            "per_col_correct": np.zeros(test_width, dtype=np.int64),
            "n_ref_pairs": 0,
        }

    # Compute residue indices for common sequences only
    ref_res_full = _res_indices(ref_aln)
    test_res_full = _res_indices(test_aln)

    ref_res = ref_res_full[common_ref_idxs]   # (n_common, ref_width)
    test_res = test_res_full[common_test_idxs]  # (n_common, test_width)
    n_common = len(common_ref_idxs)

    # Build reference pair lookup: for each seq pair (i, j), store set of (ri, rj)
    # Use dict mapping (i, j) -> set of (ri, rj) encoded as single int64
    ref_pair_sets: dict[tuple[int, int], set[int]] = {}
    n_ref_pairs = 0

    ref_cols = np.arange(ref_width)
    if ref_col_mask is not None:
        ref_cols = ref_cols[ref_col_mask]

    for c in ref_cols:
        non_gap = np.where(ref_res[:, c] > 0)[0]
        n = len(non_gap)
        for ii in range(n):
            i = non_gap[ii]
            ri = int(ref_res[i, c])
            for jj in range(ii + 1, n):
                j = non_gap[jj]
                rj = int(ref_res[j, c])
                key = (i, j)
                encoded = (ri << 16) | rj
                if key not in ref_pair_sets:
                    ref_pair_sets[key] = set()
                if encoded not in ref_pair_sets[key]:
                    ref_pair_sets[key].add(encoded)
                    n_ref_pairs += 1

    # Compute per-column stats for test alignment
    per_col_total = np.zeros(test_width, dtype=np.int64)
    per_col_correct = np.zeros(test_width, dtype=np.int64)

    for c in range(test_width):
        non_gap = np.where(test_res[:, c] > 0)[0]
        n = len(non_gap)
        total = 0
        correct = 0
        for ii in range(n):
            i = non_gap[ii]
            ri = int(test_res[i, c])
            for jj in range(ii + 1, n):
                j = non_gap[jj]
                rj = int(test_res[j, c])
                total += 1
                key = (i, j)
                if key in ref_pair_sets:
                    encoded = (ri << 16) | rj
                    if encoded in ref_pair_sets[key]:
                        correct += 1
        per_col_total[c] = total
        per_col_correct[c] = correct

    return {
        "per_col_total": per_col_total,
        "per_col_correct": per_col_correct,
        "n_ref_pairs": n_ref_pairs,
    }


def compute_f_beta_from_stats(
    stats: dict,
    col_mask: np.ndarray,
    beta: float = 1.0,
) -> dict:
    """Compute F_beta from precomputed stats — O(w) per evaluation."""
    n_test = int(stats["per_col_total"][col_mask].sum())
    n_correct = int(stats["per_col_correct"][col_mask].sum())
    n_ref = stats["n_ref_pairs"]

    precision = n_correct / n_test if n_test > 0 else 0.0
    recall = n_correct / n_ref if n_ref > 0 else 0.0

    if precision + recall == 0:
        f_beta = 0.0
    else:
        b2 = beta ** 2
        f_beta = (1 + b2) * precision * recall / (b2 * precision + recall)

    return {
        "f_beta": f_beta,
        "precision": precision,
        "recall": recall,
        "n_correct": n_correct,
        "n_test_pairs": n_test,
        "n_ref_pairs": n_ref,
    }


def _parse_core_blocks(xml_path: Path, ref_aln: MultipleSeqAlignment):
    """Parse BAliBASE XML and return a boolean column mask marking core-block
    positions in the reference alignment."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    seq_blocks: dict[str, list[tuple[int, int]]] = {}
    for seq_elem in root.iter("sequence"):
        name = seq_elem.findtext("seq-name").strip()
        blocks = []
        for fitem in seq_elem.iter("fitem"):
            ftype = fitem.findtext("ftype")
            if ftype and ftype.strip() == "CORE":
                s = int(fitem.findtext("fstart"))
                e = int(fitem.findtext("fstop"))
                blocks.append((s, e))
        if blocks:
            seq_blocks[name] = blocks

    if not seq_blocks:
        width = ref_aln.get_alignment_length()
        return np.ones(width, dtype=bool)

    width = ref_aln.get_alignment_length()
    mask = np.ones(width, dtype=bool)

    for rec in ref_aln:
        name = rec.id
        if name not in seq_blocks:
            continue
        blocks = seq_blocks[name]
        seq = str(rec.seq)
        pos = 0
        for c, ch in enumerate(seq):
            if ch not in ("-", "."):
                pos += 1
                in_block = any(s <= pos <= e for s, e in blocks)
                if not in_block:
                    mask[c] = False
    return mask


# ── public scoring functions ───────────────────────────────────────────────

def compute_sop_tc(
    ref_aln: MultipleSeqAlignment,
    test_aln: MultipleSeqAlignment,
    test_col_mask: Optional[np.ndarray] = None,
    ref_col_mask: Optional[np.ndarray] = None,
):
    """Compute classic SOP and TC scores."""
    ref_pairs = _build_pair_set(ref_aln, col_mask=ref_col_mask)
    test_pairs = _build_pair_set(test_aln, col_mask=test_col_mask)

    correct = ref_pairs & test_pairs

    sop = len(correct) / len(ref_pairs) if ref_pairs else 1.0

    nseq = len(ref_aln)
    width = ref_aln.get_alignment_length()
    res = _res_indices(ref_aln)
    names = [rec.id for rec in ref_aln]

    tc_correct = 0
    tc_total = 0
    for c in range(width):
        if ref_col_mask is not None and not ref_col_mask[c]:
            continue
        col_pairs = []
        for i in range(nseq):
            if res[i, c] == 0:
                continue
            for j in range(i + 1, nseq):
                if res[j, c] == 0:
                    continue
                col_pairs.append((names[i], names[j], res[i, c], res[j, c]))
        if not col_pairs:
            continue
        tc_total += 1
        if all(p in test_pairs for p in col_pairs):
            tc_correct += 1

    tc = tc_correct / tc_total if tc_total else 1.0

    return {
        "sop": sop,
        "tc": tc,
        "n_ref_pairs": len(ref_pairs),
        "n_test_pairs": len(test_pairs),
        "n_correct_pairs": len(correct),
    }


def compute_f_beta(
    ref_aln: MultipleSeqAlignment,
    test_aln: MultipleSeqAlignment,
    test_col_mask: np.ndarray,
    ref_col_mask: Optional[np.ndarray] = None,
    beta: float = 1.0,
):
    """Compute the F_beta reward for the trimming agent.

    For one-off evaluation. For repeated evaluation with different masks,
    use precompute_pair_stats + compute_f_beta_from_stats.
    """
    stats = precompute_pair_stats(ref_aln, test_aln, ref_col_mask)
    return compute_f_beta_from_stats(stats, test_col_mask, beta)
