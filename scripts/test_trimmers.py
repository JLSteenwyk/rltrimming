#!/usr/bin/env python3
"""Quick test of all trimmer baselines on one alignment."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
import numpy as np
from config import ALIGNMENT_CACHE
from src.trimmers import TRIMMERS
from src.scoring import compute_f_beta

# Load first cached alignment
pkls = sorted(ALIGNMENT_CACHE.glob("*.pkl"))
record = pickle.load(open(pkls[0], "rb"))
test_aln = record["test_aln"]
ref_aln = record["ref_aln"]
ref_col_mask = record.get("ref_col_mask")
w = test_aln.get_alignment_length()

print(f"Family: {record['family']}, Aligner: {record['aligner']}")
print(f"Width: {w}, Seqs: {len(test_aln)}\n")

print(f"{'Method':<20} {'F1':>8} {'Prec':>8} {'Recall':>8} {'Kept':>8}")
print("-" * 56)

for name, trim_fn in TRIMMERS.items():
    try:
        mask = trim_fn(test_aln)
        fb = compute_f_beta(ref_aln, test_aln, mask, ref_col_mask, beta=1.0)
        kept = mask.sum() / w
        print(f"{name:<20} {fb['f_beta']:>8.4f} {fb['precision']:>8.4f} {fb['recall']:>8.4f} {kept:>7.1%}")
    except Exception as e:
        print(f"{name:<20} FAILED: {e}")
