#!/usr/bin/env python3
"""Quick end-to-end smoke test: align one family, extract features, score."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from Bio import AlignIO

from config import BALIBASE_DIR
from src.alignment import align_mafft
from src.features import extract_features
from src.scoring import compute_sop_tc, compute_f_beta, _parse_core_blocks

# Pick a small family
family = "BB11001"
ref_set = "RV11"
tfa = BALIBASE_DIR / ref_set / f"{family}.tfa"
msf = BALIBASE_DIR / ref_set / f"{family}.msf"
xml = BALIBASE_DIR / ref_set / f"{family}.xml"

print(f"Family: {family}")
print(f"Unaligned: {tfa}")

# Align with MAFFT
print("\nAligning with MAFFT (auto)...")
test_aln = align_mafft(tfa, strategy="auto")
print(f"  Test alignment: {len(test_aln)} seqs x {test_aln.get_alignment_length()} cols")

# Load reference
ref_aln = AlignIO.read(msf, "msf")
print(f"  Ref  alignment: {len(ref_aln)} seqs x {ref_aln.get_alignment_length()} cols")

# Core blocks
ref_col_mask = _parse_core_blocks(xml, ref_aln)
print(f"  Core block columns: {ref_col_mask.sum()} / {len(ref_col_mask)}")

# Sequence names
print(f"  Test seq names: {[r.id for r in test_aln]}")
print(f"  Ref  seq names: {[r.id for r in ref_aln]}")

# Score: all columns
w = test_aln.get_alignment_length()
all_cols = np.ones(w, dtype=bool)
scores_all = compute_sop_tc(ref_aln, test_aln, ref_col_mask=ref_col_mask)
print(f"\nScores (all cols): SOP={scores_all['sop']:.4f}, TC={scores_all['tc']:.4f}")

# F_beta with all columns kept
fb_all = compute_f_beta(ref_aln, test_aln, all_cols, ref_col_mask=ref_col_mask)
print(f"F1 (all cols kept): {fb_all['f_beta']:.4f} (P={fb_all['precision']:.4f}, R={fb_all['recall']:.4f})")

# F_beta with some columns trimmed (gap > 0.5)
feats = extract_features(test_aln)
print(f"\nFeatures shape: {feats.shape}")
print(f"Feature ranges: min={feats.min(axis=0)}, max={feats.max(axis=0)}")

gap_frac = feats[:, 0]
mask_trim = gap_frac <= 0.5
print(f"\nGap-based trimming: keeping {mask_trim.sum()}/{w} columns")
fb_trim = compute_f_beta(ref_aln, test_aln, mask_trim, ref_col_mask=ref_col_mask)
print(f"F1 (gap trimmed):   {fb_trim['f_beta']:.4f} (P={fb_trim['precision']:.4f}, R={fb_trim['recall']:.4f})")

print("\nSmoke test passed!")
