#!/usr/bin/env python3
"""
Prepare training data: align each BAliBASE family with multiple aligners
and cache the results as pickle files.

Usage:
    python scripts/prepare_data.py [--aligners mafft_auto,muscle,clustalo]
                                   [--sets RV11,RV12,RV20,RV30,RV40,RV50]
"""

from __future__ import annotations

import argparse
import pickle
import sys
import traceback
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Bio import AlignIO
import numpy as np

from config import BALIBASE_DIR, ALIGNMENT_CACHE, REFERENCE_SETS
from src.alignment import ALIGNERS
from src.scoring import _parse_core_blocks


def load_reference(msf_path: Path):
    """Load a BAliBASE reference alignment from MSF format."""
    return AlignIO.read(msf_path, "msf")


def get_families(ref_set: str) -> list[dict]:
    """Discover all families in a reference set directory."""
    ref_dir = BALIBASE_DIR / ref_set
    families = []
    for tfa in sorted(ref_dir.glob("BB[0-9]*.tfa")):
        stem = tfa.stem
        # Skip BBS (truncated) files — we use full-length
        if stem.startswith("BBS"):
            continue
        msf = ref_dir / f"{stem}.msf"
        xml = ref_dir / f"{stem}.xml"
        if msf.exists():
            families.append({
                "name": stem,
                "ref_set": ref_set,
                "tfa": tfa,
                "msf": msf,
                "xml": xml if xml.exists() else None,
            })
    return families


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--aligners", default="mafft_auto,muscle,clustalo",
        help="Comma-separated aligner names",
    )
    parser.add_argument(
        "--sets", default=",".join(REFERENCE_SETS),
        help="Comma-separated BAliBASE reference sets",
    )
    args = parser.parse_args()

    aligner_names = args.aligners.split(",")
    ref_sets = args.sets.split(",")

    ALIGNMENT_CACHE.mkdir(parents=True, exist_ok=True)

    total = 0
    errors = 0

    for rs in ref_sets:
        families = get_families(rs)
        print(f"\n{rs}: {len(families)} families")

        for fam in families:
            ref_aln = load_reference(fam["msf"])

            # Parse core-block mask if XML exists
            ref_col_mask = None
            if fam["xml"]:
                try:
                    ref_col_mask = _parse_core_blocks(fam["xml"], ref_aln)
                except Exception:
                    pass  # fall back to full alignment

            for aligner_name in aligner_names:
                out_path = ALIGNMENT_CACHE / f"{fam['name']}_{aligner_name}.pkl"
                if out_path.exists():
                    total += 1
                    continue

                try:
                    aligner_fn = ALIGNERS[aligner_name]
                    test_aln = aligner_fn(fam["tfa"])

                    record = {
                        "family": fam["name"],
                        "ref_set": fam["ref_set"],
                        "aligner": aligner_name,
                        "test_aln": test_aln,
                        "ref_aln": ref_aln,
                        "ref_col_mask": ref_col_mask,
                    }

                    with open(out_path, "wb") as f:
                        pickle.dump(record, f)

                    total += 1
                    print(f"  {fam['name']} / {aligner_name} ✓")

                except Exception as e:
                    errors += 1
                    print(f"  {fam['name']} / {aligner_name} FAILED: {e}")
                    traceback.print_exc()

    print(f"\nDone. {total} alignments cached, {errors} errors.")


if __name__ == "__main__":
    main()
