#!/usr/bin/env python3
"""
Prepare OXBench benchmark data for evaluation.

Reads OXBench families, aligns with MAFFT, derives reference column masks
from upper/lower case convention, and saves as pickles.

Usage:
    python scripts/prepare_external_benchmarks.py --benchmark ox --max-families 10
    python scripts/prepare_external_benchmarks.py --benchmark oxx --output-dir data/alignments_oxx
"""

from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from Bio import AlignIO, SeqIO
from Bio.Align import MultipleSeqAlignment
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MAFFT_BIN

BENCH_ROOT = Path("/mnt/ca1e2e99-718e-417c-9ba6-62421455971a/RLALIGN/data/benchmarks/bench1.0")


def read_ref_alignment(ref_path: Path) -> tuple[MultipleSeqAlignment, np.ndarray]:
    """Read reference alignment and derive core column mask from case convention.

    Upper-case = core column, lower-case = non-core.
    A column is core if ALL non-gap characters are upper-case.

    Returns (uppercase_alignment, ref_col_mask).
    """
    records = []
    with open(ref_path) as f:
        seq_id = None
        seq_parts = []
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if seq_id is not None:
                    records.append((seq_id, "".join(seq_parts)))
                seq_id = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
        if seq_id is not None:
            records.append((seq_id, "".join(seq_parts)))

    if not records:
        raise ValueError(f"No sequences found in {ref_path}")

    width = len(records[0][1])
    # Derive column mask: core if all non-gap chars are uppercase
    ref_col_mask = np.ones(width, dtype=bool)
    for _, seq in records:
        for j, ch in enumerate(seq):
            if ch in "-." or ch == " ":
                continue
            if ch.islower():
                ref_col_mask[j] = False

    # Convert to uppercase alignment for scoring
    aln_records = []
    for sid, seq in records:
        # Normalize gaps
        upper_seq = seq.upper().replace(".", "-")
        aln_records.append(SeqRecord(Seq(upper_seq), id=sid, description=""))

    return MultipleSeqAlignment(aln_records), ref_col_mask


def read_unaligned(in_path: Path) -> list[SeqRecord]:
    """Read unaligned sequences from FASTA."""
    records = list(SeqIO.parse(in_path, "fasta"))
    # Ensure no gaps
    for rec in records:
        rec.seq = Seq(str(rec.seq).replace("-", "").replace(".", ""))
    return records


def align_with_mafft(seqs: list[SeqRecord]) -> MultipleSeqAlignment:
    """Align sequences with MAFFT --auto."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as tmp:
        for rec in seqs:
            tmp.write(f">{rec.id}\n{str(rec.seq)}\n")
        tmp_path = tmp.name

    result = subprocess.run(
        [MAFFT_BIN, "--auto", "--quiet", tmp_path],
        capture_output=True, timeout=120,
    )
    Path(tmp_path).unlink()

    if result.returncode != 0:
        raise RuntimeError(f"MAFFT failed: {result.stderr.decode()[:200]}")

    # Parse MAFFT output
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as out:
        out.write(result.stdout.decode())
        out_path = out.name

    aln = AlignIO.read(out_path, "fasta")
    Path(out_path).unlink()
    return aln


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="ox", choices=["ox", "oxx", "both"])
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-families", type=int, default=None)
    args = parser.parse_args()

    benchmarks = [args.benchmark] if args.benchmark != "both" else ["ox", "oxx"]

    for bench in benchmarks:
        bench_dir = BENCH_ROOT / bench
        ids_file = bench_dir / "info" / "ids.txt"
        families = ids_file.read_text().strip().split("\n")

        if args.max_families:
            families = families[:args.max_families]

        out_dir = Path(args.output_dir) if args.output_dir else Path(f"data/alignments_{bench}")
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Processing {bench}: {len(families)} families -> {out_dir}")

        success = 0
        for i, fam_id in enumerate(families):
            if i % 20 == 0:
                print(f"  {i+1}/{len(families)}...")

            try:
                ref_path = bench_dir / "ref" / fam_id
                in_path = bench_dir / "in" / fam_id

                if not ref_path.exists() or not in_path.exists():
                    print(f"    SKIP {fam_id}: missing files")
                    continue

                ref_aln, ref_col_mask = read_ref_alignment(ref_path)
                unaligned = read_unaligned(in_path)

                if len(unaligned) < 3:
                    print(f"    SKIP {fam_id}: only {len(unaligned)} sequences")
                    continue

                test_aln = align_with_mafft(unaligned)

                record = {
                    "family": fam_id,
                    "ref_set": bench.upper(),
                    "aligner": "mafft_auto",
                    "ref_aln": ref_aln,
                    "test_aln": test_aln,
                    "ref_col_mask": ref_col_mask,
                }

                pkl_path = out_dir / f"{fam_id}.pkl"
                with open(pkl_path, "wb") as f:
                    pickle.dump(record, f)
                success += 1

            except Exception as e:
                print(f"    FAIL {fam_id}: {e}")

        print(f"  Done: {success}/{len(families)} families processed.\n")


if __name__ == "__main__":
    main()
