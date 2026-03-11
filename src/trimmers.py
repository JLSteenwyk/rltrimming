"""
Baseline trimming methods: trimAl, ClipKIT, and simple heuristics.

Each function takes a MultipleSeqAlignment and returns a boolean column mask
(True = keep, False = trim).
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from Bio import AlignIO
from Bio.Align import MultipleSeqAlignment

from config import TRIMAL_BIN


def _write_fasta(aln: MultipleSeqAlignment, path: Path):
    """Write alignment as FASTA."""
    with open(path, "w") as f:
        for rec in aln:
            f.write(f">{rec.id}\n{str(rec.seq)}\n")


def _parse_kept_columns(original_aln: MultipleSeqAlignment, trimmed_aln: MultipleSeqAlignment) -> np.ndarray:
    """Compare original and trimmed alignments to derive the column mask.

    Works by reconstructing which original columns survive in the trimmed output.
    For each sequence, walk through both the original and trimmed versions matching
    residues to identify kept columns.
    """
    orig_width = original_aln.get_alignment_length()
    mask = np.zeros(orig_width, dtype=bool)

    # Use first sequence to trace columns
    orig_seq = str(original_aln[0].seq)
    trimmed_seq = str(trimmed_aln[0].seq)

    t_idx = 0
    for o_idx in range(orig_width):
        if t_idx >= len(trimmed_seq):
            break
        if orig_seq[o_idx] == trimmed_seq[t_idx]:
            mask[o_idx] = True
            t_idx += 1
        elif orig_seq[o_idx] in ("-", "."):
            # Original has a gap that was trimmed
            continue

    # Verify: number of kept columns should match trimmed width
    if mask.sum() != trimmed_aln.get_alignment_length():
        # Fallback: keep everything if parsing fails
        mask[:] = True

    return mask


def trim_trimal(aln: MultipleSeqAlignment, method: str = "gappyout") -> np.ndarray:
    """Trim with trimAl. Methods: 'gappyout', 'strict', 'automated1'."""
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "input.fasta"
        out_path = Path(tmpdir) / "output.fasta"
        colnum_path = Path(tmpdir) / "colnumbering"

        _write_fasta(aln, in_path)

        cmd = [
            TRIMAL_BIN,
            "-in", str(in_path),
            "-out", str(out_path),
            f"-{method}",
            "-colnumbering",
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=60)

        width = aln.get_alignment_length()
        mask = np.zeros(width, dtype=bool)

        if result.returncode != 0:
            # Fallback: keep all
            mask[:] = True
            return mask

        # Parse column numbering from stdout
        # trimAl prints: #ColumnsMap\t0, 1, 3, 5, ...
        stdout = result.stdout.decode()
        for line in stdout.strip().split("\n"):
            line = line.strip()
            if line and not line.startswith("#"):
                try:
                    cols = [int(x.strip().rstrip(",")) for x in line.split(",") if x.strip().rstrip(",").isdigit()]
                    for c in cols:
                        if 0 <= c < width:
                            mask[c] = True
                except ValueError:
                    pass

        if not mask.any():
            # Parsing might have failed, try from output alignment
            try:
                trimmed = AlignIO.read(out_path, "fasta")
                mask = _parse_kept_columns(aln, trimmed)
            except Exception:
                mask[:] = True

        return mask


def trim_clipkit(aln: MultipleSeqAlignment, mode: str = "smart-gap") -> np.ndarray:
    """Trim with ClipKIT. Modes: 'smart-gap', 'gappy', 'kpic', 'kpic-smart-gap'."""
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "input.fasta"
        out_path = Path(tmpdir) / "output.fasta"
        log_path = Path(tmpdir) / "output.fasta.log"

        _write_fasta(aln, in_path)

        cmd = ["clipkit", str(in_path), "-m", mode, "-o", str(out_path), "-l"]
        result = subprocess.run(cmd, capture_output=True, timeout=60)

        width = aln.get_alignment_length()
        mask = np.zeros(width, dtype=bool)

        if result.returncode != 0:
            mask[:] = True
            return mask

        # ClipKIT log format: "position keep/trim site_type score" (space-separated)
        if log_path.exists():
            with open(log_path) as f:
                for i, line in enumerate(f):
                    parts = line.strip().split()
                    if len(parts) >= 2 and i < width:
                        if parts[1].strip().lower() == "keep":
                            mask[i] = True
        else:
            # Fallback: parse from trimmed alignment
            try:
                trimmed = AlignIO.read(out_path, "fasta")
                mask = _parse_kept_columns(aln, trimmed)
            except Exception:
                mask[:] = True

        if not mask.any():
            mask[:] = True

        return mask


def trim_random(aln: MultipleSeqAlignment, keep_frac: float = 0.7, n_trials: int = 100,
                seed: int = 0) -> np.ndarray:
    """Random baseline: majority vote over n_trials random column masks."""
    width = aln.get_alignment_length()
    rng = np.random.RandomState(seed)
    votes = rng.random((n_trials, width)) < keep_frac
    mask = votes.mean(axis=0) > 0.5
    if not mask.any():
        mask[:] = True
    return mask


def trim_gap_threshold(aln: MultipleSeqAlignment, threshold: float = 0.5) -> np.ndarray:
    """Remove columns where gap fraction exceeds threshold."""
    nseq = len(aln)
    width = aln.get_alignment_length()
    arr = np.array([list(str(rec.seq)) for rec in aln])
    gap_frac = np.isin(arr, ["-", "."]).sum(axis=0) / nseq
    mask = gap_frac <= threshold
    if not mask.any():
        mask[:] = True
    return mask


TRIMMERS = {
    "no_trim": lambda aln: np.ones(aln.get_alignment_length(), dtype=bool),
    "trimal_gappyout": lambda aln: trim_trimal(aln, "gappyout"),
    "trimal_strict": lambda aln: trim_trimal(aln, "strict"),
    "trimal_auto": lambda aln: trim_trimal(aln, "automated1"),
    "clipkit_smart": lambda aln: trim_clipkit(aln, "smart-gap"),
    "clipkit_kpic": lambda aln: trim_clipkit(aln, "kpic"),
    "clipkit_kpic_sg": lambda aln: trim_clipkit(aln, "kpic-smart-gap"),
    "clipkit_gappy": lambda aln: trim_clipkit(aln, "gappy"),
    "gap_50": lambda aln: trim_gap_threshold(aln, 0.5),
    "random_70": lambda aln: trim_random(aln, 0.7),
}
