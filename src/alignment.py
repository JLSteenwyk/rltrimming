"""Wrappers around MAFFT, MUSCLE, and Clustal Omega."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from Bio import AlignIO, SeqIO
from Bio.Align import MultipleSeqAlignment

from config import MAFFT_BIN, MUSCLE_BIN, CLUSTALO_BIN


def _run_aligner(cmd: list[str], input_fasta: Path, description: str) -> MultipleSeqAlignment:
    """Run an external aligner and return the MSA."""
    result = subprocess.run(
        cmd,
        capture_output=True,
        timeout=600,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{description} failed (rc={result.returncode}):\n{result.stderr.decode()}"
        )
    # Write stdout to a temp file so BioPython can parse it
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as tmp:
        tmp.write(result.stdout.decode())
        tmp_path = tmp.name
    aln = AlignIO.read(tmp_path, "fasta")
    Path(tmp_path).unlink()
    return aln


def align_mafft(input_fasta: Path, strategy: str = "auto") -> MultipleSeqAlignment:
    """Align with MAFFT.

    strategy: 'auto', 'linsi' (L-INS-i, accurate), 'einsi', 'ginsi', 'fftns'
    """
    flag_map = {
        "auto": ["--auto"],
        "linsi": ["--localpair", "--maxiterate", "1000"],
        "einsi": ["--genafpair", "--maxiterate", "1000"],
        "ginsi": ["--globalpair", "--maxiterate", "1000"],
        "fftns": [],
    }
    flags = flag_map.get(strategy, ["--auto"])
    cmd = [MAFFT_BIN] + flags + ["--quiet", str(input_fasta)]
    return _run_aligner(cmd, input_fasta, f"MAFFT ({strategy})")


def align_muscle(input_fasta: Path) -> MultipleSeqAlignment:
    """Align with MUSCLE v5."""
    with tempfile.NamedTemporaryFile(suffix=".afa", delete=False) as tmp:
        out_path = tmp.name
    cmd = [MUSCLE_BIN, "-align", str(input_fasta), "-output", out_path]
    result = subprocess.run(cmd, capture_output=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"MUSCLE failed:\n{result.stderr.decode()}")
    aln = AlignIO.read(out_path, "fasta")
    Path(out_path).unlink()
    return aln


def align_clustalo(input_fasta: Path) -> MultipleSeqAlignment:
    """Align with Clustal Omega."""
    cmd = [CLUSTALO_BIN, "-i", str(input_fasta), "--outfmt=fasta", "--force"]
    return _run_aligner(cmd, input_fasta, "Clustal Omega")


ALIGNERS = {
    "mafft_auto": lambda f: align_mafft(f, "auto"),
    "mafft_linsi": lambda f: align_mafft(f, "linsi"),
    "mafft_einsi": lambda f: align_mafft(f, "einsi"),
    "muscle": align_muscle,
    "clustalo": align_clustalo,
}
