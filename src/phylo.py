"""
Phylogenetic evaluation: build trees from trimmed alignments and compare.

Workflow:
  1. Apply column mask to alignment → trimmed FASTA
  2. Build tree with FastTree (fast) or IQ-TREE (thorough)
  3. Compare trees using Robinson-Foulds distance

For BAliBASE we don't have "true" reference trees, so we use the tree
built from the BAliBASE structural reference alignment as ground truth.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from io import StringIO

import numpy as np
from Bio import AlignIO, Phylo
from Bio.Align import MultipleSeqAlignment
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from config import FASTTREE_BIN, IQTREE_BIN


def apply_mask(aln: MultipleSeqAlignment, col_mask: np.ndarray) -> MultipleSeqAlignment:
    """Return a new alignment with only the kept columns."""
    records = []
    for rec in aln:
        seq = str(rec.seq)
        new_seq = "".join(ch for ch, keep in zip(seq, col_mask) if keep)
        records.append(SeqRecord(Seq(new_seq), id=rec.id, description=""))
    return MultipleSeqAlignment(records)


def _write_phylip_relaxed(aln: MultipleSeqAlignment, path: Path):
    """Write alignment in FASTA format (FastTree accepts FASTA)."""
    with open(path, "w") as f:
        for rec in aln:
            f.write(f">{rec.id}\n{str(rec.seq)}\n")


def build_tree_fasttree(aln: MultipleSeqAlignment) -> str:
    """Build a tree with FastTree. Returns Newick string."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as tmp:
        for rec in aln:
            tmp.write(f">{rec.id}\n{str(rec.seq)}\n")
        tmp_path = tmp.name

    result = subprocess.run(
        [FASTTREE_BIN, "-quiet", "-nosupport", tmp_path],
        capture_output=True, timeout=120,
    )
    Path(tmp_path).unlink()
    if result.returncode != 0:
        raise RuntimeError(f"FastTree failed: {result.stderr.decode()}")
    return result.stdout.decode().strip()


def build_tree_iqtree(aln: MultipleSeqAlignment, model: str = "LG+G4") -> str:
    """Build a tree with IQ-TREE. Returns Newick string."""
    with tempfile.TemporaryDirectory() as tmpdir:
        aln_path = Path(tmpdir) / "input.fasta"
        _write_phylip_relaxed(aln, aln_path)

        cmd = [
            IQTREE_BIN,
            "-s", str(aln_path),
            "-m", model,
            "--prefix", str(Path(tmpdir) / "result"),
            "-T", "1",
            "-quiet",
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=300)
        if result.returncode != 0:
            raise RuntimeError(f"IQ-TREE failed: {result.stderr.decode()}")

        tree_path = Path(tmpdir) / "result.treefile"
        return tree_path.read_text().strip()


def robinson_foulds(tree1_nwk: str, tree2_nwk: str) -> dict:
    """Compute normalized Robinson-Foulds distance between two Newick trees.

    Returns dict with 'rf' (raw), 'max_rf', 'nrf' (normalised 0–1).
    """
    t1 = Phylo.read(StringIO(tree1_nwk), "newick")
    t2 = Phylo.read(StringIO(tree2_nwk), "newick")

    # Get bipartitions (splits) for each tree
    def get_splits(tree):
        terminals = set(t.name for t in tree.get_terminals())
        splits = set()
        for clade in tree.get_nonterminals():
            leaves = frozenset(t.name for t in clade.get_terminals())
            complement = frozenset(terminals - leaves)
            if len(leaves) > 0 and len(complement) > 0:
                # Canonical form: the split with the smaller side first
                split = tuple(sorted([leaves, complement], key=lambda s: (len(s), sorted(s))))
                splits.add(split)
        return splits

    splits1 = get_splits(t1)
    splits2 = get_splits(t2)

    rf = len(splits1.symmetric_difference(splits2))
    max_rf = len(splits1) + len(splits2)
    nrf = rf / max_rf if max_rf > 0 else 0.0

    return {"rf": rf, "max_rf": max_rf, "nrf": nrf}


def evaluate_phylo(
    test_aln: MultipleSeqAlignment,
    ref_aln: MultipleSeqAlignment,
    test_col_mask: np.ndarray,
    tree_method: str = "fasttree",
    ref_tree_nwk: str | None = None,
) -> dict:
    """Full phylogenetic evaluation pipeline.

    1. Build reference tree from the BAliBASE reference alignment (no trimming)
    2. Build test tree from the trimmed test alignment
    3. Compute RF distance

    Returns dict with rf, nrf, and metadata.
    """
    builder = build_tree_fasttree if tree_method == "fasttree" else build_tree_iqtree

    # Reference tree (from structural alignment) — use cached if provided
    if ref_tree_nwk is None:
        ref_tree_nwk = builder(ref_aln)

    # Test tree (from trimmed alignment)
    trimmed_aln = apply_mask(test_aln, test_col_mask)

    # Check we have enough columns
    trimmed_width = trimmed_aln.get_alignment_length()
    if trimmed_width < 10:
        return {"rf": -1, "max_rf": -1, "nrf": 1.0, "error": "too few columns"}

    test_tree_nwk = builder(trimmed_aln)

    result = robinson_foulds(ref_tree_nwk, test_tree_nwk)
    result["ref_tree"] = ref_tree_nwk
    result["test_tree"] = test_tree_nwk
    result["trimmed_width"] = trimmed_width
    return result
