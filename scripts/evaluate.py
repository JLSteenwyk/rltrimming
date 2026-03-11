#!/usr/bin/env python3
"""
Evaluate the trained trimming agent against established baselines.

Baselines: no_trim, trimAl (gappyout/strict/auto), ClipKIT (smart-gap/kpic),
           gap_threshold, random.

Metrics: F_beta (alignment quality) + normalised Robinson-Foulds (phylogeny).

Usage:
    python scripts/evaluate.py [--model data/best_model.pt] [--beta 1.0]
                               [--phylo] [--tree-method fasttree]
"""

from __future__ import annotations

import argparse
import pickle
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ALIGNMENT_CACHE, REWARD_BETA
from src.scoring import compute_f_beta
from src.trimmers import TRIMMERS
from src.train import TrimmingNet, prepare_obs, load_dataset


def get_agent_mask(record: dict, net: TrimmingNet, device: str) -> np.ndarray:
    obs = prepare_obs(record)
    feats_t = torch.tensor(obs[0][None], dtype=torch.float32, device=device)
    valid_t = torch.tensor(obs[1][None], dtype=torch.float32, device=device)
    w = obs[2]
    real_width = record["test_aln"].get_alignment_length()
    with torch.no_grad():
        logits, _ = net(feats_t, valid_t)
    action = (logits[0, :w] > 0).cpu().numpy()
    if not action.any():
        action[:] = True
    # Extend mask if alignment is wider than MAX_COLS
    if real_width > w:
        extended = np.zeros(real_width, dtype=bool)
        extended[:w] = action
        return extended
    return action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/best_model.pt")
    parser.add_argument("--model2", default=None, help="Optional second model for comparison")
    parser.add_argument("--beta", type=float, default=REWARD_BETA)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--phylo", action="store_true", help="Also evaluate phylogenetic accuracy (slower)")
    parser.add_argument("--tree-method", default="fasttree", choices=["fasttree", "iqtree"])
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    records = load_dataset(ALIGNMENT_CACHE)
    print(f"Evaluating on {len(records)} alignments.\n")

    # Load models
    nets = {}
    for label, mpath in [("rl_agent", args.model), ("rl_composite", args.model2)]:
        if mpath is None:
            continue
        p = Path(mpath)
        if p.exists():
            n = TrimmingNet().to(device)
            n.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            n.eval()
            nets[label] = n
            print(f"Loaded {label} from {p}")
        else:
            print(f"Model not found at {p} — skipping {label}.")
    print()

    if args.phylo:
        from src.phylo import evaluate_phylo, build_tree_fasttree, build_tree_iqtree

    # Methods to evaluate
    method_names = list(TRIMMERS.keys()) + list(nets.keys())

    metrics = ["f_beta", "precision", "recall", "kept_frac"]
    if args.phylo:
        metrics.append("nrf")
    results = {m: {k: [] for k in metrics} for m in method_names}

    # Pre-build reference trees (one per alignment, reused across methods)
    ref_trees: list[str | None] = [None] * len(records)
    if args.phylo:
        builder = build_tree_fasttree if args.tree_method == "fasttree" else build_tree_iqtree
        print("Pre-building reference trees...")
        for i, record in enumerate(records):
            if i % 50 == 0:
                print(f"  Ref tree {i+1}/{len(records)}...")
            try:
                ref_trees[i] = builder(record["ref_aln"])
            except Exception as e:
                print(f"    WARN: ref tree failed for {record['family']}: {e}")
        print(f"Built {sum(1 for t in ref_trees if t is not None)} reference trees.\n")

    for rec_idx, record in enumerate(records):
        test_aln = record["test_aln"]
        ref_aln = record["ref_aln"]
        ref_col_mask = record.get("ref_col_mask")
        w = test_aln.get_alignment_length()

        if rec_idx % 50 == 0:
            print(f"  Processing {rec_idx+1}/{len(records)}...")

        for method_name in method_names:
            try:
                if method_name in nets:
                    col_mask = get_agent_mask(record, nets[method_name], device)
                else:
                    col_mask = TRIMMERS[method_name](test_aln)

                fb = compute_f_beta(ref_aln, test_aln, col_mask, ref_col_mask, args.beta)
                results[method_name]["f_beta"].append(fb["f_beta"])
                results[method_name]["precision"].append(fb["precision"])
                results[method_name]["recall"].append(fb["recall"])
                results[method_name]["kept_frac"].append(col_mask.sum() / w)

                if args.phylo:
                    try:
                        phylo_result = evaluate_phylo(
                            test_aln, ref_aln, col_mask,
                            tree_method=args.tree_method,
                            ref_tree_nwk=ref_trees[rec_idx],
                        )
                        results[method_name]["nrf"].append(phylo_result["nrf"])
                    except Exception:
                        results[method_name]["nrf"].append(np.nan)

            except Exception as e:
                # Record NaN on failure
                for k in metrics:
                    results[method_name][k].append(np.nan)
                print(f"    WARN: {method_name} failed on {record['family']}: {e}")

    # ── Summary table ──────────────────────────────────────────────────
    header = f"{'Method':<20} {'F_beta':>8} {'Prec':>8} {'Recall':>8} {'Kept%':>8}"
    if args.phylo:
        header += f" {'nRF':>8}"
    print(f"\n{header}")
    print("-" * len(header))

    for method in method_names:
        fb = np.nanmean(results[method]["f_beta"])
        pr = np.nanmean(results[method]["precision"])
        rc = np.nanmean(results[method]["recall"])
        kp = np.nanmean(results[method]["kept_frac"])
        line = f"{method:<20} {fb:>8.4f} {pr:>8.4f} {rc:>8.4f} {kp:>7.1%}"
        if args.phylo:
            nrf = np.nanmean(results[method]["nrf"])
            line += f" {nrf:>8.4f}"
        print(line)

    # ── Per reference set breakdown ────────────────────────────────────
    ref_sets = sorted(set(r["ref_set"] for r in records))
    for rs in ref_sets:
        idx = [i for i, r in enumerate(records) if r["ref_set"] == rs]
        print(f"\n{rs} ({len(idx)} alignments):")
        sub_header = f"  {'Method':<20} {'F_beta':>8} {'Prec':>8} {'Recall':>8} {'Kept%':>8}"
        if args.phylo:
            sub_header += f" {'nRF':>8}"
        print(sub_header)
        for method in method_names:
            fb = np.nanmean([results[method]["f_beta"][i] for i in idx])
            pr = np.nanmean([results[method]["precision"][i] for i in idx])
            rc = np.nanmean([results[method]["recall"][i] for i in idx])
            kp = np.nanmean([results[method]["kept_frac"][i] for i in idx])
            line = f"  {method:<20} {fb:>8.4f} {pr:>8.4f} {rc:>8.4f} {kp:>7.1%}"
            if args.phylo:
                nrf = np.nanmean([results[method]["nrf"][i] for i in idx])
                line += f" {nrf:>8.4f}"
            print(line)

    # ── Per aligner breakdown ──────────────────────────────────────────
    aligners = sorted(set(r["aligner"] for r in records))
    if len(aligners) > 1:
        print("\n--- Per aligner ---")
        for al in aligners:
            idx = [i for i, r in enumerate(records) if r["aligner"] == al]
            print(f"\n{al} ({len(idx)} alignments):")
            sub_header = f"  {'Method':<20} {'F_beta':>8} {'Prec':>8} {'Recall':>8} {'Kept%':>8}"
            if args.phylo:
                sub_header += f" {'nRF':>8}"
            print(sub_header)
            for method in method_names:
                fb = np.nanmean([results[method]["f_beta"][i] for i in idx])
                pr = np.nanmean([results[method]["precision"][i] for i in idx])
                rc = np.nanmean([results[method]["recall"][i] for i in idx])
                kp = np.nanmean([results[method]["kept_frac"][i] for i in idx])
                line = f"  {method:<20} {fb:>8.4f} {pr:>8.4f} {rc:>8.4f} {kp:>7.1%}"
                if args.phylo:
                    nrf = np.nanmean([results[method]["nrf"][i] for i in idx])
                    line += f" {nrf:>8.4f}"
                print(line)

    # Save raw results
    out_path = ALIGNMENT_CACHE.parent / "eval_results.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({"methods": method_names, "results": results, "records_meta": [
            {"family": r["family"], "ref_set": r["ref_set"], "aligner": r["aligner"]}
            for r in records
        ]}, f)
    print(f"\nRaw results saved to {out_path}")


if __name__ == "__main__":
    main()
