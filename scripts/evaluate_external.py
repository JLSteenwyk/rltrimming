#!/usr/bin/env python3
"""
Evaluate BAliBASE-trained models on external benchmarks (zero-shot transfer).

Usage:
    python scripts/evaluate_external.py --data-dir data/alignments_ox \
        --model data/best_model_f1.pt --model2 data/best_model_composite.pt
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import REWARD_BETA
from src.scoring import compute_f_beta
from src.trimmers import TRIMMERS
from src.train import TrimmingNet, prepare_obs, load_dataset


def get_agent_mask(record, net, device):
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
    if real_width > w:
        extended = np.zeros(real_width, dtype=bool)
        extended[:w] = action
        return extended
    return action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Directory with cached .pkl alignments")
    parser.add_argument("--model", default="data/best_model_f1.pt")
    parser.add_argument("--model2", default=None)
    parser.add_argument("--beta", type=float, default=REWARD_BETA)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    records = load_dataset(Path(args.data_dir))
    print(f"Evaluating on {len(records)} alignments from {args.data_dir}\n")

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

    method_names = list(TRIMMERS.keys()) + list(nets.keys())
    metrics = ["f_beta", "precision", "recall", "kept_frac"]
    results = {m: {k: [] for k in metrics} for m in method_names}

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
            except Exception as e:
                for k in metrics:
                    results[method_name][k].append(np.nan)
                print(f"    WARN: {method_name} failed on {record.get('family','?')}: {e}")

    # Summary
    header = f"{'Method':<20} {'F_beta':>8} {'Prec':>8} {'Recall':>8} {'Kept%':>8}"
    print(f"\n{header}")
    print("-" * len(header))
    for method in method_names:
        fb = np.nanmean(results[method]["f_beta"])
        pr = np.nanmean(results[method]["precision"])
        rc = np.nanmean(results[method]["recall"])
        kp = np.nanmean(results[method]["kept_frac"])
        print(f"{method:<20} {fb:>8.4f} {pr:>8.4f} {rc:>8.4f} {kp:>7.1%}")

    # Save
    out_path = Path(args.data_dir).parent / f"eval_{Path(args.data_dir).name}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({"methods": method_names, "results": results, "records_meta": [
            {"family": r.get("family","?"), "ref_set": r.get("ref_set","?"), "aligner": r.get("aligner","?")}
            for r in records
        ]}, f)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
