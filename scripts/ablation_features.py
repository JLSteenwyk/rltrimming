#!/usr/bin/env python3
"""
Ablation: leave-one-out feature importance.

For each of 6 features, zero it out and train with 3 seeds.
Reports performance drop per removed feature.

Feature order: gap_frac, entropy, mean_pairwise_id, occupancy,
               stereochemical_diversity, conservation

Usage:
    python scripts/ablation_features.py --device cuda:0 --epochs 100
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import LEARNING_RATE, NUM_FEATURES
from src.train import train


FEATURE_NAMES = [
    "gap_frac", "entropy", "pairwise_id", "occupancy",
    "stereochem_div", "conservation"
]


def parse_train_output(output: str) -> dict:
    result = {"best_val_score": None, "best_epoch": None}
    match = re.search(r"Best val score\s*=\s*([\d.]+)\s+at epoch\s+(\d+)", output)
    if match:
        result["best_val_score"] = float(match.group(1))
        result["best_epoch"] = int(match.group(2))
    return result


class TeeStream:
    def __init__(self, primary, secondary):
        self.primary = primary
        self.secondary = secondary
    def write(self, data):
        self.primary.write(data)
        self.secondary.write(data)
    def flush(self):
        self.primary.flush()
        self.secondary.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,789,456")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-dir", default="data/ablation_features")
    args = parser.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    save_dir = PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Full model (all features) as baseline
    experiments = [("all_features", "1,1,1,1,1,1")]
    for i in range(NUM_FEATURES):
        mask = [1] * NUM_FEATURES
        mask[i] = 0
        experiments.append((f"no_{FEATURE_NAMES[i]}", ",".join(str(x) for x in mask)))

    for exp_name, feat_mask in experiments:
        for seed in seeds:
            print(f"\n{'='*60}")
            print(f"  {exp_name}, seed={seed}, mask={feat_mask}")
            print(f"{'='*60}\n")

            t0 = time.time()
            capture = io.StringIO()
            real_stdout = sys.stdout
            sys.stdout = TeeStream(real_stdout, capture)

            try:
                train(
                    epochs=args.epochs, batch_size=32, lr=LEARNING_RATE,
                    reward_mode="f1", n_samples=8, seed=seed,
                    patience=args.patience, device=args.device,
                    feature_mask=feat_mask,
                )
            finally:
                sys.stdout = real_stdout

            elapsed = time.time() - t0
            parsed = parse_train_output(capture.getvalue())

            dest = save_dir / f"{exp_name}_seed{seed}.pt"
            default_path = PROJECT_ROOT / "data" / "best_model_f1.pt"
            if default_path.exists():
                shutil.copy2(str(default_path), str(dest))

            result = {
                "experiment": exp_name,
                "feature_mask": feat_mask,
                "seed": seed,
                "best_val_score": parsed["best_val_score"],
                "best_epoch": parsed["best_epoch"],
                "elapsed_s": elapsed,
            }
            all_results.append(result)

    # Summary
    print(f"\n{'='*60}")
    print("FEATURE ABLATION SUMMARY")
    print(f"{'='*60}")

    baseline_scores = [r["best_val_score"] for r in all_results
                       if r["experiment"] == "all_features" and r["best_val_score"]]
    baseline_mean = np.mean(baseline_scores) if baseline_scores else 0

    print(f"\n{'Experiment':<25} {'Mean':>8} {'Std':>8} {'Drop':>8}")
    print("-" * 55)

    for exp_name, _ in experiments:
        scores = [r["best_val_score"] for r in all_results
                  if r["experiment"] == exp_name and r["best_val_score"]]
        if scores:
            m = np.mean(scores)
            s = np.std(scores)
            drop = baseline_mean - m
            print(f"{exp_name:<25} {m:>8.4f} {s:>8.4f} {drop:>+8.4f}")


if __name__ == "__main__":
    main()
