#!/usr/bin/env python3
"""
Ablation: sweep n_samples (RLOO sample count) to show its effect on training.

Tests n_samples in {1, 2, 4, 8, 16} with 3 seeds each (F1-only, fast).

Usage:
    python scripts/ablation_n_samples.py --device cuda:0 --epochs 100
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

from config import LEARNING_RATE, REWARD_BETA
from src.train import train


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
    parser.add_argument("--n-samples-list", default="1,2,4,8,16")
    parser.add_argument("--seeds", default="42,789,456")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-dir", default="data/ablation_nsamples")
    args = parser.parse_args()

    n_samples_list = [int(x) for x in args.n_samples_list.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    save_dir = PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for ns in n_samples_list:
        for seed in seeds:
            label = f"ns{ns}_seed{seed}"
            print(f"\n{'='*60}")
            print(f"  n_samples={ns}, seed={seed}")
            print(f"{'='*60}\n")

            t0 = time.time()
            capture = io.StringIO()
            real_stdout = sys.stdout
            sys.stdout = TeeStream(real_stdout, capture)

            try:
                train(
                    epochs=args.epochs, batch_size=32, lr=LEARNING_RATE,
                    reward_mode="f1", n_samples=ns, seed=seed,
                    patience=args.patience, device=args.device,
                )
            finally:
                sys.stdout = real_stdout

            elapsed = time.time() - t0
            parsed = parse_train_output(capture.getvalue())

            # Copy model
            default_path = PROJECT_ROOT / "data" / "best_model_f1.pt"
            dest = save_dir / f"{label}.pt"
            if default_path.exists():
                shutil.copy2(str(default_path), str(dest))

            result = {
                "n_samples": ns,
                "seed": seed,
                "best_val_score": parsed["best_val_score"],
                "best_epoch": parsed["best_epoch"],
                "elapsed_s": elapsed,
            }
            all_results.append(result)
            print(f"  -> val={parsed['best_val_score']}, epoch={parsed['best_epoch']}, time={elapsed/60:.1f}min")

    # Summary
    print(f"\n{'='*60}")
    print("ABLATION SUMMARY: n_samples")
    print(f"{'='*60}")
    header = f"{'n_samples':>10} {'seed':>6} {'val_score':>10} {'best_ep':>8} {'time(m)':>8}"
    print(header)
    print("-" * 50)

    for r in all_results:
        s = f"{r['best_val_score']:.4f}" if r['best_val_score'] else "N/A"
        e = str(r['best_epoch']) if r['best_epoch'] else "N/A"
        print(f"{r['n_samples']:>10} {r['seed']:>6} {s:>10} {e:>8} {r['elapsed_s']/60:>8.1f}")

    print(f"\n{'n_samples':>10} {'mean':>10} {'std':>10}")
    print("-" * 35)
    for ns in n_samples_list:
        scores = [r["best_val_score"] for r in all_results
                  if r["n_samples"] == ns and r["best_val_score"] is not None]
        if scores:
            print(f"{ns:>10} {np.mean(scores):>10.4f} {np.std(scores):>10.4f}")


if __name__ == "__main__":
    main()
