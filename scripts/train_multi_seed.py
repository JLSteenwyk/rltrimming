#!/usr/bin/env python3
"""
Train the MSA trimming RL agent across multiple random seeds.

Usage:
    python scripts/train_multi_seed.py --seeds 42,123,456,789,1024 --reward f1 --epochs 100
    python scripts/train_multi_seed.py --reward composite --patience 40 --device cuda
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
    """Extract best validation score and epoch from train() printed output."""
    result = {"best_val_score": None, "best_epoch": None}
    match = re.search(
        r"Best val score\s*=\s*([\d.]+)\s+at epoch\s+(\d+)", output
    )
    if match:
        result["best_val_score"] = float(match.group(1))
        result["best_epoch"] = int(match.group(2))
    return result


class TeeStream:
    """Write to two streams simultaneously."""

    def __init__(self, primary, secondary):
        self.primary = primary
        self.secondary = secondary

    def write(self, data):
        self.primary.write(data)
        self.secondary.write(data)

    def flush(self):
        self.primary.flush()
        self.secondary.flush()


def run_seed(
    seed: int, save_dir: Path, reward_mode: str,
    epochs: int, batch_size: int, lr: float, n_samples: int,
    patience: int, device: str, beta: float,
    w_f1: float, w_nrf: float,
    entropy_start: float, entropy_end: float,
) -> dict:
    """Train with a single seed and save model to seed-specific path."""
    dest = save_dir / f"seed{seed}_{reward_mode}.pt"
    default_save = PROJECT_ROOT / "data" / f"best_model_{reward_mode}.pt"

    print(f"\n{'='*70}")
    print(f"  SEED {seed}  |  reward={reward_mode}  |  saving to {dest}")
    print(f"{'='*70}\n")

    t0 = time.time()

    capture = io.StringIO()
    real_stdout = sys.stdout
    tee = TeeStream(real_stdout, capture)
    sys.stdout = tee

    try:
        ret = train(
            epochs=epochs, batch_size=batch_size, lr=lr, beta=beta,
            reward_mode=reward_mode, w_f1=w_f1, w_nrf=w_nrf,
            n_samples=n_samples, entropy_start=entropy_start,
            entropy_end=entropy_end, seed=seed, device=device,
            patience=patience,
        )
    finally:
        sys.stdout = real_stdout

    elapsed = time.time() - t0
    output_text = capture.getvalue()

    if isinstance(ret, dict):
        best_val_score = ret.get("best_val_score")
        best_epoch = ret.get("best_epoch")
    else:
        parsed = parse_train_output(output_text)
        best_val_score = parsed["best_val_score"]
        best_epoch = parsed["best_epoch"]

    if default_save.exists():
        shutil.copy2(str(default_save), str(dest))
        print(f"  -> Copied model to {dest}")
    else:
        print(f"  -> WARNING: expected model at {default_save} not found")

    return {
        "seed": seed,
        "best_val_score": best_val_score,
        "best_epoch": best_epoch,
        "save_path": str(dest),
        "elapsed_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,123,456,789,1024")
    parser.add_argument("--reward", type=str, default="f1", choices=["f1", "composite"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="data/models")
    parser.add_argument("--beta", type=float, default=REWARD_BETA)
    parser.add_argument("--w-f1", type=float, default=0.4)
    parser.add_argument("--w-nrf", type=float, default=0.6)
    parser.add_argument("--entropy-start", type=float, default=0.01)
    parser.add_argument("--entropy-end", type=float, default=0.001)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = PROJECT_ROOT / save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training with {len(seeds)} seeds: {seeds}")
    print(f"Reward mode: {args.reward}")
    print(f"Models will be saved to: {save_dir}")

    results = []
    for seed in seeds:
        result = run_seed(
            seed=seed, save_dir=save_dir, reward_mode=args.reward,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            n_samples=args.n_samples, patience=args.patience,
            device=args.device, beta=args.beta, w_f1=args.w_f1,
            w_nrf=args.w_nrf, entropy_start=args.entropy_start,
            entropy_end=args.entropy_end,
        )
        results.append(result)

    # Summary
    print(f"\n{'='*70}")
    print(f"  MULTI-SEED SUMMARY  |  reward={args.reward}")
    print(f"{'='*70}")
    header = f"{'Seed':>8}  {'Val Score':>10}  {'Best Epoch':>10}  {'Time (min)':>10}"
    print(header)
    print("-" * 50)

    scores = []
    for r in results:
        s = f"{r['best_val_score']:.4f}" if r['best_val_score'] else "N/A"
        e = str(r['best_epoch']) if r['best_epoch'] else "N/A"
        t = f"{r['elapsed_s']/60:.1f}"
        print(f"{r['seed']:>8}  {s:>10}  {e:>10}  {t:>10}")
        if r['best_val_score']:
            scores.append(r['best_val_score'])

    if scores:
        print("-" * 50)
        print(f"{'Mean':>8}  {np.mean(scores):>10.4f}")
        print(f"{'Std':>8}  {np.std(scores):>10.4f}")


if __name__ == "__main__":
    main()
