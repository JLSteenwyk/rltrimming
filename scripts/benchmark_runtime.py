#!/usr/bin/env python3
"""
Benchmark wall-clock runtime of each trimming method across alignment sizes.

Usage:
    python scripts/benchmark_runtime.py [--model data/best_model_f1.pt] [--reps 3]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ALIGNMENT_CACHE
from src.trimmers import TRIMMERS
from src.train import TrimmingNet, prepare_obs, load_dataset


def select_representative(records, n_per_bin=10):
    """Partition by width into small/medium/large, pick n_per_bin each."""
    bins = {"small": [], "medium": [], "large": []}
    for i, rec in enumerate(records):
        w = rec["test_aln"].get_alignment_length()
        if w < 200:
            bins["small"].append(i)
        elif w <= 1000:
            bins["medium"].append(i)
        else:
            bins["large"].append(i)

    rng = np.random.RandomState(42)
    selected = {}
    for label, indices in bins.items():
        if len(indices) <= n_per_bin:
            selected[label] = indices
        else:
            selected[label] = sorted(rng.choice(indices, size=n_per_bin, replace=False).tolist())
    return selected


def time_trimmer(trimmer_fn, aln, reps):
    """Time a trimmer, return mean seconds."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        trimmer_fn(aln)
        times.append(time.perf_counter() - t0)
    return float(np.mean(times))


def time_rl_agent(record, net, device, reps):
    """Time RL agent with feature extraction / forward pass breakdown."""
    feat_times, fwd_times, total_times = [], [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        obs = prepare_obs(record)
        t1 = time.perf_counter()
        feats_t = torch.tensor(obs[0][None], dtype=torch.float32, device=device)
        valid_t = torch.tensor(obs[1][None], dtype=torch.float32, device=device)
        w = obs[2]
        with torch.no_grad():
            logits, _ = net(feats_t, valid_t)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        _ = (logits[0, :w] > 0).cpu().numpy()
        t2 = time.perf_counter()
        feat_times.append(t1 - t0)
        fwd_times.append(t2 - t1)
        total_times.append(t2 - t0)
    return {
        "feature_extraction": float(np.mean(feat_times)),
        "forward_pass": float(np.mean(fwd_times)),
        "total": float(np.mean(total_times)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/best_model_f1.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--n-per-bin", type=int, default=10)
    parser.add_argument("--output", default="data/benchmark_runtime.json")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading alignments...")
    records = load_dataset(ALIGNMENT_CACHE)
    bins = select_representative(records, n_per_bin=args.n_per_bin)

    for label in ["small", "medium", "large"]:
        widths = [records[i]["test_aln"].get_alignment_length() for i in bins[label]]
        if widths:
            print(f"  {label}: {len(bins[label])} alignments (width {min(widths)}-{max(widths)})")

    # Load model
    net = None
    model_path = Path(args.model)
    if model_path.exists():
        net = TrimmingNet().to(device)
        net.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        net.eval()
        print(f"Loaded RL agent from {model_path}")

    method_names = list(TRIMMERS.keys())
    if net:
        method_names.append("rl_agent")

    results = {m: {"small": [], "medium": [], "large": []} for m in method_names}
    rl_details = {"small": [], "medium": [], "large": []}

    for size_label in ["small", "medium", "large"]:
        indices = bins[size_label]
        if not indices:
            continue
        print(f"\n--- {size_label.upper()} ({len(indices)} alignments) ---")
        for idx in indices:
            rec = records[idx]
            aln = rec["test_aln"]
            w = aln.get_alignment_length()
            print(f"  {rec.get('family','?')} (w={w})", end="", flush=True)
            for method_name in method_names:
                if method_name == "rl_agent":
                    detail = time_rl_agent(rec, net, device, args.reps)
                    results["rl_agent"][size_label].append(detail["total"])
                    rl_details[size_label].append(detail)
                else:
                    t = time_trimmer(TRIMMERS[method_name], aln, args.reps)
                    results[method_name][size_label].append(t)
            print(" done")

    # Summary table
    print(f"\n{'='*72}")
    print("RUNTIME (mean ms)")
    print(f"{'='*72}")
    header = f"{'Method':<22} {'Small':>10} {'Medium':>10} {'Large':>10} {'Overall':>10}"
    print(header)
    print("-" * len(header))

    summary = {}
    for method_name in method_names:
        all_times = []
        row = {}
        for sl in ["small", "medium", "large"]:
            times = results[method_name][sl]
            if times:
                row[sl] = np.mean(times) * 1000
                all_times.extend(times)
            else:
                row[sl] = None
        row["overall"] = np.mean(all_times) * 1000 if all_times else None
        summary[method_name] = row

        def _f(v):
            return f"{v:>10.2f}" if v is not None else f"{'N/A':>10}"
        print(f"{method_name:<22} {_f(row['small'])} {_f(row['medium'])} "
              f"{_f(row['large'])} {_f(row['overall'])}")

    if net:
        print("\nRL Agent Breakdown (ms):")
        for component in ["feature_extraction", "forward_pass", "total"]:
            parts = [f"  {component:<22}"]
            for sl in ["small", "medium", "large"]:
                dets = rl_details[sl]
                if dets:
                    parts.append(f"{np.mean([d[component] for d in dets])*1000:>10.2f}")
                else:
                    parts.append(f"{'N/A':>10}")
            print(" ".join(parts))

    # Save JSON
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"summary_ms": summary, "results_ms": {
            m: {sl: [t*1000 for t in results[m][sl]] for sl in ["small","medium","large"]}
            for m in method_names
        }}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
