#!/usr/bin/env python3
"""
Statistical analysis of MSA trimming evaluation results.

Computes bootstrap 95% CIs and pairwise Wilcoxon signed-rank tests
for all methods and metrics, with Holm-Bonferroni correction.

Usage:
    python scripts/statistical_analysis.py [--latex] [--output data/stats.json]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ALIGNMENT_CACHE


def bootstrap_ci(
    data: np.ndarray, n_boot: int = 10000, ci: float = 0.95, seed: int = 42
) -> dict:
    """Compute bootstrap confidence interval for the mean."""
    rng = np.random.RandomState(seed)
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return {"mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n": 0}
    boot_means = np.array(
        [rng.choice(data, size=len(data), replace=True).mean() for _ in range(n_boot)]
    )
    alpha = 1 - ci
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return {"mean": float(np.mean(data)), "ci_lo": float(lo), "ci_hi": float(hi), "n": len(data)}


def wilcoxon_test(x: np.ndarray, y: np.ndarray) -> dict:
    """Paired Wilcoxon signed-rank test. Returns statistic, p-value, effect size."""
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    diff = x - y
    # Remove zero differences (Wilcoxon can't handle them)
    nonzero = diff != 0
    if nonzero.sum() < 10:
        return {"statistic": np.nan, "p_value": 1.0, "effect_size": 0.0, "n": int(nonzero.sum())}
    try:
        stat, p = stats.wilcoxon(diff[nonzero], alternative="two-sided")
    except Exception:
        return {"statistic": np.nan, "p_value": 1.0, "effect_size": 0.0, "n": int(nonzero.sum())}
    # Rank-biserial correlation as effect size
    n = nonzero.sum()
    r = 1 - (2 * stat) / (n * (n + 1) / 2)
    return {"statistic": float(stat), "p_value": float(p), "effect_size": float(r), "n": int(n)}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni correction to a list of p-values."""
    n = len(p_values)
    if n == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    corrected = [0.0] * n
    for rank, (orig_idx, p) in enumerate(indexed):
        corrected[orig_idx] = min(1.0, p * (n - rank))
    # Enforce monotonicity
    for rank in range(1, n):
        orig_idx = indexed[rank][0]
        prev_idx = indexed[rank - 1][0]
        corrected[orig_idx] = max(corrected[orig_idx], corrected[prev_idx])
    return corrected


def significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="Path to eval_results.pkl")
    parser.add_argument("--output", default="data/stats.json", help="Output JSON path")
    parser.add_argument("--latex", action="store_true", help="Print LaTeX tables")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap iterations")
    args = parser.parse_args()

    pkl_path = Path(args.input) if args.input else ALIGNMENT_CACHE.parent / "eval_results.pkl"
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    methods = data["methods"]
    results = data["results"]
    meta = data["records_meta"]

    metrics = [k for k in ["f_beta", "precision", "recall", "kept_frac", "nrf"]
               if k in results[methods[0]]]

    rl_methods = [m for m in methods if m.startswith("rl_")]
    baseline_methods = [m for m in methods if not m.startswith("rl_")]

    all_stats = {}

    # ── Overall bootstrap CIs ────────────────────────────────────────────
    print("=" * 90)
    print("OVERALL RESULTS WITH 95% BOOTSTRAP CIs")
    print("=" * 90)

    header = f"{'Method':<20}"
    for metric in metrics:
        header += f" {metric:>18}"
    print(header)
    print("-" * len(header))

    ci_results = {}
    for method in methods:
        ci_results[method] = {}
        line = f"{method:<20}"
        for metric in metrics:
            vals = np.array(results[method][metric], dtype=float)
            ci = bootstrap_ci(vals, n_boot=args.n_boot)
            ci_results[method][metric] = ci
            line += f" {ci['mean']:7.4f} [{ci['ci_lo']:.4f},{ci['ci_hi']:.4f}]"
        print(line)
    all_stats["overall_ci"] = ci_results

    # ── Pairwise Wilcoxon tests ──────────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("PAIRWISE WILCOXON SIGNED-RANK TESTS (RL vs baselines)")
    print("=" * 90)

    wilcoxon_results = {}
    all_p_values = []
    all_p_labels = []

    for rl_m in rl_methods:
        wilcoxon_results[rl_m] = {}
        for baseline in baseline_methods:
            wilcoxon_results[rl_m][baseline] = {}
            for metric in metrics:
                x = np.array(results[rl_m][metric], dtype=float)
                y = np.array(results[baseline][metric], dtype=float)
                test = wilcoxon_test(x, y)
                wilcoxon_results[rl_m][baseline][metric] = test
                all_p_values.append(test["p_value"])
                all_p_labels.append((rl_m, baseline, metric))

    # Holm-Bonferroni correction
    corrected = holm_bonferroni(all_p_values)
    for i, (rl_m, baseline, metric) in enumerate(all_p_labels):
        wilcoxon_results[rl_m][baseline][metric]["p_corrected"] = corrected[i]

    all_stats["wilcoxon"] = wilcoxon_results

    for rl_m in rl_methods:
        print(f"\n--- {rl_m} vs baselines ---")
        header = f"{'Baseline':<20}"
        for metric in metrics:
            header += f" {'p(' + metric + ')':>16}"
        print(header)
        print("-" * len(header))

        for baseline in baseline_methods:
            line = f"{baseline:<20}"
            for metric in metrics:
                t = wilcoxon_results[rl_m][baseline][metric]
                stars = significance_stars(t["p_corrected"])
                line += f" {t['p_corrected']:>12.4e}{stars:>4}"
            print(line)

    # ── Per reference set ────────────────────────────────────────────────
    ref_sets = sorted(set(m["ref_set"] for m in meta))
    per_refset = {}

    print(f"\n{'=' * 90}")
    print("PER-REFERENCE-SET BOOTSTRAP CIs")
    print("=" * 90)

    for rs in ref_sets:
        idx = [i for i, m in enumerate(meta) if m["ref_set"] == rs]
        per_refset[rs] = {}
        print(f"\n{rs} ({len(idx)} alignments):")
        header = f"  {'Method':<20}"
        for metric in metrics:
            header += f" {metric:>18}"
        print(header)

        for method in methods:
            per_refset[rs][method] = {}
            line = f"  {method:<20}"
            for metric in metrics:
                vals = np.array([results[method][metric][i] for i in idx], dtype=float)
                ci = bootstrap_ci(vals, n_boot=args.n_boot)
                per_refset[rs][method][metric] = ci
                line += f" {ci['mean']:7.4f} [{ci['ci_lo']:.4f},{ci['ci_hi']:.4f}]"
            print(line)

    all_stats["per_refset"] = per_refset

    # ── LaTeX output ─────────────────────────────────────────────────────
    if args.latex:
        print(f"\n{'=' * 90}")
        print("LATEX TABLE")
        print("=" * 90)

        # Determine best method per metric (bold)
        best = {}
        for metric in metrics:
            best_val = -1
            best_m = ""
            higher_better = metric != "nrf"
            for method in methods:
                v = ci_results[method][metric]["mean"]
                if higher_better and v > best_val:
                    best_val = v
                    best_m = method
                elif not higher_better and (best_val < 0 or v < best_val):
                    best_val = v
                    best_m = method
            best[metric] = best_m

        print("\\begin{table}[ht]")
        print("\\centering")
        cols = "l" + "c" * len(metrics)
        print(f"\\begin{{tabular}}{{{cols}}}")
        print("\\toprule")
        header_parts = ["Method"] + [m.replace("_", "\\_") for m in metrics]
        print(" & ".join(header_parts) + " \\\\")
        print("\\midrule")

        for method in methods:
            parts = [method.replace("_", "\\_")]
            for metric in metrics:
                ci = ci_results[method][metric]
                val_str = f"{ci['mean']:.4f}"
                ci_str = f"\\scriptsize{{[{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}]}}"
                cell = f"{val_str} {ci_str}"
                if method == best[metric]:
                    cell = f"\\textbf{{{val_str}}} {ci_str}"
                parts.append(cell)
            print(" & ".join(parts) + " \\\\")

        print("\\bottomrule")
        print("\\end{tabular}")
        print("\\caption{Trimming method comparison on BAliBASE v3 (95\\% bootstrap CIs).}")
        print("\\end{table}")

    # ── Save JSON ────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_stats, f, indent=2, default=str)
    print(f"\nStatistics saved to {out_path}")


if __name__ == "__main__":
    main()
