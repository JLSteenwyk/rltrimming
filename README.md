# TRIMMING_RL

Reinforcement learning agent for automated multiple sequence alignment (MSA) column trimming, evaluated on BAliBASE v3 and OXBench benchmarks.

## Summary

We trained an RL agent to decide which columns to keep or remove from MSAs, using per-column features and a 1D CNN policy network. The agent uses REINFORCE with a leave-one-out (RLOO) multi-sample baseline to solve the credit assignment problem inherent in per-column decisions with alignment-level rewards.

**Key finding:** While the RL framework is mechanically sound, the agent provides marginal and unreliable improvement over simple heuristic baselines (trimAl, ClipKIT, gap thresholds). Across 5 random seeds, only 2/5 escape the "keep everything" local optimum, and the model does not generalize to OXBench. The methodology (RLOO for high-dimensional binary action spaces, O(w) F1 evaluation via precomputed pair statistics) is the primary contribution.

## Pipeline

```
Unaligned sequences (BAliBASE v3)
  → Align with MAFFT / MUSCLE / Clustal Omega
  → Extract 6 per-column features
  → 1D CNN policy outputs per-column keep/trim logits
  → Bernoulli sampling → binary column mask
  → Reward: F1 (alignment quality) or 0.4*F1 + 0.6*(1-nRF) (phylogenetic)
```

## Architecture

- **Network**: Parameterized 1D CNN (default: 3 layers, hidden=128, kernel=5)
- **Policy head**: Per-column logit → Bernoulli(keep). Bias initialized to 1.0 (P(keep)≈0.73)
- **Value head**: Global average pooling → scalar baseline
- **Features** (6 per column): gap fraction, Shannon entropy, mean pairwise identity, occupancy, stereochemical diversity, conservation score

## Training: REINFORCE + RLOO

Standard REINFORCE with a value baseline (n_samples=1) completely fails — the agent never learns to trim. The key innovation is multi-sample leave-one-out (RLOO):

1. Draw 8 Bernoulli masks per alignment from the current policy
2. Compute reward for each mask
3. Baseline for sample k = mean reward of the other 7 samples
4. Policy gradient weighted by per-alignment advantage

This provides low-variance credit assignment: columns that correlate with higher reward across samples get reinforced.

## Results

### BAliBASE v3 (789 alignments, 4 aligners)

| Method | F1 | Precision | Recall | Kept% | nRF |
|---|---|---|---|---|---|
| no_trim | 0.7069 | 0.7137 | 0.7008 | 100% | 0.3351 |
| clipkit_smart | 0.7070 | 0.7151 | 0.6997 | 70.6% | 0.3342 |
| trimal_gappyout | 0.6931 | 0.7621 | 0.6476 | 43.6% | 0.3560 |
| gap_50 | 0.7052 | 0.7327 | 0.6836 | 47.0% | 0.3443 |
| **rl_agent (F1)** | 0.7028 | 0.7391 | 0.6759 | 60.9% | 0.3435 |
| **rl_composite** | 0.6989 | 0.7257 | 0.6779 | 70.7% | 0.3399 |

### Multi-seed stability (F1-only, 5 seeds)

| Seed | Val F1 | Best Epoch | Learned? |
|---|---|---|---|
| 42 | 0.6933 | 1 | No |
| 123 | 0.6756 | 1 | No |
| 456 | 0.6968 | 70 | Yes |
| 789 | 0.7307 | 31 | Yes |
| 1024 | 0.7156 | 1 | No |

Mean: 0.7024 ± 0.019. Three seeds never escape the bias_init "keep everything" optimum.

### OXBench transfer (395 families, zero-shot)

The RL agent keeps 100% of columns on OXBench (all logits positive). No generalization beyond BAliBASE.

### Ablation: n_samples (RLOO)

| n_samples | Learning? |
|---|---|
| 1 (value baseline) | Never — all seeds stuck at epoch 1 |
| 2 | 1/3 seeds learns |
| 4–16 | 1/3 seeds learns |

Multi-sampling is essential. Standard REINFORCE fails completely.

### Ablation: Feature importance

Removing any single feature changes mean F1 by <0.002. No feature is individually critical.

### Runtime

| Method | Time/alignment |
|---|---|
| trimAl (gappyout) | ~13 ms |
| ClipKIT (smart-gap) | ~450 ms |
| **RL agent** | **~1,000 ms** |

Feature extraction dominates RL agent runtime.

## Project Structure

```
TRIMMING_RL/
├── config.py                          # Paths, hyperparameters, tool locations
├── src/
│   ├── train.py                       # TrimmingNet, RLOO training loop
│   ├── features.py                    # Vectorized per-column feature extraction
│   ├── scoring.py                     # F-beta with precomputed pair statistics
│   ├── rewards.py                     # Composite F1 + nRF reward
│   ├── phylo.py                       # FastTree/IQ-TREE + Robinson-Foulds
│   ├── trimmers.py                    # Baseline methods (trimAl, ClipKIT, etc.)
│   ├── alignment.py                   # Aligner wrappers (MAFFT, MUSCLE, Clustal Omega)
│   ├── environment.py                 # RL environment constants
│   └── model.py                       # Additional model definitions
├── scripts/
│   ├── prepare_data.py                # Align BAliBASE families → cached pickles
│   ├── prepare_external_benchmarks.py # Prepare OXBench data
│   ├── train_multi_seed.py            # Train across 5 random seeds
│   ├── evaluate.py                    # Full evaluation with phylo (nRF)
│   ├── evaluate_external.py           # OXBench zero-shot transfer evaluation
│   ├── statistical_analysis.py        # Bootstrap CIs + Wilcoxon tests + LaTeX
│   ├── ablation_n_samples.py          # RLOO sample count sweep (1,2,4,8,16)
│   ├── ablation_features.py           # Leave-one-out feature importance
│   └── benchmark_runtime.py           # Wall-clock timing per method
└── data/
    ├── alignments/                    # BAliBASE cached alignments (789 pkl)
    ├── alignments_ox/                 # OXBench cached alignments (395 pkl)
    ├── models/                        # Seed-specific model checkpoints
    ├── best_model_f1.pt               # Best F1-only model
    ├── best_model_composite.pt        # Best composite model
    ├── eval_results.pkl               # Full evaluation results
    ├── stats.json                     # Statistical analysis output
    └── benchmark_runtime.json         # Runtime comparison
```

## Usage

### Data preparation

```bash
# Prepare BAliBASE alignments (requires MAFFT, MUSCLE, Clustal Omega)
python scripts/prepare_data.py

# Prepare OXBench (requires MAFFT)
python scripts/prepare_external_benchmarks.py --benchmark ox
```

### Training

```bash
# Single run (F1 reward)
python -m src.train --reward f1 --epochs 100 --n-samples 8 --device cuda

# Multi-seed
python scripts/train_multi_seed.py --reward f1 --seeds 42,123,456,789,1024

# Composite reward (slow — requires FastTree)
python -m src.train --reward composite --w-f1 0.4 --w-nrf 0.6 --device cuda

# Architecture ablation
python -m src.train --reward f1 --n-layers 2 --hidden 64 --kernel-size 3 --bias-init 0.5

# Feature ablation (zero out feature 0 = gap_frac)
python -m src.train --reward f1 --feature-mask 0,1,1,1,1,1
```

### Evaluation

```bash
# Full evaluation with phylo
python scripts/evaluate.py --model data/best_model_f1.pt --phylo

# Compare two models
python scripts/evaluate.py --model data/best_model_f1.pt --model2 data/best_model_composite.pt --phylo

# OXBench transfer
python scripts/evaluate_external.py --data-dir data/alignments_ox --model data/best_model_f1.pt

# Statistical analysis
python scripts/statistical_analysis.py --latex
```

### Ablations

```bash
# n_samples sweep
python scripts/ablation_n_samples.py --device cuda

# Feature importance
python scripts/ablation_features.py --device cuda

# Runtime benchmark
python scripts/benchmark_runtime.py
```

## Dependencies

- Python 3.10+
- PyTorch
- BioPython
- NumPy, SciPy
- External tools: MAFFT, MUSCLE, Clustal Omega, trimAl, ClipKIT, FastTree

## Key Technical Details

### Precomputed pair statistics

Naive F1 evaluation is O(n²·w) per call (n=sequences, w=columns). With 8 RLOO samples per alignment, this is prohibitive. We precompute per-column pair counts once, reducing subsequent evaluations to O(w) masked sums (~0.03ms vs ~4.6s).

### Why PPO failed

PPO sums log-probabilities across all columns to get the action probability. For wide alignments (1000+ columns), the probability ratio explodes, making clipping ineffective. Per-column ratio clipping helps numerically but doesn't solve credit assignment — the advantage is scalar (same for all columns), so per-column gradients are too weak.

### The "keep everything" trap

With bias_init=1.0, P(keep)≈0.73 per column. Most random masks keep ~73% of columns, and the resulting alignments are similar enough that reward variance is low. The policy gradient signal is too weak to overcome the bias, especially for seeds where early random exploration doesn't produce informative reward contrasts. This is the dominant failure mode (3/5 seeds).

## Lessons Learned

1. **Credit assignment is the core challenge** for per-column RL in MSAs. RLOO multi-sampling is essential — standard REINFORCE with a value baseline (n_samples=1) never learns.

2. **Simple heuristics are hard to beat** for MSA trimming. Gap fraction and parsimony-informative site detection capture most of the useful signal. The RL agent doesn't discover features beyond what these heuristics already exploit.

3. **Seed instability reveals a fundamental optimization landscape issue.** The "keep everything" strategy is a strong local optimum because trimming can only hurt recall — the agent must discover that precision gains outweigh recall losses, which requires sufficient exploration early in training.

4. **Phylogenetic reward (nRF) is noisy and expensive.** FastTree calls dominate composite training time (~0.5s/alignment × 8 samples × 670 train records = ~45 min/epoch). The resulting nRF improvement is not statistically significant.

5. **No generalization to OXBench.** The model learns BAliBASE-specific patterns that don't transfer, suggesting the learned policy is fragile and not capturing general principles of alignment quality.
