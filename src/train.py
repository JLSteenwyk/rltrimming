#!/usr/bin/env python3
"""
Train the MSA trimming agent with REINFORCE + multi-sample baseline.

Uses multiple Bernoulli samples per alignment for better credit assignment
in the high-dimensional per-column action space.

Supports two reward modes:
  --reward f1        : F_beta only (fast, alignment-quality signal)
  --reward composite : F_beta + (1-nRF) (slower, phylo-aware)

Usage:
    python -m src.train [--epochs 200] [--reward composite] [--w-f1 0.4] [--w-nrf 0.6]
"""

from __future__ import annotations

import argparse
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Bernoulli

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    ALIGNMENT_CACHE, LEARNING_RATE, REWARD_BETA, NUM_FEATURES,
)
from src.environment import MAX_COLS
from src.features import extract_features
from src.scoring import compute_f_beta, compute_f_beta_from_stats, precompute_pair_stats
from src.rewards import compute_composite_reward


# ── Network ───────────────────────────────────────────────────────────────

class TrimmingNet(nn.Module):
    """Per-column policy network with 1D convolutions.

    Policy: per-column Bernoulli (1 = keep).
    Value:  scalar baseline for variance reduction.
    """

    def __init__(self, n_features: int = NUM_FEATURES, hidden: int = 128,
                 n_layers: int = 3, kernel_size: int = 5, bias_init: float = 1.0):
        super().__init__()
        # Build conv backbone dynamically
        layers = []
        in_ch = n_features
        first_hidden = min(64, hidden)
        for i in range(n_layers):
            out_ch = first_hidden if i == 0 else hidden
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2))
            layers.append(nn.ReLU())
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        self.policy_head = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(64, 1, kernel_size=1),
        )
        self.value_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_ch, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        # Initialize policy head bias
        with torch.no_grad():
            self.policy_head[-1].bias.fill_(bias_init)

    def forward(self, features: torch.Tensor, valid_mask: torch.Tensor):
        x = features.permute(0, 2, 1)
        h = self.conv(x)
        m = valid_mask.unsqueeze(1).float()
        h = h * m

        logits = self.policy_head(h).squeeze(1)
        logits = logits.masked_fill(valid_mask == 0, 5.0)

        value = self.value_head(h).squeeze(-1)
        return logits, value


# ── Dataset loading ────────────────────────────────────────────────────────

def load_dataset(cache_dir: Path) -> list[dict]:
    records = []
    for pkl in sorted(cache_dir.glob("*.pkl")):
        with open(pkl, "rb") as f:
            records.append(pickle.load(f))
    return records


def prepare_obs(record: dict, feat_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract features and build padded observation.

    Returns (padded_features, valid_mask, real_width).
    If feat_mask is provided, zero out excluded features.
    """
    test_aln = record["test_aln"]
    real_width = test_aln.get_alignment_length()
    raw_feats = extract_features(test_aln)

    w = min(real_width, MAX_COLS)
    padded = np.zeros((MAX_COLS, NUM_FEATURES), dtype=np.float32)
    padded[:w] = raw_feats[:w]

    if feat_mask is not None:
        padded *= feat_mask[None, :]

    valid = np.zeros(MAX_COLS, dtype=np.float32)
    valid[:w] = 1.0

    return padded, valid, w


def prepare_pair_stats(record: dict) -> dict:
    """Precompute pair stats for fast F1 evaluation during training."""
    return precompute_pair_stats(
        record["ref_aln"],
        record["test_aln"],
        record.get("ref_col_mask"),
    )


# ── Reward computation ────────────────────────────────────────────────────

def compute_reward(
    record: dict,
    col_mask: np.ndarray,
    reward_mode: str,
    beta: float,
    w_f1: float,
    w_nrf: float,
    pair_stats: dict | None = None,
) -> dict:
    """Compute reward based on mode. Returns dict with 'reward' key and components."""
    # Extend mask if alignment is wider than MAX_COLS (trim overflow columns)
    real_width = record["test_aln"].get_alignment_length()
    if len(col_mask) < real_width:
        extended = np.zeros(real_width, dtype=bool)
        extended[:len(col_mask)] = col_mask
        col_mask = extended
    if reward_mode == "f1":
        if pair_stats is not None:
            result = compute_f_beta_from_stats(pair_stats, col_mask, beta)
        else:
            result = compute_f_beta(
                ref_aln=record["ref_aln"],
                test_aln=record["test_aln"],
                test_col_mask=col_mask,
                ref_col_mask=record.get("ref_col_mask"),
                beta=beta,
            )
        return {"reward": result["f_beta"], "f_beta": result["f_beta"], "nrf": 0.0}
    else:
        return compute_composite_reward(
            ref_aln=record["ref_aln"],
            test_aln=record["test_aln"],
            col_mask=col_mask,
            ref_col_mask=record.get("ref_col_mask"),
            family=record["family"],
            beta=beta,
            w_f1=w_f1, w_nrf=w_nrf,
        )


# ── Training step ─────────────────────────────────────────────────────────

def train_step(
    net: TrimmingNet,
    optimizer: optim.Optimizer,
    feats: torch.Tensor,
    valid: torch.Tensor,
    records: list[dict],
    widths: list[int],
    reward_mode: str,
    beta: float,
    w_f1: float,
    w_nrf: float,
    n_samples: int,
    entropy_coeff: float,
    max_grad_norm: float = 0.5,
    pair_stats_list: list[dict] | None = None,
) -> dict:
    """REINFORCE with multi-sample leave-one-out baseline.

    For each alignment in the batch, draws n_samples masks from the policy.
    The baseline for each sample is the mean reward of the other n_samples-1
    samples of the SAME alignment, providing a low-variance baseline.
    """
    device = feats.device
    B = feats.shape[0]

    # Forward pass
    logits, values = net(feats, valid)
    dist = Bernoulli(logits=logits)

    # Draw n_samples masks per alignment
    all_actions = []
    all_log_probs = []
    all_rewards = []
    all_nrfs = []
    all_f1s = []

    for _ in range(n_samples):
        actions = dist.sample()  # (B, MAX_COLS)
        log_probs = dist.log_prob(actions)  # (B, MAX_COLS)
        all_actions.append(actions)
        all_log_probs.append(log_probs)

        sample_rewards = []
        sample_nrfs = []
        sample_f1s = []
        for i in range(B):
            w = widths[i]
            col_mask = actions[i, :w].cpu().numpy().astype(bool)
            ps = pair_stats_list[i] if pair_stats_list else None
            if not col_mask.any():
                sample_rewards.append(0.0)
                sample_nrfs.append(1.0)
                sample_f1s.append(0.0)
            else:
                result = compute_reward(records[i], col_mask, reward_mode, beta, w_f1, w_nrf, pair_stats=ps)
                sample_rewards.append(result["reward"])
                sample_nrfs.append(result.get("nrf", 0.0))
                sample_f1s.append(result.get("f_beta", 0.0))
        all_rewards.append(sample_rewards)
        all_nrfs.append(sample_nrfs)
        all_f1s.append(sample_f1s)

    # rewards_matrix: (n_samples, B)
    rewards_matrix = torch.tensor(all_rewards, dtype=torch.float32, device=device)
    col_counts = valid.sum(dim=1).clamp(min=1)  # (B,)

    # Compute leave-one-out baselines: for sample k, baseline = mean of all OTHER samples
    if n_samples > 1:
        total_rewards = rewards_matrix.sum(dim=0, keepdim=True)  # (1, B)
        baselines = (total_rewards - rewards_matrix) / (n_samples - 1)  # (n_samples, B)
    else:
        baselines = values.detach().unsqueeze(0)  # (1, B) — fall back to value baseline

    # Policy gradient
    policy_loss = torch.zeros(1, device=device)
    for s in range(n_samples):
        log_p = all_log_probs[s]  # (B, MAX_COLS)
        advantage = (rewards_matrix[s] - baselines[s])  # (B,)

        # Per-column log prob weighted by advantage, averaged over valid columns
        weighted = (log_p * valid) * advantage.unsqueeze(1)  # (B, MAX_COLS)
        per_sample = weighted.sum(dim=1) / col_counts  # (B,)
        policy_loss = policy_loss - per_sample.mean()

    policy_loss = policy_loss / n_samples

    # Value loss (train value to predict mean reward)
    mean_rewards = rewards_matrix.mean(dim=0)  # (B,)
    value_loss = nn.functional.mse_loss(values, mean_rewards)

    # Entropy bonus (per-column, averaged)
    entropy = (dist.entropy() * valid).sum(dim=1) / col_counts
    entropy = entropy.mean()

    loss = policy_loss + 0.5 * value_loss - entropy_coeff * entropy

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
    optimizer.step()

    return {
        "loss": loss.item(),
        "mean_reward": rewards_matrix.mean().item(),
        "mean_nrf": np.mean(all_nrfs),
        "mean_f1": np.mean(all_f1s),
    }


# ── Training loop ──────────────────────────────────────────────────────────

def train(
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = LEARNING_RATE,
    beta: float = REWARD_BETA,
    reward_mode: str = "composite",
    w_f1: float = 0.4,
    w_nrf: float = 0.6,
    n_samples: int = 8,
    entropy_start: float = 0.01,
    entropy_end: float = 0.001,
    val_fraction: float = 0.15,
    seed: int = 42,
    device: str = "auto",
    patience: int = 30,
    warm_start: str | None = None,
    # Architecture ablation params
    n_layers: int = 3,
    hidden: int = 128,
    kernel_size: int = 5,
    bias_init: float = 1.0,
    save_dir: str | None = None,
    feature_mask: str | None = None,
):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Reward: {reward_mode} (w_f1={w_f1}, w_nrf={w_nrf})")
    print(f"Samples per alignment: {n_samples}")

    # Parse feature mask (e.g. "1,1,0,1,1,1" → zero out feature 2)
    feat_mask = None
    if feature_mask is not None:
        feat_mask = np.array([int(x) for x in feature_mask.split(",")], dtype=np.float32)
        assert len(feat_mask) == NUM_FEATURES, f"feature_mask length {len(feat_mask)} != {NUM_FEATURES}"
        print(f"Feature mask: {feat_mask}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    records = load_dataset(ALIGNMENT_CACHE)
    if not records:
        print("No cached alignments found. Run scripts/prepare_data.py first.")
        return
    print(f"Loaded {len(records)} alignment records.")

    families = sorted(set(r["family"] for r in records))
    random.shuffle(families)
    n_val = max(1, int(len(families) * val_fraction))
    val_families = set(families[:n_val])
    train_records = [r for r in records if r["family"] not in val_families]
    val_records = [r for r in records if r["family"] in val_families]
    print(f"Train: {len(train_records)} records ({len(families) - n_val} families)")
    print(f"Val:   {len(val_records)} records ({n_val} families)")

    print("Pre-computing features...")
    train_data = [(prepare_obs(r, feat_mask), r, i) for i, r in enumerate(train_records)]
    val_data = [(prepare_obs(r, feat_mask), r, i) for i, r in enumerate(val_records)]

    print("Pre-computing pair statistics for fast F1...")
    train_pair_stats = [prepare_pair_stats(r) for r in train_records]
    val_pair_stats = [prepare_pair_stats(r) for r in val_records]

    net = TrimmingNet(
        n_features=NUM_FEATURES, hidden=hidden,
        n_layers=n_layers, kernel_size=kernel_size, bias_init=bias_init,
    ).to(device)
    if warm_start:
        ws_path = Path(warm_start)
        if ws_path.exists():
            net.load_state_dict(torch.load(ws_path, map_location=device, weights_only=True))
            print(f"Warm-started from {ws_path}")
        else:
            print(f"WARNING: warm-start path {ws_path} not found, training from scratch")
    optimizer = optim.Adam(net.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    best_val_score = -1.0
    best_epoch = 0
    model_suffix = f"best_model_{reward_mode}.pt"
    if save_dir:
        save_path = Path(save_dir) / model_suffix
        save_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        save_path = ALIGNMENT_CACHE.parent / model_suffix

    for epoch in range(1, epochs + 1):
        frac = (epoch - 1) / max(1, epochs - 1)
        entropy_coeff = entropy_start + (entropy_end - entropy_start) * frac

        # ── Train ─────────────────────────────────────────────────────
        net.train()
        random.shuffle(train_data)
        epoch_rewards = []
        epoch_nrfs = []
        epoch_f1s = []

        for batch_start in range(0, len(train_data), batch_size):
            batch = train_data[batch_start : batch_start + batch_size]
            feats_batch = torch.tensor(
                np.stack([obs[0] for obs, _, _ in batch]),
                dtype=torch.float32, device=device,
            )
            valid_batch = torch.tensor(
                np.stack([obs[1] for obs, _, _ in batch]),
                dtype=torch.float32, device=device,
            )
            batch_records = [r for _, r, _ in batch]
            batch_widths = [obs[2] for obs, _, _ in batch]
            batch_ps = [train_pair_stats[idx] for _, _, idx in batch]

            step_info = train_step(
                net, optimizer,
                feats_batch, valid_batch,
                batch_records, batch_widths,
                reward_mode, beta, w_f1, w_nrf,
                n_samples, entropy_coeff,
                pair_stats_list=batch_ps,
            )
            epoch_rewards.append(step_info["mean_reward"])
            epoch_nrfs.append(step_info["mean_nrf"])
            epoch_f1s.append(step_info["mean_f1"])

        scheduler.step()
        train_reward = np.mean(epoch_rewards)
        train_nrf = np.mean(epoch_nrfs) if reward_mode == "composite" else 0.0
        train_f1 = np.mean(epoch_f1s)

        # ── Validation ────────────────────────────────────────────────
        net.eval()
        val_scores = []
        val_nrfs = []
        val_f1s = []
        val_kept = []
        with torch.no_grad():
            for (obs, record, vi) in val_data:
                feats_t = torch.tensor(obs[0][None], dtype=torch.float32, device=device)
                valid_t = torch.tensor(obs[1][None], dtype=torch.float32, device=device)
                w = obs[2]

                logits, _ = net(feats_t, valid_t)
                action = (logits[0, :w] > 0).cpu().numpy()
                if not action.any():
                    action[:] = True

                result = compute_reward(record, action, reward_mode, beta, w_f1, w_nrf, pair_stats=val_pair_stats[vi])
                val_scores.append(result["reward"])
                val_nrfs.append(result.get("nrf", 0.0))
                val_f1s.append(result.get("f_beta", result.get("reward", 0.0)))
                val_kept.append(action.sum() / w)

        mean_val_score = np.mean(val_scores)
        mean_val_nrf = np.mean(val_nrfs)
        mean_val_f1 = np.mean(val_f1s)
        mean_val_kept = np.mean(val_kept)

        if reward_mode == "composite":
            print(
                f"Epoch {epoch:3d} | "
                f"train_R {train_reward:.4f} nRF {train_nrf:.4f} F1 {train_f1:.4f} | "
                f"val_R {mean_val_score:.4f} nRF {mean_val_nrf:.4f} F1 {mean_val_f1:.4f} | "
                f"kept {mean_val_kept:.1%} | "
                f"lr {scheduler.get_last_lr()[0]:.2e}"
            )
        else:
            print(
                f"Epoch {epoch:3d} | "
                f"train_R {train_reward:.4f} F1 {train_f1:.4f} | "
                f"val_F1 {mean_val_f1:.4f} | "
                f"kept {mean_val_kept:.1%} | "
                f"lr {scheduler.get_last_lr()[0]:.2e}"
            )

        if mean_val_score > best_val_score:
            best_val_score = mean_val_score
            best_epoch = epoch
            torch.save(net.state_dict(), save_path)
            print(f"  -> saved best model (val_score={best_val_score:.4f})")

        if epoch - best_epoch > patience:
            print(f"Early stopping: no improvement for {patience} epochs.")
            break

    print(f"\nTraining complete. Best val score = {best_val_score:.4f} at epoch {best_epoch}")
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--beta", type=float, default=REWARD_BETA)
    parser.add_argument("--reward", default="composite", choices=["f1", "composite"])
    parser.add_argument("--w-f1", type=float, default=0.4)
    parser.add_argument("--w-nrf", type=float, default=0.6)
    parser.add_argument("--n-samples", type=int, default=8, help="Bernoulli samples per alignment")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warm-start", default=None, help="Path to pre-trained model to warm-start from")
    parser.add_argument("--entropy-start", type=float, default=0.01)
    parser.add_argument("--entropy-end", type=float, default=0.001)
    # Architecture ablation args
    parser.add_argument("--n-layers", type=int, default=3, help="Number of conv layers")
    parser.add_argument("--hidden", type=int, default=128, help="Hidden dimension")
    parser.add_argument("--kernel-size", type=int, default=5, help="Conv kernel size")
    parser.add_argument("--bias-init", type=float, default=1.0, help="Policy head bias init")
    parser.add_argument("--save-dir", default=None, help="Directory for model output")
    parser.add_argument("--feature-mask", default=None, help="Comma-separated 0/1 mask for features, e.g. 1,1,0,1,1,1")
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta=args.beta,
        reward_mode=args.reward,
        w_f1=args.w_f1,
        w_nrf=args.w_nrf,
        n_samples=args.n_samples,
        entropy_start=args.entropy_start,
        entropy_end=args.entropy_end,
        patience=args.patience,
        device=args.device,
        warm_start=args.warm_start,
        n_layers=args.n_layers,
        hidden=args.hidden,
        kernel_size=args.kernel_size,
        bias_init=args.bias_init,
        save_dir=args.save_dir,
        feature_mask=args.feature_mask,
    )
