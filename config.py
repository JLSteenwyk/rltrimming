"""Central configuration for paths, hyperparameters, and tool locations."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
ALIGNMENT_CACHE = DATA_DIR / "alignments"

SOFTWARE = Path("/mnt/ca1e2e99-718e-417c-9ba6-62421455971a/SOFTWARE")
BALIBASE_DIR = Path("/mnt/ca1e2e99-718e-417c-9ba6-62421455971a/RLALIGN/data/bb3_release")

# ── Aligner binaries ──────────────────────────────────────────────────────
MAFFT_BIN = str(SOFTWARE / "mafft-7.525-with-extensions" / "bin" / "mafft")
MUSCLE_BIN = str(SOFTWARE / "muscle_v5.3" / "muscle-linux-x86.v5.3")
CLUSTALO_BIN = str(SOFTWARE / "clustalo" / "clustalo-1.2.4-Ubuntu-x86_64")

# ── Trimmer / tree tools ─────────────────────────────────────────────────
TRIMAL_BIN = "/tmp/trimal/source/trimal"
FASTTREE_BIN = str(SOFTWARE / "FastTree_v220" / "FastTree")
IQTREE_BIN = str(SOFTWARE / "iqtree-3.0.1-Linux-intel" / "bin" / "iqtree3")

# ── BAliBASE reference sets ───────────────────────────────────────────────
REFERENCE_SETS = ["RV11", "RV12", "RV20", "RV30", "RV40", "RV50"]

# ── Feature extraction ────────────────────────────────────────────────────
NUM_FEATURES = 6  # gap_frac, entropy, mean_pairwise_id, occupancy, stereochemical_diversity, conservation

# ── RL hyperparameters ────────────────────────────────────────────────────
REWARD_BETA = 1.0        # F_beta: beta=1 → standard F1; >1 weights recall more
LEARNING_RATE = 3e-4
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 1.0              # episodic (no discounting within a single alignment)
TOTAL_TIMESTEPS = 500_000
