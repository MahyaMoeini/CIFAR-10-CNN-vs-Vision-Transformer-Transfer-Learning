from pathlib import Path
import torch


# ==========================================
# Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESULT_DIR = OUTPUT_DIR / "results"


# Create directories if they do not exist
for directory in [
    DATA_DIR,
    CHECKPOINT_DIR,
    FIGURE_DIR,
    RESULT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================
# Reproducibility
# ==========================================

SEED = 42


# ==========================================
# Device
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# Dataset
# ==========================================

NUM_CLASSES = 10
IMAGE_SIZE = 224

TRAIN_RATIO = 0.8
VAL_RATIO = 0.2


# ==========================================
# Training
# ==========================================

BATCH_SIZE = 64
NUM_EPOCHS = 20

LEARNING_RATE = 1e-4

NUM_WORKERS = 4


# ==========================================
# Learning rate scheduler
# ==========================================

LR_FACTOR = 0.6
MIN_LR = 1e-7