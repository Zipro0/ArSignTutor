"""
Central configuration for the ArSignTutor project.

This is the SINGLE SOURCE OF TRUTH for paths, hyper-parameters and runtime
settings. Every script (preprocessing, training, evaluation, app) imports its
values from here so the project never drifts out of sync.
"""

import random
from pathlib import Path

import numpy as np

try:
    import torch
    _TORCH_AVAILABLE = True
except Exception:  # torch not installed yet (e.g. reading config in CI)
    _TORCH_AVAILABLE = False


# ============================================================
# Project Root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# Dataset Paths
# ============================================================

DATASET_DIR = PROJECT_ROOT / "dataset"

# Folder produced after extracting the Kaggle "ArASL_Database_54K_Final" archive.
RAW_DATASET_DIR = (
    DATASET_DIR
    / "raw" / "archive"
    / "ArASL_Database_54K_Final" / "ArASL_Database_54K_Final"
)

PROCESSED_DATASET_DIR = DATASET_DIR / "processed_dataset"

TRAIN_DIR = PROCESSED_DATASET_DIR / "train"
VAL_DIR = PROCESSED_DATASET_DIR / "val"
TEST_DIR = PROCESSED_DATASET_DIR / "test"


# ============================================================
# Output Paths
# ============================================================

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"

# Canonical path of the trained weights used by training/evaluation/app.
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"


# ============================================================
# Source Code Paths
# ============================================================

SRC_DIR = PROJECT_ROOT / "src"

TRAINING_DIR = SRC_DIR / "training"
EVALUATION_DIR = SRC_DIR / "evaluation"
PREPROCESSING_DIR = SRC_DIR / "preprocessing"
WEBCAM_DIR = SRC_DIR / "webcam"
APP_DIR = SRC_DIR / "app"
UTILS_DIR = SRC_DIR / "utils"


# ============================================================
# General Project Settings
# ============================================================

RANDOM_SEED = 42

IMAGE_SIZE = 224
CHANNELS = 3

NUM_CLASSES = 32  # ArASL_Database_54K_Final has 32 letter classes.

# ImageNet statistics (MobileNetV2 was pre-trained with these).
NORMALIZATION_MEAN = [0.485, 0.456, 0.406]
NORMALIZATION_STD = [0.229, 0.224, 0.225]

# Resolve the device safely instead of hard-coding "cuda".
if _TORCH_AVAILABLE:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
else:
    DEVICE = "cpu"


# ============================================================
# Dataset Split Settings
# ============================================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# Training Settings
# ============================================================

BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05

# 0 is the safe default on Windows; raise it on Linux for speed.
NUM_WORKERS = 0


# ============================================================
# Inference Settings
# ============================================================

CONFIDENCE_THRESHOLD = 0.70
SMOOTHING_WINDOW = 5


# ============================================================
# Streamlit App Settings
# ============================================================

APP_TITLE = "ArSignTutor"
APP_DESCRIPTION = "Interactive Arabic Sign Language Learning System"


# ============================================================
# Reproducibility Helper
# ============================================================

def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy and PyTorch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    if _TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
