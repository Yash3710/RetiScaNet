"""
config.py — Centralized Configuration
======================================
All hyperparameters, paths, and constants for the DR detection project.
Modify values here to change experiment settings without touching other files.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
# Project root: one level up from src/ when running locally,
# or the current working directory when running on Colab.
try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    PROJECT_ROOT = Path(os.getcwd())
DATA_DIR = PROJECT_ROOT / "data" / "aptos2019-blindness-detection"
TRAIN_CSV = DATA_DIR / "train.csv"
TRAIN_IMAGES_DIR = DATA_DIR / "train_images"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
LOGS_DIR = OUTPUT_DIR / "logs"
REPORT_DIR = PROJECT_ROOT / "report"

# Create output directories if they don't exist
for d in [FIGURES_DIR, CHECKPOINTS_DIR, LOGS_DIR, REPORT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
NUM_CLASSES = 5
CLASS_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}
# Short labels for confusion matrix axes
CLASS_LABELS = ["No DR", "Mild", "Moderate", "Severe", "Prolif."]

# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────
IMG_SIZE = 224
# ImageNet normalization (used by pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ──────────────────────────────────────────────
# Data Split
# ──────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────
BATCH_SIZE = 32
NUM_WORKERS = 2  # Conservative for Colab compatibility

# Phase 1: Frozen backbone (train classifier head only)
FROZEN_EPOCHS = 5
FROZEN_LR = 1e-3

# Phase 2: Full fine-tuning
FINETUNE_EPOCHS = 15
FINETUNE_LR = 1e-4
WEIGHT_DECAY = 1e-4

# Early stopping patience (in Phase 2)
PATIENCE = 5

# ──────────────────────────────────────────────
# Augmentation Parameters
# ──────────────────────────────────────────────
# Fundus-specific: no vertical flip, modest distortion
AUG_ROTATION_DEGREES = 30
AUG_HFLIP_PROB = 0.5
AUG_BRIGHTNESS = 0.2
AUG_CONTRAST = 0.2
AUG_SATURATION = 0.1
AUG_HUE = 0.05

# ──────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────
# Model Names (for file naming)
# ──────────────────────────────────────────────
RESNET_NAME = "resnet34"
EFFICIENTNET_NAME = "efficientnet_b0"
