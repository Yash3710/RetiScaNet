#!/usr/bin/env python3
"""
02_train_resnet.py — Train ResNet-34 Baseline
==============================================
Loads data, builds ResNet-34, trains with two-phase strategy,
saves best checkpoint and training curves.

Usage:
    python scripts/02_train_resnet.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    TRAIN_CSV, TRAIN_IMAGES_DIR, RESNET_NAME, DEVICE,
)
from src.utils import set_seed, count_parameters
from src.dataset import create_splits, compute_class_weights, create_dataloaders
from src.models import build_resnet34
from src.train import train_model


def main():
    set_seed()
    print("=" * 60)
    print(f"  TRAINING: ResNet-34 (Baseline)")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    # ── Data ──
    train_df, val_df, test_df = create_splits(TRAIN_CSV)
    class_weights = compute_class_weights(train_df)
    dataloaders = create_dataloaders(train_df, val_df, test_df, TRAIN_IMAGES_DIR)
    print(f"[INFO] Class weights: {class_weights.tolist()}")

    # ── Model ──
    model = build_resnet34(pretrained=True)
    params = count_parameters(model)
    print(f"[INFO] ResNet-34 — {params['total_millions']}M parameters")

    # ── Train ──
    results = train_model(
        model=model,
        dataloaders=dataloaders,
        model_name=RESNET_NAME,
        class_weights=class_weights,
    )

    print(f"\n[DONE] Best val loss: {results['best_val_loss']:.4f} at epoch {results['best_epoch']}")
    print(f"[DONE] Checkpoint: {results['checkpoint_path']}")


if __name__ == "__main__":
    main()
