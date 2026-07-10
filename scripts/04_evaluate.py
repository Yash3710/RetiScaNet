#!/usr/bin/env python3
"""
04_evaluate.py — Evaluate Both Models
======================================
Loads best checkpoints for ResNet-34 and EfficientNet-B0,
evaluates on the test set, and generates comparison reports.

Usage:
    python scripts/04_evaluate.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import (
    TRAIN_CSV, TRAIN_IMAGES_DIR, CHECKPOINTS_DIR,
    RESNET_NAME, EFFICIENTNET_NAME, DEVICE,
)
from src.utils import set_seed
from src.dataset import create_splits, create_dataloaders
from src.models import build_resnet34, build_efficientnet_b0
from src.evaluate import evaluate_model, print_comparison_table


def load_model_from_checkpoint(model, checkpoint_path):
    """Load model weights from a saved checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()
    print(f"[INFO] Loaded checkpoint: {checkpoint_path}")
    return model


def main():
    set_seed()
    print("=" * 60)
    print("  MODEL EVALUATION")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    # ── Data ──
    train_df, val_df, test_df = create_splits(TRAIN_CSV)
    dataloaders = create_dataloaders(train_df, val_df, test_df, TRAIN_IMAGES_DIR)
    test_loader = dataloaders["test"]
    print(f"[INFO] Test set: {len(test_df)} images")

    # ── Evaluate ResNet-34 ──
    resnet_ckpt = CHECKPOINTS_DIR / f"best_{RESNET_NAME}.pt"
    if resnet_ckpt.exists():
        print(f"\n{'─' * 40}")
        print(f"  Evaluating: ResNet-34")
        print(f"{'─' * 40}")
        resnet = build_resnet34(pretrained=False)
        resnet = load_model_from_checkpoint(resnet, resnet_ckpt)
        resnet_results = evaluate_model(resnet, test_loader, RESNET_NAME, DEVICE)
    else:
        print(f"[WARN] ResNet-34 checkpoint not found at {resnet_ckpt}")
        resnet_results = None

    # ── Evaluate EfficientNet-B0 ──
    effnet_ckpt = CHECKPOINTS_DIR / f"best_{EFFICIENTNET_NAME}.pt"
    if effnet_ckpt.exists():
        print(f"\n{'─' * 40}")
        print(f"  Evaluating: EfficientNet-B0")
        print(f"{'─' * 40}")
        effnet = build_efficientnet_b0(pretrained=False)
        effnet = load_model_from_checkpoint(effnet, effnet_ckpt)
        effnet_results = evaluate_model(effnet, test_loader, EFFICIENTNET_NAME, DEVICE)
    else:
        print(f"[WARN] EfficientNet-B0 checkpoint not found at {effnet_ckpt}")
        effnet_results = None

    # ── Comparison ──
    if resnet_results and effnet_results:
        print(f"\n{'─' * 40}")
        print(f"  Model Comparison")
        print(f"{'─' * 40}")
        comparison = print_comparison_table({
            RESNET_NAME: resnet_results,
            EFFICIENTNET_NAME: effnet_results,
        })

    print("\n" + "=" * 60)
    print("  EVALUATION COMPLETE — Check outputs/figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()
