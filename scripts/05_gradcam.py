#!/usr/bin/env python3
"""
05_gradcam.py — Grad-CAM Explainability Visualizations
=======================================================
Generates Grad-CAM heatmap grids for both models, showing
which regions the model focuses on for its predictions.

Usage:
    python scripts/05_gradcam.py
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
from src.models import build_resnet34, build_efficientnet_b0, get_last_conv_layer
from src.gradcam import generate_gradcam_grid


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
    print("  GRAD-CAM EXPLAINABILITY")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    # ── Data ──
    train_df, val_df, test_df = create_splits(TRAIN_CSV)
    dataloaders = create_dataloaders(train_df, val_df, test_df, TRAIN_IMAGES_DIR)
    test_loader = dataloaders["test"]

    # ── ResNet-34 Grad-CAM ──
    resnet_ckpt = CHECKPOINTS_DIR / f"best_{RESNET_NAME}.pt"
    if resnet_ckpt.exists():
        print(f"\n── Generating Grad-CAM for ResNet-34...")
        resnet = build_resnet34(pretrained=False)
        resnet = load_model_from_checkpoint(resnet, resnet_ckpt)
        target_layer = get_last_conv_layer(resnet, RESNET_NAME)
        path = generate_gradcam_grid(resnet, RESNET_NAME, target_layer, test_loader)
        print(f"[DONE] ResNet-34 Grad-CAM grid → {path}")
    else:
        print(f"[WARN] ResNet-34 checkpoint not found, skipping.")

    # ── EfficientNet-B0 Grad-CAM ──
    effnet_ckpt = CHECKPOINTS_DIR / f"best_{EFFICIENTNET_NAME}.pt"
    if effnet_ckpt.exists():
        print(f"\n── Generating Grad-CAM for EfficientNet-B0...")
        effnet = build_efficientnet_b0(pretrained=False)
        effnet = load_model_from_checkpoint(effnet, effnet_ckpt)
        target_layer = get_last_conv_layer(effnet, EFFICIENTNET_NAME)
        path = generate_gradcam_grid(effnet, EFFICIENTNET_NAME, target_layer, test_loader)
        print(f"[DONE] EfficientNet-B0 Grad-CAM grid → {path}")
    else:
        print(f"[WARN] EfficientNet-B0 checkpoint not found, skipping.")

    print("\n" + "=" * 60)
    print("  GRAD-CAM COMPLETE — Check outputs/figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()
