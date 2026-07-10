#!/usr/bin/env python3
"""
01_eda.py — Exploratory Data Analysis
======================================
Generates EDA visualizations for the APTOS 2019 dataset:
  1. Class distribution bar chart
  2. Sample image grid (3 images per class)
  3. Image resolution/aspect ratio analysis

Usage:
    python scripts/01_eda.py

Output:
    Figures saved to outputs/figures/
"""

import sys
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

from src.config import (
    TRAIN_CSV, TRAIN_IMAGES_DIR, FIGURES_DIR,
    CLASS_NAMES, CLASS_LABELS, NUM_CLASSES, RANDOM_SEED,
)
from src.utils import set_seed


def plot_class_distribution(df: pd.DataFrame) -> str:
    """Bar chart of class distribution with exact counts and percentages."""
    fig, ax = plt.subplots(figsize=(10, 6))

    counts = df["diagnosis"].value_counts().sort_index()
    total = len(df)
    colors = ["#2ecc71", "#f39c12", "#e67e22", "#e74c3c", "#8e44ad"]

    bars = ax.bar(
        [CLASS_NAMES[i] for i in counts.index],
        counts.values,
        color=colors,
        edgecolor="white",
        linewidth=1.5,
    )

    # Add count + percentage labels on each bar
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.005,
            f"{count}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_xlabel("DR Severity Grade", fontsize=13)
    ax.set_ylabel("Number of Images", fontsize=13)
    ax.set_title("APTOS 2019 — Class Distribution", fontsize=15, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    save_path = FIGURES_DIR / "class_distribution.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Class distribution saved → {save_path}")
    return str(save_path)


def plot_sample_grid(df: pd.DataFrame, samples_per_class: int = 3) -> str:
    """Grid of sample images (rows = classes, columns = samples)."""
    fig, axes = plt.subplots(
        NUM_CLASSES, samples_per_class,
        figsize=(4 * samples_per_class, 4 * NUM_CLASSES),
    )

    for cls_idx in range(NUM_CLASSES):
        class_df = df[df["diagnosis"] == cls_idx]
        sampled = class_df.sample(
            n=min(samples_per_class, len(class_df)),
            random_state=RANDOM_SEED,
        )

        for col_idx, (_, row) in enumerate(sampled.iterrows()):
            ax = axes[cls_idx, col_idx] if NUM_CLASSES > 1 else axes[col_idx]
            img_path = _find_image(row["id_code"])
            if img_path and img_path.exists():
                img = Image.open(img_path).convert("RGB")
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "NOT FOUND", ha="center", va="center", transform=ax.transAxes)

            ax.set_title(
                f"Class {cls_idx}: {CLASS_NAMES[cls_idx]}",
                fontsize=10, fontweight="bold",
            )
            ax.axis("off")

    plt.suptitle("Sample Fundus Images by DR Severity", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_path = FIGURES_DIR / "sample_image_grid.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Sample image grid saved → {save_path}")
    return str(save_path)


def analyze_image_sizes(df: pd.DataFrame, max_images: int = 500) -> str:
    """Analyze image resolutions and aspect ratios."""
    widths, heights = [], []
    sample = df.sample(n=min(max_images, len(df)), random_state=RANDOM_SEED)

    for _, row in tqdm(sample.iterrows(), total=len(sample), desc="Scanning image sizes"):
        img_path = _find_image(row["id_code"])
        if img_path and img_path.exists():
            with Image.open(img_path) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)

    if not widths:
        print("[WARN] No images found for size analysis.")
        return ""

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Width distribution
    axes[0].hist(widths, bins=30, color="#3498db", edgecolor="white", alpha=0.85)
    axes[0].set_title("Image Width Distribution", fontweight="bold")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Count")

    # Height distribution
    axes[1].hist(heights, bins=30, color="#e74c3c", edgecolor="white", alpha=0.85)
    axes[1].set_title("Image Height Distribution", fontweight="bold")
    axes[1].set_xlabel("Height (px)")

    # Aspect ratio scatter
    aspects = [w / h for w, h in zip(widths, heights)]
    axes[2].scatter(widths, heights, alpha=0.4, s=15, c="#2ecc71")
    axes[2].set_title("Width vs Height", fontweight="bold")
    axes[2].set_xlabel("Width (px)")
    axes[2].set_ylabel("Height (px)")

    plt.suptitle("Image Size & Quality Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = FIGURES_DIR / "image_size_analysis.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Print summary stats
    print(f"\n[INFO] Image Size Summary (n={len(widths)} images):")
    print(f"  Width  — min: {min(widths)}, max: {max(widths)}, mean: {np.mean(widths):.0f}")
    print(f"  Height — min: {min(heights)}, max: {max(heights)}, mean: {np.mean(heights):.0f}")
    print(f"  Aspect — min: {min(aspects):.2f}, max: {max(aspects):.2f}, mean: {np.mean(aspects):.2f}")
    print(f"[INFO] Image size analysis saved → {save_path}")
    return str(save_path)


def _find_image(id_code: str) -> Path:
    """Find image file by id_code, trying multiple extensions."""
    for ext in [".png", ".jpg", ".jpeg"]:
        path = TRAIN_IMAGES_DIR / f"{id_code}{ext}"
        if path.exists():
            return path
    return None


def main():
    """Run full EDA pipeline."""
    set_seed()
    print("=" * 60)
    print("  EXPLORATORY DATA ANALYSIS — APTOS 2019")
    print("=" * 60)

    # ── Load data ──
    if not TRAIN_CSV.exists():
        print(f"[ERROR] train.csv not found at {TRAIN_CSV}")
        print("Please download the APTOS 2019 dataset and place it in data/aptos2019-blindness-detection/")
        sys.exit(1)

    df = pd.read_csv(TRAIN_CSV)
    print(f"\n[INFO] Loaded {len(df)} records from {TRAIN_CSV}")
    print(f"[INFO] Columns: {list(df.columns)}")
    print(f"\n[INFO] Class Counts:")
    for cls_idx in range(NUM_CLASSES):
        count = len(df[df["diagnosis"] == cls_idx])
        print(f"  {cls_idx} ({CLASS_NAMES[cls_idx]}): {count} images ({count/len(df)*100:.1f}%)")

    # ── Check images directory ──
    if not TRAIN_IMAGES_DIR.exists():
        print(f"\n[ERROR] Images directory not found at {TRAIN_IMAGES_DIR}")
        sys.exit(1)

    image_files = list(TRAIN_IMAGES_DIR.glob("*"))
    print(f"[INFO] Found {len(image_files)} files in {TRAIN_IMAGES_DIR}")

    # ── Generate plots ──
    print("\n── Generating class distribution plot...")
    plot_class_distribution(df)

    print("\n── Generating sample image grid...")
    plot_sample_grid(df)

    print("\n── Analyzing image sizes...")
    analyze_image_sizes(df)

    print("\n" + "=" * 60)
    print("  EDA COMPLETE — Check outputs/figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()
