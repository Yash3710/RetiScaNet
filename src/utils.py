"""
utils.py — Utility Functions
=============================
Shared helpers for reproducibility, plotting, timing, and model inspection.
"""

import os
import time
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script usage

from src.config import (
    RANDOM_SEED, DEVICE, FIGURES_DIR, CLASS_LABELS, IMAGENET_MEAN, IMAGENET_STD
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seed for full reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic behavior (slight performance cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[INFO] Random seed set to {seed}")


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalization on a CHW tensor and convert to HWC uint8 numpy array.
    Useful for displaying images that were preprocessed for model input.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    tensor = tensor.cpu().clone()
    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0.0, 1.0)
    # CHW → HWC, float → uint8
    img = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return img


def plot_training_curves(
    train_losses: list,
    val_losses: list,
    train_accs: list,
    val_accs: list,
    model_name: str,
) -> str:
    """
    Plot training/validation loss and accuracy curves side by side.
    Returns the path to the saved figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(train_losses) + 1)

    # Loss curves
    ax1.plot(epochs, train_losses, "b-o", markersize=4, label="Train Loss")
    ax1.plot(epochs, val_losses, "r-o", markersize=4, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{model_name} — Loss Curves")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curves
    ax2.plot(epochs, train_accs, "b-o", markersize=4, label="Train Acc")
    ax2.plot(epochs, val_accs, "r-o", markersize=4, label="Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(f"{model_name} — Accuracy Curves")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = FIGURES_DIR / f"training_curves_{model_name}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Training curves saved → {save_path}")
    return str(save_path)


def measure_inference_time(
    model: torch.nn.Module,
    input_size: tuple = (1, 3, 224, 224),
    num_runs: int = 100,
    warmup: int = 10,
) -> float:
    """
    Measure average inference time per image in milliseconds.
    Includes GPU warmup to avoid cold-start bias.
    """
    model.eval()
    model.to(DEVICE)
    dummy_input = torch.randn(*input_size).to(DEVICE)

    # Warmup runs (not timed)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)

    # Synchronize GPU before timing
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    end = time.perf_counter()

    avg_ms = ((end - start) / num_runs) * 1000
    return round(avg_ms, 2)


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Calculate model size in megabytes from parameter count."""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_mb = (param_size + buffer_size) / (1024 ** 2)
    return round(total_mb, 2)


def get_checkpoint_size_mb(checkpoint_path: str) -> float:
    """Get the file size of a saved checkpoint in MB."""
    size_bytes = os.path.getsize(checkpoint_path)
    return round(size_bytes / (1024 ** 2), 2)


def count_parameters(model: torch.nn.Module) -> dict:
    """Count total and trainable parameters in a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "total_millions": round(total / 1e6, 2),
    }
