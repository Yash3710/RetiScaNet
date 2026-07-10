"""
train.py — Training Loop
=========================
Implements the complete two-phase training pipeline for DR classification:

  Phase 1 – Frozen backbone: only the classifier head is trained with a
            higher learning rate for rapid convergence.
  Phase 2 – Full fine-tuning: all layers are unfrozen and trained with a
            lower learning rate, cosine-annealed schedule, and early stopping.

Functions
---------
train_one_epoch : Run one training epoch; returns (avg_loss, accuracy).
validate        : Run one validation pass; returns (avg_loss, accuracy).
train_model     : Orchestrate the full two-phase training loop.
"""

import copy
import time
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.config import (
    DEVICE,
    FROZEN_EPOCHS,
    FROZEN_LR,
    FINETUNE_EPOCHS,
    FINETUNE_LR,
    WEIGHT_DECAY,
    PATIENCE,
    CHECKPOINTS_DIR,
    LOGS_DIR,
)
from src.utils import plot_training_curves


# ──────────────────────────────────────────────────────────
# Single-epoch helpers
# ──────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """
    Run a single training epoch.

    Parameters
    ----------
    model : nn.Module
        The model to train.
    dataloader : DataLoader
        Training data loader.
    criterion : nn.Module
        Loss function.
    optimizer : Optimizer
        Optimizer instance.
    device : torch.device
        Target device (CPU / CUDA).

    Returns
    -------
    avg_loss : float
        Mean loss over all batches.
    accuracy : float
        Classification accuracy in percent.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(dataloader, desc="  Train", leave=False)
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(loss=loss.item(), acc=100.0 * correct / total)

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def validate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Run a single validation pass (no gradient computation).

    Parameters
    ----------
    model : nn.Module
        The model to evaluate.
    dataloader : DataLoader
        Validation data loader.
    criterion : nn.Module
        Loss function.
    device : torch.device
        Target device.

    Returns
    -------
    avg_loss : float
        Mean validation loss.
    accuracy : float
        Classification accuracy in percent.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


# ──────────────────────────────────────────────────────────
# Main training orchestrator
# ──────────────────────────────────────────────────────────

def train_model(
    model: nn.Module,
    dataloaders: dict,
    model_name: str,
    class_weights: torch.Tensor | None = None,
) -> dict:
    """
    Two-phase training pipeline with logging and checkpointing.

    Parameters
    ----------
    model : nn.Module
        Model to train (should already be on ``DEVICE``).
    dataloaders : dict
        Must contain ``"train"`` and ``"val"`` DataLoader entries.
    model_name : str
        Human-readable name used for file naming (e.g. ``"resnet34"``).
    class_weights : Tensor, optional
        Per-class weights for the cross-entropy loss (handles class imbalance).

    Returns
    -------
    dict
        Training summary containing lists of per-epoch losses / accuracies,
        the best validation loss, and the path to the saved checkpoint.
    """
    from src.models import freeze_backbone, unfreeze_backbone

    # ── Loss function ─────────────────────────────────
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    else:
        criterion = nn.CrossEntropyLoss()

    # Accumulators across both phases
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())

    total_start = time.time()

    # ─────────────────────────────────────────────────
    # Phase 1: Frozen backbone
    # ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f" Phase 1 — Frozen Backbone ({FROZEN_EPOCHS} epochs, lr={FROZEN_LR})")
    print(f"{'='*60}")

    freeze_backbone(model, model_name)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=FROZEN_LR, weight_decay=WEIGHT_DECAY)

    for epoch in range(1, FROZEN_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{FROZEN_EPOCHS}")
        t_loss, t_acc = train_one_epoch(
            model, dataloaders["train"], criterion, optimizer, DEVICE
        )
        v_loss, v_acc = validate(model, dataloaders["val"], criterion, DEVICE)

        train_losses.append(t_loss)
        val_losses.append(v_loss)
        train_accs.append(t_acc)
        val_accs.append(v_acc)

        print(
            f"  Train Loss: {t_loss:.4f}  Acc: {t_acc:.2f}%  |  "
            f"Val Loss: {v_loss:.4f}  Acc: {v_acc:.2f}%"
        )

        # Track best model even in Phase 1
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_model_wts = copy.deepcopy(model.state_dict())

    # ─────────────────────────────────────────────────
    # Phase 2: Full fine-tuning
    # ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f" Phase 2 — Full Fine-Tuning ({FINETUNE_EPOCHS} epochs, lr={FINETUNE_LR})")
    print(f"{'='*60}")

    unfreeze_backbone(model)
    optimizer = AdamW(model.parameters(), lr=FINETUNE_LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=FINETUNE_EPOCHS)

    patience_counter = 0

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{FINETUNE_EPOCHS}")
        t_loss, t_acc = train_one_epoch(
            model, dataloaders["train"], criterion, optimizer, DEVICE
        )
        v_loss, v_acc = validate(model, dataloaders["val"], criterion, DEVICE)
        scheduler.step()

        train_losses.append(t_loss)
        val_losses.append(v_loss)
        train_accs.append(t_acc)
        val_accs.append(v_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"  Train Loss: {t_loss:.4f}  Acc: {t_acc:.2f}%  |  "
            f"Val Loss: {v_loss:.4f}  Acc: {v_acc:.2f}%  |  "
            f"LR: {current_lr:.6f}"
        )

        # Checkpoint best model
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
            print("  ✓ Best model updated")
        else:
            patience_counter += 1
            print(f"  ✗ No improvement ({patience_counter}/{PATIENCE})")

        # Early stopping
        if patience_counter >= PATIENCE:
            print(f"\n[INFO] Early stopping triggered after {epoch} fine-tune epochs.")
            break

    total_time = time.time() - total_start
    print(f"\n[INFO] Total training time: {total_time / 60:.1f} min")

    # ── Save best checkpoint ──────────────────────────
    checkpoint_path = CHECKPOINTS_DIR / f"best_{model_name}.pt"
    torch.save(best_model_wts, checkpoint_path)
    print(f"[INFO] Best checkpoint saved → {checkpoint_path}")

    # Load best weights back into the model
    model.load_state_dict(best_model_wts)

    # ── Plot training curves ──────────────────────────
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, model_name)

    # ── Save CSV log ──────────────────────────────────
    log_df = pd.DataFrame(
        {
            "epoch": list(range(1, len(train_losses) + 1)),
            "train_loss": train_losses,
            "val_loss": val_losses,
            "train_acc": train_accs,
            "val_acc": val_accs,
        }
    )
    csv_path = LOGS_DIR / f"training_log_{model_name}.csv"
    log_df.to_csv(csv_path, index=False)
    print(f"[INFO] Training log saved → {csv_path}")

    # ── Return summary ────────────────────────────────
    return {
        "model_name": model_name,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_val_loss": best_val_loss,
        "total_epochs": len(train_losses),
        "training_time_min": round(total_time / 60, 2),
        "checkpoint_path": str(checkpoint_path),
    }
