"""
evaluate.py — Model Evaluation & Visualization
=================================================
End-to-end evaluation pipeline for the DR detection project.
Provides functions to gather predictions, compute classification metrics
(accuracy, Cohen's kappa, per-class AUC), generate confusion-matrix and
ROC-curve figures, and produce a Markdown comparison table across models.
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script/notebook usage
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

from src.config import CLASS_LABELS, NUM_CLASSES, FIGURES_DIR, DEVICE
from src.utils import measure_inference_time, get_model_size_mb


# ──────────────────────────────────────────────
# 1. Prediction Gathering
# ──────────────────────────────────────────────

def get_predictions(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device = DEVICE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run the model on an entire dataloader and collect results.

    Parameters
    ----------
    model : torch.nn.Module
        Trained classification model.
    dataloader : DataLoader
        Typically the test-set loader.
    device : torch.device
        Device to run inference on.

    Returns
    -------
    all_labels_np : np.ndarray  — Ground-truth labels, shape (N,).
    all_preds_np  : np.ndarray  — Predicted class indices, shape (N,).
    all_probs_np  : np.ndarray  — Softmax probabilities, shape (N, NUM_CLASSES).
    """
    model.eval()
    model.to(device)

    all_labels: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)

            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())

    all_labels_t = torch.cat(all_labels)
    all_probs_t = torch.cat(all_probs)
    all_preds_t = torch.argmax(all_probs_t, dim=1)

    all_labels_np = all_labels_t.numpy()
    all_preds_np = all_preds_t.numpy()
    all_probs_np = all_probs_t.numpy()

    return all_labels_np, all_preds_np, all_probs_np


# ──────────────────────────────────────────────
# 2. Metric Computation
# ──────────────────────────────────────────────

def compute_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> dict:
    """
    Compute a comprehensive set of classification metrics.

    Parameters
    ----------
    labels : np.ndarray  — Ground-truth labels, shape (N,).
    preds  : np.ndarray  — Predicted class indices, shape (N,).
    probs  : np.ndarray  — Softmax probabilities, shape (N, NUM_CLASSES).

    Returns
    -------
    dict with keys:
        accuracy              – float
        classification_report – str (formatted with CLASS_LABELS)
        kappa                 – float (quadratic weighted Cohen's kappa)
        confusion_matrix      – np.ndarray, shape (NUM_CLASSES, NUM_CLASSES)
        per_class_auc         – dict  {class_label: AUC score}
    """
    acc = accuracy_score(labels, preds)

    report = classification_report(
        labels, preds, target_names=CLASS_LABELS, digits=4, zero_division=0
    )

    kappa = cohen_kappa_score(labels, preds, weights="quadratic")

    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))

    # Per-class AUC (one-vs-rest)
    labels_bin = label_binarize(labels, classes=list(range(NUM_CLASSES)))
    per_class_auc: dict[str, float] = {}
    for i, class_name in enumerate(CLASS_LABELS):
        if labels_bin[:, i].sum() == 0:
            # No positive samples for this class → undefined AUC
            per_class_auc[class_name] = float("nan")
        else:
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
            per_class_auc[class_name] = round(auc(fpr, tpr), 4)

    return {
        "accuracy": round(acc, 4),
        "classification_report": report,
        "kappa": round(kappa, 4),
        "confusion_matrix": cm,
        "per_class_auc": per_class_auc,
    }


# ──────────────────────────────────────────────
# 3. Confusion Matrix Plot
# ──────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, model_name: str) -> str:
    """
    Save a seaborn heatmap of the confusion matrix.

    Parameters
    ----------
    cm : np.ndarray         — Confusion matrix, shape (NUM_CLASSES, NUM_CLASSES).
    model_name : str        — Used in the title and filename.

    Returns
    -------
    str — Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{model_name} — Confusion Matrix")
    plt.tight_layout()

    save_path = FIGURES_DIR / f"confusion_matrix_{model_name}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confusion matrix saved → {save_path}")
    return str(save_path)


# ──────────────────────────────────────────────
# 4. ROC Curve Plot
# ──────────────────────────────────────────────

def plot_roc_curves(
    labels: np.ndarray, probs: np.ndarray, model_name: str
) -> str:
    """
    Plot one-vs-rest ROC curves for each class and save the figure.

    Parameters
    ----------
    labels : np.ndarray   — Ground-truth labels, shape (N,).
    probs  : np.ndarray   — Softmax probabilities, shape (N, NUM_CLASSES).
    model_name : str      — Used in the title and filename.

    Returns
    -------
    str — Path to the saved figure.
    """
    labels_bin = label_binarize(labels, classes=list(range(NUM_CLASSES)))

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))

    for i, (class_name, color) in enumerate(zip(CLASS_LABELS, colors)):
        if labels_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{class_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_name} — One-vs-Rest ROC Curves")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = FIGURES_DIR / f"roc_curves_{model_name}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] ROC curves saved → {save_path}")
    return str(save_path)


# ──────────────────────────────────────────────
# 5. Full Evaluation Pipeline
# ──────────────────────────────────────────────

def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    model_name: str,
    device: torch.device = DEVICE,
) -> dict:
    """
    Run the complete evaluation pipeline for a single model:
      1. Gather predictions
      2. Compute classification metrics
      3. Generate confusion matrix and ROC curve figures
      4. Measure inference time and model size

    Parameters
    ----------
    model : torch.nn.Module
        Trained model.
    dataloader : DataLoader
        Test-set dataloader.
    model_name : str
        Human-readable name (used in titles, filenames).
    device : torch.device
        Device for inference.

    Returns
    -------
    dict — Comprehensive metrics including:
        model_name, accuracy, kappa, per_class_auc, classification_report,
        confusion_matrix, confusion_matrix_path, roc_curves_path,
        inference_time_ms, model_size_mb.
    """
    print(f"\n{'='*60}")
    print(f"  Evaluating: {model_name}")
    print(f"{'='*60}")

    # 1. Predictions
    labels, preds, probs = get_predictions(model, dataloader, device)

    # 2. Metrics
    metrics = compute_metrics(labels, preds, probs)

    # 3. Plots
    cm_path = plot_confusion_matrix(metrics["confusion_matrix"], model_name)
    roc_path = plot_roc_curves(labels, probs, model_name)

    # 4. Efficiency metrics (from utils)
    inference_ms = measure_inference_time(model)
    size_mb = get_model_size_mb(model)

    # Print summary
    print(f"\n  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Kappa    : {metrics['kappa']:.4f}")
    print(f"  Inf. Time: {inference_ms:.2f} ms")
    print(f"  Size     : {size_mb:.2f} MB")
    print(f"\n{metrics['classification_report']}")

    # Build comprehensive result dict
    results = {
        "model_name": model_name,
        "accuracy": metrics["accuracy"],
        "kappa": metrics["kappa"],
        "per_class_auc": metrics["per_class_auc"],
        "classification_report": metrics["classification_report"],
        "confusion_matrix": metrics["confusion_matrix"],
        "confusion_matrix_path": cm_path,
        "roc_curves_path": roc_path,
        "inference_time_ms": inference_ms,
        "model_size_mb": size_mb,
    }
    return results


# ──────────────────────────────────────────────
# 6. Model Comparison Table
# ──────────────────────────────────────────────

def print_comparison_table(results_dict: dict[str, dict]) -> str:
    """
    Build a Markdown table comparing all evaluated models.

    Parameters
    ----------
    results_dict : dict[str, dict]
        Mapping of model_name → results dict (as returned by evaluate_model).

    Returns
    -------
    str — The Markdown table string (also printed to stdout).
    """
    header = "| Model | Accuracy | Kappa | Inf. Time (ms) | Size (MB) |"
    separator = "|:------|:--------:|:-----:|:--------------:|:---------:|"
    rows = [header, separator]

    for name, res in results_dict.items():
        row = (
            f"| {name} "
            f"| {res['accuracy']:.4f} "
            f"| {res['kappa']:.4f} "
            f"| {res['inference_time_ms']:.2f} "
            f"| {res['model_size_mb']:.2f} |"
        )
        rows.append(row)

    table = "\n".join(rows)
    print(f"\n📊 Model Comparison\n{table}\n")
    return table
