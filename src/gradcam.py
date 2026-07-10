"""
gradcam.py — Grad-CAM Visualization
=====================================
Implements Gradient-weighted Class Activation Mapping (Grad-CAM) for the
DR detection project. Provides a reusable GradCAM class, a heatmap overlay
helper, and a grid-generation utility that saves annotated samples to disk.

References:
    Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
    via Gradient-based Localization", ICCV 2017.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script / notebook usage
import matplotlib.pyplot as plt

from src.config import DEVICE, FIGURES_DIR, CLASS_LABELS
from src.utils import denormalize


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM Core
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM: computes a class-discriminative saliency heatmap by weighting
    the activation maps of a chosen convolutional layer with the
    global-average-pooled gradients flowing into that layer.

    Parameters
    ----------
    model : torch.nn.Module
        The classification model (must be in eval mode for meaningful maps).
    target_layer : torch.nn.Module
        The convolutional layer whose activations / gradients are captured
        (e.g. ``model.layer4[-1]`` for a ResNet).
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer

        # Storage for captured tensors
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        # Register hooks on the target layer
        self._forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self._backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    # -- Hook callbacks ----------------------------------------------------

    def _forward_hook(self, module, input, output):
        """Capture activations produced by the target layer during forward pass."""
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        """Capture gradients flowing back through the target layer."""
        self.gradients = grad_output[0].detach()

    # -- Public API --------------------------------------------------------

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap for a single input image.

        Parameters
        ----------
        input_tensor : torch.Tensor
            A *batched* image tensor of shape ``(1, C, H, W)`` on the
            appropriate device.
        target_class : int or None
            Class index to explain. If ``None`` the predicted (argmax) class
            is used.

        Returns
        -------
        heatmap : np.ndarray
            A 2-D float32 array of shape ``(H_act, W_act)`` with values in
            ``[0, 1]`` representing spatial importance.
        """
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)  # (1, num_classes)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Zero existing gradients, then backward from the target logit
        self.model.zero_grad()
        target_score = output[0, target_class]
        target_score.backward()

        # Compute per-channel importance weights via global average pooling
        # gradients shape: (1, C, H, W) → weights shape: (C,)
        weights = self.gradients.mean(dim=(2, 3)).squeeze(0)  # (C,)

        # Weighted combination of activation maps
        # activations shape: (1, C, H, W) → cam shape: (H, W)
        activations = self.activations.squeeze(0)  # (C, H, W)
        cam = (weights[:, None, None] * activations).sum(dim=0)  # (H, W)

        # ReLU — we only care about features that positively influence the class
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() != 0:
            cam = cam / cam.max()

        return cam.cpu().numpy().astype(np.float32)

    def remove_hooks(self) -> None:
        """Remove the forward and backward hooks from the target layer."""
        self._forward_handle.remove()
        self._backward_handle.remove()


# ─────────────────────────────────────────────────────────────────────────────
# Heatmap Overlay
# ─────────────────────────────────────────────────────────────────────────────

def overlay_heatmap(
    image_np: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Blend a Grad-CAM heatmap onto an RGB image.

    Parameters
    ----------
    image_np : np.ndarray
        Original image in HWC uint8 RGB format.
    heatmap : np.ndarray
        2-D float array in [0, 1] (any spatial size).
    alpha : float
        Blending weight for the heatmap (0 = image only, 1 = heatmap only).

    Returns
    -------
    blended : np.ndarray
        The overlaid image in HWC uint8 RGB format.
    """
    h, w = image_np.shape[:2]

    # Resize heatmap to match the image dimensions
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Convert to uint8 and apply JET colormap (returns BGR)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Convert heatmap from BGR → RGB to match the source image
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend
    blended = np.float32(heatmap_color) * alpha + np.float32(image_np) * (1 - alpha)
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    return blended


# ─────────────────────────────────────────────────────────────────────────────
# Grid Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_gradcam_grid(
    model: torch.nn.Module,
    model_name: str,
    target_layer: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    num_samples: int = 10,
) -> str:
    """
    Create and save a 2×5 grid of Grad-CAM overlays showing a mix of
    correctly and incorrectly classified samples.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model (moved to DEVICE internally).
    model_name : str
        Human-readable model identifier used in the saved filename.
    target_layer : torch.nn.Module
        Conv layer to hook for Grad-CAM.
    dataloader : DataLoader
        Typically the test dataloader.
    num_samples : int
        Total number of samples to display (default 10 for a 2×5 grid).

    Returns
    -------
    save_path : str
        Absolute path to the saved grid image.
    """
    model.to(DEVICE)
    model.eval()

    gradcam = GradCAM(model, target_layer)

    # ── Collect correct and incorrect samples ────────────────────────────
    correct_samples: list[tuple[torch.Tensor, int, int]] = []   # (image, true, pred)
    incorrect_samples: list[tuple[torch.Tensor, int, int]] = []

    half = num_samples // 2  # aim for equal split

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            for img, true_label, pred_label in zip(images, labels, preds):
                t = true_label.item()
                p = pred_label.item()
                if t == p and len(correct_samples) < half:
                    correct_samples.append((img.cpu(), t, p))
                elif t != p and len(incorrect_samples) < half:
                    incorrect_samples.append((img.cpu(), t, p))

                if len(correct_samples) >= half and len(incorrect_samples) >= half:
                    break
            if len(correct_samples) >= half and len(incorrect_samples) >= half:
                break

    # Combine and pad if we didn't find enough of either kind
    samples = correct_samples + incorrect_samples
    # If we have fewer than num_samples, just show what we have
    samples = samples[:num_samples]

    if len(samples) == 0:
        gradcam.remove_hooks()
        print("[WARNING] No samples found — skipping Grad-CAM grid.")
        return ""

    # ── Generate grid ────────────────────────────────────────────────────
    n_cols = 5
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 8))
    axes = axes.flatten()

    for idx, ax in enumerate(axes):
        if idx < len(samples):
            img_tensor, true_label, pred_label = samples[idx]

            # Grad-CAM needs gradients → re-enable
            input_tensor = img_tensor.unsqueeze(0).to(DEVICE).requires_grad_(False)
            # Ensure model params track gradients for backward
            heatmap = gradcam.generate(input_tensor.clone().detach().requires_grad_(True), target_class=pred_label)

            # Denormalize original image for display
            img_np = denormalize(img_tensor)

            # Overlay
            overlay = overlay_heatmap(img_np, heatmap)
            ax.imshow(overlay)

            # Colour-coded title
            is_correct = true_label == pred_label
            title_color = "green" if is_correct else "red"
            true_name = CLASS_LABELS[true_label]
            pred_name = CLASS_LABELS[pred_label]
            ax.set_title(
                f"True: {true_name} / Pred: {pred_name}",
                fontsize=10,
                fontweight="bold",
                color=title_color,
            )
        ax.axis("off")

    plt.suptitle(
        f"Grad-CAM Explanations — {model_name}",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    save_path = FIGURES_DIR / f"gradcam_grid_{model_name}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    gradcam.remove_hooks()
    print(f"[INFO] Grad-CAM grid saved → {save_path}")
    return str(save_path)
