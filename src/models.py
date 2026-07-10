"""
models.py — Model Definitions
===============================
Provides factory functions for the two classification architectures used in the
DR detection project (ResNet-34 and EfficientNet-B0), along with utilities to
freeze / unfreeze backbones and retrieve the last convolutional layer for
Grad-CAM visualisation.
"""

import torch.nn as nn
import torchvision.models as tv_models
from torchvision.models import ResNet34_Weights
import timm

from src.config import NUM_CLASSES, RESNET_NAME, EFFICIENTNET_NAME


# ──────────────────────────────────────────────
# Model Builders
# ──────────────────────────────────────────────

def build_resnet34(num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """Build a ResNet-34 with a custom classification head.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default from config: 5).
    pretrained : bool
        If *True*, loads ImageNet-1 K V1 pre-trained weights.

    Returns
    -------
    torchvision.models.ResNet
        The modified ResNet-34 model.
    """
    weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.resnet34(weights=weights)

    # Replace the final fully-connected layer
    model.fc = nn.Linear(512, num_classes)

    return model


def build_efficientnet_b0(num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """Build an EfficientNet-B0 via the *timm* library.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default from config: 5).
    pretrained : bool
        If *True*, loads pre-trained weights from *timm*.

    Returns
    -------
    timm.models.efficientnet.EfficientNet
        The EfficientNet-B0 model.
    """
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model


# ──────────────────────────────────────────────
# Freeze / Unfreeze Utilities
# ──────────────────────────────────────────────

def freeze_backbone(model, model_name: str):
    """Freeze all parameters except the classifier head.

    Parameters
    ----------
    model : nn.Module
        A model returned by one of the ``build_*`` functions.
    model_name : str
        One of ``RESNET_NAME`` (``'resnet34'``) or
        ``EFFICIENTNET_NAME`` (``'efficientnet_b0'``).
    """
    # Start by freezing everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the classifier head only
    if model_name == RESNET_NAME:
        for param in model.fc.parameters():
            param.requires_grad = True
    elif model_name == EFFICIENTNET_NAME:
        # timm EfficientNet exposes a `classifier` attribute for the head
        if hasattr(model, "classifier"):
            for param in model.classifier.parameters():
                param.requires_grad = True
        # Some timm versions use `get_classifier()`
        elif hasattr(model, "get_classifier"):
            for param in model.get_classifier().parameters():
                param.requires_grad = True
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    # Report counts
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{model_name}] Frozen params : {frozen:,}")
    print(f"[{model_name}] Trainable params: {trainable:,}")


def unfreeze_backbone(model):
    """Unfreeze every parameter in the model for full fine-tuning.

    Parameters
    ----------
    model : nn.Module
        Any PyTorch model.
    """
    for param in model.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters())
    print(f"All {trainable:,} parameters are now trainable.")


# ──────────────────────────────────────────────
# Grad-CAM Helper
# ──────────────────────────────────────────────

def get_last_conv_layer(model, model_name: str):
    """Return the last convolutional layer for Grad-CAM hooks.

    Parameters
    ----------
    model : nn.Module
        A model returned by one of the ``build_*`` functions.
    model_name : str
        One of ``RESNET_NAME`` or ``EFFICIENTNET_NAME``.

    Returns
    -------
    nn.Module
        The target convolutional layer.
    """
    if model_name == RESNET_NAME:
        return model.layer4[-1].conv2

    if model_name == EFFICIENTNET_NAME:
        # timm EfficientNet typically exposes `conv_head`
        if hasattr(model, "conv_head"):
            return model.conv_head
        # Fallback: last block inside `features`
        return model.features[-1]

    raise ValueError(f"Unknown model_name: {model_name}")
