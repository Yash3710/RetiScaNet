"""
dataset.py — Data Loading, Splitting & Augmentation
=====================================================
Handles everything between raw APTOS 2019 files on disk and
ready-to-train PyTorch DataLoaders:

* **RetinopathyDataset** – A custom ``torch.utils.data.Dataset`` that
  loads fundus images (PNG / JPG / JPEG) and pairs them with integer
  diagnosis labels (0-4).
* **get_train_transforms / get_val_transforms** – Compose pipelines
  with fundus-appropriate augmentations (no vertical flip, modest
  colour jitter, ImageNet normalisation).
* **create_splits** – Reads ``train.csv`` and produces stratified
  70 / 15 / 15 DataFrames.
* **compute_class_weights** – Returns balanced class weights as a
  ``torch.FloatTensor`` for use in loss functions.
* **create_dataloaders** – One-call factory that wires everything
  together and returns ``{'train': …, 'val': …, 'test': …}``.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    AUG_BRIGHTNESS,
    AUG_CONTRAST,
    AUG_HUE,
    AUG_HFLIP_PROB,
    AUG_ROTATION_DEGREES,
    AUG_SATURATION,
    BATCH_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    NUM_WORKERS,
    RANDOM_SEED,
    TRAIN_CSV,
    TRAIN_IMAGES_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
)


# ──────────────────────────────────────────────
# Custom Dataset
# ──────────────────────────────────────────────
class RetinopathyDataset(Dataset):
    """PyTorch Dataset for the APTOS 2019 Diabetic Retinopathy images.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Must contain columns ``'id_code'`` (image filename *without*
        extension) and ``'diagnosis'`` (integer label 0–4).
    image_dir : str | os.PathLike
        Directory that holds the fundus images.
    transform : torchvision.transforms.Compose, optional
        Transform pipeline applied to each PIL image before it is
        returned as a tensor.
    """

    _EXTENSIONS = (".png", ".jpg", ".jpeg")

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str | os.PathLike,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = str(image_dir)
        self.transform = transform

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.dataframe)

    # ------------------------------------------------------------------
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """Load image and label for the given index.

        The method tries ``.png``, ``.jpg``, then ``.jpeg`` extensions
        so it works regardless of how the images were downloaded.

        Returns
        -------
        image : torch.Tensor
            Transformed image tensor (C, H, W).
        label : int
            Integer diagnosis label (0-4).
        """
        row = self.dataframe.iloc[index]
        id_code: str = row["id_code"]
        label: int = int(row["diagnosis"])

        # Try each extension until we find the file
        image = None
        for ext in self._EXTENSIONS:
            path = os.path.join(self.image_dir, f"{id_code}{ext}")
            if os.path.isfile(path):
                image = Image.open(path).convert("RGB")
                break

        if image is None:
            raise FileNotFoundError(
                f"Image for id_code='{id_code}' not found in "
                f"'{self.image_dir}' with extensions {self._EXTENSIONS}."
            )

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ──────────────────────────────────────────────
# Transform Pipelines
# ──────────────────────────────────────────────
def get_train_transforms() -> transforms.Compose:
    """Return the training augmentation pipeline.

    Strategy:
        1. Resize to ``IMG_SIZE + 32`` then random-crop to ``IMG_SIZE``
           for slight scale jitter.
        2. Random rotation (±``AUG_ROTATION_DEGREES``).
        3. Horizontal flip only (no vertical flip — fundus images have
           a natural top/bottom orientation).
        4. Colour jitter tuned for retinal images.
        5. Convert to tensor and normalise with ImageNet statistics.
    """
    return transforms.Compose(
        [
            transforms.Resize(IMG_SIZE + 32),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomRotation(AUG_ROTATION_DEGREES),
            transforms.RandomHorizontalFlip(p=AUG_HFLIP_PROB),
            transforms.ColorJitter(
                brightness=AUG_BRIGHTNESS,
                contrast=AUG_CONTRAST,
                saturation=AUG_SATURATION,
                hue=AUG_HUE,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_val_transforms() -> transforms.Compose:
    """Return the validation / test transform pipeline.

    Deterministic resize → centre-crop → normalise (no augmentation).
    """
    return transforms.Compose(
        [
            transforms.Resize(IMG_SIZE),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


# ──────────────────────────────────────────────
# Data Splitting
# ──────────────────────────────────────────────
def create_splits(
    csv_path: str | os.PathLike = TRAIN_CSV,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read ``train.csv`` and return stratified 70 / 15 / 15 splits.

    Two calls to :func:`sklearn.model_selection.train_test_split` are
    used to produce three non-overlapping DataFrames while preserving
    the class distribution in each split.

    Parameters
    ----------
    csv_path : path-like, optional
        Path to the CSV file.  Defaults to ``TRAIN_CSV`` from
        ``src.config``.

    Returns
    -------
    train_df, val_df, test_df : pd.DataFrame
        DataFrames with columns ``['id_code', 'diagnosis']``.
    """
    df = pd.read_csv(csv_path)

    # First split: 70 % train, 30 % remainder
    train_df, remaining_df = train_test_split(
        df,
        test_size=1.0 - TRAIN_RATIO,
        stratify=df["diagnosis"],
        random_state=RANDOM_SEED,
    )

    # Second split: divide the 30 % remainder equally → 15 % val, 15 % test
    val_fraction = VAL_RATIO / (1.0 - TRAIN_RATIO)  # 0.15 / 0.30 = 0.50
    val_df, test_df = train_test_split(
        remaining_df,
        test_size=1.0 - val_fraction,
        stratify=remaining_df["diagnosis"],
        random_state=RANDOM_SEED,
    )

    return train_df, val_df, test_df


# ──────────────────────────────────────────────
# Class Weights
# ──────────────────────────────────────────────
def compute_class_weights(train_df: pd.DataFrame) -> torch.FloatTensor:
    """Compute balanced class weights from the training split.

    Uses :func:`sklearn.utils.class_weight.compute_class_weight` with
    ``class_weight='balanced'`` to inversely weight classes by their
    frequency, mitigating the severe APTOS class imbalance.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training DataFrame with a ``'diagnosis'`` column.

    Returns
    -------
    weights : torch.FloatTensor
        Tensor of shape ``(NUM_CLASSES,)`` suitable for passing to
        ``nn.CrossEntropyLoss(weight=...)``.
    """
    labels = train_df["diagnosis"].values
    classes = np.unique(labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels,
    )
    return torch.FloatTensor(weights)


# ──────────────────────────────────────────────
# DataLoader Factory
# ──────────────────────────────────────────────
def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    image_dir: str | os.PathLike = TRAIN_IMAGES_DIR,
) -> Dict[str, DataLoader]:
    """Build DataLoaders for train, validation, and test splits.

    Training uses augmented transforms; validation and test use
    deterministic transforms.

    Parameters
    ----------
    train_df, val_df, test_df : pd.DataFrame
        Split DataFrames produced by :func:`create_splits`.
    image_dir : path-like, optional
        Directory containing the images.  Defaults to
        ``TRAIN_IMAGES_DIR``.

    Returns
    -------
    loaders : dict[str, DataLoader]
        ``{'train': …, 'val': …, 'test': …}``
    """
    train_dataset = RetinopathyDataset(
        dataframe=train_df,
        image_dir=image_dir,
        transform=get_train_transforms(),
    )
    val_dataset = RetinopathyDataset(
        dataframe=val_df,
        image_dir=image_dir,
        transform=get_val_transforms(),
    )
    test_dataset = RetinopathyDataset(
        dataframe=test_df,
        image_dir=image_dir,
        transform=get_val_transforms(),
    )

    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        ),
    }

    return loaders
