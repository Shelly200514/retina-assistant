"""APTOS 2019 diabetic retinopathy dataset with fundus-aware preprocessing.

Key features:
-   Automatic black‑border removal (circular fundus crop)
-   Train / val transform pipelines matched to config
-   Graceful error messages for missing files
"""

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ── fundus crop ─────────────────────────────────────────────────────────────


def _fundus_bbox(image: Image.Image, threshold: int = 10) -> tuple[int, int, int, int]:
    """Return ``(x1, y1, x2, y2)`` of the non‑black fundus region.

    Scans inward from each edge until the mean pixel value exceeds *threshold*.
    Falls back to the full image dimensions when the image is uniformly bright.
    """
    gray = image.convert("L")
    arr = np.array(gray, dtype=np.uint8)

    h, w = arr.shape

    # top
    y1 = 0
    while y1 < h and arr[y1, :].mean() < threshold:
        y1 += 1
    # bottom
    y2 = h - 1
    while y2 > y1 and arr[y2, :].mean() < threshold:
        y2 -= 1
    # left
    x1 = 0
    while x1 < w and arr[:, x1].mean() < threshold:
        x1 += 1
    # right
    x2 = w - 1
    while x2 > x1 and arr[:, x2].mean() < threshold:
        x2 -= 1

    # sanity: ensure non‑zero area
    if x2 <= x1 or y2 <= y1:
        return 0, 0, w, h
    return x1, y1, x2, y2


def crop_to_fundus(image: Image.Image, threshold: int = 10) -> Image.Image:
    """Crop to the estimated fundus region and return as RGB."""
    x1, y1, x2, y2 = _fundus_bbox(image, threshold)
    return image.crop((x1, y1, x2, y2)).convert("RGB")


# ── dataset ─────────────────────────────────────────────────────────────────


class AptosDataset(Dataset):
    """Diabetic retinopathy grading dataset for APTOS 2019.

    Reads ``id_code`` + ``diagnosis`` from a CSV and loads PNG/JPG images
    from *image_dir*.
    """

    _EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif")

    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        transform: Callable | None = None,
        samples: pd.DataFrame | None = None,
        crop_black_border: bool = True,
    ) -> None:
        """
        Args:
            csv_path:   Path to the CSV with columns ``id_code,diagnosis``.
            image_dir:  Directory containing fundus images.
            transform:  torchvision transform pipeline (or None).
            samples:    Pre‑filtered DataFrame (used after train/val split).
            crop_black_border:  Whether to auto‑crop black borders.
        """
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.crop_black_border = crop_black_border

        # ── load labels ──
        if samples is not None:
            self.samples = samples.reset_index(drop=True).copy()
        else:
            csv = Path(csv_path)
            if not csv.exists():
                raise FileNotFoundError(f"CSV file not found: {csv}")
            self.samples = pd.read_csv(csv)

        self._validate()

    # ── validation ──────────────────────────────────────────────────────

    def _validate(self) -> None:
        missing = {"id_code", "diagnosis"}.difference(self.samples.columns)
        if missing:
            raise ValueError(
                f"CSV missing required columns: {sorted(missing)}. "
                f"Found: {sorted(self.samples.columns)}"
            )
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

    # ── helpers ─────────────────────────────────────────────────────────

    def _resolve_image_path(self, image_id: str) -> Path:
        for ext in self._EXTENSIONS:
            path = self.image_dir / f"{image_id}{ext}"
            if path.exists():
                return path
        raise FileNotFoundError(
            f"Image not found for id_code='{image_id}' in {self.image_dir}. "
            f"Tried extensions: {self._EXTENSIONS}"
        )

    # ── core ────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.samples.iloc[index]
        image_id = str(row["id_code"])
        label = int(row["diagnosis"])

        image_path = self._resolve_image_path(image_id)
        image = Image.open(image_path)

        if self.crop_black_border:
            image = crop_to_fundus(image)
        else:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ── transform builders ──────────────────────────────────────────────────────


def build_train_transform(
    image_size: int,
    mean: tuple[float, ...] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] = (0.229, 0.224, 0.225),
) -> Callable:
    """Training augmentations for fundus images.

    Includes geometric augmentation, colour jitter, and normalisation.
    """
    from torchvision import transforms as T

    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.1),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def build_val_transform(
    image_size: int,
    mean: tuple[float, ...] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] = (0.229, 0.224, 0.225),
) -> Callable:
    """Deterministic validation transform — no augmentation, only resize + normalise."""
    from torchvision import transforms as T

    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )
