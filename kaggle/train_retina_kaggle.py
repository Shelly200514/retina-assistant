"""Train RetinaAssistant on Kaggle with the diabetic-retinopathy-resized dataset.

Default Kaggle input:
    /kaggle/input/diabetic-retinopathy-resized

Default Kaggle output:
    /kaggle/working/retinaassistant-models

The script is intentionally self-contained because Kaggle kernels reliably run
the configured code file. It mirrors the local RetinaAssistant training stack:
EfficientNet-B0, stratified split, weighted sampler, focal loss, AMP, QWK, and
final validation artifacts.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image, ImageFile
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.exceptions import UndefinedMetricWarning
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from tqdm.auto import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff")

CLASS_FOLDER_LABELS = {
    "no_dr": 0,
    "no dr": 0,
    "nodr": 0,
    "normal": 0,
    "healthy": 0,
    "0": 0,
    "mild": 1,
    "1": 1,
    "moderate": 2,
    "2": 2,
    "severe": 3,
    "3": 3,
    "proliferative_dr": 4,
    "proliferative dr": 4,
    "proliferative diabetic retinopathy": 4,
    "proliferate_dr": 4,
    "proliferate dr": 4,
    "pdr": 4,
    "4": 4,
}


def normalize_label_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def folder_label(name: str) -> int | None:
    key = normalize_label_name(name)
    if key in CLASS_FOLDER_LABELS:
        return CLASS_FOLDER_LABELS[key]
    return CLASS_FOLDER_LABELS.get(key.replace("_", " "))


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value not in (None, "") else default


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def default_output_dir() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/retinaassistant-models")
    return Path("kaggle-output/retinaassistant-models")


@dataclass
class TrainConfig:
    data_root: Path
    output_dir: Path
    prefer_cropped: bool
    model_name: str
    image_size: int
    batch_size: int
    epochs: int
    rounds: int
    round_seed_stride: int
    max_samples_per_source: int
    learning_rate: float
    weight_decay: float
    val_ratio: float
    random_seed: int
    num_workers: int
    use_pretrained: bool
    use_amp: bool
    use_weighted_sampler: bool
    use_class_weight: bool
    focal_gamma: float
    early_stopping_patience: int
    max_train_batches: int
    max_val_batches: int
    export_onnx: bool


def parse_args() -> TrainConfig:
    default_workers = 0
    parser = argparse.ArgumentParser(description="RetinaAssistant Kaggle trainer")
    parser.add_argument("--data-root", type=Path, default=Path("/kaggle/input/diabetic-retinopathy-resized"))
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument("--prefer-cropped", dest="prefer_cropped", action="store_true", default=True)
    parser.add_argument("--no-prefer-cropped", dest="prefer_cropped", action="store_false")
    parser.add_argument("--model-name", default=os.getenv("RA_MODEL_NAME", "efficientnet_b0"))
    parser.add_argument("--image-size", type=int, default=env_int("RA_IMAGE_SIZE", 224))
    parser.add_argument("--batch-size", type=int, default=env_int("RA_BATCH_SIZE", 32))
    parser.add_argument("--epochs", type=int, default=env_int("RA_EPOCHS", 2))
    parser.add_argument("--rounds", type=int, default=env_int("RA_ROUNDS", 2))
    parser.add_argument("--round-seed-stride", type=int, default=env_int("RA_ROUND_SEED_STRIDE", 1000))
    parser.add_argument("--max-samples-per-source", type=int, default=env_int("RA_MAX_SAMPLES_PER_SOURCE", 2500))
    parser.add_argument("--learning-rate", type=float, default=env_float("RA_LR", 1e-4))
    parser.add_argument("--weight-decay", type=float, default=env_float("RA_WEIGHT_DECAY", 1e-4))
    parser.add_argument("--val-ratio", type=float, default=env_float("RA_VAL_RATIO", 0.2))
    parser.add_argument("--random-seed", type=int, default=env_int("RA_SEED", 42))
    parser.add_argument("--num-workers", type=int, default=env_int("RA_NUM_WORKERS", default_workers))
    parser.add_argument("--no-pretrained", dest="use_pretrained", action="store_false", default=True)
    parser.add_argument("--no-amp", dest="use_amp", action="store_false", default=True)
    parser.add_argument("--no-weighted-sampler", dest="use_weighted_sampler", action="store_false", default=True)
    parser.add_argument("--no-class-weight", dest="use_class_weight", action="store_false", default=True)
    parser.add_argument("--focal-gamma", type=float, default=env_float("RA_FOCAL_GAMMA", 2.0))
    parser.add_argument("--early-stopping-patience", type=int, default=env_int("RA_PATIENCE", 8))
    parser.add_argument("--max-train-batches", type=int, default=env_int("RA_MAX_TRAIN_BATCHES", 0))
    parser.add_argument("--max-val-batches", type=int, default=env_int("RA_MAX_VAL_BATCHES", 0))
    parser.add_argument("--no-onnx", dest="export_onnx", action="store_false", default=env_bool("RA_EXPORT_ONNX", False))
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def candidate_data_roots(data_root: Path) -> list[Path]:
    roots: list[Path] = []

    def add(path: Path) -> None:
        if path not in roots:
            roots.append(path)

    add(data_root)
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for base, dirs, _files in os.walk(kaggle_input):
            base_path = Path(base)
            add(base_path)
            depth = len(base_path.relative_to(kaggle_input).parts)
            if depth >= 4:
                dirs[:] = []
                continue
            dirs[:] = [
                dirname
                for dirname in dirs
                if not dirname.startswith("resized_train")
                and dirname not in {"train_images", "test_images", "__pycache__"}
            ]
    return roots


def summarize_input_tree(root: Path, max_lines: int = 80) -> str:
    if not root.exists():
        return f"{root} does not exist"

    lines: list[str] = []
    for base, dirs, files in os.walk(root):
        base_path = Path(base)
        depth = len(base_path.relative_to(root).parts)
        if depth > 4:
            dirs[:] = []
            continue
        dirs[:] = [
            dirname
            for dirname in dirs
            if not dirname.startswith("resized_train")
            and dirname not in {"train_images", "test_images", "__pycache__"}
        ]
        indent = "  " * depth
        lines.append(f"{indent}{base_path.name}/")
        for filename in sorted(files)[:12]:
            lines.append(f"{indent}  {filename}")
        if len(lines) >= max_lines:
            lines.append("  ...")
            break
    return "\n".join(lines)


def find_dataset_files(data_root: Path, prefer_cropped: bool) -> tuple[Path, Path, bool]:
    """Return (csv_path, image_dir, data_is_already_cropped)."""
    roots = candidate_data_roots(data_root)
    candidates: list[tuple[Path, Path, bool]] = []
    for root in roots:
        if prefer_cropped:
            candidates.append((root / "trainLabels_cropped.csv", root / "resized_train_cropped", True))
            candidates.append((root / "trainLabels.csv", root / "resized_train_cropped", True))
        candidates.extend(
            [
                (root / "trainLabels.csv", root / "resized_train", False),
                (root / "train.csv", root / "train_images", False),
                (root / "trainLabels_cropped.csv", root / "resized_train_cropped", True),
            ]
        )

    for csv_path, image_dir, is_cropped in candidates:
        if csv_path.exists() and image_dir.exists():
            return csv_path, image_dir, is_cropped

    raise FileNotFoundError(
        "Could not locate labels/images under "
        f"{data_root}. Expected Kaggle files like trainLabels.csv + resized_train/.\n"
        f"/kaggle/input tree:\n{summarize_input_tree(Path('/kaggle/input'))}"
    )


def normalize_labels(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if {"id_code", "diagnosis"}.issubset(df.columns):
        out = df[["id_code", "diagnosis"]].copy()
    elif {"image", "level"}.issubset(df.columns):
        out = df[["image", "level"]].rename(columns={"image": "id_code", "level": "diagnosis"})
    elif {"image", "diagnosis"}.issubset(df.columns):
        out = df[["image", "diagnosis"]].rename(columns={"image": "id_code"})
    else:
        raise ValueError(
            f"Unsupported label CSV columns: {list(df.columns)}. "
            "Need id_code/diagnosis or image/level."
        )

    out["id_code"] = out["id_code"].astype(str)
    out["diagnosis"] = out["diagnosis"].astype(int)
    out = out[out["diagnosis"].between(0, 4)].reset_index(drop=True)
    return out


def build_image_index(image_dir: Path) -> dict[str, Path]:
    image_files = [
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    print(f"Indexed {len(image_files)} image files under {image_dir}")

    index: dict[str, Path] = {}
    for path in image_files:
        keys = {
            path.name,
            path.stem,
            path.name.lower(),
            path.stem.lower(),
        }
        for key in keys:
            index.setdefault(key, path)
    return index


def resolve_image_path(image_id: str, image_index: dict[str, Path]) -> Path | None:
    raw = Path(str(image_id))
    keys = [
        str(image_id),
        raw.name,
        raw.stem,
        str(image_id).lower(),
        raw.name.lower(),
        raw.stem.lower(),
    ]
    for key in keys:
        path = image_index.get(key)
        if path is not None:
            return path
    return None


def attach_image_paths(df: pd.DataFrame, image_dir: Path) -> pd.DataFrame:
    image_index = build_image_index(image_dir)
    paths: list[str | None] = []
    for image_id in tqdm(df["id_code"], desc="matching labels"):
        path = resolve_image_path(str(image_id), image_index)
        paths.append(str(path) if path is not None else None)

    out = df.copy()
    out["image_path"] = paths
    before = len(out)
    out = out[out["image_path"].notna()].reset_index(drop=True)
    dropped = before - len(out)
    if dropped:
        missing_mask = [path is None for path in paths]
        print(f"Dropped {dropped} rows with missing image files.")
        print("First missing ids:", df.loc[missing_mask, "id_code"].head(10).tolist())
        print("First indexed images:", [str(p) for p in list(image_index.values())[:10]])
    return out


def csv_source_candidates(root: Path, prefer_cropped: bool) -> list[tuple[Path, Path, bool]]:
    candidates: list[tuple[Path, Path, bool]] = []
    if prefer_cropped:
        candidates.append((root / "trainLabels_cropped.csv", root / "resized_train_cropped", True))
        candidates.append((root / "trainLabels.csv", root / "resized_train_cropped", True))
    candidates.extend(
        [
            (root / "trainLabels.csv", root / "resized_train", False),
            (root / "train.csv", root / "train_images", False),
            (root / "trainLabels_cropped.csv", root / "resized_train_cropped", True),
        ]
    )
    return candidates


def discover_csv_sources(data_root: Path, prefer_cropped: bool) -> list[tuple[Path, Path, bool]]:
    sources: list[tuple[Path, Path, bool]] = []
    seen_roots: set[str] = set()
    for root in candidate_data_roots(data_root):
        root_key = str(root.resolve()) if root.exists() else str(root)
        if root_key in seen_roots:
            continue

        for csv_path, image_dir, already_cropped in csv_source_candidates(root, prefer_cropped):
            if csv_path.exists() and image_dir.exists():
                # Keep only the best candidate per dataset root. This prevents
                # the 2015 EyePACS resized dataset from being loaded three times
                # via cropped labels, original labels + cropped images, and
                # original labels + uncropped images.
                sources.append((csv_path, image_dir, already_cropped))
                seen_roots.add(root_key)
                break
    return sources


def discover_class_folder_sources(data_root: Path) -> list[Path]:
    roots = candidate_data_roots(data_root)
    sources: list[Path] = []
    seen: set[str] = set()

    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        try:
            children = [child for child in root.iterdir() if child.is_dir()]
        except OSError:
            continue

        class_dirs = [child for child in children if folder_label(child.name) is not None]
        if len(class_dirs) < 2:
            continue

        image_count = 0
        for class_dir in class_dirs:
            for path in class_dir.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    image_count += 1
                    break
        if image_count < 2:
            continue

        resolved = str(root.resolve())
        if resolved not in seen:
            seen.add(resolved)
            sources.append(root)

    return sources


def load_class_folder_source(image_root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for class_dir in sorted([child for child in image_root.iterdir() if child.is_dir()]):
        label = folder_label(class_dir.name)
        if label is None:
            continue
        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append(
                    {
                        "id_code": path.stem,
                        "diagnosis": label,
                        "image_path": str(path),
                        "source": image_root.name,
                        "source_root": str(image_root),
                        "crop_black_border": False,
                    }
                )
    return pd.DataFrame(rows)


def limit_source_samples(samples: pd.DataFrame, max_samples_per_source: int, seed: int) -> pd.DataFrame:
    if max_samples_per_source <= 0 or len(samples) <= max_samples_per_source:
        return samples

    fractions = samples["diagnosis"].value_counts(normalize=True)
    picked: list[pd.DataFrame] = []
    remaining = max_samples_per_source
    for label, frac in fractions.sort_index().items():
        class_rows = samples[samples["diagnosis"] == label]
        take = min(len(class_rows), max(1, int(round(max_samples_per_source * float(frac)))))
        remaining -= take
        picked.append(class_rows.sample(n=take, random_state=seed + int(label)))

    selected = pd.concat(picked)
    if len(selected) > max_samples_per_source:
        selected = selected.sample(n=max_samples_per_source, random_state=seed)
    elif len(selected) < max_samples_per_source:
        extra = samples.drop(index=selected.index, errors="ignore")
        if not extra.empty:
            selected = pd.concat([selected, extra.sample(n=min(remaining, len(extra)), random_state=seed + 99)])
    return selected.reset_index(drop=True)


def load_all_samples(config: TrainConfig) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for csv_path, image_dir, already_cropped in discover_csv_sources(config.data_root, config.prefer_cropped):
        print(f"CSV source: {csv_path} | images: {image_dir}")
        df = normalize_labels(csv_path)
        df = attach_image_paths(df, image_dir)
        if df.empty:
            continue
        df["source"] = csv_path.parent.name
        df["source_root"] = str(csv_path.parent)
        df["crop_black_border"] = not already_cropped
        df = limit_source_samples(df, config.max_samples_per_source, config.random_seed)
        print(f"  usable samples: {len(df)}")
        frames.append(df)

    for image_root in discover_class_folder_sources(config.data_root):
        print(f"Folder source: {image_root}")
        df = load_class_folder_source(image_root)
        if df.empty:
            continue
        df = limit_source_samples(df, config.max_samples_per_source, config.random_seed)
        print(f"  usable samples: {len(df)}")
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            "Could not locate any trainable DR datasets.\n"
            f"/kaggle/input tree:\n{summarize_input_tree(Path('/kaggle/input'))}"
        )

    combined = pd.concat(frames, ignore_index=True)
    combined["diagnosis"] = combined["diagnosis"].astype(int)
    combined["id_code"] = combined["id_code"].astype(str)
    combined = combined.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    combined["group_id"] = combined["id_code"].str.lower().str.replace(r"\.(png|jpg|jpeg|bmp|tif|tiff)$", "", regex=True)

    print("\nCombined source counts:")
    for source, count in combined["source"].value_counts().items():
        print(f"  {source}: {count}")
    class_distribution(combined, "Combined")
    return combined


def split_by_group(samples: pd.DataFrame, val_ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = samples.groupby("group_id", as_index=False)["diagnosis"].agg(lambda s: int(s.mode().iloc[0]))
    label_counts = groups["diagnosis"].value_counts()
    stratify = groups["diagnosis"] if label_counts.min() >= 2 else None
    if stratify is None:
        print("Group split fallback: at least one class has fewer than 2 groups; disabling stratify.")
    train_groups, val_groups = train_test_split(
        groups,
        test_size=val_ratio,
        random_state=seed,
        stratify=stratify,
    )
    train_set = set(train_groups["group_id"])
    val_set = set(val_groups["group_id"])
    train_df = samples[samples["group_id"].isin(train_set)].reset_index(drop=True)
    val_df = samples[samples["group_id"].isin(val_set)].reset_index(drop=True)
    return train_df, val_df


def class_distribution(df: pd.DataFrame, tag: str) -> None:
    counts = df["diagnosis"].value_counts().reindex(range(5), fill_value=0)
    total = int(counts.sum())
    lines = [f"  {idx}: {int(count):>5} ({count / max(total, 1) * 100:5.1f}%)" for idx, count in counts.items()]
    print(f"{tag} distribution ({total} images):\n" + "\n".join(lines))


def fundus_bbox(image: Image.Image, threshold: int = 10) -> tuple[int, int, int, int]:
    arr = np.asarray(image.convert("L"), dtype=np.uint8)
    h, w = arr.shape
    y1 = 0
    while y1 < h and arr[y1, :].mean() < threshold:
        y1 += 1
    y2 = h - 1
    while y2 > y1 and arr[y2, :].mean() < threshold:
        y2 -= 1
    x1 = 0
    while x1 < w and arr[:, x1].mean() < threshold:
        x1 += 1
    x2 = w - 1
    while x2 > x1 and arr[:, x2].mean() < threshold:
        x2 -= 1
    if x2 <= x1 or y2 <= y1:
        return 0, 0, w, h
    return x1, y1, x2, y2


def crop_to_fundus(image: Image.Image) -> Image.Image:
    return image.crop(fundus_bbox(image)).convert("RGB")


class RetinaDataset(Dataset):
    def __init__(self, samples: pd.DataFrame, transform: transforms.Compose, crop_black_border: bool) -> None:
        self.samples = samples.reset_index(drop=True)
        self.transform = transform
        self.crop_black_border = crop_black_border

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.samples.iloc[index]
        image = Image.open(row["image_path"])
        should_crop = bool(row.get("crop_black_border", self.crop_black_border))
        if should_crop:
            image = crop_to_fundus(image)
        else:
            image = image.convert("RGB")
        return self.transform(image), int(row["diagnosis"])


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, val_tf


def compute_class_weights(samples: pd.DataFrame) -> torch.Tensor:
    counts = samples["diagnosis"].value_counts().reindex(range(5), fill_value=0)
    total = counts.sum()
    weights = total / (5 * counts.clip(lower=1))
    return torch.tensor(weights.values, dtype=torch.float32)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    sampler: WeightedRandomSampler | None = None,
    shuffle: bool = False,
) -> DataLoader:
    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "sampler": sampler,
        "shuffle": shuffle if sampler is None else False,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def build_dataloaders(config: TrainConfig) -> tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame, torch.Tensor]:
    samples = load_all_samples(config)
    train_df, val_df = split_by_group(samples, config.val_ratio, config.random_seed)

    class_distribution(train_df, "Train")
    class_distribution(val_df, "Val")

    train_tf, val_tf = build_transforms(config.image_size)
    train_ds = RetinaDataset(train_df, train_tf, crop_black_border=False)
    val_ds = RetinaDataset(val_df, val_tf, crop_black_border=False)
    class_weights = compute_class_weights(train_df)

    sampler = None
    if config.use_weighted_sampler:
        labels = train_df["diagnosis"].to_numpy(dtype=int).copy()
        sample_weights = class_weights[labels].tolist()
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = make_loader(
        train_ds,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        sampler=sampler,
        shuffle=sampler is None,
    )
    val_loader = make_loader(
        val_ds,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=False,
    )
    return train_loader, val_loader, train_df, val_df, class_weights


class FocalLoss(nn.Module):
    def __init__(self, gamma: float, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def build_model(model_name: str, use_pretrained: bool) -> nn.Module:
    model_name = model_name.lower()
    if model_name != "efficientnet_b0":
        raise ValueError("This Kaggle trainer currently supports efficientnet_b0.")

    try:
        weights = models.EfficientNet_B0_Weights.DEFAULT if use_pretrained else None
        model = models.efficientnet_b0(weights=weights)
    except Exception as exc:
        print(f"Pretrained weight load failed ({exc}); falling back to random initialization.")
        model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=0.2, inplace=True), nn.Linear(in_features, 5))
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def autocast_context(device: torch.device, use_amp: bool):
    if hasattr(torch, "amp"):
        return torch.amp.autocast(device_type=device.type, enabled=use_amp)
    return torch.cuda.amp.autocast(enabled=use_amp)


def make_grad_scaler(device: torch.device, use_amp: bool):
    if hasattr(torch, "amp"):
        try:
            return torch.amp.GradScaler(device.type, enabled=use_amp)
        except TypeError:
            return torch.amp.GradScaler(enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def accuracy_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def qwk_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    try:
        score = float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=list(range(5))))
        return score if math.isfinite(score) else 0.0
    except Exception:
        return 0.0


def macro_f1_and_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, dict[str, dict[str, float | int]]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(5)),
        zero_division=0,
    )
    per_class: dict[str, dict[str, float | int]] = {}
    for idx in range(5):
        per_class[str(idx)] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1_score": float(f1[idx]),
            "support": int(support[idx]),
        }
    return float(np.mean(f1)), per_class


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    max_batches: int,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    seen = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for step, (images, labels) in enumerate(tqdm(loader, desc="train", leave=False), start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch = images.size(0)
        total_loss += float(loss.item()) * batch
        seen += batch
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())

        if max_batches and step >= max_batches:
            break

    return total_loss / max(1, seen), accuracy_score_np(np.array(y_true), np.array(y_pred))


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: int,
) -> tuple[float, float, float, float, dict[str, dict[str, float | int]], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    seen = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    probs: list[np.ndarray] = []

    for step, (images, labels) in enumerate(tqdm(loader, desc="valid", leave=False), start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast_context(device, use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        batch = images.size(0)
        total_loss += float(loss.item()) * batch
        seen += batch
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())

        if max_batches and step >= max_batches:
            break

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    probs_np = np.concatenate(probs, axis=0) if probs else np.empty((0, 5), dtype=np.float32)
    macro_f1, per_class = macro_f1_and_per_class(y_true_np, y_pred_np)
    return (
        total_loss / max(1, seen),
        accuracy_score_np(y_true_np, y_pred_np),
        qwk_score(y_true_np, y_pred_np),
        macro_f1,
        per_class,
        y_true_np,
        y_pred_np,
        probs_np,
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    best_qwk: float,
    config: TrainConfig,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": unwrap_model(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_metric": best_qwk,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
            "class_names": CLASS_NAMES,
        },
        path,
    )


def save_history(path: Path, rows: list[dict[str, float]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_training_curves(history: list[dict[str, float]], output_dir: Path) -> None:
    if not history:
        return
    hist = pd.DataFrame(history)
    for filename, columns, ylabel in [
        ("loss_curve.png", ["train_loss", "val_loss"], "loss"),
        ("acc_curve.png", ["train_acc", "val_acc"], "accuracy"),
        ("qwk_curve.png", ["val_qwk"], "quadratic weighted kappa"),
    ]:
        plt.figure(figsize=(8, 5))
        for col in columns:
            if col in hist:
                plt.plot(hist["epoch"], hist[col], marker="o", label=col)
        plt.xlabel("epoch")
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=160)
        plt.close()


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(5),
        yticks=np.arange(5),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(5):
        for j in range(5):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def save_evaluation_artifacts(
    output_dir: Path,
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    best_qwk: float,
) -> None:
    acc = accuracy_score_np(y_true, y_pred)
    qwk = qwk_score(y_true, y_pred)
    macro_f1, per_class = macro_f1_and_per_class(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(5)),
        target_names=CLASS_NAMES,
        zero_division=0,
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    save_confusion_matrix(y_true, y_pred, output_dir)

    pred_df = pd.DataFrame(
        {
            "image_id": val_df["id_code"].to_numpy()[: len(y_true)],
            "true_label": y_true,
            "pred_label": y_pred,
            **{f"prob_{idx}": y_probs[:, idx] for idx in range(5)},
        }
    )
    pred_df.to_csv(output_dir / "predictions.csv", index=False)

    summary = {
        "accuracy": acc,
        "qwk": qwk,
        "best_qwk": best_qwk,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(5))).tolist(),
    }
    (output_dir / "evaluation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Final accuracy={acc:.4f} qwk={qwk:.4f} macro_f1={macro_f1:.4f}")


def export_onnx_if_possible(model: nn.Module, output_dir: Path, image_size: int, device: torch.device, enabled: bool) -> None:
    if not enabled:
        return
    try:
        onnx_path = output_dir / "model.onnx"
        net = unwrap_model(model).to(device).eval()
        dummy = torch.randn(1, 3, image_size, image_size, device=device)
        torch.onnx.export(
            net,
            dummy,
            onnx_path,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        print(f"ONNX exported to {onnx_path}")
    except Exception as exc:
        print(f"ONNX export skipped: {exc}")


def print_gpu_info() -> None:
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    count = torch.cuda.device_count()
    print(f"cuda_device_count={count}")
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        memory_gb = props.total_memory / (1024 ** 3)
        print(f"  cuda:{idx} {props.name} ({memory_gb:.1f} GB)")


def train_round(
    config: TrainConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_df: pd.DataFrame,
    class_weights: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    round_index: int,
    round_seed: int,
) -> dict[str, object]:
    set_seed(round_seed)
    round_dir = ensure_dir(config.output_dir / f"round_{round_index:02d}")
    print("\n" + "=" * 72)
    print(f"Round {round_index}/{config.rounds} | seed={round_seed}")
    print("=" * 72)

    model = build_model(config.model_name, config.use_pretrained).to(device)
    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs.")
        model = nn.DataParallel(model)
    print(f"Model parameters: {count_parameters(model):,}")

    loss_weight = class_weights.to(device) if config.use_class_weight else None
    criterion = FocalLoss(gamma=config.focal_gamma, weight=loss_weight)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = make_grad_scaler(device, use_amp)
    print(f"AMP={use_amp} batch_size={config.batch_size} num_workers={config.num_workers}")

    best_qwk = -math.inf
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, float]] = []
    start = time.time()
    best_path = round_dir / "best_model.pth"
    last_path = round_dir / "last_model.pth"
    final_eval: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    for epoch in range(1, config.epochs + 1):
        print(f"\nRound {round_index} | Epoch {epoch}/{config.epochs}")
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
            config.max_train_batches,
        )
        val_loss, val_acc, val_qwk, val_macro_f1, per_class, y_true, y_pred, y_probs = validate(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
            config.max_val_batches,
        )
        scheduler.step()

        row = {
            "round": float(round_index),
            "seed": float(round_seed),
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_qwk": val_qwk,
            "val_macro_f1": val_macro_f1,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        save_history(round_dir / "training_log.csv", history)
        save_checkpoint(last_path, model, optimizer, epoch, best_qwk, config)

        print(
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"val_qwk={val_qwk:.4f} val_macro_f1={val_macro_f1:.4f}"
        )
        print(
            "per_class: "
            + " ".join(
                f"{idx}:P{m['precision']:.2f}/R{m['recall']:.2f}/F{m['f1_score']:.2f}"
                for idx, m in per_class.items()
            )
        )

        final_eval = (y_true, y_pred, y_probs)
        if val_qwk > best_qwk:
            best_qwk = val_qwk
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(best_path, model, optimizer, epoch, best_qwk, config)
            print(f"New round best qwk={best_qwk:.4f}; saved {best_path}")
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{config.early_stopping_patience})")

        plot_training_curves(history, round_dir)

        if config.early_stopping_patience > 0 and no_improve >= config.early_stopping_patience:
            print("Early stopping triggered.")
            break

    elapsed = (time.time() - start) / 60
    print(f"\nRound {round_index} finished in {elapsed:.1f} min. best_qwk={best_qwk:.4f} epoch={best_epoch}")

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded round best checkpoint from epoch {ckpt.get('epoch')}")
        _, _, _, _, _, y_true, y_pred, y_probs = validate(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
            config.max_val_batches,
        )
        final_eval = (y_true, y_pred, y_probs)

    if final_eval is not None:
        y_true, y_pred, y_probs = final_eval
        save_evaluation_artifacts(round_dir, val_df, y_true, y_pred, y_probs, best_qwk)

    del model, optimizer, scheduler, scaler, criterion
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "round": round_index,
        "seed": round_seed,
        "best_qwk": float(best_qwk),
        "best_epoch": best_epoch,
        "elapsed_minutes": elapsed,
        "best_path": str(best_path),
        "round_dir": str(round_dir),
    }


def copy_best_round_artifacts(best_result: dict[str, object], output_dir: Path) -> None:
    best_round_dir = Path(str(best_result["round_dir"]))
    best_path = Path(str(best_result["best_path"]))
    if best_path.exists():
        shutil.copy2(best_path, output_dir / "best_model.pth")

    for name in [
        "classification_report.txt",
        "confusion_matrix.png",
        "predictions.csv",
        "evaluation_results.json",
        "training_log.csv",
        "loss_curve.png",
        "acc_curve.png",
        "qwk_curve.png",
    ]:
        src = best_round_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)


def main() -> None:
    config = parse_args()
    ensure_dir(config.output_dir)
    set_seed(config.random_seed)

    print("=" * 72)
    print("RetinaAssistant Kaggle training")
    print("=" * 72)
    print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}, indent=2))
    print_gpu_info()

    (config.output_dir / "labels.json").write_text(
        json.dumps({str(i): name for i, name in enumerate(CLASS_NAMES)}, indent=2),
        encoding="utf-8",
    )

    train_loader, val_loader, train_df, val_df, class_weights = build_dataloaders(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config.use_amp and device.type == "cuda"

    all_results: list[dict[str, object]] = []
    start_all = time.time()
    for round_index in range(1, config.rounds + 1):
        round_seed = config.random_seed + (round_index - 1) * config.round_seed_stride
        result = train_round(
            config,
            train_loader,
            val_loader,
            val_df,
            class_weights,
            device,
            use_amp,
            round_index,
            round_seed,
        )
        all_results.append(result)
        pd.DataFrame(all_results).to_csv(config.output_dir / "round_results.csv", index=False)

    best_result = max(all_results, key=lambda item: float(item["best_qwk"]))
    copy_best_round_artifacts(best_result, config.output_dir)

    final_model = build_model(config.model_name, use_pretrained=False).to(device)
    final_ckpt = torch.load(config.output_dir / "best_model.pth", map_location=device, weights_only=False)
    final_model.load_state_dict(final_ckpt["model_state_dict"])
    export_onnx_if_possible(final_model, config.output_dir, config.image_size, device, config.export_onnx)
    del final_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed_all = (time.time() - start_all) / 60
    run_summary = {
        "best_qwk": float(best_result["best_qwk"]),
        "best_epoch": int(best_result["best_epoch"]),
        "best_round": int(best_result["round"]),
        "best_seed": int(best_result["seed"]),
        "round_results": all_results,
        "elapsed_minutes": elapsed_all,
        "output_dir": str(config.output_dir),
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    (config.output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"Artifacts written to {config.output_dir}")


if __name__ == "__main__":
    main()
