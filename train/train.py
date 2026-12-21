"""Train a diabetic retinopathy grading model.

End‑to‑end training pipeline with:
-   Stratified train/val split matching official APTOS 2019 distribution
-   Focal loss + weighted sampler for class imbalance
-   Mixed‑precision (AMP), cosine annealing, early stopping
-   Per‑epoch QWK / macro‑F1 / per‑class metrics
-   Auto‑evaluation after training; curves + report + confusion matrix

Usage::

    cd RetinaAssistant
    .\\.venv\\Scripts\\Activate.ps1
    python train\\train.py                        # default config
    python train\\train.py --config custom.yaml   # custom config
    python train\\train.py --dry-run              # sanity check (1 epoch, few batches)
"""

import argparse
import csv
import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from dataset import AptosDataset, build_train_transform, build_val_transform
from losses import build_loss
from metrics import (
    compute_accuracy,
    compute_qwk,
    per_class_metrics,
    plot_confusion_matrix,
    plot_training_curves,
    save_metrics_report,
)
from model import build_model, count_trainable_parameters
from utils import ensure_dir, project_root, set_seed

warnings.filterwarnings("ignore", category=UserWarning)

# ═══════════════════════════════════════════════════════════════════════════
#  config helpers
# ═══════════════════════════════════════════════════════════════════════════

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]


def load_config(config_path: Path) -> dict:
    """Load a YAML (or plain key:value) config file."""
    with config_path.open("r", encoding="utf-8") as fh:
        if yaml is not None:
            return yaml.safe_load(fh) or {}

        # Fallback parser for key: value lines
        cfg: dict = {}
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            cfg[k.strip()] = _parse_value(v.strip())
        return cfg


def _parse_value(v: str) -> Any:
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def resolve_path(path_value: str | None) -> Path | None:
    """Resolve a path relative to this script's directory."""
    if path_value is None:
        return None
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (Path(__file__).resolve().parent / p).resolve()


# ═══════════════════════════════════════════════════════════════════════════
#  data loading
# ═══════════════════════════════════════════════════════════════════════════


def compute_class_weights(samples: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Compute inverse‑frequency class weights, shape ``(num_classes,)``."""
    counts = samples["diagnosis"].value_counts().reindex(range(num_classes), fill_value=0)
    total = counts.sum()
    weights = total / (num_classes * counts.clip(lower=1))
    return torch.tensor(weights.values, dtype=torch.float32)


def print_class_distribution(samples: pd.DataFrame, tag: str) -> None:
    dist = samples["diagnosis"].value_counts().sort_index()
    total = len(samples)
    lines = [f"  {int(k)}: {int(v):>5}  ({v / total * 100:5.1f}%)" for k, v in dist.items()]
    print(f"{tag} distribution ({total} images):\n" + "\n".join(lines))


def build_dataloaders(
    config: dict,
) -> Tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame, torch.Tensor | None]:
    """Create train + val DataLoaders with optional WeightedRandomSampler.

    Returns:
        train_loader, val_loader, train_df, val_df, class_weights_tensor
    """
    csv_path = resolve_path(config["dataset_csv"])
    image_dir = resolve_path(config["image_dir"])
    image_size = int(config.get("image_size", 384))
    batch_size = int(config.get("batch_size", 8))
    val_ratio = float(config.get("val_ratio", 0.2))
    seed = int(config.get("random_seed", 42))
    num_workers = int(config.get("num_workers", 0))
    use_sampler = bool(config.get("use_weighted_sampler", True))
    num_classes = int(config.get("num_classes", 5))

    samples = pd.read_csv(csv_path)  # type: ignore[arg-type]

    # stratified split
    train_df, val_df = train_test_split(
        samples,
        test_size=val_ratio,
        random_state=seed,
        stratify=samples["diagnosis"],
    )

    print_class_distribution(train_df, "Train")
    print_class_distribution(val_df, "Val")

    # transforms
    train_tf = build_train_transform(image_size)
    val_tf = build_val_transform(image_size)

    train_ds = AptosDataset(
        csv_path, image_dir, transform=train_tf, samples=train_df  # type: ignore[arg-type]
    )
    val_ds = AptosDataset(
        csv_path, image_dir, transform=val_tf, samples=val_df  # type: ignore[arg-type]
    )

    # class weights (for loss)
    class_weights = compute_class_weights(train_df, num_classes)

    # weighted sampler (training only)
    pin = torch.cuda.is_available()
    if use_sampler:
        labels = train_df["diagnosis"].values.astype(int)
        sample_weights = class_weights[labels].tolist()
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=pin,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin,
        )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )

    return train_loader, val_loader, train_df, val_df, class_weights


# ═══════════════════════════════════════════════════════════════════════════
#  training & validation loops
# ═══════════════════════════════════════════════════════════════════════════


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    max_batches: int = 0,
) -> Tuple[float, float]:
    model.train()
    total_loss, seen = 0.0, 0
    all_labels, all_preds = [], []

    for bi, (imgs, labels) in enumerate(tqdm(loader, desc="train", leave=False), start=1):
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(imgs)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * imgs.size(0)
        seen += imgs.size(0)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())

        if max_batches and bi >= max_batches:
            break

    return total_loss / max(1, seen), compute_accuracy(
        np.array(all_labels), np.array(all_preds)
    )


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 0,
) -> Tuple[float, float, float, float, Dict[str, Any]]:
    model.eval()
    total_loss, seen = 0.0, 0
    all_labels, all_preds = [], []

    for bi, (imgs, labels) in enumerate(tqdm(loader, desc="valid", leave=False), start=1):
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(imgs)
            loss = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        seen += imgs.size(0)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())

        if max_batches and bi >= max_batches:
            break

    y_true, y_pred = np.array(all_labels), np.array(all_preds)
    num_cls = int(y_true.max()) + 1
    macros = per_class_metrics(y_true, y_pred, num_cls)
    macro_f1 = float(np.mean([macros[str(i)]["f1_score"] for i in range(num_cls)]))

    return (
        total_loss / max(1, seen),
        compute_accuracy(y_true, y_pred),
        compute_qwk(y_true, y_pred),
        macro_f1,
        macros,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════


def save_checkpoint(path: Path, model: nn.Module, optimizer: optim.Optimizer,
                    epoch: int, best_metric: float, config: dict) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_metric": best_metric,
            "config": config,
        },
        path,
    )


def load_checkpoint(path: Path, model: nn.Module, optimizer: optim.Optimizer,
                    device: torch.device, resume_optimizer: bool,
                    ) -> Tuple[int, float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if resume_optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return int(ckpt.get("epoch", 0)) + 1, float(ckpt.get("best_metric", -1.0))


# ═══════════════════════════════════════════════════════════════════════════
#  history CSV
# ═══════════════════════════════════════════════════════════════════════════


_FIELDNAMES = [
    "epoch", "train_loss", "train_acc",
    "val_loss", "val_acc", "val_qwk", "val_macro_f1", "learning_rate",
]


def save_history(path: Path, rows: List[Dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_FIELDNAMES)
        w.writeheader()
        w.writerows(rows)


def load_history(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ═══════════════════════════════════════════════════════════════════════════
#  main
# ═══════════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DR grading model.")
    p.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    p.add_argument("--dry-run", action="store_true", help="Quick sanity check")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = (
        Path(args.config).resolve()
        if args.config
        else Path(__file__).resolve().parent / "config.yaml"
    )
    config = load_config(cfg_path)
    seed = int(config.get("random_seed", 42))
    set_seed(seed)

    # ── device ──────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.get("use_amp", True)) and device.type == "cuda"

    # ── paths ───────────────────────────────────────────────────────────
    output_dir = ensure_dir(resolve_path(config.get("output_dir", "../models")))
    best_path = output_dir / config.get("best_model_name", "best_model.pth")
    last_path = output_dir / config.get("last_model_name", "last_model.pth")
    history_path = output_dir / config.get("history_name", "training_log.csv")
    labels_json = output_dir / "labels.json"

    # ── data ────────────────────────────────────────────────────────────
    print("Building dataloaders ...")
    train_loader, val_loader, train_df, val_df, class_weights = build_dataloaders(config)

    # ── model ───────────────────────────────────────────────────────────
    model_name = config.get("model_name", "efficientnet_b0")
    num_classes = int(config.get("num_classes", 5))
    pretrained = bool(config.get("use_pretrained", True))
    model = build_model(model_name, num_classes, pretrained).to(device)
    print(f"Model: {model_name}  |  params: {count_trainable_parameters(model):,}")

    # ── loss ────────────────────────────────────────────────────────────
    use_cls_wt = bool(config.get("use_class_weight", True))
    cw = class_weights.to(device) if use_cls_wt else None
    loss_type = config.get("loss_type", "focal")
    gamma = float(config.get("focal_gamma", 2.0))
    criterion = build_loss(loss_type, cw, gamma)
    print(f"Loss: {loss_type}  |  class_weight={'on' if use_cls_wt else 'off'}  |  focal_gamma={gamma}")

    # ── optimizer + scheduler ───────────────────────────────────────────
    lr = float(config.get("learning_rate", 1e-4))
    wd = float(config.get("weight_decay", 1e-4))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    epochs = 1 if args.dry_run else int(config.get("epochs", 30))
    sched_type = config.get("scheduler_type", "cosine")
    if sched_type == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5,
            patience=int(config.get("lr_scheduler_patience", 4)),
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    print(f"Scheduler: {sched_type}  |  lr: {lr}  |  epochs: {epochs}  |  AMP: {use_amp}")

    # ── resume ──────────────────────────────────────────────────────────
    start_epoch, best_metric = 1, -1.0
    save_metric = config.get("save_metric", "qwk")
    resume_path = resolve_path(config.get("resume_checkpoint"))
    if resume_path and resume_path.exists():
        start_epoch, best_metric = load_checkpoint(
            resume_path, model, optimizer, device,
            bool(config.get("resume_optimizer", False)),
        )
        print(f"Resumed from {resume_path}  |  start_epoch={start_epoch}  |  best={best_metric:.4f}")

    # ── history ─────────────────────────────────────────────────────────
    history = load_history(history_path) if bool(config.get("append_history", True)) and not args.dry_run else []
    if history and resume_path is None:
        # recover best from previous runs
        for row in history:
            try:
                val = float(row.get("val_qwk", -1))
                if val > best_metric:
                    best_metric = val
            except (TypeError, ValueError):
                continue

    if args.dry_run:
        start_epoch, epochs = 1, 1
        print("Dry-run mode: 1 epoch, max 2 batches")

    max_tr = 2 if args.dry_run else 0
    max_vl = 2 if args.dry_run else 0

    # ═══════════════════════════════════════════════════════  training loop
    patience = int(config.get("early_stopping_patience", 8))
    no_improve = 0
    t_start = time.time()

    if start_epoch > epochs:
        print(f"start_epoch ({start_epoch}) > epochs ({epochs}) -- nothing to train.")

    for epoch in range(start_epoch, epochs + 1):
        print(f"\n-- Epoch {epoch}/{epochs} " + "-" * 40)

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp, max_tr,
        )
        vl_loss, vl_acc, vl_qwk, vl_mf1, per_cls = validate(
            model, val_loader, criterion, device, use_amp, max_vl,
        )

        # step scheduler
        if sched_type == "plateau":
            scheduler.step(vl_qwk)
        else:
            scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]

        # ── log ─────────────────────────────────────────────────────────
        row = {
            "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": vl_loss, "val_acc": vl_acc, "val_qwk": vl_qwk,
            "val_macro_f1": vl_mf1, "learning_rate": cur_lr,
        }
        history.append(row)
        save_history(history_path, history)
        save_checkpoint(last_path, model, optimizer, epoch, best_metric, config)

        print(
            f"  train loss={tr_loss:.4f}  acc={tr_acc:.4f}  |  "
            f"val loss={vl_loss:.4f}  acc={vl_acc:.4f}  "
            f"QWK={vl_qwk:.4f}  macro-F1={vl_mf1:.4f}  lr={cur_lr:.2e}"
        )
        # per-class
        print("  Per-class  ", end="")
        for i in sorted(per_cls.keys(), key=int):
            c = per_cls[i]
            print(f"[{i}] P={c['precision']:.2f} R={c['recall']:.2f} F1={c['f1_score']:.2f}  ", end="")
        print()

        # ── checkpoint selection ────────────────────────────────────────
        cur_metric = vl_qwk if save_metric == "qwk" else (vl_acc if save_metric == "accuracy" else -vl_loss)
        improved = cur_metric > best_metric
        if improved:
            best_metric = cur_metric
            no_improve = 0
            save_checkpoint(best_path, model, optimizer, epoch, best_metric, config)
            print(f"  >> new best ({save_metric}={best_metric:.4f}) -- saved {best_path.name}")
        else:
            no_improve += 1
            print(f"  no improvement ({no_improve}/{patience})")

        if patience > 0 and no_improve >= patience:
            print(f"Early stopping after {patience} epochs without improvement.")
            break

    elapsed = time.time() - t_start
    print(f"\nTraining finished in {elapsed / 60:.1f} min  |  best {save_metric}: {best_metric:.4f}")

    # ── post‑training evaluation ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Final evaluation on validation set")
    print("=" * 60)

    # load best checkpoint
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded best checkpoint (epoch {ckpt.get('epoch', '?')})")

    model.eval()
    y_true, y_pred, y_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in tqdm(val_loader, desc="eval", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs)
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_probs.append(torch.softmax(logits, dim=1).cpu().numpy())

    y_true_np, y_pred_np = np.array(y_true), np.array(y_pred)
    y_probs_np = np.concatenate(y_probs, axis=0)

    # ── class names ─────────────────────────────────────────────────────
    class_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
    if labels_json.exists():
        with labels_json.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            class_names = [loaded[str(i)] for i in range(num_classes)]

    # ── metrics ─────────────────────────────────────────────────────────
    final_acc = compute_accuracy(y_true_np, y_pred_np)
    final_qwk = compute_qwk(y_true_np, y_pred_np)
    per_cls = per_class_metrics(y_true_np, y_pred_np, num_classes)
    macro_f1 = float(np.mean([per_cls[str(i)]["f1_score"] for i in range(num_classes)]))

    print(f"  Accuracy     : {final_acc:.4f}")
    print(f"  QWK          : {final_qwk:.4f}")
    print(f"  Macro F1     : {macro_f1:.4f}")
    print(f"\n  {'Class':<22} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print("  " + "-" * 56)
    for i in range(num_classes):
        c = per_cls[str(i)]
        print(f"  {class_names[i]:<22} {c['precision']:>8.4f} {c['recall']:>8.4f} {c['f1_score']:>8.4f} {c['support']:>8}")

    # ── save artifacts ──────────────────────────────────────────────────
    cm = np.array(confusion_matrix(y_true_np, y_pred_np))
    plot_confusion_matrix(cm, class_names, output_dir / "confusion_matrix.png")
    print(f"\nConfusion matrix saved to: {output_dir / 'confusion_matrix.png'}")

    save_metrics_report(y_true_np, y_pred_np, class_names, output_dir)
    print(f"Classification report saved to: {output_dir / 'classification_report.txt'}")

    # predictions CSV
    val_ids = val_df["id_code"].values
    pred_df = pd.DataFrame({
        "image_id": val_ids[:len(y_true_np)],
        "true_label": y_true_np,
        "pred_label": y_pred_np,
        **{f"prob_{i}": y_probs_np[:, i] for i in range(num_classes)},
    })
    pred_csv = output_dir / "predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"Predictions saved to: {pred_csv}")

    # training curves
    if len(history) > 1:
        loss_p, acc_p, qwk_p = plot_training_curves(history, output_dir)
        print(f"Curves: {loss_p.name}, {acc_p.name}, {qwk_p.name}")

    print("\nDone.")


if __name__ == "__main__":
    main()
