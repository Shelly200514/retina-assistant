"""Evaluate a trained diabetic retinopathy grading model.

Loads a checkpoint, runs inference on the validation split (identical to training
thanks to the same seed + stratify), and produces:

-   Terminal summary  (accuracy, QWK, per‑class P/R/F1)
-   ``classification_report.txt``
-   ``confusion_matrix.png``
-   ``predictions.csv``  (image_id, true/pred label, per‑class probabilities)
-   ``evaluation_results.json``  (machine‑readable)

Usage::

    cd RetinaAssistant
    .\\.venv\\Scripts\\Activate.ps1
    python train\\evaluate.py                           # best_model.pth
    python train\\evaluate.py --checkpoint path.pth     # custom checkpoint
    python train\\evaluate.py --batch-size 16           # override batch size
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import AptosDataset, build_val_transform
from metrics import (
    compute_accuracy,
    compute_linear_kappa,
    compute_qwk,
    per_class_metrics,
    plot_confusion_matrix,
    save_metrics_report,
)
from model import build_model, count_trainable_parameters
from train import build_dataloaders, load_config, resolve_path
from utils import ensure_dir, set_seed

# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate DR grading model.")
    p.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to .pth checkpoint (default: best_model.pth)")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Output directory (default: config output_dir)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Override inference batch size")
    return p.parse_args()


# ── model loading ────────────────────────────────────────────────────────────


def load_model_from_checkpoint(
    checkpoint_path: Path,
    model_name: str,
    num_classes: int,
    device: torch.device,
) -> Tuple[torch.nn.Module, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(model_name, num_classes, pretrained=False).to(device)

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        meta = {"epoch": ckpt.get("epoch"), "best_metric": ckpt.get("best_metric")}
    else:
        model.load_state_dict(ckpt)
        meta = {}
    return model, meta


# ── inference ────────────────────────────────────────────────────────────────


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(labels, preds, probs)`` where probs is [N, num_classes]."""
    model.eval()
    labels_list, preds_list, probs_list = [], [], []
    for imgs, labels in tqdm(loader, desc="Evaluating", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        labels_list.extend(labels.tolist())
        preds_list.extend(logits.argmax(dim=1).cpu().tolist())
        probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
    return (
        np.array(labels_list),
        np.array(preds_list),
        np.concatenate(probs_list, axis=0),
    )


# ── main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()

    # config
    cfg_path = (
        Path(args.config).resolve()
        if args.config
        else Path(__file__).resolve().parent / "config.yaml"
    )
    config = load_config(cfg_path)
    set_seed(int(config.get("random_seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = config.get("model_name", "efficientnet_b0")
    num_classes = int(config.get("num_classes", 5))
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size

    # checkpoint
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint).resolve()
    else:
        out_dir = resolve_path(config.get("output_dir", "../models"))
        ckpt_path = out_dir / config.get("best_model_name", "best_model.pth")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # class names
    labels_json = resolve_path("../models/labels.json")
    if labels_json and labels_json.exists():
        with labels_json.open("r", encoding="utf-8") as fh:
            cls_map: Dict[str, str] = json.load(fh)
        class_names = [cls_map[str(i)] for i in range(num_classes)]
    else:
        class_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

    # data
    train_loader, val_loader, train_df, val_df, _ = build_dataloaders(config)

    # model
    model, meta = load_model_from_checkpoint(ckpt_path, model_name, num_classes, device)

    print(f"Config     : {cfg_path}")
    print(f"Checkpoint : {ckpt_path}")
    if meta.get("epoch") is not None:
        print(f"Epoch      : {meta['epoch']}")
    print(f"Device     : {device}")
    print(f"Model      : {model_name}  |  params: {count_trainable_parameters(model):,}")
    print(f"Val images : {len(val_df)}")

    # run
    y_true, y_pred, y_probs = predict(model, val_loader, device)

    # metrics
    acc = compute_accuracy(y_true, y_pred)
    qwk = compute_qwk(y_true, y_pred)
    lin_k = compute_linear_kappa(y_true, y_pred)
    per_cls = per_class_metrics(y_true, y_pred, num_classes)
    macro_f1 = float(np.mean([per_cls[str(i)]["f1_score"] for i in range(num_classes)]))

    print("\n" + "=" * 60)
    print("  Evaluation Results")
    print("=" * 60)
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  QWK          : {qwk:.4f}  (competition metric)")
    print(f"  Linear kappa : {lin_k:.4f}")
    print(f"  Macro F1     : {macro_f1:.4f}")

    print(f"\n  {'Class':<22} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print("  " + "-" * 56)
    for i in range(num_classes):
        c = per_cls[str(i)]
        print(f"  {class_names[i]:<22} {c['precision']:>8.4f} {c['recall']:>8.4f} "
              f"{c['f1_score']:>8.4f} {c['support']:>8}")

    # output dir
    out_dir = ensure_dir(
        resolve_path(args.output_dir or config.get("output_dir", "../models"))
    )

    # JSON
    json_path = out_dir / "evaluation_results.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump({
            "accuracy": acc, "qwk": qwk, "linear_kappa": lin_k,
            "macro_f1": macro_f1, "per_class": per_cls,
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }, fh, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {json_path}")

    # classification report
    report_path = save_metrics_report(y_true, y_pred, class_names, out_dir)
    print(f"Report saved to:   {report_path}")

    # confusion matrix figure
    cm = confusion_matrix(y_true, y_pred)
    cm_path = plot_confusion_matrix(cm, class_names, out_dir / "confusion_matrix.png")
    print(f"Confusion matrix:  {cm_path}")

    # predictions CSV with probabilities
    val_ids = val_df["id_code"].values[:len(y_true)]
    pred_cols = {f"prob_{i}": y_probs[:, i] for i in range(num_classes)}
    pred_df = pd.DataFrame({
        "image_id": val_ids,
        "true_label": y_true,
        "pred_label": y_pred,
        **pred_cols,
    })
    pred_csv = out_dir / "predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"Predictions saved: {pred_csv}")


if __name__ == "__main__":
    main()
