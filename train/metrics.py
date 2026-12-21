"""Evaluation metrics and visualisation utilities.

All functions operate on numpy arrays of ``(true_labels, predictions)``.
"""

import json
import os
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")  # non-interactive backend for headless / Windows safety
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    precision_recall_fscore_support,
)

# ── scalar metrics ──────────────────────────────────────────────────────────


def compute_accuracy(labels: np.ndarray, preds: np.ndarray) -> float:
    return float(accuracy_score(labels, preds))


def compute_qwk(labels: np.ndarray, preds: np.ndarray) -> float:
    """Quadratic weighted kappa — APTOS competition metric."""
    return float(cohen_kappa_score(labels, preds, weights="quadratic"))


def compute_linear_kappa(labels: np.ndarray, preds: np.ndarray) -> float:
    return float(cohen_kappa_score(labels, preds, weights="linear"))


def compute_classification_report(
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: Sequence[str],
) -> dict:
    """Return sklearn classification report as a dict (JSON‑friendly)."""
    return classification_report(
        labels,
        preds,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )


def per_class_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    num_classes: int,
) -> dict:
    """Return per-class precision / recall / F1 / support."""
    prec, rec, f1, supp = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), zero_division=0
    )
    out: dict = {}
    for i in range(num_classes):
        out[str(i)] = {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1_score": round(float(f1[i]), 4),
            "support": int(supp[i]),
        }
    return out


# ── confusion matrix plot ───────────────────────────────────────────────────


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: str | os.PathLike,
    title: str = "Confusion Matrix",
    figsize: tuple[int, int] = (8, 6),
) -> Path:
    """Render and save a matplotlib confusion matrix figure."""
    cm = np.asarray(cm)
    num_classes = cm.shape[0]

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ── training curves ─────────────────────────────────────────────────────────


def plot_training_curves(
    history: list[dict],
    output_dir: str | os.PathLike,
) -> tuple[Path, Path, Path]:
    """Save loss, accuracy, and QWK curves from training history rows.

    Each row dict must have keys:
        epoch, train_loss, val_loss, train_acc, val_acc, val_qwk
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [r["epoch"] for r in history]

    # ── loss ──
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [r["train_loss"] for r in history], "b-", label="Train Loss")
    ax.plot(epochs, [r["val_loss"] for r in history], "r-", label="Val Loss")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Loss Curve")
    ax.legend(); ax.grid(True, alpha=0.3)
    loss_path = output_dir / "loss_curve.png"
    fig.savefig(loss_path, dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── accuracy ──
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [r["train_acc"] for r in history], "b-", label="Train Acc")
    ax.plot(epochs, [r["val_acc"] for r in history], "r-", label="Val Acc")
    ax.set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy Curve")
    ax.legend(); ax.grid(True, alpha=0.3)
    acc_path = output_dir / "acc_curve.png"
    fig.savefig(acc_path, dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── QWK ──
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [r["val_qwk"] for r in history], "g-", label="Val QWK")
    ax.set(xlabel="Epoch", ylabel="QWK", title="QWK Curve")
    ax.legend(); ax.grid(True, alpha=0.3)
    qwk_path = output_dir / "qwk_curve.png"
    fig.savefig(qwk_path, dpi=150, bbox_inches="tight"); plt.close(fig)

    return loss_path, acc_path, qwk_path


# ── report writing ──────────────────────────────────────────────────────────


def save_metrics_report(
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: Sequence[str],
    output_dir: str | os.PathLike,
) -> Path:
    """Write ``classification_report.txt`` with human-readable metrics."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "classification_report.txt"

    acc = compute_accuracy(labels, preds)
    qwk = compute_qwk(labels, preds)
    lin_k = compute_linear_kappa(labels, preds)
    cm = confusion_matrix(labels, preds)
    report_dict = compute_classification_report(labels, preds, class_names)

    lines = [
        "=" * 60,
        "Classification Report",
        "=" * 60,
        f"Accuracy              : {acc:.4f}",
        f"Quadratic Kappa (QWK) : {qwk:.4f}",
        f"Linear Kappa          : {lin_k:.4f}",
        "",
        "-" * 60,
        f"{'Class':<22} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Support':>8}",
        "-" * 60,
    ]

    for name in class_names:
        d = report_dict[name]
        lines.append(
            f"{name:<22} {d['precision']:>8.4f} {d['recall']:>8.4f} "
            f"{d['f1-score']:>8.4f} {d['support']:>8.0f}"
        )

    lines.append("-" * 60)
    macro = report_dict["macro avg"]
    weighted = report_dict["weighted avg"]
    lines.append(
        f"{'Macro Avg':<22} {macro['precision']:>8.4f} {macro['recall']:>8.4f} "
        f"{macro['f1-score']:>8.4f} {macro['support']:>8.0f}"
    )
    lines.append(
        f"{'Weighted Avg':<22} {weighted['precision']:>8.4f} {weighted['recall']:>8.4f} "
        f"{weighted['f1-score']:>8.4f} {weighted['support']:>8.0f}"
    )

    lines.append("")
    lines.append("Confusion Matrix:")
    lines.append("  " + "".join(f"{'Pred'+str(j):>8}" for j in range(len(class_names))))
    for i in range(len(class_names)):
        lines.append(f"  True {i} " + "".join(f"{cm[i,j]:>8}" for j in range(len(class_names))))

    lines.append("")
    lines.append("Medical Disclaimer:")
    lines.append("This result is for fundus image analysis and educational "
                  "reference only; it cannot replace a physician's diagnosis.")

    with report_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return report_path
