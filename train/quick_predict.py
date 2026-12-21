"""Quick single‑image prediction for diabetic retinopathy grading.

Loads the best checkpoint and runs inference on one fundus image, printing
per‑class probabilities and the predicted grade + confidence.

Usage::

    cd RetinaAssistant
    .\\.venv\\Scripts\\Activate.ps1
    python train\\quick_predict.py --image path/to/fundus.png
    python train\\quick_predict.py --image path/to/fundus.png --checkpoint models/best_model.pth
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from dataset import build_val_transform, crop_to_fundus
from model import build_model
from train import load_config, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict DR grade for a single fundus image.")
    p.add_argument("--image", type=str, required=True,
                   help="Path to a fundus image (.png / .jpg / .bmp).")
    p.add_argument("--config", type=str, default=None,
                   help="Path to config.yaml (default: train/config.yaml).")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to .pth checkpoint (default: best_model.pth).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── config ──────────────────────────────────────────────────────────
    cfg_path = (
        Path(args.config).resolve()
        if args.config
        else Path(__file__).resolve().parent / "config.yaml"
    )
    config = load_config(cfg_path)

    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model_name = config.get("model_name", "efficientnet_b0")
    num_classes = int(config.get("num_classes", 5))
    image_size = int(config.get("image_size", 384))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── class names ─────────────────────────────────────────────────────
    labels_json = resolve_path("../models/labels.json")
    if labels_json and labels_json.exists():
        with labels_json.open("r", encoding="utf-8") as fh:
            class_map = json.load(fh)
    else:
        class_map = {str(i): f"Grade {i}" for i in range(num_classes)}

    # ── checkpoint ──────────────────────────────────────────────────────
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint).resolve()
    else:
        out_dir = resolve_path(config.get("output_dir", "../models"))
        ckpt_path = out_dir / config.get("best_model_name", "best_model.pth")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # ── model ───────────────────────────────────────────────────────────
    model = build_model(model_name, num_classes, pretrained=False).to(device)
    model.eval()

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    # ── preprocess ──────────────────────────────────────────────────────
    transform = build_val_transform(image_size)
    image = Image.open(image_path)
    image = crop_to_fundus(image)
    tensor = transform(image).unsqueeze(0).to(device)  # [1, 3, H, W]

    # ── inference ───────────────────────────────────────────────────────
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_class = int(probs.argmax())
    confidence = float(probs[pred_class])

    print(f"Image   : {image_path}")
    print(f"Model   : {model_name}  (checkpoint: {ckpt_path})")
    print(f"Device  : {device}")
    print()
    print("Per-class probabilities:")
    for i in range(num_classes):
        bar = "#" * int(probs[i] * 40)
        print(f"  [{i}] {class_map[str(i)]:<22}  {probs[i]:.4f}  {bar}")
    print()
    print(f"Predicted grade : {class_map[str(pred_class)]}  (class {pred_class})")
    print(f"Confidence      : {confidence:.4f}")


if __name__ == "__main__":
    main()
