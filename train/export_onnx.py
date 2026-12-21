"""Export a trained PyTorch model to ONNX for C++ inference.

Steps:
1.  Read model_name / image_size / num_classes from config.yaml.
2.  Load best_model.pth weights.
3.  Export models/model.onnx with dynamic batch size.
4.  Run a smoke test with onnxruntime to verify the exported model.

Usage::

    cd RetinaAssistant
    .\\.venv\\Scripts\\Activate.ps1
    python train\\export_onnx.py
    python train\\export_onnx.py --checkpoint models/best_model.pth
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from model import build_model
from train import load_config, resolve_path
from utils import ensure_dir, set_seed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export DR model to ONNX.")
    p.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to .pth checkpoint (default: best_model.pth)")
    p.add_argument("--output", type=str, default=None,
                   help="Output ONNX path (default: models/model.onnx)")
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
    set_seed(int(config.get("random_seed", 42)))

    model_name = config.get("model_name", "efficientnet_b0")
    num_classes = int(config.get("num_classes", 5))
    image_size = int(config.get("image_size", 384))
    device = torch.device("cpu")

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

    print(f"Loaded weights from: {ckpt_path}")
    print(f"Model: {model_name}  |  input: [1, 3, {image_size}, {image_size}]  |  classes: {num_classes}")

    # ── ONNX export ─────────────────────────────────────────────────────
    onnx_dir = ensure_dir(
        resolve_path(args.output) if args.output
        else resolve_path(config.get("output_dir", "../models"))
    )
    onnx_path = onnx_dir / "model.onnx"

    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    print(f"ONNX exported to: {onnx_path}")

    # ── labels.json ─────────────────────────────────────────────────────
    labels = {"0": "No DR", "1": "Mild", "2": "Moderate",
              "3": "Severe", "4": "Proliferative DR"}
    labels_path = onnx_dir / "labels.json"
    with labels_path.open("w", encoding="utf-8") as fh:
        json.dump(labels, fh, indent=2, ensure_ascii=False)
    print(f"Labels saved to: {labels_path}")

    # ── smoke test with onnxruntime ─────────────────────────────────────
    try:
        import onnxruntime as ort
    except ImportError:
        print("\n[!] onnxruntime not installed -- skipping smoke test.")
        print("    Install with: pip install onnxruntime")
        return

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    test_input = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    outputs = session.run(None, {"input": test_input})

    print(f"\nONNX smoke test passed [OK]")
    print(f"  Input  shape: {test_input.shape}")
    print(f"  Output shape: {outputs[0].shape}")
    print(f"  Output (first 5 logits): {outputs[0][0, :]}")
    print(f"  Predicted class: {outputs[0].argmax(axis=1)[0]}")


if __name__ == "__main__":
    main()
