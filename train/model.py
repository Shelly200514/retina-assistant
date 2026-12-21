"""Model factory for diabetic retinopathy grading.

Builds a classification head over a pretrained backbone.
Supported backbones:  ``resnet18``, ``efficientnet_b0``.
"""

import torch.nn as nn
from torchvision import models


_MODEL_REGISTRY = {
    "resnet18": "fc",
    "efficientnet_b0": "classifier",
}


def build_model(
    model_name: str = "efficientnet_b0",
    num_classes: int = 5,
    pretrained: bool = True,
) -> nn.Module:
    """Create a *num_classes*-way classifier with optional pretrained weights.

    Args:
        model_name:   ``"resnet18"`` or ``"efficientnet_b0"``.
        num_classes:  Number of output logits (default 5).
        pretrained:   Whether to use torchvision's latest pretrained weights.

    Returns:
        A trainable ``nn.Module`` whose final layer produces ``[B, num_classes]``.

    Raises:
        ValueError:  Unsupported *model_name*.
        RuntimeError:  Model construction failed (e.g., network issue).
    """
    model_name = model_name.lower()

    if model_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_name '{model_name}'. "
            f"Supported: {', '.join(sorted(_MODEL_REGISTRY))}."
        )

    try:
        if model_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)

        elif model_name == "efficientnet_b0":
            weights = (
                models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            )
            model = models.efficientnet_b0(weights=weights)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.2, inplace=True),
                nn.Linear(in_features, num_classes),
            )

        return model

    except Exception as exc:
        raise RuntimeError(
            f"Failed to build model '{model_name}': {exc}"
        ) from exc


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of parameters that require gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
