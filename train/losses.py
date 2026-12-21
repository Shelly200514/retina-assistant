"""Loss functions for diabetic retinopathy grading.

Provides:
-   ``build_loss``          factory selected via config ``loss_type``
-   ``FocalLoss``           multi-class focal loss with optional alpha
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss:  FL = -α·(1-pₜ)^γ · log(pₜ)

    Args:
        alpha:   Per-class weight tensor of shape ``(num_classes,)`` or None.
        gamma:   Focusing parameter (higher → harder examples weighted more).
        reduction: ``"mean"`` (default) or ``"sum"``.
    """

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha          # [num_classes] or None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)                                     # pₜ for true class
        focal = ((1 - pt) ** self.gamma) * ce                    # element-wise FL

        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


def build_loss(
    loss_type: str,
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> nn.Module:
    """Create a loss module according to *loss_type*.

    Valid values:
        ``"ce"``          plain ``CrossEntropyLoss``
        ``"weighted_ce"`` ``CrossEntropyLoss(weight=class_weights)``
        ``"focal"``       ``FocalLoss(alpha=class_weights, gamma=gamma)``
    """
    loss_type = loss_type.lower()

    if loss_type == "ce":
        return nn.CrossEntropyLoss()

    if loss_type == "weighted_ce":
        if class_weights is None:
            return nn.CrossEntropyLoss()
        return nn.CrossEntropyLoss(weight=class_weights)

    if loss_type in ("focal", "focal_loss"):
        return FocalLoss(alpha=class_weights, gamma=gamma)

    raise ValueError(
        f"Unknown loss_type '{loss_type}'. Expected one of: ce, weighted_ce, focal."
    )
