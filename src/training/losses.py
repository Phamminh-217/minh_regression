"""
Pose estimation loss function module.

Combines translation and rotation losses with a configurable weighting factor (beta).
Translation and rotation have different units/scales, so they must be balanced explicitly.

INPUT:
    pred   (torch.Tensor): Predicted normalized pose, shape (B, 6).
    target (torch.Tensor): Ground truth normalized pose, shape (B, 6).

OUTPUT:
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (total_loss, loss_translation, loss_rotation) — all scalar tensors.

CẦN ĐẠT:
    - Beta must come from config, not hardcoded.
    - Translation loss covers columns [:3] (tx, ty, tz).
    - Rotation loss covers columns [3:] (rx, ry, rz).
    - Handle edge cases: NaN/Inf guard if pose_std was near zero.
"""

import torch
import torch.nn as nn
from typing import Tuple


class PoseLoss(nn.Module):
    """Combined translation + rotation loss for 6-DOF pose regression.

    Formula:
        total_loss = beta * L_translation + L_rotation

    Rationale for separating translation and rotation:
        - Translation is in metres, rotation in radians — different scales.
        - Beta balances the contribution of the two components.
        - Classic PoseNet paper uses beta=500 as a starting point.

    INPUT:
        pred   (torch.Tensor): (B, 6) normalized predicted poses.
        target (torch.Tensor): (B, 6) normalized ground truth poses.
        beta   (float): Weighting factor read from configs/default.yaml.

    OUTPUT:
        Tuple of three scalar tensors:
            total_loss, loss_translation, loss_rotation.

    CẦN ĐẠT:
        - beta is a constructor argument sourced from config, never hardcoded.
        - Returns three separate values so caller can log each independently.
    """

    def __init__(self, beta: float = 500.0) -> None:
        """
        INPUT:
            beta (float): Weighting factor for translation loss. Read from
                          configs/default.yaml key 'beta_loss'. Default 500.0.
        OUTPUT: None.
        CẦN ĐẠT:
            - Adjust beta upward if rotation loss is too small relative to translation.
            - Adjust beta downward if translation loss dominates unexpectedly.
        """
        super().__init__()
        self.beta = beta
        self.mse  = nn.MSELoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        INPUT:
            pred   (torch.Tensor): (B, 6) — normalized predicted poses.
            target (torch.Tensor): (B, 6) — normalized ground truth poses.
        OUTPUT:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                (total_loss, loss_translation, loss_rotation).
        CẦN ĐẠT:
            - Translation component: columns [:3] (tx, ty, tz).
            - Rotation component:    columns [3:] (rx, ry, rz).
        """
        loss_trans = self.mse(pred[:, :3], target[:, :3])  # (scalar) — translation
        loss_rot   = self.mse(pred[:, 3:], target[:, 3:])  # (scalar) — rotation

        total_loss = self.beta * loss_trans + loss_rot      # (scalar) — combined

        return total_loss, loss_trans, loss_rot
