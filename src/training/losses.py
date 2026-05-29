"""
Pose estimation loss function module.

Combines translation and rotation losses.
Supports two modes:
  1. Static Mode: balances translation and rotation using a static weighting factor (beta).
  2. Learnable Mode: applies Homoscedastic Uncertainty (Kendall et al.) to dynamically
     learn the optimal weights for translation and rotation during training.

INPUT:
    pred   (torch.Tensor): Predicted normalized pose, shape (B, 6).
    target (torch.Tensor): Ground truth normalized pose, shape (B, 6).

OUTPUT:
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (total_loss, loss_translation, loss_rotation) — all scalar tensors.

CẦN ĐẠT:
    - Sourced beta and loss_type from configuration (AGENTS.md §2.5).
    - Translation loss covers columns [:3] (tx, ty, tz).
    - Rotation loss covers columns [3:] (rx, ry, rz).
    - Handle learnable parameters registration for PyTorch optimizer.
"""

import math
import torch
import torch.nn as nn
from typing import Tuple


class PoseLoss(nn.Module):
    """Combined translation + rotation loss for 6-DOF pose regression.

    Formulas:
        1. Static Mode:
           total_loss = beta * L_translation + L_rotation

        2. Learnable Mode (Homoscedastic Uncertainty):
           total_loss = exp(-s_t) * L_translation + exp(-s_r) * L_rotation + s_t + s_r
           where s_t and s_r are learnable log-variance variables.

    INPUT:
        beta (float): Weighting factor for static mode. Read from config.
        loss_type (str): Type of loss weighting: "static" or "learnable".
    """

    def __init__(self, beta: float = 500.0, loss_type: str = "learnable") -> None:
        super().__init__()
        self.beta      = beta
        self.loss_type = loss_type.lower()
        self.mse       = nn.MSELoss()

        if self.loss_type == "learnable":
            # Initialize learnable log-variance variables s_t and s_r.
            # To start training near static beta = 500, we initialize:
            # exp(-s_t) = 500 -> s_t = -log(500) ≈ -6.2146
            # exp(-s_r) = 1.0 -> s_r = 0.0
            initial_s_t = -math.log(beta)
            self.s_t = nn.Parameter(torch.tensor([initial_s_t], dtype=torch.float32))
            self.s_r = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
            
            print(f"[PoseLoss] Initialized learnable parameters: s_t={self.s_t.item():.4f}, s_r={self.s_r.item():.4f}")
        else:
            print(f"[PoseLoss] Using static loss mode with beta={self.beta}")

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
        """
        # Calculate raw component losses
        loss_trans = self.mse(pred[:, :3], target[:, :3])  # (scalar) — translation
        loss_rot   = self.mse(pred[:, 3:], target[:, 3:])  # (scalar) — rotation

        if self.loss_type == "learnable":
            # Homoscedastic uncertainty loss formulation
            # exp(-s) acts as 1 / sigma^2
            # s acts as log(sigma^2)
            total_loss = torch.exp(-self.s_t) * loss_trans + torch.exp(-self.s_r) * loss_rot + self.s_t + self.s_r
        else:
            # Traditional static loss weight formulation
            total_loss = self.beta * loss_trans + loss_rot

        # Guard against NaN/Inf values (safety measure)
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = loss_trans + loss_rot  # fallback to unweighted loss

        return total_loss, loss_trans, loss_rot
