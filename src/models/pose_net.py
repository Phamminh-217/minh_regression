"""
PoseNet model definition for indoor markerless visual localization.

Architecture: MobileNetV2 backbone (pretrained on ImageNet) + regression head.
Backbone bottom 70% layers are frozen to preserve low-level features learned from ImageNet.

INPUT:  RGB image tensor (B, 3, 224, 224)
OUTPUT: Normalized 6-DOF pose tensor (B, 6) -> [tx_n, ty_n, tz_n, rx_n, ry_n, rz_n]

CẦN ĐẠT:
    - Output is a normalized pose (denormalize using pose_stats at inference time).
    - Backbone must remain MobileNetV2 — no architecture changes without explicit user request.
    - All magic numbers replaced with named constants.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


# ─── Architecture constants ───────────────────────────────────────────────────
FEATURE_DIM    = 1280   # MobileNetV2 last feature map channels
HIDDEN_DIM     = 256    # Regression head hidden size
OUTPUT_DIM     = 6      # 6-DOF: tx, ty, tz, rx, ry, rz
FREEZE_RATIO   = 0.7    # Fraction of backbone layers to freeze


class PoseNet(nn.Module):
    """Predict 6-DOF pose from a single RGB image.

    Architecture:
        MobileNetV2 (pretrained, bottom FREEZE_RATIO layers frozen)
            ↓ feature vector  (FEATURE_DIM,)
        Dropout(dropout_rate)
        Linear(FEATURE_DIM → HIDDEN_DIM)
        ReLU
        Linear(HIDDEN_DIM  → OUTPUT_DIM)

    INPUT:
        x (torch.Tensor): Batch of images, shape (B, 3, 224, 224).
        dropout_rate (float): Dropout probability for the regression head.

    OUTPUT:
        torch.Tensor: Normalized pose vector, shape (B, 6).

    CẦN ĐẠT:
        - Outputs normalized poses — denormalize using saved pose_stats at inference.
        - Backbone weights are partially frozen to accelerate training.
    """

    def __init__(self, dropout_rate: float = 0.5) -> None:
        super().__init__()

        # Load pretrained MobileNetV2 backbone from ImageNet
        backbone = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)

        # Feature extractor only (discard original classifier)
        self.features = backbone.features                   # (B, FEATURE_DIM, 7, 7)
        self.avgpool  = nn.AdaptiveAvgPool2d((1, 1))        # (B, FEATURE_DIM, 1, 1)

        # Freeze the bottom FREEZE_RATIO fraction of backbone layers
        all_params   = list(self.features.parameters())
        freeze_count = int(len(all_params) * FREEZE_RATIO)
        for i, param in enumerate(all_params):
            param.requires_grad = i >= freeze_count         # freeze bottom layers

        # Regression head: feature → pose
        self.pose_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(FEATURE_DIM, HIDDEN_DIM),
            nn.ReLU(inplace=True),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM),              # 6-DOF output
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        INPUT:
            x (torch.Tensor): (B, 3, 224, 224) — normalized RGB images.
        OUTPUT:
            pose (torch.Tensor): (B, 6) — normalized pose predictions.
        CẦN ĐẠT:
            - Tensor shapes must match comments exactly.
        """
        features = self.features(x)            # (B, FEATURE_DIM, 7, 7)
        features = self.avgpool(features)      # (B, FEATURE_DIM, 1, 1)
        features = torch.flatten(features, 1)  # (B, FEATURE_DIM)
        pose     = self.pose_head(features)    # (B, OUTPUT_DIM)
        return pose
