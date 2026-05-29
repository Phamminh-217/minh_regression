"""
PoseNet model definition for indoor markerless visual localization.

Architecture:
    Backbone (ResNet34 or MobileNetV2 pretrained on ImageNet) + multi-branch regression head.
    The backbone bottom freeze_ratio fraction of layers are frozen.
    The regression head is split into two specialized branches:
      1. Translation Head: predicts 3D coordinates [tx, ty, tz]
      2. Rotation Head: predicts orientation [rx, ry, rz]

INPUT:  RGB image tensor (B, 3, 224, 224)
OUTPUT: Normalized 6-DOF pose tensor (B, 6) -> [tx_n, ty_n, tz_n, rx_n, ry_n, rz_n]

CẦN ĐẠT:
    - Output is a normalized pose (denormalize using pose_stats at inference time).
    - Support both MobileNetV2 and ResNet34 backbones.
    - All magic numbers replaced with named constants or configuration.
    - Comment shapes for all intermediate tensors (AGENTS.md §2.3).
"""

import torch
import torch.nn as nn
from torchvision import models


OUTPUT_DIM  = 6     # 6-DOF output dimension (3 for trans, 3 for rot)


class PoseNet(nn.Module):
    """Predict 6-DOF pose from a single RGB image.

    Architecture:
        Backbone (pretrained, bottom freeze_ratio layers frozen)
            ↓ feature vector (FEATURE_DIM,)
        Dual-branch regression head (LayerNorm + GELU + Dropout + Linear)
            ├── Branch 1: Translation Head -> (B, 3)
            └── Branch 2: Rotation Head    -> (B, 3)
            ↓ Concatenate
        Final Pose Tensor -> (B, 6)

    INPUT:
        backbone_name(str): "resnet34" or "mobilenet_v2". Default "resnet34".
        dropout_rate (float): Dropout probability for the regression branches. Default 0.5.
        hidden_dim   (int): Hidden dimension size for the FC layers. Default 512.
        freeze_ratio (float): Fraction of backbone parameters to freeze. Default 0.5.
    """

    def __init__(
        self,
        backbone_name: str = "resnet34",
        dropout_rate: float = 0.5,
        hidden_dim: int = 512,
        freeze_ratio: float = 0.5,
    ) -> None:
        super().__init__()

        self.freeze_ratio = freeze_ratio
        self.hidden_dim   = hidden_dim

        # Load pretrained backbone from ImageNet
        if backbone_name == "resnet34":
            resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
            # Remove FC layer and AvgPool (we add our own adaptive pool)
            modules = list(resnet.children())[:-2] 
            self.features = nn.Sequential(*modules)
            self.feature_dim = 512
        elif backbone_name == "mobilenet_v2":
            mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
            self.features = mobilenet.features
            self.feature_dim = 1280
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze the bottom freeze_ratio fraction of backbone layers
        all_params   = list(self.features.parameters())
        freeze_count = int(len(all_params) * self.freeze_ratio)
        for i, param in enumerate(all_params):
            param.requires_grad = i >= freeze_count         # freeze bottom layers

        # Branch 1: Specialized Translation Regressor Head (X, Y, Z)
        self.translation_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.hidden_dim, 3),                  # 3-DOF translation: tx, ty, tz
        )

        # Branch 2: Specialized Rotation Regressor Head (Roll, Pitch, Yaw)
        self.rotation_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.hidden_dim, 3),                  # 3-DOF rotation: rx, ry, rz
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        INPUT:
            x (torch.Tensor): (B, 3, 224, 224) — normalized RGB images.
        OUTPUT:
            pose (torch.Tensor): (B, 6) — normalized pose predictions.
        CẦN ĐẠT:
            - Tensor shapes must match comments exactly (AGENTS.md §2.3).
        """
        features = self.features(x)            # (B, FEATURE_DIM, H, W)
        features = self.avgpool(features)      # (B, FEATURE_DIM, 1, 1)
        features = torch.flatten(features, 1)  # (B, FEATURE_DIM)
        
        # Dual-branch forward propagation
        trans_pred = self.translation_head(features)  # (B, 3)
        rot_pred   = self.rotation_head(features)      # (B, 3)

        # Concatenate back to form full 6-DOF pose
        pose = torch.cat([trans_pred, rot_pred], dim=1)  # (B, 6)
        
        return pose
