"""
Evaluation metrics for the PoseNet visual localization model.

This module computes:
    - Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) per pose axis.
    - Absolute Trajectory Error (ATE) mean, std, and max.
    - Runs denormalized inference on PyTorch DataLoaders.

INPUT:
    pred_poses — numpy array (N, 6) of predictions in real-world units (meters, radians).
    gt_poses   — numpy array (N, 6) of ground truths in real-world units.

OUTPUT:
    dict containing calculated MAE, RMSE, and ATE metrics.

CẦN ĐẠT:
    - Metrics calculated accurately.
    - Mean ATE and MAE values correctly output to dict for JSON serialization.
"""

import numpy as np
import torch
from typing import Tuple, Dict


def compute_pose_errors(pred_poses: np.ndarray, gt_poses: np.ndarray) -> Dict[str, float]:
    """Calculate MAE, RMSE, and ATE metrics between predicted and ground truth poses.

    INPUT:
        pred_poses (np.ndarray): Shape (N, 6), columns: [tx, ty, tz, rx, ry, rz]
        gt_poses   (np.ndarray): Shape (N, 6), same columns as pred_poses

    OUTPUT:
        Dict[str, float]: Standard pose regression metrics.

    CẦN ĐẠT:
        - Accurately compute differences.
        - Translation unit: meters.
        - Rotation unit: radians.
    """
    errors = pred_poses - gt_poses
    labels = ["tx", "ty", "tz", "rx", "ry", "rz"]
    metrics = {}

    for i, label in enumerate(labels):
        metrics[f"MAE_{label}"] = float(np.mean(np.abs(errors[:, i])))
        metrics[f"RMSE_{label}"] = float(np.sqrt(np.mean(errors[:, i] ** 2)))

    # ATE (Absolute Trajectory Error) - L2 norm of the translation errors per frame
    trans_errors = np.linalg.norm(errors[:, :3], axis=1)
    metrics["ATE_mean"] = float(np.mean(trans_errors))
    metrics["ATE_std"] = float(np.std(trans_errors))
    metrics["ATE_max"] = float(np.max(trans_errors))

    return metrics


def inference_on_dataset(
    model, dataloader, pose_stats: dict, device: str = "cpu"
) -> Tuple[np.ndarray, np.ndarray]:
    """Run model inference across a full dataloader and denormalize predictions.

    INPUT:
        model: PyTorch model instance (PoseNet).
        dataloader: PyTorch DataLoader containing PoseDataset batches.
        pose_stats (dict): Loaded dictionary containing 'mean' and 'std' for pose normalization.
        device (str): Device to run computation on ("cpu", "cuda").

    OUTPUT:
        Tuple[np.ndarray, np.ndarray]: (pred_poses, gt_poses) in real units.

    CẦN ĐẠT:
        - Set model to evaluation mode.
        - Apply no-gradient computation context.
        - Correctly restore original scaling using stats: pose_real = pose_norm * std + mean.
    """
    model.eval()
    model.to(device)

    all_pred = []
    all_gt = []

    mean = torch.tensor(pose_stats["mean"], device=device)
    std = torch.tensor(pose_stats["std"], device=device)

    with torch.no_grad():
        for images, poses_norm in dataloader:
            images = images.to(device)
            poses_norm = poses_norm.to(device)

            pred_norm = model(images)

            # Denormalize
            pred_real = pred_norm * std + mean
            gt_real = poses_norm * std + mean

            all_pred.append(pred_real.cpu().numpy())
            all_gt.append(gt_real.cpu().numpy())

    return np.vstack(all_pred), np.vstack(all_gt)
