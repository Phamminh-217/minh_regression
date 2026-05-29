#!/usr/bin/env python3
"""
Evaluation and trajectory plotting script for the PoseNet visual localization model.

Usage:
    python3 scripts/evaluate.py

This script:
    1. Loads configuration parameters from configs/default.yaml.
    2. Builds test dataset and loader using the pre-calculated pose_stats.json.
    3. Loads the best model from checkpoints/best_model.pth.
    4. Performs model inference and denormalizes predictions.
    5. Computes quantitative metrics (MAE, RMSE, ATE) and logs them to JSON.
    6. Plots a comparison of Predicted vs Ground Truth trajectory.

CẦN ĐẠT:
    - Automatically adds project root to sys.path.
    - Saves metrics.json in outputs/results/metrics.json.
    - Saves trajectory_2d.png in outputs/plots/trajectory_2d.png.
    - Accurately prints ATE mean and other metrics.
"""

import json
import os
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

# Add project root to sys.path so src.* imports work
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dataset.pose_dataset import PoseDataset
from src.models.pose_net import PoseNet
from src.evaluation.metrics import compute_pose_errors, inference_on_dataset
from src.evaluation.visualize import plot_trajectory_2d


def main() -> None:
    # ── Load config ───────────────────────────────────────────────────────────
    config_path = Path("configs/default.yaml")
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open() as f:
        config = yaml.safe_load(f)

    # ── Path preparation ──────────────────────────────────────────────────────
    data_dir = Path(config.get("data_dir", "data/raw"))
    images_dir = data_dir / "images"
    checkpoint_dir = Path(config.get("checkpoint_dir", "checkpoints"))
    log_dir = Path(config.get("log_dir", "outputs/logs"))

    # Output paths
    output_results_dir = Path("outputs/results")
    output_plots_dir = Path("outputs/plots")
    output_results_dir.mkdir(parents=True, exist_ok=True)
    output_plots_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_results_dir / "metrics.json"
    plot_path = output_plots_dir / "trajectory_2d.png"

    # ── Load pose stats ───────────────────────────────────────────────────────
    stats_path = checkpoint_dir / "pose_stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(
            f"Mandatory pose normalization statistics not found at: {stats_path}. "
            f"Please run scripts/train.py first."
        )

    with stats_path.open() as f:
        pose_stats = json.load(f)

    print("Successfully loaded pose_stats.json.")

    # ── Create Test Dataset & DataLoader ──────────────────────────────────────
    # Test CSV splits generated in data/raw/splits/test.csv
    test_csv = data_dir / "splits" / "test.csv"
    if not test_csv.is_file():
        # Fallback if splits do not exist, run a time-based split manually
        print(f"Split file {test_csv} not found. Re-creating splits...")
        poses_csv = data_dir / "poses.csv"
        split_dir = data_dir / "splits"
        split_dir.mkdir(parents=True, exist_ok=True)

        with poses_csv.open(newline="", encoding="utf-8") as f:
            lines = f.readlines()

        header = lines[0]
        data_lines = lines[1:]
        n = len(data_lines)
        val_end = int(0.70 * n) + int(0.15 * n)

        test_lines = data_lines[val_end:]
        with test_csv.open("w", encoding="utf-8") as f:
            f.write(header)
            f.writelines(test_lines)

    clahe_clip = config.get("clahe_clip", 2.0)
    gamma = config.get("gamma", 1.0)
    use_clahe = config.get("use_clahe", True)

    use_white_balance = config.get("use_white_balance", False)
    test_dataset = PoseDataset(
        images_dir=images_dir,
        csv_path=test_csv,
        split="test",
        pose_stats=pose_stats,
        use_clahe=use_clahe,
        clahe_clip=clahe_clip,
        gamma=gamma,
        use_white_balance=use_white_balance,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        pin_memory=True,
    )

    print(f"Loaded test dataset: {len(test_dataset)} samples.")

    # ── Model definition and weight loading ────────────────────────────────────
    dropout_rate = config.get("dropout_rate", 0.5)
    hidden_dim   = config.get("hidden_dim", 256)
    freeze_ratio = config.get("freeze_ratio", 0.7)
    model = PoseNet(
        dropout_rate=dropout_rate,
        hidden_dim=hidden_dim,
        freeze_ratio=freeze_ratio
    )
    best_model_path = checkpoint_dir / "best_model.pth"
    if not best_model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {best_model_path}")

    checkpoint = torch.load(best_model_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    best_epoch = checkpoint.get("epoch", -1)
    best_val_loss = checkpoint.get("val_loss", -1.0)
    print(
        f"Loaded best model weights from epoch {best_epoch} (val_loss={best_val_loss:.4f})."
    )

    # ── Config device ──────────────────────────────────────────────────────────
    device_cfg = config.get("device")
    if device_cfg in ["cpu", "cuda", "gpu"]:
        chosen_device = "cuda" if device_cfg == "gpu" else device_cfg
    else:
        chosen_device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(chosen_device)
    print(f"Running evaluation inference on device: {device}")

    # ── Inference ──────────────────────────────────────────────────────────────
    print("Running inference on test dataset...")
    pred_poses, gt_poses = inference_on_dataset(
        model, test_loader, pose_stats, device=chosen_device
    )

    # ── Compute quantitative metrics ───────────────────────────────────────────
    print("Computing quantitative evaluation metrics...")
    metrics = compute_pose_errors(pred_poses, gt_poses)

    # Include additional metadata into metrics output
    metrics["epoch_best"] = best_epoch
    metrics["val_loss_best"] = float(best_val_loss)

    # Save to JSON file
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved quantitative metrics → {metrics_path}")

    # ── Plot trajectory ────────────────────────────────────────────────────────
    print("Plotting trajectory comparisons...")
    plot_trajectory_2d(pred_poses, gt_poses, save_path=str(plot_path))

    # ── Export CSV for detailed comparison ─────────────────────────────────────
    comparison_csv_path = output_results_dir / "predictions_vs_gt.csv"
    print(f"Exporting comparison table to CSV...")
    import pandas as pd
    
    # Read original test filenames to align in the CSV
    test_df = pd.read_csv(test_csv)
    filenames = test_df["filename"].values[:len(pred_poses)]
    
    # Construct comparison DataFrame
    comparison_data = {
        "filename": filenames,
        "gt_tx": gt_poses[:, 0],
        "pred_tx": pred_poses[:, 0],
        "gt_ty": gt_poses[:, 1],
        "pred_ty": pred_poses[:, 1],
        "gt_tz": gt_poses[:, 2],
        "pred_tz": pred_poses[:, 2],
        "gt_rx": gt_poses[:, 3],
        "pred_rx": pred_poses[:, 3],
        "gt_ry": gt_poses[:, 4],
        "pred_ry": pred_poses[:, 4],
        "gt_rz": gt_poses[:, 5],
        "pred_rz": pred_poses[:, 5]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f"Saved predictions comparison CSV → {comparison_csv_path}")

    # ── Print Report to Console ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EVALUATION REPORT (TEST SET)")
    print("=" * 70)
    print(f"ATE (Absolute Trajectory Error) Mean : {metrics['ATE_mean']:.4f} m")
    print(f"ATE (Absolute Trajectory Error) Std  : {metrics['ATE_std']:.4f} m")
    print(f"ATE (Absolute Trajectory Error) Max  : {metrics['ATE_max']:.4f} m")
    print("-" * 70)
    print(
        f"Translation MAE: tx={metrics['MAE_tx']:.4f}m | ty={metrics['MAE_ty']:.4f}m | tz={metrics['MAE_tz']:.4f}m"
    )
    print(
        f"Translation RMSE: tx={metrics['RMSE_tx']:.4f}m | ty={metrics['RMSE_ty']:.4f}m | tz={metrics['RMSE_tz']:.4f}m"
    )
    print("-" * 70)
    print(
        f"Rotation MAE   : rx={metrics['MAE_rx']:.4f}rad | ry={metrics['MAE_ry']:.4f}rad | rz={metrics['MAE_rz']:.4f}rad"
    )
    print(
        f"Rotation RMSE  : rx={metrics['RMSE_rx']:.4f}rad | ry={metrics['RMSE_ry']:.4f}rad | rz={metrics['RMSE_rz']:.4f}rad"
    )
    print("=" * 70)

    # Simple check according to AGENTS.md §6.3
    passed_ate = metrics["ATE_mean"] < 0.3
    passed_rot = (
        metrics["MAE_rx"] < 0.2 and metrics["MAE_ry"] < 0.2 and metrics["MAE_rz"] < 0.2
    )

    print("System acceptability checks (AGENTS.md §6.3):")
    print(
        f"  - ATE mean < 0.3m?            {'✓ PASS' if passed_ate else '✗ FAIL'}"
    )
    print(
        f"  - Rotation MAE < 0.2 rad?    {'✓ PASS' if passed_rot else '✗ FAIL'}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
