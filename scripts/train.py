#!/usr/bin/env python3
"""
Main training script for the PoseNet visual localization model.

Usage:
    python3 scripts/train.py

This script:
    1. Loads config from configs/default.yaml.
    2. Splits poses.csv into train/val/test CSVs (70% / 15% / 15%) — time-ordered.
    3. Creates PoseDataset and DataLoader objects.
    4. Saves pose_stats to checkpoints/pose_stats.json (mandatory for inference).
    5. Instantiates PoseNet and PoseLoss.
    6. Runs training via Trainer.fit().

INPUT:
    configs/default.yaml — all hyperparameters.
    data/raw/poses.csv   — ground truth poses.
    data/raw/images/     — source images.

OUTPUT:
    checkpoints/best_model.pth     — model with lowest val loss.
    checkpoints/last_model.pth     — model from final epoch.
    checkpoints/pose_stats.json    — pose normalization statistics (mandatory).
    outputs/logs/                  — TensorBoard event files.

CẦN ĐẠT:
    - pose_stats.json MUST be saved after training (AGENTS.md §4.1).
    - Data split must NOT shuffle — time-series ordering preserved (AGENTS.md §4.2).
    - Gradient clipping and early stopping enforced via Trainer (AGENTS.md §5.2, §5.5).
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

# Add project root to sys.path so src.* imports work
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset.pose_dataset import PoseDataset
from src.models.pose_net import PoseNet
from src.training.losses import PoseLoss
from src.training.trainer import Trainer


# ─── Helpers ──────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.

    INPUT:  seed (int) — seed value from config.
    OUTPUT: None.
    CẦN ĐẠT: Deterministic behavior across runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_csv(poses_csv: Path, output_dir: Path) -> tuple:
    """Split poses.csv into train/val/test CSV files without shuffling.

    INPUT:
        poses_csv  (Path): Path to data/raw/poses.csv.
        output_dir (Path): Directory to write train.csv, val.csv, test.csv.

    OUTPUT:
        Tuple[Path, Path, Path]: Paths to (train_csv, val_csv, test_csv).

    CẦN ĐẠT:
        - Split ratio: 70% / 15% / 15% (AGENTS.md §4.2).
        - NO shuffling — data is a time-series, shuffling causes data leakage.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    with poses_csv.open(newline="", encoding="utf-8") as f:
        lines = f.readlines()

    header      = lines[0]
    data_lines  = lines[1:]
    n           = len(data_lines)

    train_end = int(0.70 * n)
    val_end   = train_end + int(0.15 * n)

    splits = {
        "train": data_lines[:train_end],
        "val":   data_lines[train_end:val_end],
        "test":  data_lines[val_end:],
    }

    paths = {}
    for name, rows in splits.items():
        csv_path = output_dir / f"{name}.csv"
        with csv_path.open("w", encoding="utf-8") as f:
            f.write(header)
            f.writelines(rows)
        print(f"  {name:5s}: {len(rows):5d} samples → {csv_path}")
        paths[name] = csv_path

    return paths["train"], paths["val"], paths["test"]


def save_pose_stats(pose_stats: dict, checkpoint_dir: Path) -> None:
    """Save pose normalization statistics to JSON for inference use.

    INPUT:
        pose_stats     (dict): {'mean': np.ndarray, 'std': np.ndarray}.
        checkpoint_dir (Path): Destination directory.

    OUTPUT: None — file written to checkpoint_dir/pose_stats.json.

    CẦN ĐẠT:
        - Must be saved AFTER fitting the train dataset (AGENTS.md §4.1).
        - Val and test inference MUST load this file for correct denormalization.
    """
    stats_path = checkpoint_dir / "pose_stats.json"
    with stats_path.open("w") as f:
        json.dump(
            {
                "mean": pose_stats["mean"].tolist(),
                "std":  pose_stats["std"].tolist(),
            },
            f,
            indent=2,
        )
    print(f"  pose_stats.json saved → {stats_path}")


def validate_dataset(images_dir: Path, poses_csv: Path) -> None:
    """Run pre-training dataset validation checks.

    INPUT:
        images_dir (Path): Directory containing raw images.
        poses_csv  (Path): poses.csv file to validate.

    OUTPUT: None — raises RuntimeError if validation fails.

    CẦN ĐẠT:
        - No missing images (AGENTS.md §4.3).
        - No NaN values in poses.csv (AGENTS.md §4.3).
    """
    import csv
    import math

    print("Running dataset validation checks...")

    with poses_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            # Check image file exists
            img_path = images_dir / row["filename"].strip()
            if not img_path.is_file():
                raise RuntimeError(f"Missing image at row {i+1}: {img_path}")

            # Check no NaN in poses
            for col in ["tx", "ty", "tz", "rx", "ry", "rz"]:
                val = float(row[col])
                if math.isnan(val) or math.isinf(val):
                    raise RuntimeError(
                        f"NaN/Inf detected in {col} at row {i+1}: {row['filename']}"
                    )

    print("  ✓ No missing images.")
    print("  ✓ No NaN/Inf in poses.csv.")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    """Entry point — loads config, builds datasets, trains model.

    INPUT:  configs/default.yaml
    OUTPUT: checkpoints/, outputs/logs/
    CẦN ĐẠT:
        - All hyperparameters sourced from config (no magic numbers).
        - pose_stats.json saved before Trainer.fit() returns.
    """
    # ── Load config ───────────────────────────────────────────────────────────
    config_path = Path("configs/default.yaml")
    with config_path.open() as f:
        config = yaml.safe_load(f)

    # ── Reproducibility ───────────────────────────────────────────────────────
    set_seed(config.get("seed", 42))

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_dir       = Path(config.get("data_dir", "data/raw"))
    images_dir     = data_dir / "images"
    poses_csv      = data_dir / "poses.csv"
    checkpoint_dir = Path(config.get("checkpoint_dir", "checkpoints"))
    log_dir        = Path(config.get("log_dir", "outputs/logs"))
    split_dir      = data_dir / "splits"     # Temporary CSV split files

    batch_size  = config.get("batch_size",  32)
    num_workers = config.get("num_workers",  4)

    # ── Pre-training validation ───────────────────────────────────────────────
    print("=" * 70)
    print("STEP 1: Dataset Validation")
    print("=" * 70)
    validate_dataset(images_dir, poses_csv)

    # ── Split CSV ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 2: Splitting dataset (70% / 15% / 15%) — no shuffle")
    print("=" * 70)
    train_csv, val_csv, test_csv = split_csv(poses_csv, split_dir)

    # ── Build Datasets ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 3: Building PoseDataset objects")
    print("=" * 70)

    clahe_clip = config.get("clahe_clip", 2.0)
    gamma      = config.get("gamma", 1.0)
    use_clahe  = config.get("use_clahe", True)

    use_white_balance = config.get("use_white_balance", False)
    use_color_jitter  = config.get("use_color_jitter", True)

    # Train dataset computes pose_stats internally
    train_dataset = PoseDataset(
        images_dir=images_dir,
        csv_path=train_csv,
        split="train",
        use_clahe=use_clahe,
        clahe_clip=clahe_clip,
        gamma=gamma,
        use_white_balance=use_white_balance,
        use_color_jitter=use_color_jitter,
    )
    pose_stats = train_dataset.get_pose_stats()

    # Val and test use the SAME pose_stats to prevent leakage
    val_dataset = PoseDataset(
        images_dir=images_dir,
        csv_path=val_csv,
        split="val",
        pose_stats=pose_stats,
        use_clahe=use_clahe,
        clahe_clip=clahe_clip,
        gamma=gamma,
        use_white_balance=use_white_balance,
        use_color_jitter=False,  # Val set doesn't use color jitter
    )
    test_dataset = PoseDataset(
        images_dir=images_dir,
        csv_path=test_csv,
        split="test",
        pose_stats=pose_stats,
        use_clahe=use_clahe,
        clahe_clip=clahe_clip,
        gamma=gamma,
        use_white_balance=use_white_balance,
        use_color_jitter=False,  # Test set doesn't use color jitter
    )

    print(
        f"  Dataset sizes: train={len(train_dataset)} | "
        f"val={len(val_dataset)} | test={len(test_dataset)}"
    )

    # Save pose_stats immediately after train_dataset is built (AGENTS.md §4.1)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_pose_stats(pose_stats, checkpoint_dir)

    # ── DataLoaders ───────────────────────────────────────────────────────────
    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,           # OK to shuffle within DataLoader — ordering preserved at split
            num_workers=num_workers,
            pin_memory=True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }

    # ── Model ─────────────────────────────────────────────────────────────────
    backbone_name = config.get("backbone", "resnet34")
    print("\n" + "=" * 70)
    print(f"STEP 4: Building PoseNet model ({backbone_name} backbone)")
    print("=" * 70)
    dropout_rate = config.get("dropout_rate", 0.5)
    hidden_dim   = config.get("hidden_dim", 512)
    freeze_ratio = config.get("freeze_ratio", 0.5)
    model = PoseNet(
        backbone_name=backbone_name,
        dropout_rate=dropout_rate,
        hidden_dim=hidden_dim,
        freeze_ratio=freeze_ratio
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params : {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    # ── Loss ──────────────────────────────────────────────────────────────────
    beta_loss = config.get("beta_loss", 500.0)
    loss_type = config.get("loss_type", "learnable")
    criterion = PoseLoss(beta=beta_loss, loss_type=loss_type)
    print(f"  PoseLoss mode    : {loss_type} (beta={beta_loss})")

    # ── Trainer ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 5: Starting Training")
    print("=" * 70)
    trainer = Trainer(
        model=model,
        loaders=loaders,
        pose_loss=criterion,
        config=config,
        checkpoint_dir=str(checkpoint_dir),
        log_dir=str(log_dir),
    )

    num_epochs          = config.get("num_epochs", 100)
    early_stop_patience = config.get("early_stop_patience", 15)

    trainer.fit(num_epochs=num_epochs, early_stop_patience=early_stop_patience)

    print("\nDone. Artifacts:")
    print(f"  checkpoints/ → best_model.pth, last_model.pth, pose_stats.json")
    print(f"  {log_dir}    → TensorBoard logs (run: tensorboard --logdir {log_dir})")


if __name__ == "__main__":
    main()
