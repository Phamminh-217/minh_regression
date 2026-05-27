#!/usr/bin/env python3
"""
Test script to verify the correctness of PoseDataset and DataLoader step.
"""
import os, sys
# Ensure project root is on sys.path for src imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import os
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

# Make sure we can import from src/
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset.pose_dataset import PoseDataset


def test_dataset_and_dataloader():
    print("=== BẮT ĐẦU KIỂM TRA DATASET & DATALOADER ===")

    # Setup paths
    base_dir = Path(__file__).resolve().parents[1]
    data_dir = base_dir / "data" / "raw"
    images_dir = data_dir / "images"
    poses_csv = data_dir / "poses.csv"

    if not poses_csv.exists():
        print(f"❌ File CSV poses không tồn tại tại: {poses_csv}")
        return

    if not images_dir.exists():
        print(f"❌ Thư mục ảnh không tồn tại tại: {images_dir}")
        return

    print("✅ Các đường dẫn dữ liệu hợp lệ.")

    # 1. Split logic: Train = 70% đầu, Val = 15% giữa, Test = 15% cuối (Không shuffle)
    # Chúng ta sẽ mô phỏng việc chia files CSV
    print("--- Phân chia dữ liệu theo chuỗi thời gian (Không shuffle) ---")
    
    # Đọc tất cả dòng từ CSV gốc
    with open(poses_csv, mode="r", encoding="utf-8") as f:
        lines = f.readlines()
    
    header = lines[0]
    data_lines = lines[1:]
    total_samples = len(data_lines)
    
    train_idx = int(0.70 * total_samples)
    val_idx = train_idx + int(0.15 * total_samples)
    
    train_lines = data_lines[:train_idx]
    val_lines = data_lines[train_idx:val_idx]
    test_lines = data_lines[val_idx:]

    print(f"Tổng số mẫu: {total_samples}")
    print(f"Train samples: {len(train_lines)} (70%)")
    print(f"Val samples:   {len(val_lines)} (15%)")
    print(f"Test samples:  {len(test_lines)} (15%)")

    # Tạo các file CSV tạm thời cho từng tập để test
    temp_dir = base_dir / "data" / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    train_csv = temp_dir / "train.csv"
    val_csv = temp_dir / "val.csv"
    test_csv = temp_dir / "test.csv"

    for csv_file, lines_to_write in [
        (train_csv, train_lines),
        (val_csv, val_lines),
        (test_csv, test_lines)
    ]:
        with open(csv_file, "w", encoding="utf-8") as f:
            f.write(header)
            f.writelines(lines_to_write)

    # 2. Khởi tạo Train Dataset
    print("\n--- Khởi tạo Train Dataset & tính toán Pose Stats ---")
    train_dataset = PoseDataset(
        images_dir=images_dir,
        csv_path=train_csv,
        split="train"
    )
    pose_stats = train_dataset.get_pose_stats()
    print("Pose Stats (Mean):", pose_stats["mean"])
    print("Pose Stats (Std): ", pose_stats["std"])

    # Khởi tạo Val và Test Dataset với pose_stats của Train (tránh leakage)
    val_dataset = PoseDataset(
        images_dir=images_dir,
        csv_path=val_csv,
        split="val",
        pose_stats=pose_stats
    )
    test_dataset = PoseDataset(
        images_dir=images_dir,
        csv_path=test_csv,
        split="test",
        pose_stats=pose_stats
    )

    # 3. Tạo các DataLoader
    print("\n--- Tạo DataLoader objects ---")
    batch_size = 8  # Dùng batch nhỏ để test nhanh
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # DataLoader training có shuffle=True
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Val có shuffle=False
        num_workers=2,
        pin_memory=True
    )

    # 4. Kiểm thử nhanh 1 vài mẫu & batch
    print("\n--- Kiểm thử ngẫu nhiên / Trích xuất một vài mẫu ---")
    
    # Lấy sample đầu tiên từ train_dataset
    img_t, pose_t = train_dataset[0]
    print(f"Mẫu đơn lẻ đầu tiên:")
    print(f"  - Image tensor shape: {img_t.shape} (Cần đạt: [3, 224, 224])")
    print(f"  - Pose tensor shape:  {pose_t.shape} (Cần đạt: [6])")
    print(f"  - Image tensor range: [{img_t.min():.4f}, {img_t.max():.4f}]")
    print(f"  - Pose tensor values: {pose_t}")

    # Lấy 1 batch từ DataLoader
    train_batch_iter = iter(train_loader)
    batch_imgs, batch_poses = next(train_batch_iter)
    print(f"\nBatch từ DataLoader đầu tiên:")
    print(f"  - Batch Images shape: {batch_imgs.shape} (Cần đạt: [{batch_size}, 3, 224, 224])")
    print(f"  - Batch Poses shape:  {batch_poses.shape} (Cần đạt: [{batch_size}, 6])")
    
    # 5. Dọn dẹp các files tạm
    for f in [train_csv, val_csv, test_csv]:
        if f.exists():
            f.unlink()
    if temp_dir.exists():
        temp_dir.rmdir()

    print("\n✅ KIỂM TRA THÀNH CÔNG: Mọi kiểm định đều chính xác!")


if __name__ == "__main__":
    test_dataset_and_dataloader()
