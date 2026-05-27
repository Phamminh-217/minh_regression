#!/usr/bin/env python3
"""
Convert Microsoft 7-Scenes Chess dataset to the project structure:

regression_model/
└── data/
    ├── raw/
    │   ├── images/
    │   │   ├── img_000001.jpg
    │   │   ├── img_000002.jpg
    │   │   └── ...
    │   └── poses.csv
    └── processed/
        └── images/

Expected input structure, for example:

chess/
├── seq-01/
│   ├── frame-000000.color.png
│   ├── frame-000000.depth.png
│   ├── frame-000000.pose.txt
│   └── ...
├── seq-02/
├── TrainSplit.txt
└── TestSplit.txt

Output poses.csv format:

image_name,tx,ty,tz,rx,ry,rz,sequence,source_image,source_pose

Where:
- tx, ty, tz are translation values from the 4x4 pose matrix
- rx, ry, rz are roll, pitch, yaw in radians
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from PIL import Image


def rotation_matrix_to_euler_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert rotation matrix to Euler angles using XYZ convention:
    roll  = rotation around X
    pitch = rotation around Y
    yaw   = rotation around Z

    Returns:
        roll, pitch, yaw in radians.
    """
    if R.shape != (3, 3):
        raise ValueError(f"Expected R shape (3, 3), got {R.shape}")

    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0

    return roll, pitch, yaw


def load_pose_matrix(pose_path: Path) -> np.ndarray:
    """
    Load a 7-Scenes pose file.

    The pose is usually a 4x4 camera-to-world homogeneous matrix.
    Some datasets may store 3x4, in which case [0, 0, 0, 1] is appended.
    """
    T = np.loadtxt(pose_path, dtype=np.float64)

    if T.shape == (3, 4):
        T = np.vstack([T, np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)])

    if T.shape != (4, 4):
        raise ValueError(f"Invalid pose shape {T.shape} in {pose_path}")

    if not np.all(np.isfinite(T)):
        raise ValueError(f"Pose contains NaN or Inf values: {pose_path}")

    return T


def iter_sequence_dirs(chess_dir: Path) -> Iterable[Path]:
    seq_dirs = sorted([p for p in chess_dir.iterdir() if p.is_dir() and p.name.startswith("seq-")])
    if not seq_dirs:
        raise FileNotFoundError(
            f"No seq-* folders found in {chess_dir}. "
            "Please pass the path to the extracted 7-Scenes chess folder."
        )
    return seq_dirs


def convert_image_to_jpg(src_image: Path, dst_image: Path, quality: int = 95) -> None:
    """
    Convert image to RGB JPG.

    7-Scenes color images are PNG. The user's project structure uses .jpg names,
    so this script converts them to .jpg.
    """
    with Image.open(src_image) as img:
        img = img.convert("RGB")
        img.save(dst_image, "JPEG", quality=quality)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Microsoft 7-Scenes Chess dataset to indoor-visual-localization/data/raw format."
    )
    parser.add_argument(
        "--chess_dir",
        type=str,
        required=True,
        help="Path to extracted Microsoft 7-Scenes chess folder, e.g. /path/to/chess",
    )
    parser.add_argument(
        "--project_dir",
        type=str,
        required=True,
        help="Path to your indoor-visual-localization project folder.",
    )
    parser.add_argument(
        "--start_index",
        type=int,
        default=1,
        help="Starting index for generated image names. Default: 1",
    )
    parser.add_argument(
        "--copy_as_png",
        action="store_true",
        help="Keep images as PNG instead of converting to JPG.",
    )
    parser.add_argument(
        "--skip_invalid_pose",
        action="store_true",
        help="Skip frames with invalid pose instead of stopping.",
    )
    args = parser.parse_args()

    chess_dir = Path(args.chess_dir).expanduser().resolve()
    project_dir = Path(args.project_dir).expanduser().resolve()

    if not chess_dir.exists():
        raise FileNotFoundError(f"Chess dataset folder not found: {chess_dir}")

    raw_dir = project_dir / "data" / "raw"
    raw_images_dir = raw_dir / "images"
    processed_images_dir = project_dir / "data" / "processed" / "images"

    raw_images_dir.mkdir(parents=True, exist_ok=True)
    processed_images_dir.mkdir(parents=True, exist_ok=True)

    poses_csv = raw_dir / "poses.csv"

    rows = []
    image_index = args.start_index

    for seq_dir in iter_sequence_dirs(chess_dir):
        color_images = sorted(seq_dir.glob("*.color.png"))

        if not color_images:
            print(f"[WARN] No color images found in {seq_dir}")
            continue

        for color_path in color_images:
            pose_path = color_path.with_name(color_path.name.replace(".color.png", ".pose.txt"))

            if not pose_path.exists():
                print(f"[WARN] Missing pose file for {color_path.name}: {pose_path}")
                continue

            try:
                T = load_pose_matrix(pose_path)
            except Exception as exc:
                if args.skip_invalid_pose:
                    print(f"[WARN] Skipping invalid pose: {pose_path} | {exc}")
                    continue
                raise

            R = T[:3, :3]
            t = T[:3, 3]
            roll, pitch, yaw = rotation_matrix_to_euler_xyz(R)

            if args.copy_as_png:
                output_name = f"img_{image_index:06d}.png"
                output_path = raw_images_dir / output_name
                shutil.copy2(color_path, output_path)
            else:
                output_name = f"img_{image_index:06d}.jpg"
                output_path = raw_images_dir / output_name
                convert_image_to_jpg(color_path, output_path)

            rows.append({
                "image_name": output_name,
                "tx": f"{t[0]:.9f}",
                "ty": f"{t[1]:.9f}",
                "tz": f"{t[2]:.9f}",
                "rx": f"{roll:.9f}",
                "ry": f"{pitch:.9f}",
                "rz": f"{yaw:.9f}",
                "sequence": seq_dir.name,
                "source_image": str(color_path.relative_to(chess_dir)),
                "source_pose": str(pose_path.relative_to(chess_dir)),
            })

            image_index += 1

    if not rows:
        raise RuntimeError("No valid image-pose pairs were converted.")

    fieldnames = [
        "image_name",
        "tx",
        "ty",
        "tz",
        "rx",
        "ry",
        "rz",
        "sequence",
        "source_image",
        "source_pose",
    ]

    with poses_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("Conversion completed.")
    print(f"Converted frames : {len(rows)}")
    print(f"Images saved to  : {raw_images_dir}")
    print(f"Pose CSV saved to: {poses_csv}")
    print()
    print("CSV columns:")
    print(",".join(fieldnames))


if __name__ == "__main__":
    main()
