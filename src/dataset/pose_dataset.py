# """
# PoseDataset
#
# A PyTorch Dataset for loading image‑pose pairs for indoor markerless visual localization.
#
# INPUT:
#   - `images_dir` (Path or str): Directory containing processed/raw RGB images.
#   - `csv_path`   (Path or str): CSV file with columns `filename, tx, ty, tz, rx, ry, rz`.
#   - `transform`  (callable, optional): torchvision transform applied to each image.
#   - `split`      (str, optional): Identifier for the dataset split (e.g., 'train', 'val', 'test').
#   - `pose_stats` (dict, optional): Mean and standard deviation of training set poses.
#
# OUTPUT:
#   - ``__getitem__(idx)`` returns a tuple ``(image_tensor, pose_tensor)`` where:
#       * ``image_tensor`` – FloatTensor of shape ``(3, 224, 224)`` (RGB, normalized).
#       * ``pose_tensor``  – FloatTensor of shape ``(6,)`` representing
#         normalized ``[tx, ty, tz, rx, ry, rz]``.
#
# CẦN ĐẠT:
#   - Load images using OpenCV or PIL.
#   - Apply the predefined preprocessing pipeline BGR → CLAHE (kênh L trong LAB) → Gamma → RGB → Resize → Normalize.
#   - Normalize the regression targets (poses) using training set stats.
#   - Preserve the exact pose ordering from ``poses.csv`` without shuffling.
# """

import csv
import pathlib
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Union

import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

from src.preprocessing.lighting import preprocess_image
from src.preprocessing.transforms import get_train_transforms, get_val_transforms


class PoseDataset(Dataset):
    """PyTorch Dataset that yields ``(image, pose)`` pairs.

    INPUT:
        images_dir (Path | str): Directory with image files.
        csv_path   (Path | str): CSV file containing ``filename, tx, ty, tz, rx, ry, rz``.
        split      (str, optional): One of ``'train'``, ``'val'`` or ``'test'``.
        pose_stats (dict, optional): Pre-computed pose mean/std dictionary from training set.
        use_clahe  (bool, optional): Whether to apply CLAHE. Default is True.
        clahe_clip (float, optional): Clip limit for CLAHE. Default is 2.0.
        gamma      (float, optional): Gamma correction value. Default is 1.0.
    OUTPUT:
        Tuple[torch.Tensor, torch.Tensor]: ``(image_tensor, pose_tensor)``.
    CẦN ĐẠT:
        - Pose normalization is required and uses only the training set statistics.
        - All tensors have explicit shape comments.
    """

    POSE_COLUMNS = ["tx", "ty", "tz", "rx", "ry", "rz"]

    def __init__(
        self,
        images_dir: Union[Path, str],
        csv_path: Union[Path, str],
        split: str = "train",
        pose_stats: Union[Dict[str, np.ndarray], None] = None,
        use_clahe: bool = True,
        clahe_clip: float = 2.0,
        gamma: Union[float, str] = 1.0,
        use_white_balance: bool = False,
        use_color_jitter: bool = True,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.csv_path = Path(csv_path)
        self.split = split.lower()
        self.use_clahe = use_clahe
        self.clahe_clip = clahe_clip
        self.gamma = gamma
        self.use_white_balance = use_white_balance
        self.use_color_jitter = use_color_jitter

        # Validate split
        if self.split not in {"train", "val", "test"}:
            raise ValueError(
                f"Invalid split '{self.split}'. Expected 'train', 'val' or 'test'."
            )

        # Load CSV samples
        self.filenames: List[str] = []
        poses_list: List[List[float]] = []

        with self.csv_path.open(newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            expected_fields = ["filename", "tx", "ty", "tz", "rx", "ry", "rz"]
            if reader.fieldnames != expected_fields:
                raise ValueError(
                    f"CSV header mismatch. Expected {expected_fields}, got {reader.fieldnames}."
                )
            for row in reader:
                self.filenames.append(row["filename"].strip())
                poses_list.append([float(row[col]) for col in expected_fields[1:]])

        self.poses_raw = np.array(poses_list, dtype=np.float32)  # (N, 6)

        # Setup transforms
        self.transform = (
            get_train_transforms(use_color_jitter=self.use_color_jitter)
            if self.split == "train"
            else get_val_transforms()
        )

        # Handle Pose Normalization
        if pose_stats is None:
            if self.split != "train":
                raise ValueError(
                    "pose_stats must be provided for val/test splits to prevent leakage."
                )
            # Calculate from training set
            self.pose_mean = self.poses_raw.mean(axis=0)
            self.pose_std = self.poses_raw.std(axis=0) + 1e-8  # Avoid division by zero
        else:
            self.pose_mean = pose_stats["mean"]
            self.pose_std = pose_stats["std"]

        # Normalize the raw poses
        self.poses_normalized = (self.poses_raw - self.pose_mean) / self.pose_std  # (N, 6)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Get filename and load image using BGR format first
        filename = self.filenames[idx]
        img_path = self.images_dir / filename
        
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Không tìm thấy ảnh: {img_path}")

        # Pipeline: BGR -> WhiteBalance -> CLAHE -> Gamma
        img_bgr = preprocess_image(
            img_bgr,
            use_clahe=self.use_clahe,
            clahe_clip=self.clahe_clip,
            gamma=self.gamma,
            use_white_balance=self.use_white_balance
        )

        # Convert to RGB -> PIL Image for torchvision transforms
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        # Apply standard torchvision transforms (Resize, Normalize)
        image_tensor = self.transform(img_pil)  # (3, 224, 224)
        # image_tensor: (3, 224, 224)

        # Return normalized pose tensor
        pose_tensor = torch.tensor(self.poses_normalized[idx], dtype=torch.float32)  # (6,)
        # pose_tensor: (6,)

        return image_tensor, pose_tensor

    def get_pose_stats(self) -> Dict[str, np.ndarray]:
        """Get the mean and standard deviation of the poses.

        OUTPUT:
            Dict containing 'mean' and 'std'.
        """
        return {"mean": self.pose_mean, "std": self.pose_std}

# End of file
