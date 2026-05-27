#!/usr/bin/env python3
"""
Offline preprocessing runner script.
Loads raw images, applies lighting normalization (CLAHE + Gamma),
and saves them to the processed directory for training.
"""

import os
import argparse
from pathlib import Path
import cv2
import yaml
from tqdm import tqdm

from src.preprocessing.lighting import preprocess_image


def load_yaml_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run offline lighting preprocessing for raw dataset."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to experiment config file.",
    )
    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    config = load_yaml_config(config_path)

    # Resolve paths
    raw_dir = Path(config.get("data_dir", "data/raw"))
    raw_images_dir = raw_dir / "images"
    
    # Processed output directory structure (read from default.yaml or derived)
    processed_dir = Path("data/processed")
    processed_images_dir = processed_dir / "images"
    processed_images_dir.mkdir(parents=True, exist_ok=True)

    # Lighting configs
    use_clahe = config.get("use_clahe", True)
    clahe_clip = config.get("clahe_clip", 2.0)
    gamma = config.get("gamma", 1.0)

    print("--- Preprocessing settings ---")
    print(f"Input directory  : {raw_images_dir}")
    print(f"Output directory : {processed_images_dir}")
    print(f"Apply CLAHE      : {use_clahe} (clip limit: {clahe_clip})")
    print(f"Apply Gamma      : {gamma}")
    print("------------------------------")

    # Get all raw image files
    extensions = ("*.jpg", "*.jpeg", "*.png")
    image_paths = []
    for ext in extensions:
        image_paths.extend(raw_images_dir.glob(ext))
    image_paths = sorted(image_paths)

    if not image_paths:
        raise FileNotFoundError(
            f"No images found in raw directory {raw_images_dir}. Did you run data collection?"
        )

    print(f"Found {len(image_paths)} images to process.")

    # Main preprocessing loop
    for img_path in tqdm(image_paths, desc="Preprocessing images"):
        # Error handling mandatory for critical entrypoints
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to load raw image: {img_path}")

        # Preprocess lighting
        processed_img = preprocess_image(
            img_bgr,
            use_clahe=use_clahe,
            clahe_clip=clahe_clip,
            gamma=gamma
        )

        # Save to processed folder (keep same filename)
        out_path = processed_images_dir / img_path.name
        cv2.imwrite(str(out_path), processed_img)

    print()
    print("Preprocessing completed successfully!")
    print(f"Processed images saved to: {processed_images_dir}")


if __name__ == "__main__":
    main()
