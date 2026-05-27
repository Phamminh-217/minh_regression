"""
Preprocessing lighting module for visual localization.
Provides local contrast enhancement (CLAHE) and global illumination correction (Gamma).
"""

import cv2
import numpy as np


def apply_clahe(image_bgr: np.ndarray,
                clip_limit: float = 2.0,
                tile_size: int = 8) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on the L channel of LAB space.

    INPUT:
        image_bgr:  np.ndarray - Input BGR image, shape (H, W, 3), dtype uint8.
        clip_limit: float - Threshold for contrast limiting. Default is 2.0.
        tile_size:  int - Grid size for histogram equalization (tile_size x tile_size). Default is 8.

    OUTPUT:
        np.ndarray - Enhanced BGR image, shape (H, W, 3), dtype uint8.

    CẦN ĐẠT:
        - The L channel (luminance) in LAB space is equalized adaptively.
        - Brightness is normalized locally without color distortions.
        - Robust handling of input errors.
    """
    if image_bgr is None:
        raise ValueError("Input image to apply_clahe cannot be None")

    if not isinstance(image_bgr, np.ndarray) or len(image_bgr.shape) != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image array with shape (H, W, 3), got {type(image_bgr)}")

    # Convert to LAB - L channel is luminance
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Apply CLAHE only on the L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_enhanced = clahe.apply(l_channel)

    # Merge channels back and convert to BGR
    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    enhanced_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced_bgr


def apply_gamma_correction(image_bgr: np.ndarray,
                           gamma: float = 1.0) -> np.ndarray:
    """
    Apply Gamma Correction for global brightness adjustments.

    INPUT:
        image_bgr: np.ndarray - Input BGR image, dtype uint8.
        gamma:     float - Gamma exponent value:
                           > 1.0 : darkens the image (useful for overexposed areas)
                           < 1.0 : brightens the image (useful for dark indoor areas)
                           = 1.0 : no change.

    OUTPUT:
        np.ndarray - Gamma corrected BGR image, dtype uint8.

    CẦN ĐẠT:
        - Safe pixel transformation using lookup table for efficiency.
        - No pixel clipping or value overflow.
    """
    if image_bgr is None:
        raise ValueError("Input image to apply_gamma_correction cannot be None")

    if gamma <= 0:
        raise ValueError(f"Gamma value must be greater than 0, got {gamma}")

    if gamma == 1.0:
        return image_bgr.copy()

    # Build lookup table
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in range(256)
    ]).astype(np.uint8)

    # Apply correction
    return cv2.LUT(image_bgr, table)


def preprocess_image(image_bgr: np.ndarray,
                     use_clahe: bool = True,
                     clahe_clip: float = 2.0,
                     gamma: float = 1.0) -> np.ndarray:
    """
    Complete lighting preprocessing pipeline for an indoor BGR image.

    INPUT:
        image_bgr:  np.ndarray - Input BGR image from raw dataset, dtype uint8.
        use_clahe:  bool - Whether to apply CLAHE enhancement. Default is True.
        clahe_clip: float - Clip limit for CLAHE. Default is 2.0.
        gamma:      float - Exponent value for Gamma Correction. Default is 1.0.

    OUTPUT:
        np.ndarray - Processed BGR image, dtype uint8.

    CẦN ĐẠT:
        - Pipeline order MUST NOT be altered: BGR -> CLAHE -> Gamma.
    """
    if image_bgr is None:
        raise ValueError("Input image to preprocess_image cannot be None")

    img = image_bgr.copy()

    if use_clahe:
        img = apply_clahe(img, clip_limit=clahe_clip)

    if gamma != 1.0:
        img = apply_gamma_correction(img, gamma=gamma)

    return img
