"""
Preprocessing lighting module for visual localization.
Provides local contrast enhancement (CLAHE), global illumination correction (Gamma),
and white balance adjustments (Gray World).
"""

import cv2
import numpy as np
from typing import Union


def apply_gray_world_white_balance(image_bgr: np.ndarray) -> np.ndarray:
    """
    Apply Gray World algorithm for adaptive white balance.
    Assumes that the average color in the image is gray, and balances color channels accordingly.

    INPUT:
        image_bgr: np.ndarray - Input BGR image, shape (H, W, 3), dtype uint8.

    OUTPUT:
        np.ndarray - Color-balanced BGR image, shape (H, W, 3), dtype uint8.

    CẦN ĐẠT:
        - Scaled color channels to equalize average intensities.
        - Proper pixel clipping between 0 and 255.
    """
    if image_bgr is None:
        raise ValueError("Input image to apply_gray_world_white_balance cannot be None")

    img = image_bgr.astype(np.float32)
    
    # Calculate mean values for each channel
    mean_b = np.mean(img[:, :, 0])
    mean_g = np.mean(img[:, :, 1])
    mean_r = np.mean(img[:, :, 2])

    # Avoid division by zero
    if mean_b == 0 or mean_g == 0 or mean_r == 0:
        return image_bgr.copy()

    # Target gray value is the overall average of all channels
    gray_val = (mean_b + mean_g + mean_r) / 3.0

    # Calculate gains
    gain_b = gray_val / mean_b
    gain_g = gray_val / mean_g
    gain_r = gray_val / mean_r

    # Apply gains to each channel
    img[:, :, 0] = np.clip(img[:, :, 0] * gain_b, 0, 255)
    img[:, :, 1] = np.clip(img[:, :, 1] * gain_g, 0, 255)
    img[:, :, 2] = np.clip(img[:, :, 2] * gain_r, 0, 255)

    return img.astype(np.uint8)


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
                            gamma: Union[float, str] = 1.0) -> np.ndarray:
    """
    Apply Gamma Correction for global brightness adjustments.
    Supports either a static float gamma value or "adaptive" gamma calculation.

    INPUT:
        image_bgr: np.ndarray - Input BGR image, dtype uint8.
        gamma:     Union[float, str] - Gamma exponent:
                            - "adaptive" : dynamically computed based on average luminance.
                            - float value:
                              > 1.0 : darkens the image.
                              < 1.0 : brightens the image.
                              = 1.0 : no change.

    OUTPUT:
        np.ndarray - Gamma corrected BGR image, dtype uint8.

    CẦN ĐẠT:
        - Safe pixel transformation using lookup table for efficiency.
        - No pixel clipping or value overflow.
    """
    if image_bgr is None:
        raise ValueError("Input image to apply_gamma_correction cannot be None")

    gamma_val = 1.0

    if isinstance(gamma, str) and gamma == "adaptive":
        # Calculate dynamic gamma based on L channel in LAB
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        mean_l = np.mean(l_channel)

        if mean_l > 0:
            # We want to map the mean luminance to the ideal middle gray (127.5)
            # gamma = log(0.5) / log(mean_L / 255.0) -> equivalent to log(127.5) / log(mean_L)
            gamma_val = np.log(127.5) / np.log(mean_l)
        else:
            gamma_val = 1.0

        # Bound gamma to avoid extreme distortion
        gamma_val = float(np.clip(gamma_val, 0.4, 2.5))
    else:
        gamma_val = float(gamma)

    if gamma_val <= 0:
        raise ValueError(f"Gamma value must be greater than 0, got {gamma_val}")

    if gamma_val == 1.0:
        return image_bgr.copy()

    # Build lookup table
    inv_gamma = 1.0 / gamma_val
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in range(256)
    ]).astype(np.uint8)

    # Apply correction
    return cv2.LUT(image_bgr, table)


def preprocess_image(image_bgr: np.ndarray,
                     use_clahe: bool = True,
                     clahe_clip: float = 2.0,
                     gamma: Union[float, str] = 1.0,
                     use_white_balance: bool = False) -> np.ndarray:
    """
    Complete lighting preprocessing pipeline for an indoor BGR image.

    INPUT:
        image_bgr:  np.ndarray - Input BGR image from raw dataset, dtype uint8.
        use_clahe:  bool - Whether to apply CLAHE enhancement. Default is True.
        clahe_clip: float - Clip limit for CLAHE. Default is 2.0.
        gamma:      Union[float, str] - Exponent value for Gamma Correction. Default is 1.0.
        use_white_balance: bool - Whether to apply Gray World white balance. Default is False.

    OUTPUT:
        np.ndarray - Processed BGR image, dtype uint8.

    CẦN ĐẠT:
        - Pipeline order MUST NOT be altered: BGR -> WhiteBalance -> CLAHE -> Gamma.
    """
    if image_bgr is None:
        raise ValueError("Input image to preprocess_image cannot be None")

    img = image_bgr.copy()

    if use_white_balance:
        img = apply_gray_world_white_balance(img)

    if use_clahe:
        img = apply_clahe(img, clip_limit=clahe_clip)

    if gamma != 1.0:
        img = apply_gamma_correction(img, gamma=gamma)

    return img
