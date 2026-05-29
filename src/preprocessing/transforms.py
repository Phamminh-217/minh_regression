"""
Transforms definitions for visual localization dataset loaders.
Provides standard resizing, normalization and pose-safe augmentations.
"""

import torchvision.transforms as T
from PIL import Image


# ImageNet statistics for normalization (mandatory for pretrained backbones)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 224


def get_train_transforms(use_color_jitter: bool = True) -> T.Compose:
    """
    Get training dataset PyTorch transforms with optional pose-safe color augmentations.

    INPUT:
        use_color_jitter (bool): Flag to enable/disable T.ColorJitter.

    OUTPUT:
        T.Compose - Compose pipeline transforming a PIL Image to a normalized float tensor (3, 224, 224).

    CẦN ĐẠT:
        - Image size normalized to INPUT_SIZE x INPUT_SIZE.
        - Pose-safe color transformations (ColorJitter) applied if use_color_jitter is True.
        - No coordinate altering transforms (no flip, rotation or random cropping).
    """
    transforms_list = [T.Resize((INPUT_SIZE, INPUT_SIZE))]
    
    if use_color_jitter:
        transforms_list.append(T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1))
        
    transforms_list.extend([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    
    return T.Compose(transforms_list)


def get_val_transforms() -> T.Compose:
    """
    Get validation/testing dataset PyTorch transforms without any augmentations.

    INPUT:
        None

    OUTPUT:
        T.Compose - Standard preprocessing transform pipeline for validation and testing.

    CẦN ĐẠT:
        - Resize image to INPUT_SIZE x INPUT_SIZE.
        - Convert to PyTorch Tensor.
        - Normalize using the exact same ImageNet mean and standard deviation.
    """
    return T.Compose([
        T.Resize((INPUT_SIZE, INPUT_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
