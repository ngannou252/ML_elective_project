"""Optional albumentations-based augmentation pipeline."""
import numpy as np

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    _HAS_ALBUMENTATIONS = True
except ImportError:
    _HAS_ALBUMENTATIONS = False


def build_train_transform(input_size=(640, 640)):
    if not _HAS_ALBUMENTATIONS:
        return None

    return A.Compose([
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.3),
        A.GaussNoise(p=0.2),
        A.MotionBlur(blur_limit=3, p=0.1),
        A.Resize(*input_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def build_val_transform(input_size=(640, 640)):
    if not _HAS_ALBUMENTATIONS:
        return None

    return A.Compose([
        A.Resize(*input_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
