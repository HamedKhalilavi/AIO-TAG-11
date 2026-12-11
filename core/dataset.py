import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image, ImageEnhance, ImageOps
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Tuple, Optional
from core.config import (
    IMAGE_SIZE,
    NORM_MEAN,
    NORM_STD,
    BATCH_SIZE,
    CLEANED_DIR,
    CLASS_TO_IDX
)

class ImageTransformer:
    """
    Lightweight, self-contained PIL/Numpy transform pipeline.
    Requires only Pillow, Numpy, and PyTorch (no torchvision dependency required).
    """
    def __init__(self, is_training: bool = False, image_size: Tuple[int, int] = IMAGE_SIZE):
        self.is_training = is_training
        self.image_size = image_size
        self.mean = np.array(NORM_MEAN, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(NORM_STD, dtype=np.float32).reshape(3, 1, 1)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB")

        if self.is_training:
            # Random Horizontal Flip
            if np.random.rand() > 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            # Random slight rotation
            if np.random.rand() > 0.5:
                angle = float(np.random.uniform(-11, 11))
                fill = img.getpixel((0, 0)) if np.random.rand() < 0.5 else (0, 0, 0)
                img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=fill)

            # Random slight brightness jitter
            if np.random.rand() > 0.5:
                factor = float(np.random.uniform(0.65, 1.35))
                img = ImageEnhance.Brightness(img).enhance(factor)

            # Random slight contrast jitter
            if np.random.rand() > 0.5:
                factor = float(np.random.uniform(0.85, 1.15))
                img = ImageEnhance.Contrast(img).enhance(factor)

            if np.random.rand() < 0.25:
                scale = float(np.random.uniform(0.5, 0.85))
                size = tuple(max(1, round(side * scale)) for side in img.size)
                img = img.resize(size, resample=Image.Resampling.BILINEAR)

        # Ensure target size
        if img.size != self.image_size:
            img = img.resize(self.image_size, resample=Image.Resampling.BILINEAR)

        # Convert to numpy (H, W, C) -> (C, H, W) in [0.0, 1.0]
        np_img = np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0

        # Normalize with ImageNet mean and std
        np_img = (np_img - self.mean) / self.std

        return torch.from_numpy(np_img).float()

class GarmentDataset(Dataset):
    """
    PyTorch Dataset for Garment Presentation Condition Classification.
    """
    def __init__(self, df: pd.DataFrame, is_training: bool = False):
        self.df = df.reset_index(drop=True)
        self.transform = ImageTransformer(is_training=is_training)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        relative_path = row.get("relative_path")
        if pd.notna(relative_path) and relative_path:
            image_path = CLEANED_DIR / relative_path
        else:
            image_path = Path(row["filepath"])
            if not image_path.is_absolute() and image_path.parts[:1] == ("images",):
                image_path = CLEANED_DIR / image_path

        try:
            with Image.open(image_path) as im:
                tensor = self.transform(im)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Image not found: {image_path}. Run python main.py --stage preprocess to prepare the images."
            ) from exc
        except OSError as exc:
            raise OSError(f"Image cannot be read: {image_path}. Run python main.py --stage preprocess to rebuild it.") from exc

        label_idx = int(row.get("label_idx", CLASS_TO_IDX.get(row.get("label", 0), 0)))
        return tensor, label_idx

def get_data_loaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
    augment_training: bool = True,
    balance_training: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, val, and test DataLoaders."""
    train_dataset = GarmentDataset(train_df, is_training=augment_training)
    val_dataset = GarmentDataset(val_df, is_training=False)
    test_dataset = GarmentDataset(test_df, is_training=False)

    sampler = None
    if balance_training:
        # Give each class equal sampling weight and each garment equal weight within its class.
        group_size = train_df.groupby(["label", "group"])["group"].transform("size")
        class_groups = train_df.groupby("label")["group"].transform("nunique")
        sampler = WeightedRandomSampler((1 / (class_groups * group_size)).tolist(), len(train_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )

    return train_loader, val_loader, test_loader
