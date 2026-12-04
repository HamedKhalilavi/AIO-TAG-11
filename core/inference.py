"""Shared garment-photo inference for the API and NEXORA."""

from functools import lru_cache

import torch
from PIL import Image, ImageOps

from core.config import BEST_MODEL_PATH, CROP_MODEL_PATH, IMAGE_SIZE
from core.dataset import ImageTransformer
from core.model import GarmentConditionCNN


class GarmentPredictor:
    def __init__(self, device, crop_available):
        self.device = device
        self.condition = GarmentConditionCNN.from_checkpoint(BEST_MODEL_PATH, device)
        self.transform = ImageTransformer(is_training=False)
        self.crop = None
        if crop_available:
            import joblib

            self.crop = joblib.load(CROP_MODEL_PATH)

    def predict(self, photo: Image.Image):
        photo = ImageOps.exif_transpose(photo)
        padded = ImageOps.pad(photo.convert("RGB"), IMAGE_SIZE, method=Image.Resampling.BILINEAR)
        result = self.condition.predict_single(self.transform(padded).to(self.device))
        if self.crop is not None:
            from core.crop import predict_crop

            result["crop_status"] = predict_crop(self.crop, photo)
        return result


@lru_cache(maxsize=2)
def _load_predictor(device, condition_version, crop_version):
    # Checkpoint timestamps are part of the cache key so new local weights are picked up.
    return GarmentPredictor(device, crop_version is not None)


def get_predictor(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        condition_version = BEST_MODEL_PATH.stat().st_mtime_ns
    except FileNotFoundError as error:
        raise FileNotFoundError("Train the condition model with `python main.py --stage train`.") from error
    try:
        crop_version = CROP_MODEL_PATH.stat().st_mtime_ns
    except FileNotFoundError:
        crop_version = None
    return _load_predictor(device, condition_version, crop_version)
