"""Shared garment-photo inference for the API and NEXORA."""

from functools import lru_cache

import torch
from PIL import Image, ImageOps

from core.config import BEST_MODEL_PATH, CLASS_NAMES, CROP_MODEL_PATH, IMAGE_SIZE
from core.dataset import ImageTransformer
from core.model import GarmentConditionCNN
from core.orientation import OrientationScreen, combine_condition_scores


REVIEW_CONFIDENCE = 0.80


class GarmentPredictor:
    def __init__(self, device, crop_available):
        self.device = device
        self.condition = GarmentConditionCNN.from_checkpoint(BEST_MODEL_PATH, device)
        self.base_missing_classes = [label for label in CLASS_NAMES if label not in self.condition.class_names]
        self.orientation = OrientationScreen.from_environment() if self.base_missing_classes == ["inside_out"] else None
        self.transform = ImageTransformer(is_training=False)
        self.crop = None
        if crop_available:
            import joblib

            self.crop = joblib.load(CROP_MODEL_PATH)

    def predict(self, photo: Image.Image):
        photo = ImageOps.exif_transpose(photo)
        padded = ImageOps.pad(photo.convert("RGB"), IMAGE_SIZE, method=Image.Resampling.BILINEAR)
        result = self.condition.predict_single(self.transform(padded).to(self.device))
        missing_classes = self.base_missing_classes
        evidence = None
        if self.orientation is not None:
            evidence = self.orientation.evidence(photo)
            if evidence is not None:
                combine_condition_scores(result, evidence)
                missing_classes = []
        if self.crop is not None:
            from core.crop import predict_crop

            result["crop_status"] = predict_crop(self.crop, photo)
        reasons = []
        if result["predicted_condition"] != "properly_displayed":
            reasons.append("unsuitable_condition")
        if result["confidence"] < REVIEW_CONFIDENCE:
            reasons.append("low_confidence")
        if result.get("crop_status") == "cropped":
            reasons.append("incomplete_frame")
        if evidence is not None and evidence["uncertain_score"] >= 0.25:
            reasons.append("orientation_uncertain")
        if missing_classes:
            reasons.append("incomplete_class_coverage")
        result["review_required"] = bool(reasons)
        result["review_reasons"] = reasons
        return result

    def active_classes(self):
        if self.orientation is not None and self.orientation.ready():
            return CLASS_NAMES
        return list(self.condition.class_names)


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
