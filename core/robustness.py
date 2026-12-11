"""Reproduce the held-out baseline or score a separately labelled photo set."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from core.config import BEST_MODEL_PATH, CLASS_NAMES, CLEANED_DIR, IMAGE_SIZE, REAL_DATA_DIR
from core.dataset import ImageTransformer
from core.model import GarmentConditionCNN


def baseline_photos():
    rows = pd.read_csv(REAL_DATA_DIR / "test.csv")
    return [(CLEANED_DIR / row.filepath, row.label) for row in rows.itertuples()]


def independent_photos(manifest):
    rows = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if not {"filepath", "label", "group"} <= set(rows):
        raise ValueError("The independent manifest requires filepath, label and group columns.")
    if rows.empty or set(rows["label"]) != set(CLASS_NAMES):
        raise ValueError("The independent manifest must include all four official labels.")
    if not rows["group"].str.strip().all():
        raise ValueError("Every independent photo must identify its garment group.")
    previous = pd.read_csv(REAL_DATA_DIR / "dataset_manifest.csv", dtype=str, keep_default_na=False)
    groups = set(previous["group"])
    groups.update(group.removeprefix("manifest/") for group in previous["group"])
    if groups.intersection(rows["group"].str.strip()):
        raise ValueError("The independent set shares garment groups with the existing data.")

    seen = set(previous.get("source_sha256", ()))
    seen.update(
        sha256(path.read_bytes()).hexdigest()
        for path in (CLEANED_DIR / value for value in previous["filepath"])
        if path.is_file()
    )
    photos = []
    for row in rows.itertuples():
        path = (manifest.parent / row.filepath).resolve()
        fingerprint = sha256(path.read_bytes()).hexdigest()
        if fingerprint in seen:
            raise ValueError(f"Duplicate photo in the existing data or independent set: {path.name}")
        seen.add(fingerprint)
        photos.append((path, row.label))
    return photos


def run(checkpoint, manifest=None, stress=False):
    model = GarmentConditionCNN.from_checkpoint(checkpoint)
    photos = independent_photos(manifest) if manifest else baseline_photos()
    targets = [label for _, label in photos]
    if set(targets) != set(model.class_names):
        raise ValueError("The evaluation labels must match the checkpoint's supported classes.")
    transform = ImageTransformer()
    variants = {"original": lambda photo: photo}
    if stress:
        variants.update(
            dim=lambda photo: ImageEnhance.Brightness(photo).enhance(0.65),
            bright=lambda photo: ImageEnhance.Brightness(photo).enhance(1.35),
            tilted=lambda photo: photo.rotate(8, resample=Image.Resampling.BILINEAR),
            lower_resolution=lambda photo: photo.resize((64, 64), Image.Resampling.BILINEAR),
        )
    report = {
        "dataset": "independent_real_photos" if manifest else "deepfashion_inshop_held_out",
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "samples": len(photos),
        "labels": list(model.class_names),
        "variants": {},
    }
    for variant, adjust in variants.items():
        predictions = []
        for start in range(0, len(photos), 32):
            batch = []
            for path, _ in photos[start:start + 32]:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image = ImageOps.pad(image, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
                    batch.append(transform(adjust(image)))
            indices = model.predict_probabilities(torch.stack(batch)).argmax(1).tolist()
            predictions.extend(model.class_names[index] for index in indices)
        _, recall, f1, support = precision_recall_fscore_support(
            targets, predictions, labels=model.class_names, zero_division=0,
        )
        report["variants"][variant] = {
            "accuracy": float(accuracy_score(targets, predictions)),
            "macro_f1": float(f1.mean()),
            "confusion_matrix": confusion_matrix(targets, predictions, labels=model.class_names).tolist(),
            "per_class": {
                label: {"recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
                for i, label in enumerate(model.class_names)
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--manifest", type=Path, help="A separate set of real photos with filepath,label,group")
    parser.add_argument("--stress", action="store_true", help="Also test controlled perturbations of the same photos")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this file")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        result = run(args.checkpoint, args.manifest, args.stress)
        output = json.dumps(result, indent=2) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
