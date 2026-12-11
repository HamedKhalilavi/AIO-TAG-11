"""Prepare condition labels from real DeepFashion photos and labelled user photos."""

import json
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from zipfile import BadZipFile, ZipFile

import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

from core.config import CLASS_NAMES, CLEANED_DIR, IMAGE_SIZE, RANDOM_SEED, RAW_DIR, REAL_DATA_DIR, SAMPLES_PER_CLASS
from core.crop_data import BENCHMARKS, INSHOP_ARCHIVES, image_index, read_landmarks
from core.utils import setup_logger

logger = setup_logger("Level2-Preprocess")


def prepared_photo_is_readable(path):
    try:
        with Image.open(path) as image:
            if image.size != IMAGE_SIZE or image.format != "JPEG":
                return False
            image.load()
    except OSError:
        return False
    return True


def real_condition_candidates(real_manifest=None, require_all_classes=False):
    candidates = defaultdict(list)
    folder_name, annotation = BENCHMARKS["inshop"]
    folder = RAW_DIR / folder_name
    images, warnings = image_index(folder, INSHOP_ARCHIVES)
    for warning in warnings:
        logger.warning("In-shop: %s", warning)
    labels = {}
    if images:
        try:
            labels = read_landmarks(folder / annotation)
        except (OSError, ValueError) as error:
            logger.warning("In-shop: %s", error)
    for name, cropped in sorted(labels.items()):
        if name not in images:
            continue
        if cropped:
            label = "poorly_positioned"
        elif name.endswith("_front.jpg"):
            label = "properly_displayed"
        elif name.endswith("_back.jpg"):
            label = "back_side"
        else:
            continue
        path, member = images[name]
        garment = name.rsplit("/", 1)[0]
        candidates[label].append((path, member, f"inshop/{garment}", f"inshop/{name}"))

    if real_manifest is not None:
        real_manifest = Path(real_manifest).resolve()
        manifest = pd.read_csv(real_manifest, keep_default_na=False)
        if not {"filepath", "label"} <= set(manifest.columns):
            raise ValueError("The real photo manifest requires filepath and label columns.")
        seen = set()
        for row in manifest.to_dict("records"):
            if row.get("source_type", "real_photo") != "real_photo":
                continue
            path = (real_manifest.parent / row["filepath"]).resolve()
            label = row["label"]
            if label not in CLASS_NAMES or not path.is_file() or path in seen:
                raise ValueError(f"Invalid or duplicate real photo in {real_manifest}: {path} ({label})")
            seen.add(path)
            group = str(row.get("group", "")).strip()
            if require_all_classes and not group:
                raise ValueError(f"Give every real photo a garment group in {real_manifest}: {path.name}")
            group = group or row["filepath"]
            candidates[label].append((path, None, f"manifest/{group}", f"manifest/{row['filepath']}"))
    return candidates


def extract_and_prepare_dataset(samples_per_class=SAMPLES_PER_CLASS, real_manifest=None, require_all_classes=False):
    if samples_per_class < 7:
        raise ValueError("Use at least seven real photos per class to build three splits.")
    candidates = real_condition_candidates(real_manifest, require_all_classes)
    class_names = [name for name in CLASS_NAMES if candidates.get(name)]
    missing = [name for name in CLASS_NAMES if name not in class_names]
    if require_all_classes and missing:
        raise ValueError(f"Missing real photographs for {', '.join(missing)}. Supply them with --real-manifest.")
    if len(class_names) < 2:
        raise ValueError("At least two condition classes with real photos are required.")
    generator = Random(RANDOM_SEED)
    records = []
    seen_sources = {}
    with ExitStack() as stack:
        archives = {}
        for idx, label in enumerate(class_names):
            samples = candidates[label]
            generator.shuffle(samples)
            samples.sort(key=lambda sample: not sample[3].startswith("manifest/"))
            image_dir = REAL_DATA_DIR / "images" / label
            image_dir.mkdir(parents=True, exist_ok=True)
            count = 0
            for path, member, group, source in samples:
                version = ""
                if source.startswith("manifest/"):
                    version = sha256(path.read_bytes()).hexdigest()
                    if version in seen_sources:
                        if seen_sources[version] != (label, group):
                            raise ValueError(f"Same photo has conflicting labels or groups: {path.name}")
                        continue
                    seen_sources[version] = (label, group)
                identity = f"{source}/{version}" if version else source
                image_id = sha256(identity.encode("utf-8")).hexdigest()[:20]
                destination = image_dir / f"{image_id}.jpg"
                if not prepared_photo_is_readable(destination):
                    try:
                        if member is not None and path not in archives:
                            archives[path] = stack.enter_context(ZipFile(path))
                        stream = archives[path].open(member) if member is not None else path.open("rb")
                        with stream, Image.open(stream) as photo:
                            photo = ImageOps.exif_transpose(photo).convert("RGB")
                            photo = ImageOps.pad(photo, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
                    except (OSError, ValueError, BadZipFile) as error:
                        logger.warning("Unreadable photo %s: %s", source, error)
                        continue
                    temporary = destination.with_suffix(".tmp")
                    photo.save(temporary, format="JPEG", quality=92)
                    temporary.replace(destination)
                relative = destination.relative_to(CLEANED_DIR).as_posix()
                records.append({"image_id": image_id, "filepath": relative, "relative_path": relative,
                                "label": label, "label_idx": idx, "group": group, "source": source,
                                "source_sha256": version})
                count += 1
                if count == samples_per_class:
                    break
            logger.info("%s: %d real photos selected from %d candidates", label, count, len(samples))
            if count < 7:
                raise ValueError(f"{label} needs at least seven readable real photos.")
    return pd.DataFrame(records)


def run_preprocessing(samples_per_class=SAMPLES_PER_CLASS, real_manifest=None, require_all_classes=False):
    df = extract_and_prepare_dataset(samples_per_class, real_manifest, require_all_classes)
    if df.empty or df.groupby("label")["group"].nunique().min() < 7:
        raise ValueError("Each condition class needs at least seven groups of readable real photos.")
    classes = set(df["label"])
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=RANDOM_SEED)
    folds = [test for _, test in splitter.split(df, df["label"], df["group"])]
    for val_indices, test_indices in combinations(folds, 2):
        if set(df.iloc[val_indices]["label"]) != classes or set(df.iloc[test_indices]["label"]) != classes:
            continue
        train_df = df.drop(index=[*val_indices, *test_indices])
        if set(train_df["label"]) == classes:
            break
    else:
        raise ValueError("Could not build train, validation and test splits with all available classes.")

    splits = {"train": train_df, "val": df.iloc[val_indices], "test": df.iloc[test_indices]}
    splits = {name: split.assign(split=name) for name, split in splits.items()}
    for name, split in splits.items():
        split.to_csv(REAL_DATA_DIR / f"{name}.csv", index=False)
    pd.concat(splits.values()).to_csv(REAL_DATA_DIR / "dataset_manifest.csv", index=False)
    summary = {
        "total_images": len(df),
        "class_counts": df["label"].value_counts().to_dict(),
        "split_counts": {name: len(split) for name, split in splits.items()},
        "real_manifest": Path(real_manifest).name if real_manifest else None,
        "samples_per_class": samples_per_class,
    }
    (REAL_DATA_DIR / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Prepared %d real photos: %s", len(df), summary["split_counts"])
    return {f"{name}_df": split for name, split in splits.items()} | {"summary": summary}


if __name__ == "__main__":
    run_preprocessing()
