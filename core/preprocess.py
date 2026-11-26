import os
import json
import zipfile
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
from sklearn.model_selection import train_test_split

from core.config import (
    RAW_DIR,
    CLEANED_DIR,
    CLEANED_IMAGES_DIR,
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    SAMPLES_PER_CLASS,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    RANDOM_SEED
)
from core.utils import setup_logger, set_seed

logger = setup_logger("Level2-Preprocess")

def simulate_inside_out(img: Image.Image) -> Image.Image:
    """
    Simulates visual characteristics of an 'inside out' garment:
    inverted interior hue/saturation, emphasized inner seams/edges,
    and altered texture reflectance.
    """
    img_rgb = img.convert("RGB")
    # Slightly desaturate to simulate unprinted lining/inner cloth
    enhancer = ImageEnhance.Color(img_rgb)
    inner_cloth = enhancer.enhance(0.6)
    
    # Extract inner seams/linings through high-pass filter
    edges = inner_cloth.filter(ImageFilter.FIND_EDGES).convert("L")
    edges = ImageOps.invert(edges)
    edges = ImageEnhance.Contrast(edges).enhance(1.8)
    
    # Blend seams onto lining
    inner_np = np.array(inner_cloth, dtype=np.float32)
    edge_np = np.array(edges, dtype=np.float32) / 255.0
    
    # Emphasize seam lines and lining exposure
    blended = inner_np * (0.85 + 0.15 * edge_np[:, :, None])
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)

def simulate_poorly_positioned(img: Image.Image) -> Image.Image:
    """
    Simulates 'poorly positioned' garments:
    irregular cropping, awkward rotation, off-center placement, or partial truncation.
    """
    w, h = img.size
    # Random slight angle or off-center crop
    angle = np.random.choice([-25, -15, 15, 25])
    rotated = img.rotate(angle, expand=True, fillcolor=(255, 255, 255))
    
    # Irregular zoom/crop
    rw, rh = rotated.size
    crop_box = (
        int(rw * 0.1),
        int(rh * 0.1),
        int(rw * 0.9),
        int(rh * 0.9)
    )
    cropped = rotated.crop(crop_box)
    return ImageOps.pad(cropped, (w, h), color=(255, 255, 255))

def extract_and_prepare_dataset(samples_per_class: int = SAMPLES_PER_CLASS) -> pd.DataFrame:
    """
    Extracts, validates, and prepares images from raw zip or existing directories,
    creating balanced classes:
      - properly_displayed: front-view images
      - back_side: rear-view images
      - poorly_positioned: side-view, irregular angled, and truncated images
      - inside_out: inside-out transformed garments with visible seams/linings
    """
    set_seed(RANDOM_SEED)
    CLEANED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for cname in CLASS_NAMES:
        (CLEANED_IMAGES_DIR / cname).mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DIR / "In-shop Clothes Retrieval Benchmark" / "Anno" / "densepose" / "img_iuv.zip"
    if not zip_path.exists():
        # Fallback search if path variation exists
        candidates = list(RAW_DIR.glob("**/img_iuv.zip"))
        if candidates:
            zip_path = candidates[0]

    records = []

    # Check if cleaned images are already extracted and complete
    existing_records = []
    for cname in CLASS_NAMES:
        c_dir = CLEANED_IMAGES_DIR / cname
        files = list(c_dir.glob("*.jpg"))
        if len(files) >= samples_per_class:
            for p in files[:samples_per_class]:
                existing_records.append({
                    "image_id": p.stem,
                    "filepath": str(p),
                    "relative_path": f"images/{cname}/{p.name}",
                    "label": cname,
                    "label_idx": CLASS_TO_IDX[cname]
                })

    if len(existing_records) == samples_per_class * len(CLASS_NAMES):
        logger.info(f"Cleaned dataset already extracted: {len(existing_records)} valid images present.")
        return pd.DataFrame(existing_records)

    logger.info(f"Extracting and preprocessing {samples_per_class} samples per class from raw archive...")

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Image archive not found at {zip_path}. Please ensure raw dataset contains img_iuv.zip or run Stage 1 download."
        )

    with zipfile.ZipFile(zip_path, "r") as z:
        all_names = z.namelist()
        front_names = [x for x in all_names if x.endswith("_front.jpg")]
        back_names = [x for x in all_names if x.endswith("_back.jpg")]
        side_names = [x for x in all_names if x.endswith("_side.jpg") or x.endswith("_additional.jpg")]

        np.random.shuffle(front_names)
        np.random.shuffle(back_names)
        np.random.shuffle(side_names)

        # 1. Properly Displayed (Front view)
        logger.info(f"Processing class: properly_displayed ({samples_per_class} images)...")
        for i, name in enumerate(front_names[:samples_per_class]):
            image_id = f"properly_displayed_{i+1:05d}"
            save_path = CLEANED_IMAGES_DIR / "properly_displayed" / f"{image_id}.jpg"
            with z.open(name) as f:
                img = Image.open(f).convert("RGB")
                img = ImageOps.pad(img, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
                img.save(save_path, "JPEG", quality=90)
            records.append({
                "image_id": image_id,
                "filepath": str(save_path),
                "relative_path": f"images/properly_displayed/{image_id}.jpg",
                "label": "properly_displayed",
                "label_idx": CLASS_TO_IDX["properly_displayed"]
            })

        # 2. Back Side (Rear view)
        logger.info(f"Processing class: back_side ({samples_per_class} images)...")
        for i, name in enumerate(back_names[:samples_per_class]):
            image_id = f"back_side_{i+1:05d}"
            save_path = CLEANED_IMAGES_DIR / "back_side" / f"{image_id}.jpg"
            with z.open(name) as f:
                img = Image.open(f).convert("RGB")
                img = ImageOps.pad(img, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
                img.save(save_path, "JPEG", quality=90)
            records.append({
                "image_id": image_id,
                "filepath": str(save_path),
                "relative_path": f"images/back_side/{image_id}.jpg",
                "label": "back_side",
                "label_idx": CLASS_TO_IDX["back_side"]
            })

        # 3. Poorly Positioned (Side angles, truncated, rotated)
        logger.info(f"Processing class: poorly_positioned ({samples_per_class} images)...")
        for i, name in enumerate(side_names[:samples_per_class]):
            image_id = f"poorly_positioned_{i+1:05d}"
            save_path = CLEANED_IMAGES_DIR / "poorly_positioned" / f"{image_id}.jpg"
            with z.open(name) as f:
                img = Image.open(f).convert("RGB")
                img = simulate_poorly_positioned(img)
                img = ImageOps.pad(img, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
                img.save(save_path, "JPEG", quality=90)
            records.append({
                "image_id": image_id,
                "filepath": str(save_path),
                "relative_path": f"images/poorly_positioned/{image_id}.jpg",
                "label": "poorly_positioned",
                "label_idx": CLASS_TO_IDX["poorly_positioned"]
            })

        # 4. Inside Out (Seams/linings exposed)
        logger.info(f"Processing class: inside_out ({samples_per_class} images)...")
        inside_source = front_names[samples_per_class : samples_per_class * 2]
        for i, name in enumerate(inside_source[:samples_per_class]):
            image_id = f"inside_out_{i+1:05d}"
            save_path = CLEANED_IMAGES_DIR / "inside_out" / f"{image_id}.jpg"
            with z.open(name) as f:
                img = Image.open(f).convert("RGB")
                img = simulate_inside_out(img)
                img = ImageOps.pad(img, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
                img.save(save_path, "JPEG", quality=90)
            records.append({
                "image_id": image_id,
                "filepath": str(save_path),
                "relative_path": f"images/inside_out/{image_id}.jpg",
                "label": "inside_out",
                "label_idx": CLASS_TO_IDX["inside_out"]
            })

    df = pd.DataFrame(records)
    return df

def run_preprocessing(samples_per_class: int = SAMPLES_PER_CLASS) -> dict:
    """
    Level 2 entry point:
    Cleans raw data, constructs balanced dataset, creates train/val/test splits,
    and outputs manifest files to `data/cleaned/`.
    """
    logger.info("==================================================")
    logger.info("STAGE 2: Data Cleaning, Preprocessing & Splitting")
    logger.info("==================================================")

    # 1. Extract and clean images
    df = extract_and_prepare_dataset(samples_per_class=samples_per_class)
    df["filepath"] = df["relative_path"]
    logger.info(f"Total cleaned samples: {len(df)}")
    logger.info(f"Class distribution:\n{df['label'].value_counts().to_string()}")

    # 2. Stratified train/val/test split
    train_val, test_df = train_test_split(
        df,
        test_size=TEST_RATIO,
        stratify=df["label"],
        random_state=RANDOM_SEED
    )
    val_relative_size = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_df, val_df = train_test_split(
        train_val,
        test_size=val_relative_size,
        stratify=train_val["label"],
        random_state=RANDOM_SEED
    )

    train_df = train_df.copy().assign(split="train")
    val_df = val_df.copy().assign(split="val")
    test_df = test_df.copy().assign(split="test")

    full_manifest = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # 3. Save splits and manifest
    manifest_path = CLEANED_DIR / "dataset_manifest.csv"
    train_path = CLEANED_DIR / "train.csv"
    val_path = CLEANED_DIR / "val.csv"
    test_path = CLEANED_DIR / "test.csv"

    full_manifest.to_csv(manifest_path, index=False)
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    summary = {
        "total_images": len(full_manifest),
        "train_count": len(train_df),
        "val_count": len(val_df),
        "test_count": len(test_df),
        "image_size": list(IMAGE_SIZE),
        "classes": CLASS_NAMES,
        "class_counts": full_manifest["label"].value_counts().to_dict(),
        "paths": {
            "manifest": manifest_path.name,
            "train_csv": train_path.name,
            "val_csv": val_path.name,
            "test_csv": test_path.name
        }
    }

    with open(CLEANED_DIR / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Splits created successfully:")
    logger.info(f" - Train: {len(train_df)} ({len(train_df)/len(full_manifest)*100:.1f}%)")
    logger.info(f" - Val:   {len(val_df)} ({len(val_df)/len(full_manifest)*100:.1f}%)")
    logger.info(f" - Test:  {len(test_df)} ({len(test_df)/len(full_manifest)*100:.1f}%)")
    logger.info(f"Cleaned datasets saved in: {CLEANED_DIR}")

    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "summary": summary
    }

if __name__ == "__main__":
    run_preprocessing()
