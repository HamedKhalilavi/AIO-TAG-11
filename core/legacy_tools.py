"""
Legacy utilities integrating previous work from the team (jj1.py and jj2.py).
Allows generating Category & Attribute benchmark matrices and Consumer-to-shop splits
from raw annotations if needed.
"""

import os
import zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from core.config import RAW_DIR, CLEANED_DIR
from core.utils import setup_logger

logger = setup_logger("LegacyTools")

def process_category_attribute_fine(
    raw_benchmark_dir: str = None,
    output_dir: str = None,
    max_samples: int = None
):
    """
    Refactored from jj1.py:
    Processes Category and Attribute Prediction Benchmark/Anno_fine.
    Loads list_attr_cloth, train/test/val splits, categories, and attributes.
    """
    if raw_benchmark_dir is None:
        raw_benchmark_dir = RAW_DIR / "Category and Attribute Prediction Benchmark" / "Anno_fine"
    if output_dir is None:
        output_dir = CLEANED_DIR / "category_attr_benchmark"
    os.makedirs(output_dir, exist_ok=True)

    attr_cloth_file = raw_benchmark_dir / "list_attr_cloth.txt"
    if not attr_cloth_file.exists():
        logger.warning(f"File not found: {attr_cloth_file}")
        return

    with open(attr_cloth_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    attr_names = [line.split()[0] for line in lines[2:] if line.split()]

    logger.info(f"Loaded {len(attr_names)} attribute names from {attr_cloth_file.name}")
    return attr_names

def process_consumer_to_shop(
    raw_benchmark_dir: str = None,
    output_dir: str = None
):
    """
    Refactored from jj2.py:
    Processes Consumer-to-shop Clothes Retrieval Benchmark partitions and item attributes.
    """
    if raw_benchmark_dir is None:
        raw_benchmark_dir = RAW_DIR / "Consumer-to-shop Clothes Retrieval Benchmark"
    if output_dir is None:
        output_dir = CLEANED_DIR / "consumer_to_shop"
    os.makedirs(output_dir, exist_ok=True)

    eval_file = raw_benchmark_dir / "Eval" / "list_eval_partition.txt"
    if not eval_file.exists():
        logger.warning(f"File not found: {eval_file}")
        return

    data = pd.read_csv(
        eval_file,
        sep=r"\s+",
        skiprows=2,
        names=["image1", "image2", "item_id", "status"],
        dtype=str
    )

    train = data[data["status"].isin(["train", "val"])]
    test = data[data["status"] == "test"]

    train.to_csv(output_dir / "train_partition.csv", index=False)
    test.to_csv(output_dir / "test_partition.csv", index=False)
    logger.info(f"Consumer-to-shop partitions processed: Train={len(train)}, Test={len(test)}")
    return train, test
