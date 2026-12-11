"""
Fashion Vision AI — Intelligent Garment Condition Inspector
Main Orchestration Pipeline (End-to-End)

Stages:
  Stage 1 (Level 1): Dataset Verification & Google Drive Resume Downloader
  Stage 2 (Level 2): Data Cleaning, Validation, Augmentation & Train/Val/Test Split
  Stage 3 (Level 3): Deep Learning CNN Model Training & Checkpointing to `model/`
  Stage 4 (Level 4): Comprehensive Model Evaluation, Metrics & Visual Reports
"""

import argparse
import sys
import time
from pathlib import Path

from core.config import (
    RAW_DIR,
    CLASS_NAMES,
    REAL_DATA_DIR,
    MODEL_DIR,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    SAMPLES_PER_CLASS,
    CROP_SAMPLES_PER_CLASS,
    BEST_MODEL_PATH
)

def main(argv=None):
    stage_parser = argparse.ArgumentParser(add_help=False)
    stage_parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "download", "preprocess", "train", "evaluate", "crop", "chat"],
        help="Pipeline stage to run (default: all)"
    )
    stage, remaining = stage_parser.parse_known_args(argv)
    if stage.stage == "chat":
        from core.chatbot.cli import run_chat
        return run_chat(remaining)

    parser = argparse.ArgumentParser(
        description="Fashion Vision AI — Intelligent Garment Condition Inspector Pipeline",
        parents=[stage_parser],
    )
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Resume downloading any missing files from Google Drive (Stage 1)"
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Skip image archives during the download stage",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help=f"Number of training epochs (default: {NUM_EPOCHS})"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Batch size for DataLoader (default: {BATCH_SIZE})"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help=f"Learning rate for optimizer (default: {LEARNING_RATE})"
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        help=f"Maximum real CNN photos per class (default: {SAMPLES_PER_CLASS})"
    )
    parser.add_argument("--real-manifest", type=Path, help="CSV of additional real photos with filepath and label columns")
    parser.add_argument("--require-all-classes", action="store_true",
                        help="Require all four official classes for preparation, training and evaluation")
    parser.add_argument("--augment", action="store_true", help="Apply photometric and geometric training augmentation")
    parser.add_argument("--warm-start", type=Path, metavar="CHECKPOINT",
                        help="Initialize shared weights and matching class rows from a trained condition checkpoint")
    parser.add_argument("--action", choices=["check", "train", "predict"], default="train", help="Action for the crop stage")
    parser.add_argument("--image", type=Path, help="Image for crop prediction")
    parser.add_argument("--crop-samples-per-class", type=int, default=CROP_SAMPLES_PER_CLASS,
                        help="Maximum crop photos per class per benchmark")
    parser.add_argument("--require-all-datasets", action="store_true", help="Require usable crop data for all five DeepFashion benchmarks")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("--epochs, --batch-size and --lr must be positive")

    if args.stage == "crop":
        from core.crop import run_crop

        if args.action == "predict" and args.image is None:
            parser.error("--stage crop --action predict requires --image")
        try:
            return run_crop(args.action, image_path=args.image, samples_per_class=args.crop_samples_per_class,
                            require_all=args.require_all_datasets)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")

    from core.utils import setup_logger, set_seed
    from core.downloader import run_downloader
    from core.preprocess import run_preprocessing
    from core.dataset import get_data_loaders
    from core.train import run_training
    from core.evaluate import run_evaluation

    logger = setup_logger("MainPipeline")
    set_seed()

    start_total_time = time.time()

    print("\n" + "=" * 70)
    print("      FASHION VISION AI — INTELLIGENT GARMENT CONDITION INSPECTOR")
    print("                     End-to-End Deep Learning Pipeline")
    print("=" * 70)
    print(f"Target Stage:         {args.stage.upper()}")
    print(f"Raw Data Directory:   {RAW_DIR}")
    print(f"Real Data Directory:  {REAL_DATA_DIR}")
    print(f"Model Save Directory: {MODEL_DIR}")
    print("=" * 70 + "\n")

    # =========================================================================
    # STAGE 1: Dataset Verification & Downloader
    # =========================================================================
    if args.stage in ["all", "download"]:
        logger.info("[1/4] Starting Level 1: Dataset Verification & Downloader...")
        run_downloader(resume_missing=args.download_missing, metadata_only=args.metadata_only)

    # =========================================================================
    # STAGE 2: Data Preprocessing & Splitting
    # =========================================================================
    train_df, val_df, test_df = None, None, None
    if args.stage in ["all", "preprocess", "train", "evaluate"]:
        split_paths = [REAL_DATA_DIR / f"{name}.csv" for name in ("train", "val", "test")]
        if (args.stage in ["all", "preprocess"] or not all(path.is_file() for path in split_paths)
                or not (REAL_DATA_DIR / "images").is_dir()
                or args.real_manifest is not None or args.samples_per_class is not None):
            logger.info("[2/4] Starting Level 2: Data Preprocessing & Cleaning...")
            prep_out = run_preprocessing(
                samples_per_class=args.samples_per_class if args.samples_per_class is not None else SAMPLES_PER_CLASS,
                real_manifest=args.real_manifest,
                require_all_classes=args.require_all_classes,
            )
            train_df = prep_out["train_df"]
            val_df = prep_out["val_df"]
            test_df = prep_out["test_df"]
        else:
            logger.info("Loading existing real photo splits from %s", REAL_DATA_DIR)
            import pandas as pd
            train_df, val_df, test_df = (pd.read_csv(path) for path in split_paths)

    if args.require_all_classes and train_df is not None:
        for split_name, split in zip(("train", "val", "test"), (train_df, val_df, test_df)):
            missing = [label for label in CLASS_NAMES if label not in set(split["label"])]
            if missing:
                parser.exit(1, f"The {split_name} split is missing {', '.join(missing)}. Supply real photos with --real-manifest.\n")

    # Build DataLoaders if training or evaluation is requested
    train_loader, val_loader, test_loader = None, None, None
    if args.stage in ["all", "train", "evaluate"]:
        train_loader, val_loader, test_loader = get_data_loaders(
            train_df, val_df, test_df, batch_size=args.batch_size,
            augment_training=args.augment or args.require_all_classes,
            balance_training=args.require_all_classes
        )

    # =========================================================================
    # STAGE 3: Model Training
    # =========================================================================
    if args.stage in ["all", "train"]:
        logger.info("[3/4] Starting Level 3: Deep Learning Model Training...")
        if train_loader is None or val_loader is None:
            raise RuntimeError("DataLoaders could not be initialized for training.")

        run_training(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            class_names=train_df.sort_values("label_idx")["label"].drop_duplicates().tolist(),
            warm_start=args.warm_start,
            select_by_macro_f1=args.require_all_classes,
        )

    # =========================================================================
    # STAGE 4: Model Evaluation
    # =========================================================================
    if args.stage in ["all", "evaluate"]:
        logger.info("[4/4] Starting Level 4: Model Evaluation & Reporting...")
        if not BEST_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model checkpoint not found at {BEST_MODEL_PATH}. Run training first."
            )

        run_evaluation(
            test_loader=test_loader,
            test_df=test_df,
            model_checkpoint_path=BEST_MODEL_PATH
        )

    if args.stage == "all":
        from core.crop import run_crop

        run_crop("train", samples_per_class=args.crop_samples_per_class,
                 require_all=args.require_all_datasets, optional=True)

    total_pipeline_time = time.time() - start_total_time
    print("\n" + "=" * 70)
    print("                    PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Total Execution Time: {total_pipeline_time/60:.2f} minutes")
    print(f"Model Checkpoints & Outputs:")
    print(f"  • Best Model:           {MODEL_DIR / 'garment_classifier_best.pth'}")
    print(f"  • Training Curves:      {MODEL_DIR / 'training_curves.png'}")
    print(f"  • Confusion Matrix:     {MODEL_DIR / 'confusion_matrix.png'}")
    print(f"  • Evaluation Metrics:   {MODEL_DIR / 'evaluation_metrics.json'}")
    print(f"  • Classification Report:{MODEL_DIR / 'classification_report.txt'}")
    print(f"  • Predictions Summary:  {MODEL_DIR / 'predictions_summary.csv'}")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    sys.exit(main())
