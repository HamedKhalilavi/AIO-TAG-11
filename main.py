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

from core.config import (
    RAW_DIR,
    CLEANED_DIR,
    MODEL_DIR,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    SAMPLES_PER_CLASS,
    BEST_MODEL_PATH
)

def main(argv=None):
    stage_parser = argparse.ArgumentParser(add_help=False)
    stage_parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "download", "preprocess", "train", "evaluate", "chat"],
        help="Pipeline stage to run: all (default), download, preprocess, train, evaluate, chat"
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
        default=SAMPLES_PER_CLASS,
        help=f"Number of balanced image samples per class (default: {SAMPLES_PER_CLASS})"
    )
    args = parser.parse_args(argv)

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
    print(f"Cleaned Directory:    {CLEANED_DIR}")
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
        if args.stage in ["all", "preprocess"] or not (CLEANED_DIR / "train.csv").exists():
            logger.info("[2/4] Starting Level 2: Data Preprocessing & Cleaning...")
            prep_out = run_preprocessing(samples_per_class=args.samples_per_class)
            train_df = prep_out["train_df"]
            val_df = prep_out["val_df"]
            test_df = prep_out["test_df"]
        else:
            logger.info("Found existing cleaned splits in data/cleaned/, loading existing CSVs...")
            import pandas as pd
            train_df = pd.read_csv(CLEANED_DIR / "train.csv")
            val_df = pd.read_csv(CLEANED_DIR / "val.csv")
            test_df = pd.read_csv(CLEANED_DIR / "test.csv")

    # Build DataLoaders if training or evaluation is requested
    train_loader, val_loader, test_loader = None, None, None
    if args.stage in ["all", "train", "evaluate"]:
        train_loader, val_loader, test_loader = get_data_loaders(
            train_df, val_df, test_df, batch_size=args.batch_size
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
            learning_rate=args.lr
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
