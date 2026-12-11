import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from core.config import (
    BEST_MODEL_PATH,
    EVALUATION_METRICS_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    PREDICTIONS_CSV_PATH,
    REAL_DATA_DIR,
    CLASS_LABELS_FA
)
from core.model import GarmentConditionCNN
from core.dataset import GarmentDataset
from core.utils import setup_logger, get_device, plot_confusion_matrix

logger = setup_logger("Level4-Evaluate")

def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    test_df: pd.DataFrame,
    device: torch.device
) -> dict:
    """Evaluates the model over test data, collects predictions and metrics."""
    model.eval()
    class_names = model.class_names
    labels = range(len(class_names))
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)

            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # 1. Core Metrics
    acc = float(accuracy_score(all_targets, all_preds))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="weighted", zero_division=0
    )

    # 2. Textual Classification Report
    target_names = [CLASS_LABELS_FA[name] for name in class_names]
    report_dict = classification_report(
        all_targets,
        all_preds,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    report_text = classification_report(
        all_targets,
        all_preds,
        labels=labels,
        target_names=target_names,
        digits=4,
        zero_division=0
    )

    # 3. Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds, labels=labels)

    # 4. Detailed Predictions DataFrame
    pred_records = []
    for i in range(len(all_targets)):
        true_name = class_names[all_targets[i]]
        pred_name = class_names[all_preds[i]]
        conf = float(all_probs[i][all_preds[i]])
        orig_row = test_df.iloc[i] if i < len(test_df) else {}
        relative_path = orig_row.get("relative_path")

        record = {
            "image_id": orig_row.get("image_id", f"img_{i}"),
            "filepath": relative_path if pd.notna(relative_path) and relative_path else orig_row.get("filepath", ""),
            "true_condition": true_name,
            "predicted_condition": pred_name,
            "confidence": round(conf, 4),
            "is_correct": bool(true_name == pred_name)
        }
        for c_idx, c_name in enumerate(class_names):
            record[f"prob_{c_name}"] = round(float(all_probs[i][c_idx]), 4)
        pred_records.append(record)

    pred_df = pd.DataFrame(pred_records)

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(precision_macro), 4),
        "recall_macro": round(float(recall_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(precision_weighted), 4),
        "recall_weighted": round(float(recall_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm,
        "predictions_df": pred_df
    }

def run_evaluation(
    test_loader: DataLoader = None,
    test_df: pd.DataFrame = None,
    model_checkpoint_path: Path = BEST_MODEL_PATH
) -> dict:
    """
    Level 4 entry point:
    Loads trained model, performs complete evaluation on test set,
    plots confusion matrix, and saves all evaluation artifacts to `model/`.
    """
    logger.info("==================================================")
    logger.info("STAGE 4: Model Evaluation & Reporting")
    logger.info("==================================================")

    device = get_device()
    logger.info(f"Evaluation Device: {device}")

    # Load Model
    if not model_checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {model_checkpoint_path}")

    model = GarmentConditionCNN.from_checkpoint(model_checkpoint_path, device)
    logger.info(f"Loaded trained model weights from: {model_checkpoint_path.name}")

    # Load Test Data if not passed
    if test_loader is None or test_df is None:
        test_csv = REAL_DATA_DIR / "test.csv"
        if not test_csv.exists():
            raise FileNotFoundError(f"Test split CSV not found at: {test_csv}")
        test_df = pd.read_csv(test_csv)
        test_dataset = GarmentDataset(test_df, is_training=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    expected_labels = test_df["label"].map({name: i for i, name in enumerate(model.class_names)})
    if not expected_labels.eq(test_df["label_idx"]).all():
        raise ValueError("The checkpoint and real test split use different class indices. Train on the current split first.")

    logger.info(f"Evaluating model on {len(test_df)} test samples...")
    results = evaluate_model(model, test_loader, test_df, device)

    # 1. Save Classification Report Text
    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("Fashion Vision AI — Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(results["classification_report_text"] + "\n")
    logger.info(f"Saved classification report to: {CLASSIFICATION_REPORT_PATH}")

    # 2. Save Numerical Metrics JSON
    metrics_summary = {
        "test_accuracy": results["accuracy"],
        "precision_macro": results["precision_macro"],
        "recall_macro": results["recall_macro"],
        "f1_macro": results["f1_macro"],
        "precision_weighted": results["precision_weighted"],
        "recall_weighted": results["recall_weighted"],
        "f1_weighted": results["f1_weighted"],
        "per_class": results["classification_report_dict"],
        "total_test_samples": len(test_df)
    }
    with open(EVALUATION_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved numerical metrics to: {EVALUATION_METRICS_PATH}")

    # 3. Save Confusion Matrix Plot
    try:
        plot_confusion_matrix(results["confusion_matrix"], list(model.class_names), CONFUSION_MATRIX_PATH)
        logger.info(f"Saved confusion matrix plot to: {CONFUSION_MATRIX_PATH}")
    except Exception as e:
        logger.warning(f"Could not save confusion matrix plot: {e}")

    # 4. Save Predictions CSV
    results["predictions_df"].to_csv(PREDICTIONS_CSV_PATH, index=False)
    logger.info(f"Saved test predictions summary to: {PREDICTIONS_CSV_PATH}")

    # Print Report Summary to Console
    print("\n" + "=" * 65)
    print("                FINAL TEST EVALUATION RESULTS")
    print("=" * 65)
    print(f"Overall Test Accuracy: {results['accuracy'] * 100:.2f}%")
    print(f"Macro F1-Score:        {results['f1_macro'] * 100:.2f}%")
    print(f"Weighted F1-Score:     {results['f1_weighted'] * 100:.2f}%")
    print("-" * 65)
    report_text = results["classification_report_text"]
    try:
        print(report_text)
    except UnicodeEncodeError:
        for label in model.class_names:
            report_text = report_text.replace(CLASS_LABELS_FA[label], label)
        print(report_text)
    print("=" * 65 + "\n")

    return results

if __name__ == "__main__":
    run_evaluation()
