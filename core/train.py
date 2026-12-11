import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from core.config import (
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
    BEST_MODEL_PATH,
    LATEST_MODEL_PATH,
    TRAINING_HISTORY_PATH,
    TRAINING_CURVES_PATH,
    CLASS_NAMES
)
from core.model import GarmentConditionCNN
from core.utils import setup_logger, set_seed, get_device, plot_training_curves

logger = setup_logger("Level3-Train")


def save_checkpoint(checkpoint, destination):
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        staging = Path(file.name)
    try:
        torch.save(checkpoint, staging)
        staging.replace(destination)
    finally:
        staging.unlink(missing_ok=True)

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> tuple[float, float]:
    """Runs a single training epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc

def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_count: int,
) -> tuple[float, float, float]:
    """Runs a single validation epoch."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    predicted_labels = []
    true_labels = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)
            predicted_labels.extend(preds.tolist())
            true_labels.extend(targets.tolist())

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    macro_f1 = f1_score(true_labels, predicted_labels, labels=range(class_count), average="macro", zero_division=0)
    return epoch_loss, epoch_acc, float(macro_f1)

def run_training(
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = EARLY_STOPPING_PATIENCE,
    class_names=CLASS_NAMES,
    warm_start: Path | None = None,
    select_by_macro_f1: bool = False,
) -> dict:
    """
    Level 3 entry point:
    Trains the GarmentConditionCNN, optimizes weights, tracks metrics,
    and checkpoints the best model into `model/`.
    """
    logger.info("==================================================")
    logger.info("STAGE 3: Model Training (GarmentConditionCNN)")
    logger.info("==================================================")

    set_seed()
    device = get_device()
    logger.info(f"Training Device: {device}")
    logger.info(f"Target Epochs: {num_epochs} | Batch Size: {train_loader.batch_size} | Learning Rate: {learning_rate}")

    if warm_start is None:
        model = GarmentConditionCNN(num_classes=len(class_names), class_names=class_names)
    else:
        model = GarmentConditionCNN.from_checkpoint(warm_start)
        previous = model.classifier[-1]
        head = nn.Linear(previous.in_features, len(class_names))
        with torch.no_grad():
            for index, name in enumerate(class_names):
                if name in model.class_names:
                    old_index = model.class_names.index(name)
                    head.weight[index].copy_(previous.weight[old_index])
                    head.bias[index].copy_(previous.bias[old_index])
        model.classifier[-1] = head
        model.class_names = tuple(class_names)
        logger.info("Initialized shared weights from %s", warm_start.name)
    model.to(device)
    logger.info(f"CNN channels: {model.channels} | Parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1_macro": [],
        "learning_rates": []
    }

    best_val_acc = -1.0
    best_score = -1.0
    selection_metric = "macro F1" if select_by_macro_f1 else "accuracy"
    best_epoch = 0
    epochs_no_improve = 0

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = validate_one_epoch(model, val_loader, criterion, device, len(class_names))
        scheduler.step()

        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["val_f1_macro"].append(round(val_f1, 4))
        history["learning_rates"].append(round(current_lr, 6))

        logger.info(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:5.2f}% | Val Macro F1: {val_f1:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        # Save Latest Checkpoint
        save_checkpoint({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "channels": model.channels,
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "val_f1_macro": val_f1,
            "val_loss": val_loss,
            "classes": list(class_names)
        }, LATEST_MODEL_PATH)

        # Check for Best Checkpoint
        score = val_f1 if select_by_macro_f1 else val_acc
        if score > best_score:
            best_score = score
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_no_improve = 0

            save_checkpoint({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "channels": model.channels,
                "val_acc": val_acc,
                "val_f1_macro": val_f1,
                "val_loss": val_loss,
                "classes": list(class_names),
                "history": history
            }, BEST_MODEL_PATH)
            logger.info("Saved %s at validation %s %.4f", BEST_MODEL_PATH.name, selection_metric, score)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"Early stopping triggered after {epoch} epochs (No improvement for {patience} epochs).")
                break

    total_time = time.time() - start_time
    logger.info(f"Training completed in {total_time/60:.2f} minutes.")
    logger.info("Best validation %s %.4f at epoch %d", selection_metric, best_score, best_epoch)

    # Save training history JSON
    with open(TRAINING_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Plot training curves
    try:
        plot_training_curves(history, TRAINING_CURVES_PATH)
        logger.info(f"Training curves plot saved to: {TRAINING_CURVES_PATH}")
    except Exception as e:
        logger.warning(f"Could not generate training plot: {e}")

    logger.info(f"Best model saved in: {BEST_MODEL_PATH}")

    return {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "history": history,
        "model_path": str(BEST_MODEL_PATH)
    }

if __name__ == "__main__":
    import sys
    from main import main

    sys.exit(main(["--stage", "train", *sys.argv[1:]]))
