from pathlib import Path

# ==========================================
# Base Directories
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent

# Raw data directory: supports both data/raw and raw junction
RAW_DIR = BASE_DIR / "data" / "raw"
if not RAW_DIR.exists() and (BASE_DIR / "raw").is_dir():
    RAW_DIR = BASE_DIR / "raw"

# Cleaned data directory
CLEANED_DIR = BASE_DIR / "data" / "cleaned"
CLEANED_IMAGES_DIR = CLEANED_DIR / "images"
REAL_DATA_DIR = CLEANED_DIR / "real"

# Model directory for saving weights and evaluation outputs
MODEL_DIR = BASE_DIR / "model"

# Logs directory
LOGS_DIR = BASE_DIR / "logs"

# Ensure essential directories exist
for directory in [RAW_DIR, CLEANED_DIR, CLEANED_IMAGES_DIR, MODEL_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ==========================================
# Google Drive Dataset Manifest Settings
# ==========================================
GDRIVE_FOLDER_ID = "0B7EVK8r0v71pQ2FuZ0k0QnhBQnc"
GDRIVE_RESOURCEKEY = "0-NWldFxSChFuCpK4nzAIGsg"
DOWNLOAD_STATUS_FILE = RAW_DIR / "download_status.json"
DOWNLOAD_LOG_FILE = RAW_DIR / "download_progress.log"

# ==========================================
# Classification Challenge Classes
# ==========================================
CLASS_NAMES = [
    "properly_displayed",
    "inside_out",
    "back_side",
    "poorly_positioned"
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# Human-readable labels (Persian & English)
CLASS_LABELS_FA = {
    "properly_displayed": "نمایش صحیح (Properly Displayed)",
    "inside_out": "وارونه / پشت و رو (Inside Out)",
    "back_side": "نمای پشت (Back Side)",
    "poorly_positioned": "قرارگیری نامناسب (Poorly Positioned)"
}

# ==========================================
# Dataset Splits & Preprocessing Defaults
# ==========================================
IMAGE_SIZE = (128, 128)
SAMPLES_PER_CLASS = 1200
CROP_SAMPLES_PER_CLASS = 3000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Normalization constants (ImageNet defaults)
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# ==========================================
# Model Training Hyperparameters
# ==========================================
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 4

# Checkpoint paths
BEST_MODEL_PATH = MODEL_DIR / "garment_classifier_best.pth"
CROP_MODEL_PATH = MODEL_DIR / "clothing_model.pkl"
CROP_METRICS_PATH = MODEL_DIR / "crop_evaluation.json"
LATEST_MODEL_PATH = MODEL_DIR / "garment_classifier_latest.pth"
TRAINING_HISTORY_PATH = MODEL_DIR / "training_history.json"
EVALUATION_METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
CLASSIFICATION_REPORT_PATH = MODEL_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = MODEL_DIR / "training_curves.png"
PREDICTIONS_CSV_PATH = MODEL_DIR / "predictions_summary.csv"
