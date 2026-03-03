"""
Central configuration for Diabetic Retinopathy Detection System.
All configurable parameters. No hardcoded paths — everything derived from PROJECT_ROOT.
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple

# ─── Project Root ────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).parent.resolve()

# ─── Dataset ─────────────────────────────────────────────────────────────────
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
TRAIN_DIR: Path = DATASET_DIR / "train"
VAL_DIR: Path = DATASET_DIR / "val"
TEST_DIR: Path = DATASET_DIR / "test"

# ─── Classes ─────────────────────────────────────────────────────────────────
NUM_CLASSES: int = 3
CLASS_NAMES: Dict[int, str] = {
    0: "No DR",
    1: "Non-Proliferative DR",
    2: "Severe / Proliferative DR",
}
# Remap from 5-class folder names (0-4) to 3-class labels
CLASS_REMAP: Dict[int, int] = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2}
ORIGINAL_NUM_CLASSES: int = 5

# ─── Preprocessing ───────────────────────────────────────────────────────────
IMAGE_SIZE: Tuple[int, int] = (224, 224)
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)
BEN_GRAHAM_SIGMA: int = 10
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# ─── Augmentation (train only) ──────────────────────────────────────────────
ROTATION_DEGREES: int = 30
HORIZONTAL_FLIP_PROB: float = 0.5
ZOOM_SCALE: Tuple[float, float] = (0.8, 1.2)

# ─── Model ───────────────────────────────────────────────────────────────────
MODEL_DIR: Path = PROJECT_ROOT / "model_artifacts"
BEST_MODEL_PATH: Path = MODEL_DIR / "best_model.pth"
CLASS_INDICES_PATH: Path = MODEL_DIR / "class_indices.json"
TRAINING_LOGS_PATH: Path = MODEL_DIR / "training_logs.json"

BACKBONE: str = "resnet50"
FEATURE_DIM: int = 2048
HIDDEN_DIM: int = 512
DROPOUT_RATE: float = 0.5
FREEZE_BACKBONE: bool = True

# ─── Training ────────────────────────────────────────────────────────────────
BATCH_SIZE: int = 16
NUM_EPOCHS: int = 15
LEARNING_RATE: float = 1e-4
WEIGHT_DECAY: float = 1e-5
EARLY_STOPPING_PATIENCE: int = 5
LR_SCHEDULER_PATIENCE: int = 3
LR_SCHEDULER_FACTOR: float = 0.1
MIN_LR: float = 1e-7
NUM_WORKERS: int = 0  # 0 is safest on Windows; increase on Linux
RANDOM_SEED: int = 42

# Training validation gates
MIN_ACCURACY_THRESHOLD: float = 0.60
TARGET_ACCURACY_RANGE: Tuple[float, float] = (0.85, 0.95)
TARGET_F1_MIN: float = 0.60

# ─── Grad-CAM ────────────────────────────────────────────────────────────────
GRADCAM_TARGET_LAYER: str = "layer4"
GRADCAM_COLORMAP: int = 2  # cv2.COLORMAP_JET
GRADCAM_ALPHA: float = 0.4

# ─── Flask ───────────────────────────────────────────────────────────────────
FLASK_HOST: str = "0.0.0.0"
FLASK_PORT: int = 5000
FLASK_DEBUG: bool = False
UPLOAD_FOLDER: Path = PROJECT_ROOT / "static" / "uploads"
HEATMAP_FOLDER: Path = PROJECT_ROOT / "static" / "heatmaps"
ALLOWED_EXTENSIONS: set = {"png", "jpg", "jpeg", "bmp", "tiff"}
MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024  # 16 MB

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_DIR: Path = PROJECT_ROOT / "logs"
LOG_LEVEL: str = "INFO"


def get_device():
    """Return the best available torch device (lazy import)."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs() -> None:
    """Create all required directories if they do not exist."""
    for d in (MODEL_DIR, UPLOAD_FOLDER, HEATMAP_FOLDER, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
