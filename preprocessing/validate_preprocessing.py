"""
Visual validation of the preprocessing pipeline.

Picks 5 random images from the training set, applies the full pipeline, and
saves a before / after comparison grid to ``static/preprocessing_check.png``.

Run standalone:
    python -m preprocessing.validate_preprocessing
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # non-interactive back-end
import matplotlib.pyplot as plt
import numpy as np

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import DATASET_DIR, IMAGE_SIZE, PROJECT_ROOT
from preprocessing.pipeline import preprocess_image
from utils.logger import get_logger

logger = get_logger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def _collect_images(root: Path, max_images: int = 5) -> list[Path]:
    """Recursively gather image paths under *root* and return a random sample."""
    all_imgs: list[Path] = []
    for ext in _IMAGE_EXTENSIONS:
        all_imgs.extend(root.rglob(f"*{ext}"))
    if not all_imgs:
        raise FileNotFoundError(f"No images found under {root}")
    return random.sample(all_imgs, min(max_images, len(all_imgs)))


def validate_preprocessing(
    dataset_dir: Path | None = None,
    n_images: int = 5,
    save_path: Path | None = None,
) -> Path:
    """
    Generate a visual comparison of raw vs. preprocessed images.

    Args:
        dataset_dir: Root of the dataset tree.
        n_images: Number of sample images.
        save_path: Where to save the figure.

    Returns:
        Path to the saved figure.
    """
    dataset_dir = dataset_dir or DATASET_DIR
    save_path = save_path or (PROJECT_ROOT / "static" / "preprocessing_check.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    images = _collect_images(dataset_dir / "train", n_images)
    logger.info("Validating preprocessing on %d images…", len(images))

    fig, axes = plt.subplots(len(images), 2, figsize=(8, 3 * len(images)))
    if len(images) == 1:
        axes = np.array([axes])

    for i, img_path in enumerate(images):
        raw_bgr = cv2.imread(str(img_path))
        if raw_bgr is None:
            logger.warning("Skipping unreadable image: %s", img_path)
            continue
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)

        processed_bgr = preprocess_image(raw_bgr, size=IMAGE_SIZE)
        processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

        axes[i, 0].imshow(raw_rgb)
        axes[i, 0].set_title(f"Raw — {img_path.name}", fontsize=8)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(processed_rgb)
        axes[i, 1].set_title("After pipeline", fontsize=8)
        axes[i, 1].axis("off")

    plt.suptitle("Preprocessing Validation (5 random samples)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    logger.info("Preprocessing validation saved → %s", save_path)
    return save_path


if __name__ == "__main__":
    validate_preprocessing()
