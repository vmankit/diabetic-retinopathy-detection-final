"""
run_training.py — main entry-point for the full training pipeline.

Orchestrates:
  1. Seed & logging setup
  2. Directory creation
  3. Dataset loading (auto-format detection)
  4. Preprocessing validation (5 random images)
  5. Model initialisation
  6. Training with validation gates
  7. Evaluation on test set
  8. Training-curve plots + overfitting check
  9. Grad-CAM validation on 3 test images
 10. Artifact saving (model, class_indices, training_logs)

Usage:
    python run_training.py
    python run_training.py --dataset_dir /path/to/dataset --epochs 30
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

# Ensure project root on path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import (
    BATCH_SIZE,
    DATASET_DIR,
    NUM_EPOCHS,
    NUM_WORKERS,
    ensure_dirs,
)
from utils.logger import get_logger
from utils.seed import set_global_seed

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DR classifier")
    parser.add_argument("--dataset_dir", type=str, default=None,
                        help="Override dataset root directory")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── 1. Seed & dirs ───────────────────────────────────────────────────
    set_global_seed(args.seed)
    ensure_dirs()
    logger.info("═══════════════════════════════════════════════════════")
    logger.info("  Diabetic Retinopathy Detection — Training Pipeline  ")
    logger.info("═══════════════════════════════════════════════════════")

    # ── 2. Preprocessing transforms ──────────────────────────────────────
    from preprocessing.pipeline import get_train_transform, get_val_transform

    train_transform = get_train_transform()
    val_transform = get_val_transform()

    # ── 3. Dataset loading ───────────────────────────────────────────────
    from data.dataset_loader import DatasetLoader

    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else DATASET_DIR
    loader = DatasetLoader(
        dataset_dir=dataset_dir,
        batch_size=args.batch_size or BATCH_SIZE,
        num_workers=NUM_WORKERS,
        train_transform=train_transform,
        val_transform=val_transform,
    ).load()

    train_loader, val_loader, test_loader = loader.get_dataloaders()
    loader.save_class_indices()

    # ── 4. Preprocessing visual validation ───────────────────────────────
    try:
        from preprocessing.validate_preprocessing import validate_preprocessing
        validate_preprocessing(dataset_dir=dataset_dir)
    except Exception as exc:
        logger.warning("Preprocessing validation skipped: %s", type(exc).__name__)

    # ── 5. Class weights ─────────────────────────────────────────────────
    class_weights = loader.compute_class_weights()

    # ── 6. Model ─────────────────────────────────────────────────────────
    from model.resnet_model import DRModel

    model = DRModel.from_config()

    # ── 7. Training ──────────────────────────────────────────────────────
    from training.trainer import Trainer

    import config
    epochs = args.epochs or NUM_EPOCHS

    trainer = Trainer.from_config(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
    )
    if args.epochs:
        trainer.num_epochs = args.epochs

    training_logs = trainer.train()

    # ── 8. Evaluation ────────────────────────────────────────────────────
    if test_loader is not None:
        from training.evaluate import Evaluator

        # Reload best weights
        best_model = DRModel.load_trained()
        evaluator = Evaluator(best_model, test_loader)
        metrics = evaluator.evaluate()
        evaluator.plot_confusion_matrix()
    else:
        logger.warning("No test set found — skipping held-out evaluation.")

    # ── 9. Training curves + overfitting ─────────────────────────────────
    from training.evaluate import Evaluator as EvalCls

    EvalCls.plot_training_curves(training_logs)
    EvalCls.detect_overfitting(training_logs)

    # ── 10. Grad-CAM validation on 3 test images ────────────────────────
    try:
        from model.gradcam import validate_gradcam
        from config import get_device

        best_model = DRModel.load_trained()
        test_image_dir = dataset_dir / "test"
        if test_image_dir.is_dir():
            all_test_imgs = list(test_image_dir.rglob("*.png")) + \
                            list(test_image_dir.rglob("*.jpg")) + \
                            list(test_image_dir.rglob("*.jpeg"))
            if len(all_test_imgs) >= 3:
                sample_imgs = random.sample(all_test_imgs, 3)
                validate_gradcam(best_model, [str(p) for p in sample_imgs],
                                 device=get_device())
            else:
                logger.warning("Fewer than 3 test images — Grad-CAM validation skipped.")
        else:
            logger.warning("No test/ directory — Grad-CAM validation skipped.")
    except Exception as exc:
        logger.error("Grad-CAM validation failed: %s", exc)

    logger.info("═══ Pipeline complete. Artifacts in model_artifacts/ ═══")


if __name__ == "__main__":
    main()
