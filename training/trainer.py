"""
Training loop with early stopping, LR scheduling, class-weight handling,
per-epoch metrics logging, and automatic validation-gate checking.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from tqdm import tqdm

from utils.logger import get_logger

logger = get_logger(__name__)


class Trainer:
    """End-to-end training orchestrator with validation gates."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_weights: Optional[np.ndarray] = None,
        device: Optional[torch.device] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        num_epochs: int = 25,
        patience: int = 5,
        lr_patience: int = 3,
        lr_factor: float = 0.1,
        min_lr: float = 1e-7,
        save_dir: Optional[Path] = None,
    ) -> None:
        from config import get_device, MODEL_DIR

        self.device = device or get_device()
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.patience = patience
        self.save_dir = Path(save_dir or MODEL_DIR)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # ── Loss (with optional class weights) ───────────────────────────
        if class_weights is not None:
            cw_tensor = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=cw_tensor)
            logger.info("CrossEntropyLoss with class weights enabled.")
        else:
            self.criterion = nn.CrossEntropyLoss()

        # ── Optimizer + scheduler ────────────────────────────────────────
        self.optimizer = Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=lr_factor,
            patience=lr_patience,
            min_lr=min_lr,
        )

        # ── State ────────────────────────────────────────────────────────
        self.best_val_loss = float("inf")
        self.epochs_no_improve = 0
        self.training_logs: List[Dict[str, Any]] = []
        self.best_model_state: Optional[Dict] = None

        logger.info(
            "Trainer ready — device=%s  epochs=%d  patience=%d  lr=%.1e",
            self.device, num_epochs, patience, learning_rate,
        )

    # ═════════════════════════════════════════════════════════════════════
    # Public API
    # ═════════════════════════════════════════════════════════════════════

    def train(self) -> List[Dict[str, Any]]:
        """
        Run the full training loop.

        Returns:
            List of per-epoch log dicts.
        """
        logger.info("═══ Training started ═══")
        for epoch in range(1, self.num_epochs + 1):
            t0 = time.time()

            train_loss, train_acc = self._train_one_epoch(epoch)
            val_loss, val_acc, val_preds, val_labels = self._validate_one_epoch(epoch)

            # Metrics
            val_f1 = f1_score(val_labels, val_preds, average="weighted", zero_division=0)
            val_precision = precision_score(val_labels, val_preds, average="weighted", zero_division=0)
            val_recall = recall_score(val_labels, val_preds, average="weighted", zero_division=0)
            current_lr = self.optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0

            epoch_log = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 4),
                "val_f1": round(val_f1, 4),
                "val_precision": round(val_precision, 4),
                "val_recall": round(val_recall, 4),
                "lr": current_lr,
                "time_s": round(elapsed, 1),
            }
            self.training_logs.append(epoch_log)

            logger.info(
                "Epoch %02d/%02d  "
                "train_loss=%.4f  train_acc=%.4f  "
                "val_loss=%.4f  val_acc=%.4f  val_f1=%.4f  lr=%.1e  (%.1fs)",
                epoch, self.num_epochs,
                train_loss, train_acc, val_loss, val_acc, val_f1,
                current_lr, elapsed,
            )

            # Per-class recall
            self._log_per_class_recall(val_labels, val_preds)

            # Scheduler step
            self.scheduler.step(val_loss)

            # Early stopping check
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_no_improve = 0
                self.best_model_state = {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                }
                self._save_best_model()
            else:
                self.epochs_no_improve += 1
                logger.info(
                    "No improvement for %d epoch(s) (patience=%d)",
                    self.epochs_no_improve, self.patience,
                )

            if self.epochs_no_improve >= self.patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        # ── Post-training validation gates ───────────────────────────────
        self._check_validation_gates(val_preds, val_labels)
        self._save_training_logs()

        logger.info("═══ Training complete ═══")
        return self.training_logs

    # ═════════════════════════════════════════════════════════════════════
    # Epoch routines
    # ═════════════════════════════════════════════════════════════════════

    def _train_one_epoch(self, epoch: int) -> Tuple[float, float]:
        """Train for one epoch. Returns (loss, accuracy)."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"  Train {epoch:02d}",
            leave=False,
            ncols=100,
        )
        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")

        avg_loss = running_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def _validate_one_epoch(
        self, epoch: int
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """Validate for one epoch. Returns (loss, accuracy, predictions, labels)."""
        self.model.eval()
        running_loss = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []

        pbar = tqdm(
            self.val_loader,
            desc=f"  Val   {epoch:02d}",
            leave=False,
            ncols=100,
        )
        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        total = len(all_labels)
        avg_loss = running_loss / total
        accuracy = accuracy_score(all_labels, all_preds)

        return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)

    # ═════════════════════════════════════════════════════════════════════
    # Validation gates
    # ═════════════════════════════════════════════════════════════════════

    def _check_validation_gates(
        self, preds: np.ndarray, labels: np.ndarray
    ) -> None:
        """
        Post-training checks:
        - Model is NOT predicting majority class only
        - Accuracy ≥ 75 %  (if below → auto-diagnose)
        - Print confusion matrix
        """
        from config import MIN_ACCURACY_THRESHOLD, TARGET_F1_MIN

        unique_preds = np.unique(preds)
        if len(unique_preds) == 1:
            logger.warning(
                "⚠  MODEL PREDICTS SINGLE CLASS ONLY (%d). "
                "Likely collapsed — review class weights and learning rate.",
                unique_preds[0],
            )

        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="weighted", zero_division=0)

        logger.info("─── Validation Gate Report ───")
        logger.info("  Accuracy : %.4f", acc)
        logger.info("  Weighted F1: %.4f", f1)

        cm = confusion_matrix(labels, preds)
        logger.info("  Confusion matrix:\n%s", cm)

        if acc < MIN_ACCURACY_THRESHOLD:
            logger.warning(
                "⚠  Accuracy %.2f%% < %.0f%% threshold — running auto-diagnosis…",
                acc * 100, MIN_ACCURACY_THRESHOLD * 100,
            )
            self._auto_diagnose(preds, labels)

        if f1 < TARGET_F1_MIN:
            logger.warning(
                "⚠  F1 %.4f below target %.2f. Consider unfreezing backbone "
                "or increasing augmentation.",
                f1, TARGET_F1_MIN,
            )

    def _auto_diagnose(self, preds: np.ndarray, labels: np.ndarray) -> None:
        """Heuristic diagnosis when accuracy is below threshold."""
        diagnosis: List[str] = []

        # 1. Majority-class collapse
        unique_preds = np.unique(preds)
        if len(unique_preds) <= 2:
            diagnosis.append(
                "COLLAPSE: model predicts ≤2 classes. "
                "→ Enable class_weight in loss and reduce LR."
            )

        # 2. Frozen backbone holding model back
        frozen = not any(
            p.requires_grad for p in self.model.backbone.parameters()  # type: ignore[attr-defined]
        )
        if frozen:
            diagnosis.append(
                "FROZEN BACKBONE: consider unfreezing last 1-2 blocks for fine-tuning."
            )

        # 3. Class imbalance
        from collections import Counter
        label_dist = Counter(labels.tolist())
        counts = list(label_dist.values())
        if max(counts) / (min(counts) + 1) > 5:
            diagnosis.append(
                "SEVERE IMBALANCE: ratio >5×. "
                "→ Ensure class_weight is applied to CrossEntropyLoss."
            )

        # 4. Learning rate
        current_lr = self.optimizer.param_groups[0]["lr"]
        if current_lr < 1e-6:
            diagnosis.append("LR VERY LOW: scheduler may have decayed too aggressively.")

        if not diagnosis:
            diagnosis.append("No obvious issue detected. Try more epochs or stronger augmentation.")

        logger.warning("─── Auto-Diagnosis ───")
        for i, item in enumerate(diagnosis, 1):
            logger.warning("  %d. %s", i, item)

    # ═════════════════════════════════════════════════════════════════════
    # Per-class recall logging
    # ═════════════════════════════════════════════════════════════════════

    def _log_per_class_recall(
        self, labels: np.ndarray, preds: np.ndarray
    ) -> None:
        from config import CLASS_NAMES

        per_class_recall = recall_score(
            labels, preds, average=None, zero_division=0
        )
        for cls_id, rec in enumerate(per_class_recall):
            name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
            logger.info("    Recall [%d %s]: %.4f", cls_id, name, rec)

    # ═════════════════════════════════════════════════════════════════════
    # Saving
    # ═════════════════════════════════════════════════════════════════════

    def _save_best_model(self) -> None:
        from config import BEST_MODEL_PATH

        BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.best_model_state, str(BEST_MODEL_PATH))
        logger.info("Best model saved → %s", BEST_MODEL_PATH)

    def _save_training_logs(self) -> None:
        from config import TRAINING_LOGS_PATH

        TRAINING_LOGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(TRAINING_LOGS_PATH, "w", encoding="utf-8") as f:
            json.dump(self.training_logs, f, indent=2)
        logger.info("Training logs saved → %s", TRAINING_LOGS_PATH)

    # ═════════════════════════════════════════════════════════════════════
    # Convenience factory
    # ═════════════════════════════════════════════════════════════════════

    @classmethod
    def from_config(
        cls,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_weights: Optional[np.ndarray] = None,
    ) -> "Trainer":
        """Create a Trainer using parameters from ``config.py``."""
        from config import (
            LEARNING_RATE, WEIGHT_DECAY, NUM_EPOCHS,
            EARLY_STOPPING_PATIENCE, LR_SCHEDULER_PATIENCE,
            LR_SCHEDULER_FACTOR, MIN_LR,
        )
        return cls(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            learning_rate=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            num_epochs=NUM_EPOCHS,
            patience=EARLY_STOPPING_PATIENCE,
            lr_patience=LR_SCHEDULER_PATIENCE,
            lr_factor=LR_SCHEDULER_FACTOR,
            min_lr=MIN_LR,
        )
