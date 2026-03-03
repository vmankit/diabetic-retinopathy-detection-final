"""
Evaluation module — accuracy, precision, recall, F1, confusion matrix,
loss / accuracy curves, and overfitting detection.

All plots are saved to ``model_artifacts/`` (or a custom directory).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.logger import get_logger

logger = get_logger(__name__)


class Evaluator:
    """Comprehensive model evaluation on a held-out test set."""

    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        class_names: Optional[Dict[int, str]] = None,
        device: Optional[torch.device] = None,
        save_dir: Optional[Path] = None,
    ) -> None:
        from config import CLASS_NAMES, MODEL_DIR, get_device

        self.device = device or get_device()
        self.model = model.to(self.device)
        self.model.eval()
        self.test_loader = test_loader
        self.class_names = class_names or CLASS_NAMES
        self.save_dir = Path(save_dir or MODEL_DIR)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.all_preds: np.ndarray = np.array([])
        self.all_labels: np.ndarray = np.array([])
        self.all_probs: np.ndarray = np.array([])

    # ═════════════════════════════════════════════════════════════════════
    # Public API
    # ═════════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def evaluate(self) -> Dict[str, Any]:
        """
        Run inference on the test set and return a metrics dictionary.

        Returns:
            Dict with accuracy, precision, recall, f1, per_class_recall,
            confusion_matrix, and classification_report.
        """
        logger.info("═══ Evaluation started ═══")
        all_preds: List[int] = []
        all_labels: List[int] = []
        all_probs: List[np.ndarray] = []

        for images, labels in tqdm(self.test_loader, desc="Evaluating", ncols=100):
            images = images.to(self.device, non_blocking=True)
            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().tolist()

            all_preds.extend(preds)
            all_labels.extend(labels.tolist())
            all_probs.append(probs)

        self.all_preds = np.array(all_preds)
        self.all_labels = np.array(all_labels)
        self.all_probs = np.vstack(all_probs)

        acc = accuracy_score(self.all_labels, self.all_preds)
        f1 = f1_score(self.all_labels, self.all_preds, average="weighted", zero_division=0)
        prec = precision_score(self.all_labels, self.all_preds, average="weighted", zero_division=0)
        rec = recall_score(self.all_labels, self.all_preds, average="weighted", zero_division=0)
        per_class_rec = recall_score(self.all_labels, self.all_preds, average=None, zero_division=0)
        cm = confusion_matrix(self.all_labels, self.all_preds)
        report = classification_report(
            self.all_labels,
            self.all_preds,
            target_names=[self.class_names[i] for i in sorted(self.class_names)],
            zero_division=0,
        )

        metrics: Dict[str, Any] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "per_class_recall": {
                self.class_names[i]: round(float(v), 4)
                for i, v in enumerate(per_class_rec)
            },
            "confusion_matrix": cm.tolist(),
        }

        logger.info("─── Test Results ───")
        logger.info("  Accuracy  : %.4f", acc)
        logger.info("  Precision : %.4f", prec)
        logger.info("  Recall    : %.4f", rec)
        logger.info("  F1 (wt)   : %.4f", f1)
        logger.info("  Per-class recall:")
        for i, v in enumerate(per_class_rec):
            logger.info("    %s: %.4f", self.class_names.get(i, f"cls_{i}"), v)
        logger.info("\n%s", report)

        logger.info("═══ Evaluation complete ═══")
        return metrics

    # ═════════════════════════════════════════════════════════════════════
    # Plots
    # ═════════════════════════════════════════════════════════════════════

    def plot_confusion_matrix(self, filename: str = "confusion_matrix.png") -> Path:
        """Save a heatmap of the confusion matrix."""
        if self.all_labels.size == 0:
            raise RuntimeError("Call evaluate() first.")

        cm = confusion_matrix(self.all_labels, self.all_preds)
        labels = [self.class_names[i] for i in sorted(self.class_names)]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()

        path = self.save_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved → %s", path)
        return path

    @staticmethod
    def plot_training_curves(
        training_logs: List[Dict[str, Any]],
        save_dir: Optional[Path] = None,
    ) -> Tuple[Path, Path]:
        """
        Plot loss and accuracy curves from training logs.

        Returns:
            Tuple of (loss_plot_path, accuracy_plot_path).
        """
        from config import MODEL_DIR

        save_dir = Path(save_dir or MODEL_DIR)
        save_dir.mkdir(parents=True, exist_ok=True)

        epochs = [e["epoch"] for e in training_logs]
        train_loss = [e["train_loss"] for e in training_logs]
        val_loss = [e["val_loss"] for e in training_logs]
        train_acc = [e["train_acc"] for e in training_logs]
        val_acc = [e["val_acc"] for e in training_logs]

        # Loss curve
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(epochs, train_loss, "o-", label="Train Loss")
        ax1.plot(epochs, val_loss, "o-", label="Val Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training & Validation Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()
        loss_path = save_dir / "loss_curve.png"
        fig1.savefig(loss_path, dpi=150)
        plt.close(fig1)

        # Accuracy curve
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(epochs, train_acc, "o-", label="Train Accuracy")
        ax2.plot(epochs, val_acc, "o-", label="Val Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Training & Validation Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        acc_path = save_dir / "accuracy_curve.png"
        fig2.savefig(acc_path, dpi=150)
        plt.close(fig2)

        logger.info("Training curves saved → %s, %s", loss_path, acc_path)
        return loss_path, acc_path

    @staticmethod
    def detect_overfitting(
        training_logs: List[Dict[str, Any]],
        gap_threshold: float = 0.10,
    ) -> bool:
        """
        Check for overfitting by comparing final train vs. val metrics.

        Args:
            training_logs: Per-epoch log dicts.
            gap_threshold: Max tolerated accuracy gap.

        Returns:
            *True* if overfitting is detected.
        """
        if not training_logs:
            return False

        last = training_logs[-1]
        gap = last["train_acc"] - last["val_acc"]

        if gap > gap_threshold:
            logger.warning(
                "⚠  OVERFITTING detected — train_acc=%.4f  val_acc=%.4f  gap=%.4f (threshold=%.2f)",
                last["train_acc"], last["val_acc"], gap, gap_threshold,
            )
            logger.warning(
                "   Recommendations: increase dropout, add more augmentation, "
                "or reduce model capacity."
            )
            return True

        logger.info(
            "No overfitting — train/val accuracy gap %.4f ≤ %.2f", gap, gap_threshold
        )
        return False
