"""
ResNet-50 model for Diabetic Retinopathy grading.

Architecture
────────────
ResNet-50 (ImageNet pretrained, frozen backbone by default)
└── FC head:
    Linear(2048 → 512) → ReLU → Dropout(0.5) → Linear(512 → 5)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights

from utils.logger import get_logger

logger = get_logger(__name__)


class DRModel(nn.Module):
    """Diabetic Retinopathy classifier built on a ResNet-50 backbone."""

    def __init__(
        self,
        num_classes: int = 5,
        feature_dim: int = 2048,
        hidden_dim: int = 512,
        dropout_rate: float = 0.5,
        freeze_backbone: bool = True,
        pretrained: bool = True,
    ) -> None:
        """
        Args:
            num_classes: Number of DR severity grades (0-4).
            feature_dim: Output dimension of the backbone (2048 for ResNet-50).
            hidden_dim: Hidden layer size in the classification head.
            dropout_rate: Dropout probability.
            freeze_backbone: If *True*, all backbone parameters are frozen.
            pretrained: Use ImageNet-pretrained weights.
        """
        super().__init__()

        # ── Backbone ─────────────────────────────────────────────────────
        if pretrained:
            try:
                weights = ResNet50_Weights.IMAGENET1K_V2
                backbone = models.resnet50(weights=weights)
                logger.info("Loaded ImageNet-pretrained ResNet-50 weights.")
            except Exception as exc:
                logger.warning(
                    "Failed to download pretrained weights (%s). "
                    "Falling back to random initialisation.", exc,
                )
                backbone = models.resnet50(weights=None)
        else:
            backbone = models.resnet50(weights=None)

        # Strip the original FC layer; keep everything up to avgpool
        self.backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.avgpool = backbone.avgpool

        # Keep a direct reference for Grad-CAM hook registration
        self.layer4 = backbone.layer4

        # ── Classification head ──────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

        # ── Optionally freeze backbone ───────────────────────────────────
        if freeze_backbone:
            self.freeze_backbone()

        n_total = sum(p.numel() for p in self.parameters())
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            "DRModel created — total params: %s, trainable: %s (backbone %s)",
            f"{n_total:,}",
            f"{n_train:,}",
            "frozen" if freeze_backbone else "trainable",
        )

    # ── Forward ──────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, 3, 224, 224).

        Returns:
            Logits of shape (B, num_classes).
        """
        features = self.backbone(x)           # (B, 2048, 7, 7)
        pooled = self.avgpool(features)        # (B, 2048, 1, 1)
        pooled = torch.flatten(pooled, 1)      # (B, 2048)
        logits = self.classifier(pooled)       # (B, num_classes)
        return logits

    # ── Backbone control ─────────────────────────────────────────────────
    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("Backbone frozen.")

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen — all parameters trainable.")

    # ── Grad-CAM helpers ─────────────────────────────────────────────────
    def get_target_layer(self) -> nn.Module:
        """Return the last convolutional block (``layer4``) for Grad-CAM."""
        return self.layer4

    # ── Factory ──────────────────────────────────────────────────────────
    @classmethod
    def from_config(cls) -> "DRModel":
        """Instantiate model using values from ``config.py``."""
        from config import (
            NUM_CLASSES, FEATURE_DIM, HIDDEN_DIM, DROPOUT_RATE, FREEZE_BACKBONE,
        )
        return cls(
            num_classes=NUM_CLASSES,
            feature_dim=FEATURE_DIM,
            hidden_dim=HIDDEN_DIM,
            dropout_rate=DROPOUT_RATE,
            freeze_backbone=FREEZE_BACKBONE,
        )

    @classmethod
    def load_trained(cls, checkpoint_path: Optional[str] = None, device=None) -> "DRModel":
        """
        Load a trained model from a checkpoint.

        Args:
            checkpoint_path: Path to ``.pth`` file. Defaults to ``config.BEST_MODEL_PATH``.
            device: Target device. Defaults to ``config.get_device()``.

        Returns:
            Model in eval mode with loaded weights.
        """
        from config import BEST_MODEL_PATH, get_device

        checkpoint_path = checkpoint_path or str(BEST_MODEL_PATH)
        device = device or get_device()

        model = cls.from_config()
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.to(device)
        model.eval()
        logger.info("Model loaded from %s → %s", checkpoint_path, device)
        return model
