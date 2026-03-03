"""
Grad-CAM visualisation for Diabetic Retinopathy predictions.

Hooks ``layer4`` (last conv block) of ResNet-50, computes class-discriminative
activation heatmaps, and overlays them on the original image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.logger import get_logger

logger = get_logger(__name__)


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Usage::

        gradcam = GradCAM(model, model.get_target_layer())
        heatmap = gradcam.generate(input_tensor)
        overlay  = GradCAM.overlay_heatmap(heatmap, original_bgr)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        """
        Args:
            model: The full DR model (must be in eval mode for inference).
            target_layer: The convolutional layer to hook (e.g. ``model.layer4``).
        """
        self.model = model
        self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        # Register hooks
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

        logger.debug("Grad-CAM hooks registered on %s", target_layer.__class__.__name__)

    # ── Hook callbacks ───────────────────────────────────────────────────
    def _save_activation(self, _module, _input, output) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self._gradients = grad_output[0].detach()

    # ── Core ─────────────────────────────────────────────────────────────
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap.

        Args:
            input_tensor: Preprocessed image tensor of shape ``(1, 3, H, W)``.
            target_class: Class index to highlight. If *None*, use the
                          predicted class.

        Returns:
            Heatmap as a uint8 numpy array of shape ``(H, W)`` in [0, 255].
        """
        self.model.eval()

        # Ensure gradient graph flows through the frozen backbone so
        # the backward hook on layer4 fires.
        input_tensor = input_tensor.requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass for the target class
        self.model.zero_grad()
        score = output[0, target_class]
        score.backward(retain_graph=True)

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not fire — check the target layer.")

        # Global-average-pool the gradients → channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activation maps
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)  # keep only positive influence

        # Normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        if cam.max() != cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        # Resize to input spatial size
        cam_uint8 = (cam * 255).astype(np.uint8)
        cam_resized = cv2.resize(
            cam_uint8,
            (input_tensor.shape[3], input_tensor.shape[2]),
            interpolation=cv2.INTER_LINEAR,
        )
        return cam_resized

    # ── Overlay ──────────────────────────────────────────────────────────
    @staticmethod
    def overlay_heatmap(
        heatmap: np.ndarray,
        original_bgr: np.ndarray,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.4,
    ) -> np.ndarray:
        """
        Blend a Grad-CAM heatmap onto the original image.

        Args:
            heatmap: Grayscale heatmap (uint8, H×W).
            original_bgr: Original BGR image (uint8, H×W×3).
            colormap: OpenCV colormap constant.
            alpha: Heatmap opacity.

        Returns:
            Blended BGR image (uint8).
        """
        # Ensure heatmap matches image size
        if heatmap.shape[:2] != original_bgr.shape[:2]:
            heatmap = cv2.resize(
                heatmap,
                (original_bgr.shape[1], original_bgr.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        colored = cv2.applyColorMap(heatmap, colormap)
        blended = cv2.addWeighted(original_bgr, 1 - alpha, colored, alpha, 0)
        return blended

    # ── High-level convenience ───────────────────────────────────────────
    def predict_with_gradcam(
        self,
        image_path: str,
        device: Optional[torch.device] = None,
    ) -> Tuple[int, float, np.ndarray]:
        """
        Full pipeline: read image → preprocess → predict → Grad-CAM overlay.

        Args:
            image_path: Path to a fundus image on disk.
            device: Torch device.

        Returns:
            ``(prediction, confidence, heatmap_overlay_bgr)``
        """
        from config import get_device
        from preprocessing.pipeline import preprocess_for_inference

        device = device or get_device()
        input_tensor, preprocessed_bgr = preprocess_for_inference(image_path)
        input_tensor = input_tensor.to(device)

        # Forward + Grad-CAM
        heatmap = self.generate(input_tensor)

        # Prediction & confidence
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            confidence, prediction = probs.max(dim=1)

        overlay = self.overlay_heatmap(heatmap, preprocessed_bgr)

        logger.info(
            "Grad-CAM prediction: class=%d  confidence=%.2f%%",
            prediction.item(), confidence.item() * 100,
        )
        return prediction.item(), confidence.item(), overlay

    # ── Cleanup ──────────────────────────────────────────────────────────
    def remove_hooks(self) -> None:
        """Remove forward/backward hooks."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()
        logger.debug("Grad-CAM hooks removed.")

    def __del__(self) -> None:
        try:
            self.remove_hooks()
        except Exception:
            pass


# ═════════════════════════════════════════════════════════════════════════
# Standalone validation helper
# ═════════════════════════════════════════════════════════════════════════

def validate_gradcam(
    model: nn.Module,
    image_paths: list[str],
    save_dir: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> list[Path]:
    """
    Generate and save Grad-CAM overlays for a list of test images.

    Args:
        model: Trained DRModel (will be set to eval mode).
        image_paths: Paths to fundus images.
        save_dir: Directory to save overlays.
        device: Torch device.

    Returns:
        List of saved overlay image paths.
    """
    from config import HEATMAP_FOLDER, CLASS_NAMES

    save_dir = Path(save_dir or HEATMAP_FOLDER)
    save_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    gradcam = GradCAM(model, model.get_target_layer())  # type: ignore[attr-defined]

    saved: list[Path] = []
    for img_path in image_paths:
        try:
            pred, conf, overlay = gradcam.predict_with_gradcam(str(img_path), device)
            name = Path(img_path).stem
            label = CLASS_NAMES.get(pred, f"class_{pred}")
            out_path = save_dir / f"gradcam_{name}_{label}_{conf:.2f}.png"
            cv2.imwrite(str(out_path), overlay)
            saved.append(out_path)
            logger.info("Grad-CAM saved → %s", out_path)
        except Exception as exc:
            logger.error("Grad-CAM failed for %s: %s", img_path, exc)

    gradcam.remove_hooks()
    return saved
