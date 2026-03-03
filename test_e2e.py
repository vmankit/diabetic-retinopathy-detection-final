"""
End-to-end smoke test.

Validates:
  1. Config loads correctly
  2. Preprocessing pipeline runs on a synthetic image
  3. Model forward-pass produces correct output shape
  4. Grad-CAM produces a valid heatmap
  5. Flask app boots and the /predict endpoint returns JSON

Does NOT require a trained checkpoint — uses randomly-initialised weights.

Usage:
    python test_e2e.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

# Ensure project root on path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

_PASS = 0
_FAIL = 0


def _check(name: str, condition: bool, detail: str = "") -> None:
    global _PASS, _FAIL
    status = "✅ PASS" if condition else "❌ FAIL"
    msg = f"  {status} — {name}"
    if detail:
        msg += f"  ({detail})"
    logger.info(msg)
    if condition:
        _PASS += 1
    else:
        _FAIL += 1


def test_config() -> None:
    logger.info("── Test 1: Configuration ──")
    from config import (
        PROJECT_ROOT, NUM_CLASSES, IMAGE_SIZE, BEST_MODEL_PATH, ensure_dirs,
    )
    _check("PROJECT_ROOT exists", PROJECT_ROOT.is_dir())
    _check("NUM_CLASSES == 3", NUM_CLASSES == 3)
    _check("IMAGE_SIZE == (224, 224)", IMAGE_SIZE == (224, 224))
    ensure_dirs()
    _check("ensure_dirs() runs", True)


def test_preprocessing() -> None:
    logger.info("── Test 2: Preprocessing ──")
    from preprocessing.pipeline import (
        remove_black_borders, resize_image, apply_clahe,
        ben_graham_filter, preprocess_image, DRPreprocessTransform,
    )
    from PIL import Image

    # Synthetic 640×480 BGR image with black border
    synthetic = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.circle(synthetic, (320, 240), 200, (100, 150, 200), -1)

    cropped = remove_black_borders(synthetic)
    _check("remove_black_borders reduces size", cropped.shape[0] < 480 or cropped.shape[1] < 640)

    resized = resize_image(cropped, (224, 224))
    _check("resize_image → (224,224)", resized.shape[:2] == (224, 224))

    clahe = apply_clahe(resized)
    _check("apply_clahe returns same shape", clahe.shape == resized.shape)

    bg = ben_graham_filter(clahe)
    _check("ben_graham_filter returns same shape", bg.shape == clahe.shape)

    full = preprocess_image(synthetic)
    _check("preprocess_image full pipeline", full.shape == (224, 224, 3))

    # Transform (PIL → tensor)
    pil_img = Image.fromarray(cv2.cvtColor(synthetic, cv2.COLOR_BGR2RGB))
    tf = DRPreprocessTransform(is_training=False)
    tensor = tf(pil_img)
    _check("DRPreprocessTransform → tensor (3,224,224)",
           tensor.shape == torch.Size([3, 224, 224]))

    tf_train = DRPreprocessTransform(is_training=True)
    tensor_train = tf_train(pil_img)
    _check("Training transform → tensor (3,224,224)",
           tensor_train.shape == torch.Size([3, 224, 224]))


def test_model_forward() -> None:
    logger.info("── Test 3: Model forward pass ──")
    from model.resnet_model import DRModel
    from config import get_device, NUM_CLASSES

    device = get_device()
    model = DRModel(num_classes=NUM_CLASSES, pretrained=False, freeze_backbone=True)
    model.to(device).eval()

    dummy = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        logits = model(dummy)

    _check("Output shape (2,NUM_CLASSES)", logits.shape == (2, NUM_CLASSES),
           f"got {logits.shape}")
    _check("No NaN in output", not torch.isnan(logits).any().item())

    # Freeze / unfreeze
    model.unfreeze_backbone()
    trainable_all = sum(p.requires_grad for p in model.parameters())
    model.freeze_backbone()
    trainable_frozen = sum(p.requires_grad for p in model.parameters())
    _check("Unfreeze increases trainable params", trainable_all > trainable_frozen)


def test_gradcam() -> None:
    logger.info("── Test 4: Grad-CAM ──")
    from model.resnet_model import DRModel
    from model.gradcam import GradCAM
    from config import get_device

    device = get_device()
    model = DRModel(pretrained=False)
    model.to(device).eval()

    gradcam = GradCAM(model, model.get_target_layer())
    dummy = torch.randn(1, 3, 224, 224).to(device)

    heatmap = gradcam.generate(dummy)
    _check("Heatmap shape (224,224)", heatmap.shape == (224, 224))
    _check("Heatmap dtype uint8", heatmap.dtype == np.uint8)
    _check("Heatmap max > 0", heatmap.max() > 0, f"max={heatmap.max()}")

    # Overlay
    fake_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    overlay = GradCAM.overlay_heatmap(heatmap, fake_img)
    _check("Overlay shape matches", overlay.shape == fake_img.shape)

    # Full pipeline with temp image
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, fake_img)
        pred, conf, overlay_bgr = gradcam.predict_with_gradcam(f.name, device)
    _check("predict_with_gradcam returns int class", isinstance(pred, int))
    _check("confidence in [0,1]", 0 <= conf <= 1, f"conf={conf:.4f}")
    _check("overlay is 3-channel", overlay_bgr.ndim == 3 and overlay_bgr.shape[2] == 3)

    gradcam.remove_hooks()


def test_flask_app() -> None:
    logger.info("── Test 5: Flask app ──")
    from app import app

    client = app.test_client()

    resp = client.get("/")
    _check("GET / returns 200", resp.status_code == 200)
    _check("HTML contains 'Diabetic Retinopathy'",
           b"Diabetic Retinopathy" in resp.data)

    # POST without file
    resp = client.post("/predict")
    _check("POST /predict without file → 400", resp.status_code == 400)


def main() -> None:
    from utils.seed import set_global_seed
    from config import ensure_dirs

    set_global_seed(42)
    ensure_dirs()

    logger.info("═══════════════════════════════════════════")
    logger.info("  End-to-End Smoke Test")
    logger.info("═══════════════════════════════════════════")

    test_config()
    test_preprocessing()
    test_model_forward()
    test_gradcam()
    test_flask_app()

    logger.info("═══════════════════════════════════════════")
    logger.info("  Results: %d passed, %d failed", _PASS, _FAIL)
    logger.info("═══════════════════════════════════════════")

    if _FAIL > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
