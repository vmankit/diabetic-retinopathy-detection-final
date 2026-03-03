"""
Flask application for Diabetic Retinopathy inference.

Flow:
  Upload → validate file → preprocess (same pipeline as training) →
  lazy-load model (once) → predict → Grad-CAM → display DR stage +
  confidence + heatmap.

Run with:
    python app.py
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

# Ensure project root on path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from flask import Flask, render_template, request, jsonify, url_for

from config import (
    ALLOWED_EXTENSIONS,
    CLASS_NAMES,
    FLASK_DEBUG,
    FLASK_HOST,
    FLASK_PORT,
    HEATMAP_FOLDER,
    MAX_CONTENT_LENGTH,
    UPLOAD_FOLDER,
    ensure_dirs,
    get_device,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# ═════════════════════════════════════════════════════════════════════════
# App setup
# ═════════════════════════════════════════════════════════════════════════

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# ── Lazy-loaded globals ──────────────────────────────────────────────────
_model = None
_gradcam = None
_device = None


def _get_model():
    """Load model once at first request (lazy singleton)."""
    global _model, _gradcam, _device
    if _model is None:
        from model.resnet_model import DRModel
        from model.gradcam import GradCAM

        _device = get_device()
        logger.info("Loading model on %s …", _device)
        try:
            _model = DRModel.load_trained(device=_device)
        except FileNotFoundError:
            logger.error("No trained model found. Run run_training.py first.")
            raise
        _gradcam = GradCAM(_model, _model.get_target_layer())
        logger.info("Model & Grad-CAM ready.")
    return _model, _gradcam, _device


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ═════════════════════════════════════════════════════════════════════════
# Routes
# ═════════════════════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def index():
    """Render the upload page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Accept an uploaded image, run prediction + Grad-CAM, return results."""
    try:
        # ── File validation ──────────────────────────────────────────────
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded."}), 400

        file = request.files["file"]
        if file.filename == "" or file.filename is None:
            return jsonify({"error": "Empty filename."}), 400

        if not _allowed_file(file.filename):
            return jsonify({
                "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400

        # ── Save upload ──────────────────────────────────────────────────
        ext = file.filename.rsplit(".", 1)[1].lower()
        unique_name = f"{uuid.uuid4().hex}.{ext}"
        upload_path = UPLOAD_FOLDER / unique_name
        file.save(str(upload_path))
        logger.info("Upload saved → %s", upload_path)

        # ── Load model (lazy) ────────────────────────────────────────────
        model, gradcam, device = _get_model()

        # ── Predict + Grad-CAM ───────────────────────────────────────────
        pred_class, confidence, overlay_bgr = gradcam.predict_with_gradcam(
            str(upload_path), device=device,
        )

        # Save heatmap
        import cv2
        heatmap_name = f"heatmap_{unique_name}"
        heatmap_path = HEATMAP_FOLDER / heatmap_name
        cv2.imwrite(str(heatmap_path), overlay_bgr)

        # ── Response ─────────────────────────────────────────────────────
        result = {
            "prediction": pred_class,
            "label": CLASS_NAMES.get(pred_class, f"Class {pred_class}"),
            "confidence": round(confidence * 100, 2),
            "original_url": url_for("static", filename=f"uploads/{unique_name}"),
            "heatmap_url": url_for("static", filename=f"heatmaps/{heatmap_name}"),
        }
        logger.info("Prediction: %s (%.2f%%)", result["label"], result["confidence"])
        return jsonify(result)

    except FileNotFoundError as exc:
        logger.error("Model not found: %s", exc)
        return jsonify({"error": "Trained model not found. Please train the model first."}), 500
    except Exception as exc:
        logger.exception("Prediction failed")
        return jsonify({"error": str(exc)}), 500


# ═════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ensure_dirs()
    logger.info("Starting Flask app on %s:%d", FLASK_HOST, FLASK_PORT)
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
