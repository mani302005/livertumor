"""
Flask Web Application for Liver Tumor Localization
Provides endpoints for medical image analysis and tumor classification.
"""

import os
import uuid
import logging
import json
import numpy as np
import cv2
from flask import (
    Flask, render_template, request, jsonify, session, redirect, url_for, send_file
)
from werkzeug.utils import secure_filename
import base64

# ==================== ENVIRONMENT CONFIG ====================

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ==================== LOGGING SETUP ====================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ==================== TENSORFLOW IMPORT ====================

TENSORFLOW_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
    logger.info("TensorFlow %s loaded successfully.", tf.__version__)
except ImportError:
    logger.warning("TensorFlow not available — using MockModel for demonstration.")

# ==================== LOCAL IMPORTS ====================

import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "model"))

from utils import (
    load_image, calculate_tumor_area,
    classify_tumor_stage, get_treatment_recommendation
)

# ==================== FLASK APP SETUP ====================

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-liver-scan-key-2026")

UPLOAD_FOLDER  = os.path.join(BASE_DIR, "uploads")
RESULTS_FOLDER = os.path.join(BASE_DIR, "results")   # stores result JSON + images
app.config["UPLOAD_FOLDER"]       = UPLOAD_FOLDER
app.config["RESULTS_FOLDER"]      = RESULTS_FOLDER
app.config["MAX_CONTENT_LENGTH"]  = int(os.environ.get("MAX_CONTENT_LENGTH", 16 * 1024 * 1024))
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

os.makedirs(UPLOAD_FOLDER,  exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

MODEL = None


# ==================== MODEL LOADING ====================

def load_trained_model():
    global MODEL
    model_path = os.path.join(BASE_DIR, os.environ.get("MODEL_PATH", os.path.join("model", "model.h5")))

    if not os.path.exists(model_path):
        logger.warning("Model file not found at %s — using MockModel.", model_path)
        _load_mock_model()
        return False

    if not TENSORFLOW_AVAILABLE:
        logger.warning("TensorFlow unavailable — using MockModel.")
        _load_mock_model()
        return False

    try:
        from model.losses import combined_loss, dice_loss, dice_metric
        MODEL = keras.models.load_model(
            model_path,
            custom_objects={"combined_loss": combined_loss, "dice_loss": dice_loss, "dice_metric": dice_metric},
        )
        logger.info("Model loaded from %s", model_path)
        return True
    except Exception as exc:
        logger.error("Error loading model: %s — falling back to MockModel.", exc)
        _load_mock_model()
        return False


def _load_mock_model():
    global MODEL
    from model.attention_unet import build_attention_unet
    MODEL = build_attention_unet()
    logger.info("MockModel loaded for demonstration.")


# ==================== HELPERS ====================

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_ct_scan(color_img, gray_img):
    """
    Multi-stage validation to reject non-CT images.

    Checks (in order):
      1. Color saturation — CT scans are grayscale; photos/screenshots have coloured pixels
      2. Uniformity / contrast — blank or solid images have no diagnostic value
      3. Intensity extremes — completely black or white images are invalid
      4. Bimodal white-background test — pure UI screenshots are mostly white

    Args:
        color_img : BGR uint8 image (3-channel)
        gray_img  : Grayscale uint8 image (1-channel)

    Returns:
        (is_valid: bool, message: str)
    """
    if color_img is None or gray_img is None or gray_img.size == 0:
        return False, "Could not read the image file"

    # ── Check 1: Colour saturation ────────────────────────────────────────────
    # Convert to HSV; CT scans have near-zero saturation across all pixels
    hsv = cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    mean_sat   = float(np.mean(saturation))
    high_sat_pct = float(np.mean(saturation > 0.25))   # fraction with notable colour

    if mean_sat > 0.18:
        return False, (
            f"Image appears to be coloured (mean saturation={mean_sat:.2f}). "
            "CT scans are grayscale — please upload a proper CT scan image."
        )
    if high_sat_pct > 0.10:
        return False, (
            f"Image contains {high_sat_pct*100:.0f}% coloured pixels. "
            "CT scans should be entirely grayscale."
        )

    # ── Check 2: Contrast / uniformity ───────────────────────────────────────
    gray_f    = gray_img.astype(np.float32) / 255.0
    img_std   = float(np.std(gray_f))
    img_range = float(np.max(gray_f) - np.min(gray_f))

    if img_range < 0.05:
        return False, "Image is too uniform — not a medical scan"
    if img_std < 0.04:
        return False, "Image has insufficient contrast — not a valid CT scan"

    # ── Check 3: Intensity extremes ───────────────────────────────────────────
    if float(np.max(gray_f)) < 0.12:
        return False, "Image is too dark to be a valid CT scan"
    if float(np.min(gray_f)) > 0.92:
        return False, "Image is too bright to be a valid CT scan"

    # ── Check 4: Pure UI / screenshot test ────────────────────────────────────
    # Screenshots typically have >60 % near-white pixels (backgrounds, text areas)
    white_pct = float(np.mean(gray_f > 0.90))
    if white_pct > 0.60:
        return False, (
            f"{white_pct*100:.0f}% of the image is near-white. "
            "This looks like a screenshot or document, not a CT scan."
        )

    return True, (
        f"Valid grayscale medical image "
        f"(std={img_std:.3f}, range={img_range:.3f}, sat={mean_sat:.3f})"
    )


def preprocess_image(image_path, target_size=(128, 128)):
    """Read, validate, and preprocess an image for model inference."""
    # Read as color so we can check saturation
    color_img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    gray_img  = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if color_img is None or gray_img is None:
        raise ValueError("Could not read the image file — it may be corrupted or unsupported.")

    is_valid, msg = validate_ct_scan(color_img, gray_img)
    if not is_valid:
        raise ValueError(msg)

    original = gray_img.copy()
    resized  = cv2.resize(gray_img, target_size).astype(np.float32) / 255.0
    resized  = np.expand_dims(resized, axis=-1)   # H×W×1
    resized  = np.expand_dims(resized, axis=0)    # 1×H×W×1
    return resized, original


def overlay_masks(original, mask, alpha=0.5):
    h, w = original.shape[:2]
    mask_r = cv2.resize(mask, (w, h))
    norm = cv2.normalize(original, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bgr = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
    colored = np.zeros_like(bgr)
    colored[:, :, 2] = (mask_r * 255).astype(np.uint8)
    return cv2.addWeighted(bgr, 1 - alpha, colored, alpha, 0)


def array_to_base64(image):
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    _, buf = cv2.imencode(".png", image)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def cleanup_old_results():
    """Remove result JSON files older than 1 hour to save disk space."""
    import time
    now = time.time()
    try:
        for fname in os.listdir(RESULTS_FOLDER):
            fpath = os.path.join(RESULTS_FOLDER, fname)
            if os.path.isfile(fpath) and (now - os.path.getmtime(fpath)) > 3600:
                os.remove(fpath)
    except Exception as e:
        logger.warning("Cleanup error: %s", e)


# ==================== ROUTES ====================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/result")
def result():
    result_id = session.get("result_id")
    if not result_id:
        return redirect(url_for("home"))
    result_path = os.path.join(RESULTS_FOLDER, f"{result_id}.json")
    if not os.path.exists(result_path):
        return redirect(url_for("home"))
    return render_template("result.html")


@app.route("/api/result-data")
def result_data():
    """Return prediction result JSON stored on disk (avoids cookie size limits)."""
    result_id = session.get("result_id")
    if not result_id:
        return jsonify({"error": "No result available. Please upload a scan first."}), 404
    result_path = os.path.join(RESULTS_FOLDER, f"{result_id}.json")
    if not os.path.exists(result_path):
        return jsonify({"error": "Result expired. Please upload a new scan."}), 404
    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data)


@app.route("/predict", methods=["POST"])
def predict():
    filepath = None
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400
        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type. Please use PNG or JPG"}), 400

        # Save upload with UUID name
        ext      = secure_filename(file.filename).rsplit(".", 1)[-1].lower()
        filename = f"{uuid.uuid4()}.{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # Preprocess & validate
        try:
            preprocessed, original = preprocess_image(filepath)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        # Run model
        raw_mask       = MODEL.predict(preprocessed, verbose=0)
        predicted_mask = raw_mask[0].squeeze()

        # Staging
        tumor_area_mm2             = calculate_tumor_area(predicted_mask)
        stage, stage_name, area_cm2 = classify_tumor_stage(tumor_area_mm2)
        recommendation             = get_treatment_recommendation(stage)

        logger.info("Prediction — stage=%s, area=%.2f mm²", stage, tumor_area_mm2)

        # Build images
        original_display = cv2.cvtColor(
            cv2.normalize(original, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
            cv2.COLOR_GRAY2BGR,
        )
        mask_display = (predicted_mask * 255).astype(np.uint8)
        overlay      = overlay_masks(original, predicted_mask)

        # Confidence: average probability over tumor pixels (0-100)
        tumor_pixels = predicted_mask[predicted_mask > 0.5]
        confidence_pct = float(np.mean(tumor_pixels) * 100) if len(tumor_pixels) > 0 else 0.0

        payload = {
            "original_image":         array_to_base64(original_display),
            "segmentation_mask":      array_to_base64(mask_display),
            "overlay_image":          array_to_base64(overlay),
            "tumor_area_cm2":         f"{area_cm2:.2f}",
            "tumor_area_mm2":         f"{tumor_area_mm2:.2f}",
            "tumor_stage":            stage,
            "stage_name":             stage_name,
            "treatment_recommendation": recommendation["treatment"],
            "additional_info":        recommendation["additional"],
            "urgency":                recommendation["urgency"],
            "disclaimer":             recommendation["disclaimer"],
            "confidence":             f"{confidence_pct:.1f}%",
            "causes":                 recommendation.get("causes", []),
            "diet_plan":              recommendation.get("diet_plan", {}),
            "surgery_details":        recommendation.get("surgery_details", {}),
            "follow_up":              recommendation.get("follow_up", []),
        }

        # Save result to disk (avoids Flask session cookie 4KB size limit)
        result_id   = str(uuid.uuid4())
        result_path = os.path.join(RESULTS_FOLDER, f"{result_id}.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        # Only store the tiny result_id in the session cookie
        session["result_id"] = result_id
        session.modified = True

        # Cleanup old results in background
        cleanup_old_results()

        return jsonify({"redirect": "/result"})

    except Exception as exc:
        logger.exception("Unexpected error during prediction: %s", exc)
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    finally:
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError as e:
                logger.warning("Could not remove temp file %s: %s", filepath, e)


@app.route("/api/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "tensorflow_available": TENSORFLOW_AVAILABLE,
        "version": "2.0.0",
    })


# ==================== ERROR HANDLERS ====================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "File is too large. Maximum size is 16 MB"}), 413

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Page not found"}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({"error": "Internal server error"}), 500


# ==================== ENTRY POINT ====================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  LIVER TUMOR LOCALIZATION SYSTEM  v2.0")
    print("=" * 60)
    print("\n[1/2] Loading model...")
    load_trained_model()

    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"[2/2] Starting Flask server (debug={debug})...")
    print("\n  Local:  http://127.0.0.1:5000")
    print("=" * 60 + "\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=debug,
        use_reloader=False,
    )
