"""DeepGuard AI v3 Flask Web Application (PyTorch Multi-Class Image Forensics)."""

import os
import sys
import threading

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Keep HuggingFace cache on D:
HF_CACHE_DIR = os.path.join(BASE_DIR, "ai_model", "hf_cache")
os.makedirs(HF_CACHE_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", HF_CACHE_DIR)

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload cap

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

_analyzer = None
_analyzer_lock = threading.Lock()


def get_analyzer():
    """Lazily load DeepGuardAnalyzer once in a thread-safe manner."""
    global _analyzer
    if _analyzer is not None:
        return _analyzer
    with _analyzer_lock:
        if _analyzer is None:
            from forensics.inference import DeepGuardAnalyzer

            _analyzer = DeepGuardAnalyzer()
    return _analyzer


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": _analyzer is not None,
        "supported_classes": ["REAL", "DEEPFAKE", "AI_EDITED", "UNCERTAIN"],
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    if "media" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["media"]
    if not file or file.filename == "":
        return jsonify({"error": "Please select a file"}), 400

    filename = secure_filename(file.filename)
    if not filename.lower().endswith(ALLOWED_EXTENSIONS):
        return jsonify({
            "error": "Supported image formats: JPG, JPEG, PNG, or WEBP."
        }), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        analyzer = get_analyzer()
        report = analyzer.analyze_image(filepath)
        report["filename"] = filename
        return jsonify(report)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": f"Model checkpoint missing: {exc}"}), 500
    except Exception as exc:
        return jsonify({"error": f"Analysis failed: {exc}"}), 500


if __name__ == "__main__":
    # Preload model once when not in reloader parent
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
        try:
            get_analyzer()
        except Exception as e:
            print(f"[startup] Deferred model load: {e}")
    app.run(debug=False, host="127.0.0.1", port=5000)
