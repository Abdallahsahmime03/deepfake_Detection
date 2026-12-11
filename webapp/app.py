"""Flask web application.

    /          upload an image, get Real/Fake + score + Grad-CAM
    /network   GUI presenting the CNN architecture and its training (reads static/training_log.json)

    python webapp/app.py                      # uses models/trained_model/cnn.keras
    python webapp/app.py --model efficientnet # uses models/trained_model/efficientnet.keras
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root

from flask import Flask, render_template, request, send_from_directory  # noqa: E402

from config import MODELS_DIR  # noqa: E402
from preprocessing.face_detection import DetectionError, MAX_BYTES  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True   # template edits apply without restarting
MODEL_NAME = "cnn"
_detector = None


def get_detector():
    """Load the model lazily so the /network page works even without a trained model."""
    global _detector
    if _detector is None:
        path = MODELS_DIR / f"{MODEL_NAME}.keras"
        if not path.exists():
            raise DetectionError(f"Model not found: {path}. Train it first (or copy cnn.keras from Colab).")
        from webapp.detector import DeepfakeDetector
        _detector = DeepfakeDetector(MODEL_NAME)
    return _detector


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"model_name": MODEL_NAME}
    if request.method == "POST":
        f = request.files.get("image")
        if not f or not f.filename:
            ctx["error"] = "Please choose an image file."
        else:
            try:
                ctx["result"] = get_detector().analyze(f.filename, f.read(),
                                                       assume_face=bool(request.form.get("is_crop")))
                ctx["filename"] = f.filename
            except DetectionError as e:
                ctx["error"] = str(e)
    return render_template("index.html", **ctx)


@app.route("/network")
def network():
    return send_from_directory(app.static_folder, "network.html")


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", model_name=MODEL_NAME,
                           error="The file is too large (max 10 MB)."), 413


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cnn",
                   help="name of a file in models/trained_model/ without .keras (cnn, cnn_v2_128px, efficientnet...)")
    p.add_argument("--port", type=int, default=5000)
    args = p.parse_args()
    MODEL_NAME = args.model
    app.run(host="127.0.0.1", port=args.port, debug=False)
