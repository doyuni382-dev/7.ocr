"""
Flask web app for handwritten digit recognition.

Serves a browser canvas where the user draws a digit, then POSTs the
drawing to /predict, which returns the model's prediction. The classifier
is trained once at process startup on scikit-learn's built-in `digits`
dataset (8x8 grayscale digit images), matching the desktop version's
approach -- no external dataset download or persisted model file needed.
"""

import base64
import io

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits
from sklearn.svm import SVC

# Side length (in pixels) of the images the model was trained on.
MODEL_IMAGE_SIZE = 8

app = Flask(__name__)


def train_model():
    """Train an SVM classifier on the built-in 8x8 digits dataset."""
    dataset = load_digits()
    # gamma/C chosen empirically; this combo performs well on this dataset.
    svc = SVC(kernel="rbf", gamma=0.001, C=10)
    # Wrap with calibration so predict_proba is available (SVC's own
    # probability=True option is deprecated as of scikit-learn 1.9).
    classifier = CalibratedClassifierCV(svc, ensemble=False)
    classifier.fit(dataset.data, dataset.target)
    return classifier


# Trained once at startup and reused for every request.
MODEL = train_model()


def preprocess(image):
    """Crop a black-background/white-stroke drawing to the model's input size."""
    grayscale = image.convert("L")
    bbox = grayscale.getbbox()
    if bbox is None:
        return None

    left, top, right, bottom = bbox
    pad = int(max(right - left, bottom - top) * 0.2) + 1
    width, height = grayscale.size
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(width, right + pad)
    bottom = min(height, bottom + pad)

    # Pad to a square so resizing doesn't distort the digit's aspect ratio.
    crop_w, crop_h = right - left, bottom - top
    side = max(crop_w, crop_h)
    square = Image.new("L", (side, side), color=0)
    square.paste(
        grayscale.crop((left, top, right, bottom)),
        ((side - crop_w) // 2, (side - crop_h) // 2),
    )

    small = square.resize((MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), Image.LANCZOS)
    # The sklearn digits dataset uses pixel values in the range 0-16.
    pixels = np.asarray(small, dtype=np.float64) / 255.0 * 16.0
    return pixels.reshape(1, -1)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image", "")
    if "," not in data_url:
        return jsonify(error="Missing image data"), 400

    encoded = data_url.split(",", 1)[1]
    try:
        image_bytes = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(image_bytes))
    except Exception:
        return jsonify(error="Invalid image data"), 400

    features = preprocess(image)
    if features is None:
        return jsonify(error="No drawing found"), 400

    prediction = int(MODEL.predict(features)[0])
    probabilities = MODEL.predict_proba(features)[0]
    confidence = float(probabilities[prediction] * 100)

    return jsonify(digit=prediction, confidence=confidence)


if __name__ == "__main__":
    app.run(debug=True)
