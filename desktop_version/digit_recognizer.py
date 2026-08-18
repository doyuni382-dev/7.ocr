"""
Handwritten digit recognizer.

Draw a digit (0-9) with the mouse and click "Predict" to see what the
model thinks you drew. The classifier is trained at startup on
scikit-learn's built-in `digits` dataset (8x8 grayscale digit images),
so no internet connection or external dataset download is required.
"""

import sys
import tkinter as tk
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageDraw
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits
from sklearn.svm import SVC

# Size of the drawing canvas in pixels (square).
CANVAS_SIZE = 280
# Width of the drawing brush in pixels.
BRUSH_WIDTH = 18
# Side length (in pixels) of the images the model was trained on.
MODEL_IMAGE_SIZE = 8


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


class DigitRecognizerApp(tk.Tk):
    """Tkinter app: draw a digit, then classify it."""

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

        self.title("Handwritten Digit Recognizer")
        self.resizable(False, False)

        # Offscreen image mirrors what is drawn on the canvas, so we can
        # feed the pixel data to the model (Tkinter canvases can't be
        # read back as pixel arrays directly).
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self._build_widgets()
        self._last_x = None
        self._last_y = None

    def _build_widgets(self):
        self.canvas = tk.Canvas(
            self,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="cross",
        )
        self.canvas.grid(row=0, column=0, columnspan=2, padx=10, pady=10)
        self.canvas.bind("<Button-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        self.result_label = tk.Label(
            self, text="Draw a digit and click Predict", font=("Segoe UI", 16)
        )
        self.result_label.grid(row=1, column=0, columnspan=2, pady=(0, 10))

        predict_btn = tk.Button(
            self, text="Predict", command=self.predict, width=12
        )
        predict_btn.grid(row=2, column=0, padx=10, pady=(0, 10))

        clear_btn = tk.Button(self, text="Clear", command=self.clear, width=12)
        clear_btn.grid(row=2, column=1, padx=10, pady=(0, 10))

    def _on_mouse_down(self, event):
        self._last_x, self._last_y = event.x, event.y

    def _on_mouse_up(self, _event):
        self._last_x, self._last_y = None, None

    def _on_mouse_move(self, event):
        if self._last_x is not None:
            # Draw on the visible canvas (white stroke on black background).
            self.canvas.create_line(
                self._last_x,
                self._last_y,
                event.x,
                event.y,
                width=BRUSH_WIDTH,
                fill="white",
                capstyle=tk.ROUND,
                smooth=True,
            )
            # Mirror the same stroke onto the offscreen image.
            self.draw.line(
                [self._last_x, self._last_y, event.x, event.y],
                fill=255,
                width=BRUSH_WIDTH,
            )
        self._last_x, self._last_y = event.x, event.y

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=0)
        self.result_label.config(text="Draw a digit and click Predict")

    def _preprocess(self):
        """Crop to the drawn strokes, then resize to the model's input size."""
        bbox = self.image.getbbox()
        if bbox is None:
            return None

        # Add padding around the bounding box so the digit isn't touching
        # the edges, similar to how the training images are centered.
        left, top, right, bottom = bbox
        pad = int(max(right - left, bottom - top) * 0.2) + 1
        left = max(0, left - pad)
        top = max(0, top - pad)
        right = min(CANVAS_SIZE, right + pad)
        bottom = min(CANVAS_SIZE, bottom + pad)

        # Pad to a square so resizing doesn't distort the digit's aspect ratio.
        width, height = right - left, bottom - top
        side = max(width, height)
        square = Image.new("L", (side, side), color=0)
        square.paste(
            self.image.crop((left, top, right, bottom)),
            ((side - width) // 2, (side - height) // 2),
        )

        small = square.resize(
            (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), Image.LANCZOS
        )
        # The sklearn digits dataset uses pixel values in the range 0-16.
        pixels = np.asarray(small, dtype=np.float64) / 255.0 * 16.0
        return pixels.reshape(1, -1)

    def predict(self):
        features = self._preprocess()
        if features is None:
            messagebox.showinfo("No drawing", "Please draw a digit first.")
            return

        prediction = self.classifier.predict(features)[0]
        probabilities = self.classifier.predict_proba(features)[0]
        confidence = probabilities[prediction] * 100

        self.result_label.config(
            text=f"Predicted digit: {prediction}  (confidence: {confidence:.1f}%)"
        )


def main():
    classifier = train_model()
    app = DigitRecognizerApp(classifier)
    app.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - show any startup error to the user
        # pythonw.exe has no visible console, so surface errors in a dialog.
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Digit Recognizer Error", str(exc))
        finally:
            sys.exit(1)
