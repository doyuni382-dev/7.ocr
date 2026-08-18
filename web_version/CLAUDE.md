# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This folder is the **web version** of the handwritten digit recognizer — a Flask app with a browser canvas. See `../desktop_version/CLAUDE.md` for the Tkinter counterpart; the two apply the same recognition approach independently (separate venvs, no shared code, so a change to one's model/preprocessing logic must be mirrored in the other by hand if they should stay in sync).

## Commands

The project uses a local virtual environment at `.venv` (Windows). All commands below assume PowerShell from this folder (`web_version/`).

Install/refresh dependencies (flask, numpy, scikit-learn, pillow):
```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip -r requirements.txt
```

Run the dev server (visit http://127.0.0.1:5000 afterward):
```powershell
.venv\Scripts\python.exe app.py
```

Double-clicking `run_web.bat` in Explorer does the same thing and also opens the page in the default browser automatically.

There is no test suite, linter, or build step configured in this folder.

## Architecture

Single Flask app (`app.py`) with one HTML template (`templates/index.html`) and no persisted model — like the desktop version, the classifier is trained fresh in-memory once at process startup, on scikit-learn's built-in `load_digits` dataset (1797 8x8 grayscale digit images). No database, no external dataset download.

Key flow:
- `train_model()` and `preprocess()` in `app.py` mirror the desktop version's logic exactly (same `SVC` + `CalibratedClassifierCV` classifier, same bbox-crop → center-pad-to-square → resize-to-8x8 → rescale-to-0-16 pipeline), except `preprocess()` takes a `PIL.Image` decoded from a browser-submitted PNG instead of an offscreen Tkinter-mirrored image.
- `templates/index.html` renders an HTML5 `<canvas>` (280x280, black background, white strokes — matching the dataset's dark-background convention) with mouse and touch drawing handlers, plus Predict/Clear buttons.
- Predict calls `canvas.toDataURL("image/png")` and POSTs `{"image": "<data URL>"}` as JSON to `POST /predict`.
- `/predict` in `app.py` base64-decodes the PNG, runs it through `preprocess()`, and returns `{"digit": ..., "confidence": ...}` as JSON (or a 4xx with `{"error": ...}` if the payload is missing/invalid or the canvas was empty).
- `GET /` just renders the template; there's no other routing or session state — every prediction request is independent.
