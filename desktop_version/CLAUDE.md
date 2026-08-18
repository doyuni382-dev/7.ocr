# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This folder is the **desktop version** of the handwritten digit recognizer — a standalone Tkinter app. See `../web_version/CLAUDE.md` for the browser-based counterpart; the two share the same recognition logic but are otherwise independent (separate venvs, no shared code).

## Commands

The project uses a local virtual environment at `.venv` (Windows). All commands below assume PowerShell from this folder (`desktop_version/`).

Install/refresh dependencies (numpy, scikit-learn, pillow):
```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip numpy scikit-learn pillow
```

Run the app directly (console visible, useful for seeing errors/tracebacks):
```powershell
.venv\Scripts\python.exe digit_recognizer.py
```

Run the app silently, the way an end user launches it (double-clicking `run_digit_recognizer.bat` in Explorer does the same thing):
```powershell
.venv\Scripts\pythonw.exe digit_recognizer.py
```

There is no test suite, linter, or build step configured in this folder.

## Architecture

This is a single-file Tkinter desktop app (`digit_recognizer.py`) with no persisted model — the classifier is trained fresh in-memory every time the app starts, using scikit-learn's built-in `load_digits` dataset (1797 8x8 grayscale digit images), so it needs no network access or external data files.

Key flow:
- `train_model()` fits an `SVC(kernel="rbf", gamma=0.001, C=10)` wrapped in `CalibratedClassifierCV` (needed to get `predict_proba` — `SVC(probability=True)` is deprecated in the installed scikit-learn version).
- `DigitRecognizerApp` (a `tk.Tk` subclass) owns a `Canvas` the user draws on with the mouse, and mirrors every stroke onto an offscreen `PIL.Image` in parallel (`ImageDraw.line`) since a Tkinter canvas cannot be read back as pixel data directly — the offscreen image is the actual source of truth for prediction.
- `_preprocess()` converts a drawing into a model-ready feature vector: it finds the bounding box of the drawn strokes (`Image.getbbox()`), pads it, pastes it centered into a square canvas (to avoid distorting aspect ratio on resize), downsamples to 8x8 with `Image.LANCZOS`, and rescales pixel values from 0-255 to the dataset's 0-16 range.
- `main()` is wrapped in a top-level try/except that shows a `messagebox` on any startup failure — this matters because the production launch path uses `pythonw.exe`, which has no console to print tracebacks to.

`run_digit_recognizer.bat` launches the app via the venv's `pythonw.exe` using `%~dp0`-relative paths, so it works when double-clicked from Explorer regardless of the current working directory.
