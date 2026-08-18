# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

This repo contains two independent implementations of the same handwritten digit recognizer, each with its own venv and no shared code:

- `desktop_version/` — a Tkinter desktop app. See `desktop_version/CLAUDE.md`.
- `web_version/` — a Flask web app with an HTML5 canvas UI. See `web_version/CLAUDE.md`.

Both train the same kind of classifier (`SVC` + `CalibratedClassifierCV` on scikit-learn's built-in `load_digits` 8x8 dataset) fresh in-memory at startup, and use the same drawing-preprocessing pipeline (bbox-crop → center-pad-to-square → resize-to-8x8 → rescale-to-0-16). They were split from a single original script, so if the recognition logic needs to change, check whether it should change in both places.

Read the relevant subfolder's `CLAUDE.md` before working in it — commands and architecture details are documented there, not here.
