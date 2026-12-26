# Neon Air Drawing

A Python vision project that draws bright green strokes when a hand gesture is detected in the webcam feed.

## Features

- MediaPipe hand landmarks.
- Gesture-based drawing on a separate canvas.
- Neon overlay on the live webcam preview.

## Getting started

Use Python, a webcam, and a desktop environment with GUI support. From the repository directory:

```bash
python -m pip install opencv-python numpy "mediapipe==0.10.21"
python "neon.py"
```

## Usage

Raise your index finger while lowering your middle finger to draw. Press c to clear the canvas and q or Esc to quit.

## Project status

Experimental desktop demo. Requires a GUI, webcam and a MediaPipe build with the legacy Hands API. Webcam behavior is not verified here.
