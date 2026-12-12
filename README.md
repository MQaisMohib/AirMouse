# AirMouse

Control your Windows mouse cursor in real time using hand gestures through a standard webcam, powered by OpenCV, MediaPipe Tasks (`HandLandmarker`), and PyAutoGUI.

## Setup (Windows, Python 3.12 64-bit)

1. **Create and activate a Python 3.12 virtual environment:**
   ```powershell
   py -3.12 -m venv .venv
   ```
2. **Install pinned dependencies:**
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Ensure the MediaPipe model is present** at `models/hand_landmarker.task` (download from Google's MediaPipe model storage if missing):
   ```powershell
   New-Item -ItemType Directory -Force -Path "models" | Out-Null
   Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
   ```

## Run

```powershell
.venv\Scripts\python.exe main.py
```

## Gesture & Hotkey Guide

| Input | Action | Notes |
| :--- | :--- | :--- |
| **Index fingertip** | Move cursor | Mapped from the green inner box to the full screen |
| **Thumb + Index pinch** | Left click | Fires on pinch release |
| **Two quick Left pinches** | Double click | Second pinch within `0.50s` (`DOUBLE_CLICK_WINDOW`); cursor stays still between them |
| **Hold Left pinch** | Drag & drop | Hold `0.30s` (`DRAG_HOLD_TIME`) to grab; release to drop |
| **Thumb + Middle pinch** | Right click | Debounced (`0.50s` cooldown) |
| **Index + Middle up** (Ring & Pinky down) | Scroll | Move hand up/down to scroll; cursor stays locked |
| **Open palm** (4 fingers up, 1.0s) | Pause / Resume | Progress bar fills; lower palm before toggling again |
| **`Ctrl + Alt + P`** (or **`P`** focused) | Pause / Resume | Global hotkey (works when preview is unfocused) |
| **`Ctrl + Alt + Q`** (or **`Q`** / **`Esc`** focused) | Quit | Releases any held mouse button and exits cleanly |
| **Physical mouse to screen corner** | Emergency stop | Triggers PyAutoGUI `FAILSAFE` and exits cleanly |

## Key `config.py` Settings

- **Active Box**: `BOX_MARGIN_LEFT`, `BOX_MARGIN_RIGHT`, `BOX_MARGIN_TOP`, `BOX_MARGIN_BOTTOM` — adjust how much of the camera frame maps to your screen.
- **Edge Safety**: `SCREEN_EDGE_MARGIN` (`5` px) — keeps hand movement from hitting screen corners while preserving physical-mouse `FAILSAFE`.
- **Smoothing**: `SMOOTHING_ALPHA` (`0.35`) & `CURSOR_DEADZONE_PX` (`2`) — balance cursor smoothness vs. responsiveness.
- **Pinch & Click**: `PINCH_START_RATIO` (`0.35`), `PINCH_RELEASE_RATIO` (`0.45`), `DOUBLE_CLICK_WINDOW` (`0.50`s), `DRAG_HOLD_TIME` (`0.30`s), `PINCH_FREEZE_TIME` (`0.12`s), `RIGHT_CLICK_COOLDOWN` (`0.50`s).
- **Scroll & Pause**: `SCROLL_SENSITIVITY` (`300`), `SCROLL_DEADZONE` (`0.008`), `PAUSE_HOLD_TIME` (`1.0`s).

## Troubleshooting

- **Camera missing or busy**: Close other apps using the webcam (Zoom, Teams, Windows Camera) or change `CAMERA_INDEX` in [config.py](file:///d:/Projects/AirMouse/config.py).
- **`hand_landmarker.task` not found**: Re-run step 3 of Setup so `models/hand_landmarker.task` exists.
- **App exited with `FAILSAFE` message**: Your physical mouse reached a screen corner—re-run `main.py`.
- **Cursor jitters or clicks misfire**: Improve front lighting, lower `SMOOTHING_ALPHA` slightly (e.g., `0.25`), or adjust `PINCH_START_RATIO` / `PINCH_RELEASE_RATIO` in [config.py](file:///d:/Projects/AirMouse/config.py).
