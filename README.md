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
| **Make a Fist** (4 fingers curled) | Fist Drag & drop | Hold `0.15s` (`FIST_HOLD_TIME`) to grab; open hand to drop |
| **Thumb + Middle pinch** | Right click | Debounced (`0.50s` cooldown) |
| **Index + Middle up** (Ring & Pinky down) | Continuous scroll | Position when started is neutral; move above/below to scroll up/down (blocked from clicking for `0.40s` after ending) |
| **Open palm** (4 fingers up, 1.0s) | Pause / Resume | Progress bar fills; lower palm before toggling again |
| **`Ctrl + Alt + P`** (or **`P`** focused) | Pause / Resume | Global hotkey (works when preview is unfocused) |
| **`Ctrl + Alt + Q`** (or **`Q`** / **`Esc`** focused) | Quit | Releases any held mouse button and exits cleanly |
| **Physical mouse to screen corner** | Emergency stop | Triggers PyAutoGUI `FAILSAFE` and exits cleanly |

## Key `config.py` Settings

- **Active Box**: `BOX_MARGIN_LEFT`, `BOX_MARGIN_RIGHT`, `BOX_MARGIN_TOP`, `BOX_MARGIN_BOTTOM` — adjust how much of the camera frame maps to your screen.
- **Edge Safety**: `SCREEN_EDGE_MARGIN` (`5` px) — keeps hand movement from hitting screen corners while preserving physical-mouse `FAILSAFE`.
- **Smoothing (One Euro Filter)**: `ONE_EURO_MIN_CUTOFF` (`1.0` Hz), `ONE_EURO_BETA` (`0.007`), `ONE_EURO_D_CUTOFF` (`1.0` Hz), & `CURSOR_DEADZONE_PX` (`2`) — adaptive smoothing that stays steady when slow and responsive when fast.
- **Pinch & Click**: `PINCH_START_RATIO` (`0.40`), `PINCH_RELEASE_RATIO` (`0.52`), `DOUBLE_CLICK_WINDOW` (`0.50`s), `DRAG_HOLD_TIME` (`0.30`s), `PINCH_FREEZE_TIME` (`0.12`s), `LEFT_CLICK_COOLDOWN` (`0.15`s), `LEFT_CLICK_FLASH_TIME` (`0.50`s), `RIGHT_CLICK_COOLDOWN` (`0.50`s).
- **Fist-to-Drag**: `FIST_HOLD_TIME` (`0.15`s), `FIST_FREEZE_TIME` (`0.15`s), `FIST_CURL_RATIO` (`0.65`), `FIST_RELEASE_RATIO` (`0.80`).
- **Scroll & Lockout**: `SCROLL_SPEED` (`1500` units/sec), `SCROLL_NEUTRAL_ZONE` (`0.03`), `SCROLL_FULL_SPEED_OFFSET` (`0.16`), `SCROLL_CLICK_LOCKOUT` (`0.40`s), `PAUSE_HOLD_TIME` (`1.0`s).
- **Handedness & Toggles**: `HAND_PREFERENCE` (`"Right"`, `"Left"`, or `"Any"`), plus `ENABLE_LEFT_CLICK`, `ENABLE_RIGHT_CLICK`, `ENABLE_DOUBLE_CLICK`, `ENABLE_PINCH_DRAG`, `ENABLE_FIST_DRAG`, `ENABLE_SCROLL`, `ENABLE_PALM_PAUSE`.
- **Low-Light & HUD**: `LOW_LIGHT_THRESHOLD` (`65.0`), `LOW_LIGHT_ENHANCE` (`True`), `CLAHE_CLIP_LIMIT` (`2.5`), `CLAHE_TILE_SIZE` (`8`), `SHOW_LATENCY` (`True`).

## One Euro Filter Tuning Guide

- **Cursor jitters when holding still**: lower `ONE_EURO_MIN_CUTOFF` slightly (e.g. `0.7` or `0.8`) or increase `CURSOR_DEADZONE_PX` to `3`.
- **Cursor feels sluggish on fast flicks**: raise `ONE_EURO_BETA` (e.g. `0.015` or `0.025`).
- **Fast movement feels too jumpy**: lower `ONE_EURO_BETA` (e.g. `0.003`–`0.005`).

## Low-Light Tip

When room lighting drops below `LOW_LIGHT_THRESHOLD`, AirMouse displays a `LOW LIGHT` warning on the preview and applies CLAHE contrast enhancement to the detection frame (keeping the preview untouched). For best accuracy and lowest CPU usage, face a soft front light source or desk lamp.

## Troubleshooting

- **Camera missing or busy**: Close other apps using the webcam (Zoom, Teams, Windows Camera) or change `CAMERA_INDEX` in [config.py](file:///d:/Projects/AirMouse/config.py).
- **`hand_landmarker.task` not found**: Re-run step 3 of Setup so `models/hand_landmarker.task` exists.
- **App exited with `FAILSAFE` message**: Your physical mouse reached a screen corner—re-run `main.py`.
- **Cursor jitters or clicks misfire**: Improve front lighting, lower `ONE_EURO_MIN_CUTOFF` slightly (e.g., `0.8`), or adjust `PINCH_START_RATIO` / `PINCH_RELEASE_RATIO` in [config.py](file:///d:/Projects/AirMouse/config.py).
