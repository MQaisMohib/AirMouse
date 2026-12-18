# AirMouse Project Plan & Progress

## Tech Stack & Setup
- **Python**: 3.12 (64-bit) in `.venv` (`py -3.12 -m venv .venv`)
- **Libraries**: `opencv-python==5.1.0.95`, `mediapipe==1.4.0` (Tasks API `HandLandmarker`), `pyautogui==0.9.54`, `numpy==2.5.5`
- **Target**: Windows, single monitor, right hand, normal laptop webcam

## Approved Changes & Preferences
1. **Edge safety margin**: Keep the cursor a few pixels inside screen edges (`SCREEN_EDGE_MARGIN = 5`) so normal hand movement never triggers PyAutoGUI's `FAILSAFE`. Moving the physical mouse into a corner still triggers `FAILSAFE` and stops the app.
2. **Global hotkeys**: Support global hotkeys (`Ctrl+Alt+P` for pause/resume, `Ctrl+Alt+Q` for quit) so controls work even when the preview window is unfocused, alongside local keys (`P`, `Q`, `Esc`).
3. **Double-click (Option A)**: Send a single left click immediately on the first pinch release, keep the cursor still between pinches, and send only ONE more click for the second pinch within an adjustable window (`DOUBLE_CLICK_WINDOW = 0.50`s).
4. **Windows DPI scaling**: Enable DPI awareness before reading screen dimensions.

## Progress
- [x] **Phase 1**: Environment setup (`.venv`, `requirements.txt`), `models/hand_landmarker.task`, `config.py`, `hand_tracker.py`, `ui_overlay.py`, `main.py` (21-landmark preview + global hotkeys + camera error handling).
- [x] **Phase 2**: `mouse_controller.py` (Windows DPI awareness, `PAUSE = 0`, `FAILSAFE = True`, inner-box mapping, edge safety margin, EMA smoothing) wired into `main.py`.
- [x] **Phase 3**: `gesture_detector.py` (hand-size normalization, left click, right click, double-click Option A, drag-and-drop, safety release on hand loss/pause/exit).
- [x] **Phase 4**: 2-finger scroll, 1-second open-palm pause/resume toggle with HUD progress bar.
- [x] **Phase 5**: Final tuning and `README.md` (setup, gesture guide, troubleshooting).
- [x] **Phase 6 (AirMouse v2.0 Upgrade)**: Scroll-pinch lockout (`0.40s`), adaptive One Euro cursor smoothing, low-light detection + CLAHE enhancement, HUD latency readout, fist-to-drag with freeze & ownership, `HAND_PREFERENCE` filtering (`Right`/`Left`/`Any`), per-gesture enable/disable toggles, and `test_phase6.py`.
- [x] **Phase 7 (Two-hand mode + smoothness upgrade)**: 144 Hz Win32 cursor glide thread + velocity prediction, threaded MJPG camera capture, landmark/ratio One Euro + 3-frame median filtering, 100 ms pinch anchoring, 120 ms dropout grace, drag dead zone, speed-based pointer acceleration, scroll easing + fine zone, smoothness presets, two-hand role assignment, secondary gestures (volume, drag-lock, window switch, two-hand zoom), primary middle click, per-hand HUD, and `test_phase7.py`.
- [x] **Click & Cursor Control Polish**: Separated left-click from pinch-drag (`ENABLE_PINCH_DRAG = False` by default), added `POINTER_LANDMARK = "INDEX_BLEND"`, `120 ms` pinch anchoring, `CURSOR_SENSITIVITY`, and `MAX_CURSOR_SPEED_PX_PER_SEC` jump clamping.
