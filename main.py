"""
AirMouse - Phase 1 Entry Point
------------------------------
Opens the webcam, tracks 21 hand landmarks via MediaPipe's Tasks API,
displays the mirrored preview with HUD, and supports both local
window keys and global Windows hotkeys for pause and quit.
"""

from collections import deque
import ctypes
import sys
import time

import cv2
import pyautogui

import config
from gesture_detector import GestureDetector
from hand_tracker import HandTracker
from mouse_controller import MouseController
from ui_overlay import draw_hud

# Windows Virtual-Key codes for global hotkeys (work even when unfocused)
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt key
VK_P = 0x50
VK_Q = 0x51


class GlobalHotkeys:
    """Polls Windows key states so pause/quit work even when AirMouse is unfocused."""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        self._pause_was_down = False
        self._quit_was_down = False

    def _is_pressed(self, vk_code: int) -> bool:
        if self._user32 is None:
            return False
        return bool(self._user32.GetAsyncKeyState(vk_code) & 0x8000)

    def poll(self) -> tuple[bool, bool]:
        """Return (toggle_pause_triggered, quit_triggered) on key-down edges."""
        if self._user32 is None:
            return False, False

        ctrl_alt = self._is_pressed(VK_CONTROL) and self._is_pressed(VK_MENU)
        pause_down = ctrl_alt and self._is_pressed(VK_P)
        quit_down = ctrl_alt and self._is_pressed(VK_Q)

        toggle_pause = pause_down and not self._pause_was_down
        quit_app = quit_down and not self._quit_was_down

        self._pause_was_down = pause_down
        self._quit_was_down = quit_down
        return toggle_pause, quit_app


def open_camera(index: int) -> cv2.VideoCapture:
    """Open the webcam on Windows, trying DirectShow first for reliability."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {index}. "
            "Check that your camera is connected and not in use by another app "
            "(such as Zoom, Teams, or the Windows Camera app)."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return cap


def main() -> None:
    """Run the AirMouse Phase 1 preview loop."""
    cap = None
    tracker = None

    try:
        tracker = HandTracker(config.MODEL_PATH)
        cap = open_camera(config.CAMERA_INDEX)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"\n[AirMouse Error] {exc}")
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        sys.exit(1)

    hotkeys = GlobalHotkeys()
    mouse = MouseController()
    detector = GestureDetector()
    is_paused = False
    prev_time = time.perf_counter()
    fps = 0.0
    start_time = prev_time
    latency_samples: deque[float] = deque(maxlen=30)

    if config.SHOW_PREVIEW:
        cam_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or config.FRAME_WIDTH
        cam_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or config.FRAME_HEIGHT
        preview_w = config.PREVIEW_WIDTH
        preview_h = max(1, int(round(preview_w * (cam_h / max(cam_w, 1)))))
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(config.WINDOW_NAME, preview_w, preview_h)
        cv2.moveWindow(config.WINDOW_NAME, max(0, mouse.screen_width - preview_w - 20), 20)

    print("AirMouse v2.0 (Phase 6) started.")
    print("Controls: Ctrl+Alt+P (or P) to pause/resume | Ctrl+Alt+Q (or Q/Esc) to quit.")
    print("Emergency stop: Move physical mouse to any screen corner (PyAutoGUI FAILSAFE).")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("\n[AirMouse Error] Lost connection to webcam (failed to read frame).")
                break

            capture_time = time.perf_counter()

            if config.MIRROR_FRAME:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                # Smooth FPS reading so the number doesn't flicker wildly
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

            timestamp_ms = int((now - start_time) * 1000)
            landmarks = tracker.detect(frame, timestamp_ms)

            pause_progress = 0.0
            left_ratio = None
            is_left_pinching = False
            left_click_flash = False
            pinch_points = None
            if landmarks is not None:
                HandTracker.draw_landmarks(frame, landmarks)
                action = detector.update(landmarks, now, is_paused=is_paused)
                pause_progress = action.pause_progress
                left_ratio = action.left_ratio
                is_left_pinching = action.is_left_pinching
                left_click_flash = action.left_click_flash
                pinch_points = (
                    (landmarks[4][0], landmarks[4][1]),
                    (landmarks[8][0], landmarks[8][1]),
                )

                if action.toggle_pause:
                    is_paused = not is_paused
                    mouse.release_all()
                    mouse.reset_smoothing()

                if is_paused:
                    mouse.reset_smoothing()
                    mouse.release_all()
                else:
                    if action.start_drag:
                        mouse.start_drag()
                    if action.end_drag:
                        mouse.end_drag()
                    if action.left_click:
                        mouse.left_click()
                    if action.right_click:
                        mouse.right_click()
                    if action.scroll_amount != 0:
                        mouse.scroll(action.scroll_amount)
                    if action.allow_cursor_move:
                        index_tip = landmarks[8]
                        mouse.move_cursor(index_tip[0], index_tip[1], timestamp=now)

                gesture_label = action.label
            else:
                detector.reset()
                mouse.reset_smoothing()
                mouse.release_all()
                gesture_label = "No Hand"

            latency_samples.append((time.perf_counter() - capture_time) * 1000.0)
            avg_latency_ms = sum(latency_samples) / len(latency_samples)

            draw_hud(
                frame,
                fps=fps,
                is_paused=is_paused,
                gesture_label=gesture_label,
                pause_progress=pause_progress,
                left_ratio=left_ratio,
                is_left_pinching=is_left_pinching,
                left_click_flash=left_click_flash,
                pinch_points=pinch_points,
                is_low_light=tracker.last_is_low_light,
                latency_ms=avg_latency_ms,
            )

            if config.SHOW_PREVIEW:
                cv2.imshow(config.WINDOW_NAME, frame)

            # Handle global hotkeys (work even when preview window is unfocused)
            hk_pause, hk_quit = hotkeys.poll()
            if hk_pause:
                is_paused = not is_paused
                if is_paused:
                    detector.reset()
                    mouse.release_all()
                    mouse.reset_smoothing()
            if hk_quit:
                break

            # Handle local OpenCV window keys + window close ('X') button
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # q, Q, or Esc
                break
            if key in (ord("p"), ord("P")):
                is_paused = not is_paused
                if is_paused:
                    detector.reset()
                    mouse.release_all()
                    mouse.reset_smoothing()

            if config.SHOW_PREVIEW:
                if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except pyautogui.FailSafeException:
        print("\n[AirMouse] Emergency stop triggered (PyAutoGUI FAILSAFE corner reached).")
    finally:
        mouse.release_all()
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()
        print("AirMouse closed cleanly.")


if __name__ == "__main__":
    main()
