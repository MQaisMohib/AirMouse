"""
AirMouse - Phase 7 Entry Point
------------------------------
Opens the webcam via ThreadedCamera, tracks up to 2 hands via MediaPipe's
Tasks API (primary + secondary roles), drives a 144 Hz Win32 cursor thread,
displays the mirrored preview with HUD, and supports both local window keys
and global Windows hotkeys for pause and quit.
"""

from collections import deque
import ctypes
import sys
import time

import cv2
import pyautogui

import config
from gesture_detector import GestureDetector
from hand_tracker import HandTracker, ThreadedCamera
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


def get_pointer_coords(landmarks, mode: str = config.POINTER_LANDMARK) -> tuple[float, float]:
    """Return normalized (x, y) for the configured pointer landmark."""
    if mode == "INDEX_TIP":
        return landmarks[8][0], landmarks[8][1]
    if mode == "INDEX_DIP":
        return landmarks[7][0], landmarks[7][1]
    if mode == "INDEX_PIP":
        return landmarks[6][0], landmarks[6][1]
    # Default "INDEX_BLEND": average of tip (8) and PIP (6) for steadier clicks
    return (landmarks[8][0] + landmarks[6][0]) * 0.5, (landmarks[8][1] + landmarks[6][1]) * 0.5


def main() -> None:
    """Run the AirMouse Phase 7 loop."""
    cap = None
    tracker = None

    try:
        tracker = HandTracker(config.MODEL_PATH)
        cap = ThreadedCamera(config.CAMERA_INDEX)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"\n[AirMouse Error] {exc}")
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        sys.exit(1)

    hotkeys = GlobalHotkeys()
    mouse = MouseController()
    mouse.start_cursor_thread()
    detector = GestureDetector()
    is_paused = False
    prev_time = time.perf_counter()
    fps = 0.0
    start_time = prev_time
    latency_samples: deque[float] = deque(maxlen=30)

    if config.SHOW_PREVIEW:
        cam_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or config.CAMERA_WIDTH
        cam_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or config.CAMERA_HEIGHT
        preview_w = config.PREVIEW_WIDTH
        preview_h = max(1, int(round(preview_w * (cam_h / max(cam_w, 1)))))
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(config.WINDOW_NAME, preview_w, preview_h)
        cv2.moveWindow(config.WINDOW_NAME, max(0, mouse.screen_width - preview_w - 20), 20)

    print("AirMouse v2.0 (Phase 7: Two-hand + Smoothness) started.")
    print("Controls: Ctrl+Alt+P (or P) to pause/resume | Ctrl+Alt+Q (or Q/Esc) to quit.")
    print("Emergency stop: Move physical mouse to any screen corner (PyAutoGUI FAILSAFE).")

    try:
        while True:
            mouse.check_failsafe()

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
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

            timestamp_ms = int((now - start_time) * 1000)
            roles = tracker.detect_hands(frame, timestamp_ms)
            primary_lm = roles.get("primary")
            secondary_lm = roles.get("secondary")

            if primary_lm is None and secondary_lm is not None and config.SECONDARY_CAN_TAKE_CURSOR:
                primary_lm = secondary_lm
                secondary_lm = None

            if primary_lm is not None:
                HandTracker.draw_landmarks(
                    frame,
                    primary_lm,
                    landmark_color=config.PRIMARY_LANDMARK_COLOR,
                    connection_color=config.PRIMARY_CONNECTION_COLOR,
                )
            if secondary_lm is not None:
                HandTracker.draw_landmarks(
                    frame,
                    secondary_lm,
                    landmark_color=config.SECONDARY_LANDMARK_COLOR,
                    connection_color=config.SECONDARY_CONNECTION_COLOR,
                )

            action = detector.update_hands(
                primary_landmarks=primary_lm,
                secondary_landmarks=secondary_lm,
                now=now,
                is_paused=is_paused,
                cursor_target=mouse.get_cursor_target(),
            )

            if action.toggle_pause:
                is_paused = not is_paused
                mouse.release_all()
                mouse.reset_smoothing()

            if is_paused:
                mouse.reset_smoothing()
                mouse.release_all()
            else:
                if action.anchor_cursor:
                    mouse.anchor_cursor(now)
                if action.start_drag:
                    mouse.start_drag()
                if action.end_drag:
                    mouse.end_drag()
                if action.left_click:
                    mouse.left_click()
                if action.right_click:
                    mouse.right_click()
                if action.middle_click:
                    mouse.middle_click()
                if action.scroll_amount != 0:
                    mouse.scroll(action.scroll_amount)
                if action.zoom_amount != 0:
                    mouse.zoom(action.zoom_amount)
                if action.volume_step != 0:
                    mouse.volume_step(action.volume_step)
                if action.switch_window != 0:
                    mouse.switch_window(forward=(action.switch_window > 0))
                if action.allow_cursor_move and primary_lm is not None:
                    px, py = get_pointer_coords(primary_lm, config.POINTER_LANDMARK)
                    mouse.move_cursor(px, py, timestamp=now)
                elif primary_lm is None and action.label == "No Hand":
                    mouse.reset_smoothing()
                    mouse.release_all()

            pinch_points = (
                ((primary_lm[4][0], primary_lm[4][1]), (primary_lm[8][0], primary_lm[8][1]))
                if primary_lm is not None
                else None
            )
            primary_anchor = (primary_lm[0][0], primary_lm[0][1]) if primary_lm is not None else None
            secondary_anchor = (secondary_lm[0][0], secondary_lm[0][1]) if secondary_lm is not None else None

            latency_samples.append((time.perf_counter() - capture_time) * 1000.0)
            avg_latency_ms = sum(latency_samples) / len(latency_samples)

            draw_hud(
                frame,
                fps=fps,
                is_paused=is_paused,
                gesture_label=action.label,
                pause_progress=action.pause_progress,
                left_ratio=action.left_ratio,
                is_left_pinching=action.is_left_pinching,
                left_click_flash=action.left_click_flash,
                pinch_points=pinch_points,
                is_low_light=tracker.last_is_low_light,
                latency_ms=avg_latency_ms,
                cursor_hz=mouse.actual_hz,
                secondary_label=action.secondary_label,
                secondary_ratio=action.secondary_ratio,
                secondary_pinching=action.secondary_pinching,
                primary_anchor=primary_anchor,
                secondary_anchor=secondary_anchor,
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
        mouse.stop_cursor_thread()
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()
        print("AirMouse closed cleanly.")


if __name__ == "__main__":
    main()
