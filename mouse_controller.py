"""
Mouse Controller Module
-----------------------
Wraps Win32 ctypes (SetCursorPos & SendInput) to map normalized hand
coordinates to the Windows screen with:
- Landmark-space One Euro filtering + speed-based pointer acceleration
- Pinch anchoring (snap to ~100 ms earlier position on pinch start)
- 144 Hz threaded cursor glide with short velocity prediction
- Edge safety margins, Windows DPI awareness, and PyAutoGUI FAILSAFE check
"""

from collections import deque
import ctypes
from ctypes import wintypes
import math
import sys
import threading
import time
from typing import Deque, Optional, Tuple

import pyautogui

import config

# Win32 SendInput constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800

KEYEVENTF_KEYUP = 0x0002
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_TAB = 0x09
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF


if sys.platform == "win32":
    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("_input",)
        _fields_ = [("type", wintypes.DWORD), ("_input", _INPUT_UNION)]

    _USER32 = ctypes.windll.user32
else:
    _USER32 = None


def enable_windows_dpi_awareness() -> None:
    """Ensure screen coordinates match actual pixels on scaled Windows displays."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _send_mouse_event(flags: int, data: int = 0) -> None:
    if _USER32 is None:
        return
    inp = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=0,
            dy=0,
            mouseData=wintypes.DWORD(data & 0xFFFFFFFF),
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        ),
    )
    _USER32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def _send_key_event(vk: int, key_up: bool = False) -> None:
    if _USER32 is None:
        return
    flags = KEYEVENTF_KEYUP if key_up else 0
    inp = INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(
            wVk=vk,
            wScan=0,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        ),
    )
    _USER32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def _win32_set_cursor_pos(x: int, y: int) -> None:
    if _USER32 is not None:
        _USER32.SetCursorPos(int(x), int(y))


def _win32_get_cursor_pos() -> Tuple[int, int]:
    if _USER32 is None:
        return (0, 0)
    pt = wintypes.POINT()
    if _USER32.GetCursorPos(ctypes.byref(pt)):
        return (pt.x, pt.y)
    return (0, 0)


class OneEuroFilter:
    """Adaptive low-pass filter: smooths strongly when slow, low lag when fast."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        """Reset filter history so the next sample starts fresh."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _smoothing_factor(t_e: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * t_e
        return r / (r + 1.0)

    @staticmethod
    def _exponential_smoothing(alpha: float, x: float, x_prev: float) -> float:
        return alpha * x + (1.0 - alpha) * x_prev

    def filter(self, x: float, t: float) -> float:
        """Filter sample `x` at timestamp `t` (seconds)."""
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        t_e = t - self._t_prev
        if t_e <= 1e-6:
            return self._x_prev

        a_d = self._smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self._x_prev) / t_e
        dx_hat = self._exponential_smoothing(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._smoothing_factor(t_e, cutoff)
        x_hat = self._exponential_smoothing(a, x, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class MouseController:
    """Maps hand coordinates to smooth, edge-safe Windows cursor movement."""

    def __init__(self) -> None:
        enable_windows_dpi_awareness()
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True

        self.screen_width, self.screen_height = pyautogui.size()

        # Landmark-space One Euro filters
        self._lm_filter_x = OneEuroFilter(
            min_cutoff=config.LANDMARK_ONE_EURO_MIN_CUTOFF,
            beta=config.LANDMARK_ONE_EURO_BETA,
            d_cutoff=config.LANDMARK_ONE_EURO_D_CUTOFF,
        )
        self._lm_filter_y = OneEuroFilter(
            min_cutoff=config.LANDMARK_ONE_EURO_MIN_CUTOFF,
            beta=config.LANDMARK_ONE_EURO_BETA,
            d_cutoff=config.LANDMARK_ONE_EURO_D_CUTOFF,
        )

        # Screen-space One Euro filters (used by 144 Hz glide thread or sync move)
        self._filter_x = OneEuroFilter(
            min_cutoff=config.ONE_EURO_MIN_CUTOFF,
            beta=config.ONE_EURO_BETA,
            d_cutoff=config.ONE_EURO_D_CUTOFF,
        )
        self._filter_y = OneEuroFilter(
            min_cutoff=config.ONE_EURO_MIN_CUTOFF,
            beta=config.ONE_EURO_BETA,
            d_cutoff=config.ONE_EURO_D_CUTOFF,
        )

        # Acceleration state (normalized box coordinates 0..1)
        self._prev_box_x: Optional[float] = None
        self._prev_box_y: Optional[float] = None
        self._prev_box_t: Optional[float] = None
        self._accel_box_x: Optional[float] = None
        self._accel_box_y: Optional[float] = None

        # Pinch anchoring history: (timestamp, screen_x, screen_y)
        self._pos_history: Deque[Tuple[float, float, float]] = deque()
        self._frozen = False
        self._last_x: Optional[float] = None
        self._last_y: Optional[float] = None
        self.is_dragging = False

        # Shared state for 144 Hz cursor thread
        self._lock = threading.Lock()
        self._target_x: Optional[float] = None
        self._target_y: Optional[float] = None
        self._target_vx: float = 0.0
        self._target_vy: float = 0.0
        self._target_time: float = 0.0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.actual_hz: float = 0.0

    def start_cursor_thread(self) -> None:
        """Start the high-frequency cursor glide thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._cursor_loop,
            name="AirMouseCursorThread",
            daemon=True,
        )
        self._thread.start()

    def stop_cursor_thread(self) -> None:
        """Stop the cursor thread cleanly and release any held mouse button."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.release_all()

    def check_failsafe(self) -> None:
        """Raise PyAutoGUI FailSafeException if the physical mouse hit a corner."""
        if not pyautogui.FAILSAFE:
            return
        x, y = _win32_get_cursor_pos()
        if x <= 0 or y <= 0 or x >= self.screen_width - 1 or y >= self.screen_height - 1:
            raise pyautogui.FailSafeException(
                "PyAutoGUI fail-safe triggered from mouse moving to a corner of the screen."
            )

    def _clamp_screen(self, x: float, y: float) -> Tuple[float, float]:
        margin = config.SCREEN_EDGE_MARGIN
        min_x = float(margin)
        max_x = float(max(margin, self.screen_width - 1 - margin))
        min_y = float(margin)
        max_y = float(max(margin, self.screen_height - 1 - margin))
        return min(max(x, min_x), max_x), min(max(y, min_y), max_y)

    def _cursor_loop(self) -> None:
        """144 Hz loop that glides the OS cursor toward the latest predicted target."""
        hz = max(config.CURSOR_UPDATE_HZ, 30)
        period = 1.0 / hz
        rate_ema = float(hz)
        last_tick = time.perf_counter()

        while not self._stop_event.is_set():
            tick_start = time.perf_counter()
            dt = tick_start - last_tick
            last_tick = tick_start
            if dt > 1e-5:
                rate_ema = 0.9 * rate_ema + 0.1 * (1.0 / dt)
                self.actual_hz = rate_ema

            with self._lock:
                tx = self._target_x
                ty = self._target_y
                vx = self._target_vx
                vy = self._target_vy
                t_ref = self._target_time
                frozen = self._frozen

            if tx is not None and ty is not None and not frozen:
                # Short velocity prediction bounded so brief frame gaps never overshoot
                age = min(max(tick_start - t_ref, 0.0), 0.05)
                pred_sec = age + (config.CURSOR_PREDICTION_MS / 1000.0)
                pred_x, pred_y = self._clamp_screen(tx + vx * pred_sec, ty + vy * pred_sec)

                fx = self._filter_x.filter(pred_x, tick_start)
                fy = self._filter_y.filter(pred_y, tick_start)
                fx, fy = self._clamp_screen(fx, fy)

                if (
                    self._last_x is None
                    or self._last_y is None
                    or math.hypot(fx - self._last_x, fy - self._last_y) >= config.CURSOR_DEADZONE_PX
                ):
                    self._last_x = fx
                    self._last_y = fy
                    _win32_set_cursor_pos(int(round(fx)), int(round(fy)))

            elapsed = time.perf_counter() - tick_start
            sleep_for = period - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    def reset_smoothing(self) -> None:
        """Clear filter, acceleration, and target history on hand loss or pause."""
        with self._lock:
            self._lm_filter_x.reset()
            self._lm_filter_y.reset()
            self._filter_x.reset()
            self._filter_y.reset()
            self._prev_box_x = None
            self._prev_box_y = None
            self._prev_box_t = None
            self._accel_box_x = None
            self._accel_box_y = None
            self._pos_history.clear()
            self._target_x = None
            self._target_y = None
            self._target_vx = 0.0
            self._target_vy = 0.0
            self._last_x = None
            self._last_y = None
            self._frozen = False

    def release_all(self) -> None:
        """Safely release any held mouse button."""
        if self.is_dragging:
            try:
                _send_mouse_event(MOUSEEVENTF_LEFTUP)
            except Exception:
                pass
            self.is_dragging = False
        with self._lock:
            self._frozen = False

    def left_click(self) -> None:
        """Perform a single left click."""
        _send_mouse_event(MOUSEEVENTF_LEFTDOWN)
        _send_mouse_event(MOUSEEVENTF_LEFTUP)

    def right_click(self) -> None:
        """Perform a single right click."""
        _send_mouse_event(MOUSEEVENTF_RIGHTDOWN)
        _send_mouse_event(MOUSEEVENTF_RIGHTUP)

    def middle_click(self) -> None:
        """Perform a single middle click."""
        _send_mouse_event(MOUSEEVENTF_MIDDLEDOWN)
        _send_mouse_event(MOUSEEVENTF_MIDDLEUP)

    def start_drag(self) -> None:
        """Press and hold the left mouse button to begin dragging."""
        with self._lock:
            self._frozen = False
        if not self.is_dragging:
            _send_mouse_event(MOUSEEVENTF_LEFTDOWN)
            self.is_dragging = True

    def end_drag(self) -> None:
        """Release the left mouse button to drop."""
        if self.is_dragging:
            _send_mouse_event(MOUSEEVENTF_LEFTUP)
            self.is_dragging = False

    def scroll(self, amount: int) -> None:
        """Scroll vertically by `amount` wheel units (positive = up, negative = down)."""
        if amount != 0:
            _send_mouse_event(MOUSEEVENTF_WHEEL, data=amount)

    def zoom(self, amount: int) -> None:
        """Send Ctrl + vertical scroll for two-hand zoom."""
        if amount != 0:
            _send_key_event(VK_CONTROL, key_up=False)
            _send_mouse_event(MOUSEEVENTF_WHEEL, data=amount)
            _send_key_event(VK_CONTROL, key_up=True)

    def volume_step(self, direction: int) -> None:
        """Send a single VK_VOLUME_UP (direction > 0) or VK_VOLUME_DOWN (< 0)."""
        if direction == 0:
            return
        vk = VK_VOLUME_UP if direction > 0 else VK_VOLUME_DOWN
        _send_key_event(vk, key_up=False)
        _send_key_event(vk, key_up=True)

    def switch_window(self, forward: bool = True) -> None:
        """Trigger Alt+Tab (forward=True) or Alt+Shift+Tab (forward=False)."""
        _send_key_event(VK_MENU, key_up=False)
        if not forward:
            _send_key_event(VK_SHIFT, key_up=False)
        _send_key_event(VK_TAB, key_up=False)
        _send_key_event(VK_TAB, key_up=True)
        if not forward:
            _send_key_event(VK_SHIFT, key_up=True)
        _send_key_event(VK_MENU, key_up=True)

    @staticmethod
    def compute_accel_gain(speed: float) -> float:
        """Return speed-based pointer gain between ACCEL_SLOW_GAIN and ACCEL_FAST_GAIN."""
        if not config.ACCEL_ENABLED:
            return 1.0
        threshold = max(config.ACCEL_SPEED_THRESHOLD, 1e-4)
        t = min(max(speed / threshold, 0.0), 1.0)
        smooth_t = t * t * (3.0 - 2.0 * t)
        return config.ACCEL_SLOW_GAIN + (config.ACCEL_FAST_GAIN - config.ACCEL_SLOW_GAIN) * smooth_t

    def _to_box_coords(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        box_w = 1.0 - config.BOX_MARGIN_LEFT - config.BOX_MARGIN_RIGHT
        box_h = 1.0 - config.BOX_MARGIN_TOP - config.BOX_MARGIN_BOTTOM
        rel_x = (norm_x - config.BOX_MARGIN_LEFT) / max(box_w, 1e-6)
        rel_y = (norm_y - config.BOX_MARGIN_TOP) / max(box_h, 1e-6)
        sens = config.CURSOR_SENSITIVITY
        if sens != 1.0:
            rel_x = 0.5 + (rel_x - 0.5) * sens
            rel_y = 0.5 + (rel_y - 0.5) * sens
        return min(max(rel_x, 0.0), 1.0), min(max(rel_y, 0.0), 1.0)

    def _box_to_screen(self, box_x: float, box_y: float) -> Tuple[float, float]:
        margin = config.SCREEN_EDGE_MARGIN
        min_x = margin
        max_x = max(margin, self.screen_width - 1 - margin)
        min_y = margin
        max_y = max(margin, self.screen_height - 1 - margin)
        return min_x + box_x * (max_x - min_x), min_y + box_y * (max_y - min_y)

    def _map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Map normalized camera coords inside the active box to screen pixels."""
        rel_x, rel_y = self._to_box_coords(norm_x, norm_y)
        return self._box_to_screen(rel_x, rel_y)

    def anchor_cursor(self, now: Optional[float] = None) -> None:
        """Snap cursor to where it was PINCH_ANCHOR_MS earlier and freeze movement."""
        now_t = time.perf_counter() if now is None else now
        anchor_t = now_t - (config.PINCH_ANCHOR_MS / 1000.0)
        with self._lock:
            self._frozen = True
            if not self._pos_history:
                return
            chosen = self._pos_history[0]
            for sample in self._pos_history:
                if sample[0] <= anchor_t:
                    chosen = sample
                else:
                    break
            ax, ay = self._clamp_screen(chosen[1], chosen[2])
            self._target_x = ax
            self._target_y = ay
            self._target_vx = 0.0
            self._target_vy = 0.0
            self._last_x = ax
            self._last_y = ay
        _win32_set_cursor_pos(int(round(ax)), int(round(ay)))

    def unfreeze_cursor(self) -> None:
        """Resume cursor updates after a pinch/fist freeze."""
        with self._lock:
            self._frozen = False

    def get_cursor_target(self) -> Optional[Tuple[float, float]]:
        """Return the latest screen-space target coordinates."""
        with self._lock:
            if self._target_x is None or self._target_y is None:
                return None
            return (self._target_x, self._target_y)

    def move_cursor(
        self,
        norm_x: float,
        norm_y: float,
        timestamp: Optional[float] = None,
    ) -> None:
        """Filter landmark, apply acceleration, and update the cursor target."""
        now = time.perf_counter() if timestamp is None else timestamp

        # 1. Landmark-space One Euro filter
        fx_norm = self._lm_filter_x.filter(norm_x, now)
        fy_norm = self._lm_filter_y.filter(norm_y, now)
        box_x, box_y = self._to_box_coords(fx_norm, fy_norm)

        # 2. Speed-based pointer acceleration
        if (
            self._prev_box_x is None
            or self._prev_box_y is None
            or self._prev_box_t is None
            or self._accel_box_x is None
            or self._accel_box_y is None
        ):
            self._accel_box_x = box_x
            self._accel_box_y = box_y
        else:
            dt = now - self._prev_box_t
            dx = box_x - self._prev_box_x
            dy = box_y - self._prev_box_y
            if dt > 1e-6:
                speed = math.hypot(dx, dy) / dt
                gain = self.compute_accel_gain(speed)
                self._accel_box_x = min(max(self._accel_box_x + dx * gain, 0.0), 1.0)
                self._accel_box_y = min(max(self._accel_box_y + dy * gain, 0.0), 1.0)

        self._prev_box_x = box_x
        self._prev_box_y = box_y
        self._prev_box_t = now

        target_x, target_y = self._box_to_screen(self._accel_box_x, self._accel_box_y)
        target_x, target_y = self._clamp_screen(target_x, target_y)

        # Clamp sudden glitch jumps to MAX_CURSOR_SPEED_PX_PER_SEC
        with self._lock:
            prev_tx = self._target_x
            prev_ty = self._target_y
            prev_t = self._target_time
        if prev_tx is not None and prev_ty is not None and prev_t > 0.0:
            dt_jump = max(now - prev_t, 1e-4)
            max_step = config.MAX_CURSOR_SPEED_PX_PER_SEC * dt_jump
            jx = target_x - prev_tx
            jy = target_y - prev_ty
            dist = math.hypot(jx, jy)
            if dist > max_step and dist > 1e-6:
                scale = max_step / dist
                target_x = prev_tx + jx * scale
                target_y = prev_ty + jy * scale
                target_x, target_y = self._clamp_screen(target_x, target_y)

        with self._lock:
            self._frozen = False
            if self._target_x is not None and self._target_y is not None:
                dt_target = now - self._target_time
                if dt_target > 1e-5:
                    self._target_vx = (target_x - self._target_x) / dt_target
                    self._target_vy = (target_y - self._target_y) / dt_target
            self._target_x = target_x
            self._target_y = target_y
            self._target_time = now

            # Maintain ~300 ms position history for pinch anchoring
            self._pos_history.append((now, target_x, target_y))
            cutoff_t = now - (config.PINCH_HISTORY_MS / 1000.0)
            while len(self._pos_history) > 1 and self._pos_history[0][0] < cutoff_t:
                self._pos_history.popleft()

        # Synchronous fallback when the 144 Hz cursor thread is not started (e.g. unit tests)
        if self._thread is None or not self._thread.is_alive():
            if self._last_x is None or self._last_y is None:
                fx = self._filter_x.filter(target_x, now)
                fy = self._filter_y.filter(target_y, now)
                self._last_x = fx
                self._last_y = fy
                _win32_set_cursor_pos(int(round(fx)), int(round(fy)))
                return

            if math.hypot(target_x - self._last_x, target_y - self._last_y) < config.CURSOR_DEADZONE_PX:
                return

            fx = self._filter_x.filter(target_x, now)
            fy = self._filter_y.filter(target_y, now)
            self._last_x = fx
            self._last_y = fy
            _win32_set_cursor_pos(int(round(fx)), int(round(fy)))
