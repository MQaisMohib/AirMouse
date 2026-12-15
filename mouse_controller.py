"""
Mouse Controller Module
-----------------------
Wraps PyAutoGUI to map normalized index-fingertip coordinates from the
inner camera box to the full Windows screen with EMA smoothing, edge
safety margins, and Windows DPI awareness.
"""

import ctypes
import math
import sys
import time
from typing import Optional

import pyautogui

import config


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
        self._last_x: Optional[float] = None
        self._last_y: Optional[float] = None
        self.is_dragging = False

    def reset_smoothing(self) -> None:
        """Clear One Euro filter history when hand is lost or paused."""
        self._filter_x.reset()
        self._filter_y.reset()
        self._last_x = None
        self._last_y = None

    def release_all(self) -> None:
        """Safely release any held mouse button."""
        if self.is_dragging:
            try:
                pyautogui.mouseUp(button="left", _pause=False)
            except Exception:
                pass
            self.is_dragging = False

    def left_click(self) -> None:
        """Perform a single left click."""
        pyautogui.click(button="left", _pause=False)

    def right_click(self) -> None:
        """Perform a single right click."""
        pyautogui.click(button="right", _pause=False)

    def start_drag(self) -> None:
        """Press and hold the left mouse button to begin dragging."""
        if not self.is_dragging:
            pyautogui.mouseDown(button="left", _pause=False)
            self.is_dragging = True

    def end_drag(self) -> None:
        """Release the left mouse button to drop."""
        if self.is_dragging:
            pyautogui.mouseUp(button="left", _pause=False)
            self.is_dragging = False

    def scroll(self, amount: int) -> None:
        """Scroll vertically by `amount` clicks (positive = up, negative = down)."""
        if amount != 0:
            pyautogui.scroll(amount, _pause=False)

    def _map_to_screen(self, norm_x: float, norm_y: float) -> tuple[float, float]:
        """Map normalized camera coords inside the active box to screen pixels."""
        box_w = 1.0 - config.BOX_MARGIN_LEFT - config.BOX_MARGIN_RIGHT
        box_h = 1.0 - config.BOX_MARGIN_TOP - config.BOX_MARGIN_BOTTOM

        rel_x = (norm_x - config.BOX_MARGIN_LEFT) / max(box_w, 1e-6)
        rel_y = (norm_y - config.BOX_MARGIN_TOP) / max(box_h, 1e-6)

        rel_x = min(max(rel_x, 0.0), 1.0)
        rel_y = min(max(rel_y, 0.0), 1.0)

        margin = config.SCREEN_EDGE_MARGIN
        min_x = margin
        max_x = max(margin, self.screen_width - 1 - margin)
        min_y = margin
        max_y = max(margin, self.screen_height - 1 - margin)

        target_x = min_x + rel_x * (max_x - min_x)
        target_y = min_y + rel_y * (max_y - min_y)
        return target_x, target_y

    def move_cursor(
        self,
        norm_x: float,
        norm_y: float,
        timestamp: Optional[float] = None,
    ) -> None:
        """Smoothly move the cursor toward the mapped index fingertip position."""
        now = time.perf_counter() if timestamp is None else timestamp
        target_x, target_y = self._map_to_screen(norm_x, norm_y)

        if self._last_x is None or self._last_y is None:
            fx = self._filter_x.filter(target_x, now)
            fy = self._filter_y.filter(target_y, now)
            self._last_x = fx
            self._last_y = fy
            pyautogui.moveTo(int(round(fx)), int(round(fy)), _pause=False)
            return

        if math.hypot(target_x - self._last_x, target_y - self._last_y) < config.CURSOR_DEADZONE_PX:
            return

        fx = self._filter_x.filter(target_x, now)
        fy = self._filter_y.filter(target_y, now)
        self._last_x = fx
        self._last_y = fy

        pyautogui.moveTo(
            int(round(fx)),
            int(round(fy)),
            _pause=False,
        )
