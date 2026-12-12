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


class MouseController:
    """Maps hand coordinates to smooth, edge-safe Windows cursor movement."""

    def __init__(self) -> None:
        enable_windows_dpi_awareness()
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True

        self.screen_width, self.screen_height = pyautogui.size()
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None
        self.is_dragging = False

    def reset_smoothing(self) -> None:
        """Clear EMA history when hand is lost or paused."""
        self._smooth_x = None
        self._smooth_y = None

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

    def move_cursor(self, norm_x: float, norm_y: float) -> None:
        """Smoothly move the cursor toward the mapped index fingertip position."""
        target_x, target_y = self._map_to_screen(norm_x, norm_y)

        if self._smooth_x is None or self._smooth_y is None:
            self._smooth_x = target_x
            self._smooth_y = target_y
            pyautogui.moveTo(int(round(target_x)), int(round(target_y)), _pause=False)
            return

        dx = target_x - self._smooth_x
        dy = target_y - self._smooth_y
        if math.hypot(dx, dy) < config.CURSOR_DEADZONE_PX:
            return

        alpha = config.SMOOTHING_ALPHA
        self._smooth_x += alpha * dx
        self._smooth_y += alpha * dy

        pyautogui.moveTo(
            int(round(self._smooth_x)),
            int(round(self._smooth_y)),
            _pause=False,
        )
