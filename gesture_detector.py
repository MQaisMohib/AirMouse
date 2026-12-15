"""
Gesture Detector Module
-----------------------
Classifies hand landmarks into mouse actions using hand-size normalized
pinch ratios, hysteresis thresholds, cursor-freeze on pinch start,
Option A double-click logic, 2-finger scroll, and 1s open-palm pause/resume.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import config

Landmark = Tuple[float, float, float]


@dataclass
class GestureResult:
    """Output of a single frame's gesture evaluation."""

    label: str
    allow_cursor_move: bool = True
    left_click: bool = False
    right_click: bool = False
    start_drag: bool = False
    end_drag: bool = False
    scroll_amount: int = 0
    toggle_pause: bool = False
    pause_progress: float = 0.0
    left_ratio: Optional[float] = None
    is_left_pinching: bool = False
    left_click_flash: bool = False


class GestureDetector:
    """State machine for clicks, drag, scroll, and open-palm pause/resume."""

    def __init__(self) -> None:
        self._left_pinching = False
        self._right_pinching = False
        self._drag_started = False
        self._drag_source: Optional[str] = None

        self._fist_active = False
        self._fist_drag_started = False
        self._fist_start_time = 0.0

        self._left_pinch_start_time = 0.0
        self._right_pinch_start_time = 0.0
        self._last_left_click_time = 0.0
        self._last_left_click_any_time = 0.0
        self._last_right_click_time = 0.0

        # Continuous joystick-style scroll state & click lockout
        self._scroll_neutral_y: Optional[float] = None
        self._prev_scroll_time: Optional[float] = None
        self._scroll_accum = 0.0
        self._scroll_lockout_until = 0.0

        # Open-palm pause/resume state
        self._palm_start_time: Optional[float] = None
        self._palm_latched = False  # Must lower palm before toggling again

        # Brief display timer so click labels remain readable on the HUD
        self._flash_label = ""
        self._flash_until = 0.0
        self._left_click_flash_until = 0.0

    def _reset_scroll_state(self) -> None:
        """Clear continuous scroll anchor and accumulator."""
        self._scroll_neutral_y = None
        self._prev_scroll_time = None
        self._scroll_accum = 0.0

    def reset(self, keep_palm_state: bool = False) -> None:
        """Clear active pinch/drag/scroll state when hand is lost or paused."""
        self._left_pinching = False
        self._right_pinching = False
        self._drag_started = False
        self._drag_source = None
        self._fist_active = False
        self._fist_drag_started = False
        self._fist_start_time = 0.0
        self._left_pinch_start_time = 0.0
        self._right_pinch_start_time = 0.0
        self._last_left_click_time = 0.0
        self._last_left_click_any_time = 0.0
        self._scroll_lockout_until = 0.0
        self._reset_scroll_state()
        self._flash_label = ""
        self._flash_until = 0.0
        self._left_click_flash_until = 0.0
        if not keep_palm_state:
            self._palm_start_time = None
            self._palm_latched = False

    @staticmethod
    def _distance(a: Landmark, b: Landmark) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @staticmethod
    def _is_finger_up(landmarks: List[Landmark], tip_idx: int, pip_idx: int) -> bool:
        """Return True if fingertip is clearly above its PIP joint (smaller y)."""
        return landmarks[tip_idx][1] < (landmarks[pip_idx][1] - 0.015)

    @staticmethod
    def _is_finger_down(landmarks: List[Landmark], tip_idx: int, pip_idx: int) -> bool:
        """Return True if fingertip is curled below its PIP joint (larger y)."""
        return landmarks[tip_idx][1] > (landmarks[pip_idx][1] + 0.005)

    def _set_flash(self, label: str, now: float, duration: float = 0.35) -> None:
        self._flash_label = label
        self._flash_until = now + duration

    def update(
        self,
        landmarks: Optional[List[Landmark]],
        now: float,
        is_paused: bool = False,
    ) -> GestureResult:
        """Evaluate landmarks at timestamp `now` (seconds) and return mouse actions."""
        if not landmarks or len(landmarks) < 21:
            self.reset()
            return GestureResult(label="No Hand", allow_cursor_move=False)

        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_mcp = landmarks[9]
        middle_tip = landmarks[12]

        hand_scale = self._distance(wrist, middle_mcp)
        if hand_scale < 1e-4:
            self._reset_scroll_state()
            return GestureResult(label="Hand Too Small", allow_cursor_move=False)

        left_ratio = self._distance(thumb_tip, index_tip) / hand_scale
        right_ratio = self._distance(thumb_tip, middle_tip) / hand_scale

        def _with_pinch_info(res: GestureResult) -> GestureResult:
            res.left_ratio = left_ratio
            res.is_left_pinching = self._left_pinching
            res.left_click_flash = now < self._left_click_flash_until
            return res

        index_up = self._is_finger_up(landmarks, 8, 6)
        middle_up = self._is_finger_up(landmarks, 12, 10)
        ring_up = self._is_finger_up(landmarks, 16, 14)
        pinky_up = self._is_finger_up(landmarks, 20, 18)

        ring_down = self._is_finger_down(landmarks, 16, 14)
        pinky_down = self._is_finger_down(landmarks, 20, 18)

        not_pinching = (
            left_ratio > config.PINCH_RELEASE_RATIO
            and right_ratio > config.RIGHT_PINCH_RELEASE_RATIO
            and not self._left_pinching
            and not self._right_pinching
        )

        # --- 1. Open Palm (Hold 1s to Pause / Resume) ---
        is_open_palm = (
            config.ENABLE_PALM_PAUSE
            and not self._fist_active
            and index_up
            and middle_up
            and ring_up
            and pinky_up
            and not_pinching
        )
        if is_open_palm:
            self._reset_scroll_state()
            self._left_pinching = False
            self._right_pinching = False
            self._last_left_click_time = 0.0
            if self._palm_latched:
                return _with_pinch_info(GestureResult(
                    label="Lower Palm" if not is_paused else "Paused (Lower Palm)",
                    allow_cursor_move=False,
                    pause_progress=0.0,
                ))

            if self._palm_start_time is None:
                self._palm_start_time = now

            elapsed = now - self._palm_start_time
            progress = min(elapsed / max(config.PAUSE_HOLD_TIME, 1e-3), 1.0)
            if elapsed >= config.PAUSE_HOLD_TIME:
                self._palm_latched = True
                self._palm_start_time = None
                self.reset(keep_palm_state=True)
                return _with_pinch_info(GestureResult(
                    label="Paused" if not is_paused else "Resumed",
                    allow_cursor_move=False,
                    toggle_pause=True,
                    pause_progress=0.0,
                ))

            return _with_pinch_info(GestureResult(
                label="Hold Palm...",
                allow_cursor_move=False,
                pause_progress=progress,
            ))
        else:
            # Palm lowered: reset timer and unlatch so it can toggle next time
            self._palm_start_time = None
            self._palm_latched = False

        # While paused, ignore all cursor/click/scroll/drag gestures
        if is_paused:
            self.reset(keep_palm_state=True)
            return _with_pinch_info(GestureResult(label="Paused", allow_cursor_move=False))

        # --- 1b. Fist-to-Drag (All 4 fingers curled; thumb ignored) ---
        max_curl_ratio = max(
            self._distance(landmarks[tip], landmarks[mcp]) / hand_scale
            for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17))
        )
        if not self._fist_active:
            if (
                config.ENABLE_FIST_DRAG
                and self._drag_source != "pinch"
                and max_curl_ratio < config.FIST_CURL_RATIO
            ):
                self._fist_active = True
                self._fist_start_time = now
                self._fist_drag_started = False
                self._left_pinching = False
                self._right_pinching = False
                self._last_left_click_time = 0.0
                self._reset_scroll_state()
        else:
            if max_curl_ratio > config.FIST_RELEASE_RATIO or not config.ENABLE_FIST_DRAG:
                self._fist_active = False
                self._left_pinching = False
                self._right_pinching = False
                self._last_left_click_time = 0.0
                self._last_left_click_any_time = now
                if self._fist_drag_started:
                    self._fist_drag_started = False
                    self._drag_source = None
                    self._set_flash("Drop", now)
                    return _with_pinch_info(GestureResult(
                        label="Drop",
                        allow_cursor_move=True,
                        end_drag=True,
                    ))

        if self._fist_active:
            fist_elapsed = now - self._fist_start_time
            if not self._fist_drag_started and fist_elapsed >= config.FIST_HOLD_TIME:
                self._fist_drag_started = True
                self._drag_source = "fist"
                return _with_pinch_info(GestureResult(
                    label="Fist Drag",
                    allow_cursor_move=True,
                    start_drag=True,
                ))
            if self._fist_drag_started:
                return _with_pinch_info(GestureResult(
                    label="Fist Drag",
                    allow_cursor_move=True,
                ))
            return _with_pinch_info(GestureResult(
                label="Fist Hold",
                allow_cursor_move=(fist_elapsed >= config.FIST_FREEZE_TIME),
            ))

        # --- 2. Continuous Scroll Mode (Index + Middle Up, Ring + Pinky Down, Not Pinching) ---
        is_scroll_pose = (
            config.ENABLE_SCROLL
            and self._drag_source is None
            and index_up
            and middle_up
            and ring_down
            and pinky_down
            and not_pinching
        )
        if is_scroll_pose:
            self._scroll_lockout_until = now + config.SCROLL_CLICK_LOCKOUT
            self._left_pinching = False
            self._right_pinching = False
            self._last_left_click_time = 0.0
            curr_y = (index_tip[1] + middle_tip[1]) * 0.5
            scroll_amount = 0
            if self._scroll_neutral_y is None or self._prev_scroll_time is None:
                self._scroll_neutral_y = curr_y
                self._prev_scroll_time = now
                self._scroll_accum = 0.0
            else:
                dt = max(0.0, min(now - self._prev_scroll_time, 0.1))
                self._prev_scroll_time = now
                offset = self._scroll_neutral_y - curr_y  # Above neutral (> 0) = scroll up
                if abs(offset) <= config.SCROLL_NEUTRAL_ZONE:
                    self._scroll_accum = 0.0
                else:
                    direction = 1.0 if offset > 0.0 else -1.0
                    span = max(config.SCROLL_FULL_SPEED_OFFSET - config.SCROLL_NEUTRAL_ZONE, 1e-4)
                    intensity = min((abs(offset) - config.SCROLL_NEUTRAL_ZONE) / span, 1.0)
                    speed = intensity * config.SCROLL_SPEED
                    self._scroll_accum += direction * speed * dt
                    scroll_amount = int(self._scroll_accum)
                    self._scroll_accum -= scroll_amount
            return _with_pinch_info(GestureResult(
                label="Scrolling",
                allow_cursor_move=False,
                scroll_amount=scroll_amount,
            ))
        else:
            self._reset_scroll_state()

        in_scroll_lockout = now < self._scroll_lockout_until
        result = GestureResult(label="Cursor Move", allow_cursor_move=True)

        # --- 3. Left Pinch (Thumb + Index): Left Click, Double-Click (Option A), Drag ---
        left_pinch_enabled = config.ENABLE_LEFT_CLICK or config.ENABLE_PINCH_DRAG
        if left_pinch_enabled:
            if not self._left_pinching:
                if (
                    not in_scroll_lockout
                    and self._drag_source != "fist"
                    and left_ratio < config.PINCH_START_RATIO
                    and (now - self._last_left_click_any_time) >= config.LEFT_CLICK_COOLDOWN
                ):
                    self._left_pinching = True
                    self._left_pinch_start_time = now
                    self._drag_started = False
                    self._right_pinching = False
            else:
                if left_ratio > config.PINCH_RELEASE_RATIO:
                    self._left_pinching = False
                    if self._drag_started:
                        result.end_drag = True
                        self._drag_started = False
                        self._drag_source = None
                        self._last_left_click_time = 0.0
                        self._set_flash("Drop", now)
                    elif config.ENABLE_LEFT_CLICK and not in_scroll_lockout:
                        result.left_click = True
                        self._last_left_click_any_time = now
                        self._left_click_flash_until = now + config.LEFT_CLICK_FLASH_TIME
                        if (
                            config.ENABLE_DOUBLE_CLICK
                            and self._last_left_click_time > 0.0
                            and (now - self._last_left_click_time) <= config.DOUBLE_CLICK_WINDOW
                        ):
                            self._last_left_click_time = 0.0
                            self._set_flash("Double Click", now, duration=config.LEFT_CLICK_FLASH_TIME)
                        else:
                            self._last_left_click_time = now if config.ENABLE_DOUBLE_CLICK else 0.0
                            self._set_flash("LEFT CLICK", now, duration=config.LEFT_CLICK_FLASH_TIME)

            if self._left_pinching:
                pinch_elapsed = now - self._left_pinch_start_time
                if (
                    config.ENABLE_PINCH_DRAG
                    and not in_scroll_lockout
                    and not self._drag_started
                    and pinch_elapsed >= config.DRAG_HOLD_TIME
                ):
                    self._drag_started = True
                    self._drag_source = "pinch"
                    result.start_drag = True

                if self._drag_started:
                    result.label = "Dragging"
                    result.allow_cursor_move = True
                else:
                    result.label = "Pinch Hold"
                    if pinch_elapsed < config.PINCH_FREEZE_TIME:
                        result.allow_cursor_move = False
                    elif (
                        config.ENABLE_DOUBLE_CLICK
                        and self._last_left_click_time > 0.0
                        and (now - self._last_left_click_time) <= config.DOUBLE_CLICK_WINDOW
                    ):
                        result.allow_cursor_move = False
                return _with_pinch_info(result)
        else:
            self._left_pinching = False
            self._drag_started = False
            self._last_left_click_time = 0.0

        # Keep cursor still between the 1st click release and the 2nd pinch (Option A)
        if (
            config.ENABLE_LEFT_CLICK
            and config.ENABLE_DOUBLE_CLICK
            and not in_scroll_lockout
            and self._last_left_click_time > 0.0
            and (now - self._last_left_click_time) <= config.DOUBLE_CLICK_WINDOW
        ):
            result.allow_cursor_move = False
            result.label = (
                self._flash_label if now < self._flash_until else "Double-Click Window"
            )
            return _with_pinch_info(result)

        # --- 4. Right Pinch (Thumb + Middle): Right Click ---
        if config.ENABLE_RIGHT_CLICK and not in_scroll_lockout:
            if not self._right_pinching:
                if (
                    right_ratio < config.RIGHT_PINCH_START_RATIO
                    and (now - self._last_right_click_time) >= config.RIGHT_CLICK_COOLDOWN
                ):
                    self._right_pinching = True
                    self._right_pinch_start_time = now
                    result.right_click = True
                    self._last_right_click_time = now
                    self._set_flash("Right Click", now)
            else:
                if right_ratio > config.RIGHT_PINCH_RELEASE_RATIO:
                    self._right_pinching = False

            if self._right_pinching:
                if (now - self._right_pinch_start_time) < config.PINCH_FREEZE_TIME:
                    result.allow_cursor_move = False
                result.label = self._flash_label if now < self._flash_until else "Right Pinch"
                return _with_pinch_info(result)
        else:
            self._right_pinching = False

        if now < self._flash_until and self._flash_label:
            result.label = self._flash_label

        return _with_pinch_info(result)
