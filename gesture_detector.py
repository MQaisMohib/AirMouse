"""
Gesture Detector Module
-----------------------
Classifies single-hand and two-hand landmarks into mouse/keyboard actions:
- Ratio median + One Euro smoothing, 120 ms dropout grace, pinch anchoring,
  and drag dead zone
- Primary hand: cursor, left/right/middle click, double-click, pinch-drag, fist-drag
- Secondary hand (priority: pause > volume > drag-lock > scroll > window switch):
  open-palm pause, volume pinch, fist drag-lock, continuous eased scroll, Alt+Tab swipe
- Two-hand zoom: both hands pinching thumb+index and spreading/pinching apart
"""

from collections import deque
from dataclasses import dataclass
import math
import statistics
from typing import Deque, List, Optional, Tuple

import config
from mouse_controller import OneEuroFilter

Landmark = Tuple[float, float, float]


class RatioSmoother:
    """3-frame median filter + One Euro filter for pinch and fist ratios."""

    def __init__(self) -> None:
        self._window: Deque[float] = deque(maxlen=max(1, config.RATIO_MEDIAN_WINDOW))
        self._euro = OneEuroFilter(
            min_cutoff=config.RATIO_ONE_EURO_MIN_CUTOFF,
            beta=config.RATIO_ONE_EURO_BETA,
            d_cutoff=config.RATIO_ONE_EURO_D_CUTOFF,
        )

    def reset(self) -> None:
        self._window.clear()
        self._euro.reset()

    def update(self, raw_value: float, now: float) -> float:
        self._window.append(raw_value)
        med = statistics.median(self._window)
        return self._euro.filter(med, now)


@dataclass
class GestureResult:
    """Output of a single frame's gesture evaluation."""

    label: str
    allow_cursor_move: bool = True
    left_click: bool = False
    right_click: bool = False
    middle_click: bool = False
    start_drag: bool = False
    end_drag: bool = False
    scroll_amount: int = 0
    zoom_amount: int = 0
    volume_step: int = 0
    switch_window: int = 0  # +1 = Alt+Tab, -1 = Alt+Shift+Tab
    toggle_pause: bool = False
    pause_progress: float = 0.0
    anchor_cursor: bool = False
    left_ratio: Optional[float] = None
    is_left_pinching: bool = False
    left_click_flash: bool = False
    secondary_label: str = ""
    secondary_ratio: Optional[float] = None
    secondary_pinching: bool = False


class GestureDetector:
    """State machine for single-hand and two-hand gestures."""

    def __init__(self) -> None:
        # Primary hand state
        self._left_pinching = False
        self._right_pinching = False
        self._middle_pinching = False
        self._drag_started = False
        self._drag_source: Optional[str] = None  # "pinch", "fist", or "sec_fist"

        self._fist_active = False
        self._fist_drag_started = False
        self._fist_start_time = 0.0

        self._left_pinch_start_time = 0.0
        self._right_pinch_start_time = 0.0
        self._middle_pinch_start_time = 0.0
        self._last_left_click_time = 0.0
        self._last_left_click_any_time = 0.0
        self._last_right_click_time = 0.0
        self._last_middle_click_time = 0.0
        self._pinch_start_pos: Optional[Tuple[float, float]] = None
        self._pinch_hold_anchor_pos: Optional[Tuple[float, float]] = None

        # Primary ratio smoothers & short raw pinch history
        self._p_left_smoother = RatioSmoother()
        self._p_right_smoother = RatioSmoother()
        self._p_middle_smoother = RatioSmoother()
        self._p_curl_smoother = RatioSmoother()
        self._left_raw_history: Deque[float] = deque(maxlen=max(1, config.PINCH_HISTORY_FRAMES))
        self._primary_dropout_frames = 0

        # Dropout grace state
        self._primary_last_seen: Optional[float] = None
        self._secondary_last_seen: Optional[float] = None

        # Continuous joystick-style scroll state & click lockout
        self._scroll_neutral_y: Optional[float] = None
        self._prev_scroll_time: Optional[float] = None
        self._scroll_velocity = 0.0
        self._scroll_accum = 0.0
        self._scroll_lockout_until = 0.0

        # Open-palm pause/resume state
        self._palm_start_time: Optional[float] = None
        self._palm_latched = False  # Must lower palm before toggling again

        # Secondary hand state (volume, drag-lock, window switch)
        self._s_left_smoother = RatioSmoother()
        self._s_curl_smoother = RatioSmoother()
        self._sec_pinching = False
        self._sec_volume_neutral_y: Optional[float] = None
        self._sec_last_volume_time = 0.0
        self._sec_fist_active = False
        self._sec_fist_drag_started = False
        self._sec_fist_start_time = 0.0
        self._sec_prev_x: Optional[float] = None
        self._sec_prev_x_time: Optional[float] = None
        self._last_window_switch_time = 0.0

        # Two-hand zoom state
        self._zoom_active = False
        self._zoom_prev_dist: Optional[float] = None

        # Brief display timer so click labels remain readable on the HUD
        self._flash_label = ""
        self._flash_until = 0.0
        self._left_click_flash_until = 0.0

    def _reset_scroll_state(self) -> None:
        """Clear continuous scroll anchor, velocity, and accumulator."""
        self._scroll_neutral_y = None
        self._prev_scroll_time = None
        self._scroll_velocity = 0.0
        self._scroll_accum = 0.0

    def _reset_secondary_state(self, keep_palm_state: bool = False) -> None:
        """Clear secondary-hand gesture state."""
        self._sec_pinching = False
        self._sec_volume_neutral_y = None
        self._sec_fist_active = False
        self._sec_fist_drag_started = False
        self._sec_fist_start_time = 0.0
        self._sec_prev_x = None
        self._sec_prev_x_time = None
        self._s_left_smoother.reset()
        self._s_curl_smoother.reset()
        self._zoom_active = False
        self._zoom_prev_dist = None
        if not keep_palm_state:
            self._palm_start_time = None
            self._palm_latched = False

    def reset(self, keep_palm_state: bool = False) -> None:
        """Clear active pinch/drag/scroll state when hand is lost or paused."""
        self._left_pinching = False
        self._right_pinching = False
        self._middle_pinching = False
        self._drag_started = False
        self._drag_source = None
        self._fist_active = False
        self._fist_drag_started = False
        self._fist_start_time = 0.0
        self._left_pinch_start_time = 0.0
        self._right_pinch_start_time = 0.0
        self._middle_pinch_start_time = 0.0
        self._last_left_click_time = 0.0
        self._last_left_click_any_time = 0.0
        self._pinch_start_pos = None
        self._pinch_hold_anchor_pos = None
        self._primary_last_seen = None
        self._secondary_last_seen = None
        self._scroll_lockout_until = 0.0
        self._p_left_smoother.reset()
        self._p_right_smoother.reset()
        self._p_middle_smoother.reset()
        self._p_curl_smoother.reset()
        self._left_raw_history.clear()
        self._primary_dropout_frames = 0
        self._reset_scroll_state()
        self._reset_secondary_state(keep_palm_state=keep_palm_state)
        self._flash_label = ""
        self._flash_until = 0.0
        self._left_click_flash_until = 0.0

    @staticmethod
    def _distance(a: Landmark, b: Landmark) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @staticmethod
    def _distance_3d(a: Landmark, b: Landmark) -> float:
        az = a[2] if len(a) > 2 else 0.0
        bz = b[2] if len(b) > 2 else 0.0
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (az - bz) ** 2)

    @staticmethod
    def _debug_click_log(
        now: float,
        ratio: float,
        state: str,
        blocked_reason: str = "none",
    ) -> None:
        if config.DEBUG_CLICK:
            print(
                f"[DEBUG_CLICK] t={now:.3f} ratio={ratio:.3f} "
                f"thr={config.PINCH_START_RATIO:.2f} state={state} blocked={blocked_reason}"
            )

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

    def _compute_scroll_step(self, curr_y: float, now: float) -> int:
        """Continuous joystick-style scroll with neutral zone, fine zone, and easing."""
        if self._scroll_neutral_y is None or self._prev_scroll_time is None:
            self._scroll_neutral_y = curr_y
            self._prev_scroll_time = now
            self._scroll_velocity = 0.0
            self._scroll_accum = 0.0
            return 0

        dt = max(0.0, min(now - self._prev_scroll_time, 0.1))
        self._prev_scroll_time = now
        offset = self._scroll_neutral_y - curr_y  # Above neutral (> 0) = scroll up
        abs_off = abs(offset)

        if abs_off <= config.SCROLL_NEUTRAL_ZONE:
            target_speed = 0.0
        else:
            direction = 1.0 if offset > 0.0 else -1.0
            if abs_off <= config.SCROLL_FINE_ZONE:
                fine_span = max(config.SCROLL_FINE_ZONE - config.SCROLL_NEUTRAL_ZONE, 1e-4)
                fine_t = (abs_off - config.SCROLL_NEUTRAL_ZONE) / fine_span
                intensity = fine_t * config.SCROLL_FINE_GAIN
            else:
                main_span = max(config.SCROLL_FULL_SPEED_OFFSET - config.SCROLL_FINE_ZONE, 1e-4)
                main_t = min((abs_off - config.SCROLL_FINE_ZONE) / main_span, 1.0)
                intensity = config.SCROLL_FINE_GAIN + (1.0 - config.SCROLL_FINE_GAIN) * main_t
            target_speed = direction * intensity * config.SCROLL_SPEED

        ease_alpha = 1.0 - math.exp(-config.SCROLL_EASE_RATE * dt) if dt > 0 else 1.0
        self._scroll_velocity += ease_alpha * (target_speed - self._scroll_velocity)

        if abs_off <= config.SCROLL_NEUTRAL_ZONE and abs(self._scroll_velocity) < 5.0:
            self._scroll_velocity = 0.0
            self._scroll_accum = 0.0
            return 0

        self._scroll_accum += self._scroll_velocity * dt
        scroll_amount = int(self._scroll_accum)
        self._scroll_accum -= scroll_amount
        return scroll_amount

    def _evaluate_open_palm(
        self,
        landmarks: List[Landmark],
        left_ratio: float,
        right_ratio: float,
        now: float,
        is_paused: bool,
    ) -> Optional[GestureResult]:
        """Evaluate 1-second open-palm hold to toggle pause/resume."""
        index_up = self._is_finger_up(landmarks, 8, 6)
        middle_up = self._is_finger_up(landmarks, 12, 10)
        ring_up = self._is_finger_up(landmarks, 16, 14)
        pinky_up = self._is_finger_up(landmarks, 20, 18)
        not_pinching = (
            left_ratio > config.PINCH_RELEASE_RATIO
            and right_ratio > config.RIGHT_PINCH_RELEASE_RATIO
        )

        is_open_palm = (
            config.ENABLE_PALM_PAUSE
            and not self._fist_active
            and not self._sec_fist_active
            and index_up
            and middle_up
            and ring_up
            and pinky_up
            and not_pinching
        )
        if not is_open_palm:
            self._palm_start_time = None
            self._palm_latched = False
            return None

        self._reset_scroll_state()
        self._left_pinching = False
        self._right_pinching = False
        self._middle_pinching = False
        self._last_left_click_time = 0.0

        if self._palm_latched:
            return GestureResult(
                label="Lower Palm" if not is_paused else "Paused (Lower Palm)",
                allow_cursor_move=False,
                pause_progress=0.0,
            )

        if self._palm_start_time is None:
            self._palm_start_time = now

        elapsed = now - self._palm_start_time
        progress = min(elapsed / max(config.PAUSE_HOLD_TIME, 1e-3), 1.0)
        if elapsed >= config.PAUSE_HOLD_TIME:
            self._palm_latched = True
            self._palm_start_time = None
            self.reset(keep_palm_state=True)
            return GestureResult(
                label="Paused" if not is_paused else "Resumed",
                allow_cursor_move=False,
                toggle_pause=True,
                pause_progress=0.0,
            )

        return GestureResult(
            label="Hold Palm...",
            allow_cursor_move=False,
            pause_progress=progress,
        )

    def _update_secondary_hand(
        self,
        landmarks: List[Landmark],
        now: float,
        is_paused: bool,
        primary_pinching: bool,
        primary_wrist: Optional[Landmark],
    ) -> Tuple[str, Optional[float], bool, GestureResult]:
        """
        Evaluate secondary hand gestures in strict priority order:
        1. Pause (open palm 1s)
        2. Volume (thumb+index pinch + up/down)
        3. Drag-lock (secondary fist hold)
        4. Scroll (index+middle up, ring+pinky down)
        5. Window switch (fast horizontal swipe)
        """
        sec_out = GestureResult(label="")
        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_mcp = landmarks[9]
        middle_tip = landmarks[12]

        hand_scale = self._distance(wrist, middle_mcp)
        if hand_scale < 1e-4:
            return "Hand Too Small", None, False, sec_out

        raw_left = self._distance(thumb_tip, index_tip) / hand_scale
        raw_right = self._distance(thumb_tip, middle_tip) / hand_scale
        raw_curl = max(
            self._distance(landmarks[tip], landmarks[mcp]) / hand_scale
            for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17))
        )

        sec_left_ratio = self._s_left_smoother.update(raw_left, now)
        sec_curl_ratio = self._s_curl_smoother.update(raw_curl, now)

        # Track secondary pinch state (used for volume & two-hand zoom)
        if not self._sec_pinching:
            if sec_left_ratio < config.PINCH_START_RATIO:
                self._sec_pinching = True
                self._sec_volume_neutral_y = index_tip[1]
        else:
            if sec_left_ratio > config.PINCH_RELEASE_RATIO:
                self._sec_pinching = False
                self._sec_volume_neutral_y = None

        # Priority 5 (pre-check for fast horizontal swipe before palm hold commits)
        index_up = self._is_finger_up(landmarks, 8, 6)
        middle_up = self._is_finger_up(landmarks, 12, 10)
        ring_up = self._is_finger_up(landmarks, 16, 14)
        pinky_up = self._is_finger_up(landmarks, 20, 18)
        is_open_hand = index_up and middle_up and ring_up and pinky_up and not self._sec_pinching
        palm_holding_steady = (
            self._palm_start_time is not None
            and (now - self._palm_start_time) >= 0.25
        )
        if (
            config.ENABLE_WINDOW_SWITCH
            and is_open_hand
            and not is_paused
            and not palm_holding_steady
            and not self._palm_latched
            and not self._sec_fist_active
        ):
            curr_x = middle_mcp[0]
            if self._sec_prev_x is not None and self._sec_prev_x_time is not None:
                dt = now - self._sec_prev_x_time
                if 1e-4 < dt < 0.25:
                    vx = (curr_x - self._sec_prev_x) / dt
                    if (
                        abs(vx) >= config.WINDOW_SWITCH_SWIPE_SPEED
                        and (now - self._last_window_switch_time) >= config.WINDOW_SWITCH_COOLDOWN
                    ):
                        sec_out.switch_window = 1 if vx > 0 else -1
                        self._last_window_switch_time = now
                        self._palm_start_time = None
                        self._sec_prev_x = curr_x
                        self._sec_prev_x_time = now
                        return "Window Switch", sec_left_ratio, self._sec_pinching, sec_out
            self._sec_prev_x = curr_x
            self._sec_prev_x_time = now
        else:
            self._sec_prev_x = None
            self._sec_prev_x_time = None

        # Priority 1: Open-palm pause/resume
        palm_res = self._evaluate_open_palm(landmarks, sec_left_ratio, raw_right, now, is_paused)
        if palm_res is not None:
            sec_out.toggle_pause = palm_res.toggle_pause
            sec_out.pause_progress = palm_res.pause_progress
            return palm_res.label, sec_left_ratio, self._sec_pinching, sec_out

        if is_paused:
            return "Paused", sec_left_ratio, self._sec_pinching, sec_out

        # Two-hand Zoom (both hands pinching thumb+index)
        if config.ENABLE_ZOOM and primary_pinching and self._sec_pinching and primary_wrist is not None:
            dist = self._distance(primary_wrist, wrist)
            if not self._zoom_active:
                self._zoom_active = True
                self._zoom_prev_dist = dist
            else:
                delta = dist - (self._zoom_prev_dist or dist)
                if abs(delta) >= config.ZOOM_DEADZONE:
                    sec_out.zoom_amount = int(round(delta * config.ZOOM_SENSITIVITY))
                    self._zoom_prev_dist = dist
            self._reset_scroll_state()
            self._sec_prev_x = None
            return "Zoom", sec_left_ratio, self._sec_pinching, sec_out
        else:
            self._zoom_active = False
            self._zoom_prev_dist = None

        # Priority 2: Volume (secondary thumb+index pinch, move up/down)
        if config.ENABLE_VOLUME and self._sec_pinching:
            self._reset_scroll_state()
            self._sec_prev_x = None
            if self._sec_volume_neutral_y is None:
                self._sec_volume_neutral_y = index_tip[1]
            offset = self._sec_volume_neutral_y - index_tip[1]
            if abs(offset) > config.VOLUME_NEUTRAL_ZONE:
                if (now - self._sec_last_volume_time) >= config.VOLUME_STEP_INTERVAL:
                    sec_out.volume_step = 1 if offset > 0 else -1
                    self._sec_last_volume_time = now
            return "Volume", sec_left_ratio, self._sec_pinching, sec_out

        # Priority 3: Drag-lock (secondary fist)
        if not self._sec_fist_active:
            if (
                config.ENABLE_DRAG_LOCK
                and self._drag_source not in ("pinch", "fist")
                and sec_curl_ratio < config.FIST_CURL_RATIO
            ):
                self._sec_fist_active = True
                self._sec_fist_start_time = now
                self._sec_fist_drag_started = False
                self._reset_scroll_state()
                self._sec_prev_x = None
        else:
            if sec_curl_ratio > config.FIST_RELEASE_RATIO or not config.ENABLE_DRAG_LOCK:
                self._sec_fist_active = False
                if self._sec_fist_drag_started:
                    self._sec_fist_drag_started = False
                    self._drag_source = None
                    sec_out.end_drag = True
                    return "Drop", sec_left_ratio, self._sec_pinching, sec_out

        if self._sec_fist_active:
            self._reset_scroll_state()
            self._sec_prev_x = None
            if not self._sec_fist_drag_started and (now - self._sec_fist_start_time) >= config.FIST_HOLD_TIME:
                self._sec_fist_drag_started = True
                self._drag_source = "sec_fist"
                sec_out.start_drag = True
            label = "Drag Lock" if self._sec_fist_drag_started else "Fist Hold"
            return label, sec_left_ratio, self._sec_pinching, sec_out

        # Priority 4: Scroll (index + middle up, ring + pinky down, not pinching)
        index_up = self._is_finger_up(landmarks, 8, 6)
        middle_up = self._is_finger_up(landmarks, 12, 10)
        ring_up = self._is_finger_up(landmarks, 16, 14)
        pinky_up = self._is_finger_up(landmarks, 20, 18)
        ring_down = self._is_finger_down(landmarks, 16, 14)
        pinky_down = self._is_finger_down(landmarks, 20, 18)

        is_scroll_pose = (
            config.ENABLE_SCROLL
            and index_up
            and middle_up
            and ring_down
            and pinky_down
            and not self._sec_pinching
        )
        if is_scroll_pose:
            self._scroll_lockout_until = now + config.SCROLL_CLICK_LOCKOUT
            self._sec_prev_x = None
            curr_y = (index_tip[1] + middle_tip[1]) * 0.5
            sec_out.scroll_amount = self._compute_scroll_step(curr_y, now)
            return "Scrolling", sec_left_ratio, self._sec_pinching, sec_out
        else:
            self._reset_scroll_state()

        # Priority 5: Window switch (fast horizontal swipe of open secondary hand)
        is_open_hand = index_up and middle_up and ring_up and pinky_up and not self._sec_pinching
        if config.ENABLE_WINDOW_SWITCH and is_open_hand:
            curr_x = middle_mcp[0]
            if self._sec_prev_x is not None and self._sec_prev_x_time is not None:
                dt = now - self._sec_prev_x_time
                if 1e-4 < dt < 0.25:
                    vx = (curr_x - self._sec_prev_x) / dt
                    if (
                        abs(vx) >= config.WINDOW_SWITCH_SWIPE_SPEED
                        and (now - self._last_window_switch_time) >= config.WINDOW_SWITCH_COOLDOWN
                    ):
                        sec_out.switch_window = 1 if vx > 0 else -1
                        self._last_window_switch_time = now
                        self._sec_prev_x = curr_x
                        self._sec_prev_x_time = now
                        return "Window Switch", sec_left_ratio, self._sec_pinching, sec_out
            self._sec_prev_x = curr_x
            self._sec_prev_x_time = now
        else:
            self._sec_prev_x = None
            self._sec_prev_x_time = None

        return "Secondary Ready", sec_left_ratio, self._sec_pinching, sec_out

    def update(
        self,
        landmarks: Optional[List[Landmark]],
        now: float,
        is_paused: bool = False,
        cursor_target: Optional[Tuple[float, float]] = None,
    ) -> GestureResult:
        """Single-hand convenience wrapper around `update_hands`."""
        return self.update_hands(
            primary_landmarks=landmarks,
            secondary_landmarks=None,
            now=now,
            is_paused=is_paused,
            cursor_target=cursor_target,
        )

    def update_hands(
        self,
        primary_landmarks: Optional[List[Landmark]],
        secondary_landmarks: Optional[List[Landmark]],
        now: float,
        is_paused: bool = False,
        cursor_target: Optional[Tuple[float, float]] = None,
    ) -> GestureResult:
        """Evaluate primary and optional secondary landmarks at timestamp `now`."""
        grace_sec = config.HAND_DROPOUT_GRACE_MS / 1000.0

        # Handle secondary hand loss with dropout grace
        if secondary_landmarks is None or len(secondary_landmarks) < 21:
            if (
                self._secondary_last_seen is not None
                and (now - self._secondary_last_seen) <= grace_sec
            ):
                pass
            else:
                had_sec_drag = self._sec_fist_drag_started
                self._secondary_last_seen = None
                self._reset_secondary_state(keep_palm_state=False)
                if had_sec_drag:
                    self._drag_source = None
                    return GestureResult(
                        label="Drop",
                        allow_cursor_move=primary_landmarks is not None,
                        end_drag=True,
                    )
        else:
            self._secondary_last_seen = now

        # Handle primary hand loss with 120 ms / PINCH_DROPOUT_FRAMES dropout grace
        if not primary_landmarks or len(primary_landmarks) < 21:
            self._primary_dropout_frames += 1
            within_time_grace = (
                self._primary_last_seen is not None
                and (now - self._primary_last_seen) <= grace_sec
            )
            if within_time_grace:
                self._debug_click_log(now, 0.0, "dropout_grace", "wrong_hand")
                return GestureResult(
                    label="Dropout Grace",
                    allow_cursor_move=False,
                    is_left_pinching=self._left_pinching,
                    left_click_flash=now < self._left_click_flash_until,
                )
            had_drag = self._drag_started or self._fist_drag_started or self._sec_fist_drag_started
            self.reset()
            return GestureResult(
                label="No Hand",
                allow_cursor_move=False,
                end_drag=had_drag,
            )

        self._primary_last_seen = now
        self._primary_dropout_frames = 0

        wrist = primary_landmarks[0]
        thumb_tip = primary_landmarks[4]
        index_tip = primary_landmarks[8]
        middle_mcp = primary_landmarks[9]
        middle_tip = primary_landmarks[12]
        ring_tip = primary_landmarks[16]

        hand_scale = self._distance_3d(wrist, middle_mcp)
        if hand_scale < 1e-4:
            self._reset_scroll_state()
            return GestureResult(label="Hand Too Small", allow_cursor_move=False)

        raw_left = self._distance_3d(thumb_tip, index_tip) / hand_scale
        raw_right = self._distance(thumb_tip, middle_tip) / hand_scale
        raw_middle = self._distance(thumb_tip, ring_tip) / hand_scale
        raw_curl = max(
            self._distance(primary_landmarks[tip], primary_landmarks[mcp]) / hand_scale
            for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17))
        )

        self._left_raw_history.append(raw_left)
        left_ratio = self._p_left_smoother.update(raw_left, now)
        right_ratio = self._p_right_smoother.update(raw_right, now)
        middle_ratio = self._p_middle_smoother.update(raw_middle, now)
        curl_ratio = self._p_curl_smoother.update(raw_curl, now)

        index_up = self._is_finger_up(primary_landmarks, 8, 6)
        middle_up = self._is_finger_up(primary_landmarks, 12, 10)
        ring_down = self._is_finger_down(primary_landmarks, 16, 14)
        pinky_down = self._is_finger_down(primary_landmarks, 20, 18)

        not_pinching = (
            left_ratio > config.PINCH_RELEASE_RATIO
            and right_ratio > config.RIGHT_PINCH_RELEASE_RATIO
            and not self._left_pinching
            and not self._right_pinching
            and not self._middle_pinching
        )

        # Evaluate secondary hand if present
        sec_label = ""
        sec_ratio: Optional[float] = None
        sec_pinching = False
        sec_res = GestureResult(label="")
        if secondary_landmarks is not None and len(secondary_landmarks) >= 21:
            primary_is_pinching_now = left_ratio < config.PINCH_START_RATIO or self._left_pinching
            sec_label, sec_ratio, sec_pinching, sec_res = self._update_secondary_hand(
                secondary_landmarks,
                now=now,
                is_paused=is_paused,
                primary_pinching=primary_is_pinching_now,
                primary_wrist=wrist,
            )

        def _with_pinch_info(res: GestureResult) -> GestureResult:
            res.left_ratio = left_ratio
            res.is_left_pinching = self._left_pinching
            res.left_click_flash = now < self._left_click_flash_until
            res.secondary_label = sec_label
            res.secondary_ratio = sec_ratio
            res.secondary_pinching = sec_pinching
            if sec_res.toggle_pause:
                res.toggle_pause = True
                res.pause_progress = 0.0
                res.label = "Paused" if not is_paused else "Resumed"
                res.allow_cursor_move = False
            elif sec_res.pause_progress > 0.0:
                res.pause_progress = sec_res.pause_progress
            if sec_res.scroll_amount != 0:
                res.scroll_amount = sec_res.scroll_amount
            if sec_res.zoom_amount != 0:
                res.zoom_amount = sec_res.zoom_amount
            if sec_res.volume_step != 0:
                res.volume_step = sec_res.volume_step
            if sec_res.switch_window != 0:
                res.switch_window = sec_res.switch_window
            if sec_res.start_drag:
                res.start_drag = True
            if sec_res.end_drag:
                res.end_drag = True
            return res

        if sec_res.toggle_pause:
            return _with_pinch_info(GestureResult(label="Paused" if not is_paused else "Resumed", allow_cursor_move=False))

        # --- 1. Single-hand Open Palm (only when no secondary hand is controlling pause) ---
        if secondary_landmarks is None:
            palm_res = self._evaluate_open_palm(primary_landmarks, left_ratio, right_ratio, now, is_paused)
            if palm_res is not None:
                return _with_pinch_info(palm_res)

        # While paused, ignore all cursor/click/scroll/drag gestures
        if is_paused:
            self.reset(keep_palm_state=True)
            return _with_pinch_info(GestureResult(label="Paused", allow_cursor_move=False))

        # If two-hand zoom is active, suppress normal clicks & pinch-drag
        if self._zoom_active:
            self._left_pinching = False
            self._right_pinching = False
            self._middle_pinching = False
            self._drag_started = False
            return _with_pinch_info(GestureResult(label="Zoom", allow_cursor_move=False))

        # --- 1b. Primary Fist-to-Drag (All 4 fingers curled; thumb ignored) ---
        if not self._fist_active:
            if (
                config.ENABLE_FIST_DRAG
                and self._drag_source not in ("pinch", "sec_fist")
                and curl_ratio < config.FIST_CURL_RATIO
            ):
                self._fist_active = True
                self._fist_start_time = now
                self._fist_drag_started = False
                self._left_pinching = False
                self._right_pinching = False
                self._middle_pinching = False
                self._last_left_click_time = 0.0
                self._reset_scroll_state()
                return _with_pinch_info(GestureResult(
                    label="Fist Hold",
                    allow_cursor_move=False,
                    anchor_cursor=True,
                ))
        else:
            if curl_ratio > config.FIST_RELEASE_RATIO or not config.ENABLE_FIST_DRAG:
                self._fist_active = False
                self._left_pinching = False
                self._right_pinching = False
                self._middle_pinching = False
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

        # --- 2. Single-hand Continuous Scroll Mode (when no secondary hand) ---
        if secondary_landmarks is None:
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
                self._middle_pinching = False
                self._last_left_click_time = 0.0
                curr_y = (index_tip[1] + middle_tip[1]) * 0.5
                scroll_amount = self._compute_scroll_step(curr_y, now)
                return _with_pinch_info(GestureResult(
                    label="Scrolling",
                    allow_cursor_move=False,
                    scroll_amount=scroll_amount,
                ))
            else:
                self._reset_scroll_state()

        in_scroll_lockout = now < self._scroll_lockout_until
        result = GestureResult(label="Cursor Move", allow_cursor_move=True)

        # --- 3. Left Pinch (Thumb + Index): Click on Confirmed Pinch, Double-Click (Option A), Optional Drag ---
        left_pinch_enabled = config.ENABLE_LEFT_CLICK or config.ENABLE_PINCH_DRAG
        med_left = statistics.median(self._left_raw_history) if self._left_raw_history else raw_left
        pinch_confirmed = med_left < config.PINCH_START_RATIO
        if left_pinch_enabled:
            if not self._left_pinching:
                blocked_reason = "none"
                if in_scroll_lockout:
                    blocked_reason = "scroll_lockout"
                elif self._drag_source in ("fist", "sec_fist"):
                    blocked_reason = "drag_state"
                elif (now - self._last_left_click_any_time) < config.LEFT_CLICK_COOLDOWN:
                    blocked_reason = "cooldown"
                elif not config.ENABLE_LEFT_CLICK and not config.ENABLE_PINCH_DRAG:
                    blocked_reason = "toggle_off"

                if pinch_confirmed or raw_left < config.PINCH_RELEASE_RATIO:
                    self._debug_click_log(now, med_left, "idle", blocked_reason)

                if pinch_confirmed and blocked_reason != "none":
                    self._left_raw_history.clear()
                elif pinch_confirmed and blocked_reason == "none":
                    self._left_pinching = True
                    self._left_pinch_start_time = now
                    self._drag_started = False
                    self._right_pinching = False
                    self._middle_pinching = False
                    self._pinch_start_pos = cursor_target
                    self._pinch_hold_anchor_pos = None
                    result.anchor_cursor = True
                    result.allow_cursor_move = False

                    if config.ENABLE_LEFT_CLICK:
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
                        result.label = self._flash_label
                        if config.DEBUG_CLICK:
                            print(
                                f"[DEBUG_CLICK] CLICK t={now:.3f} ratio={med_left:.3f} "
                                f"start_pos={self._pinch_start_pos} click_pos={cursor_target}"
                            )
                    else:
                        self._debug_click_log(now, med_left, "pinch_start", "toggle_off")
            else:
                self._debug_click_log(
                    now,
                    med_left,
                    "dragging" if self._drag_started else "pinching",
                    "freeze" if (now - self._left_pinch_start_time) < config.PINCH_FREEZE_TIME else "none",
                )
                if med_left > config.PINCH_RELEASE_RATIO:
                    self._left_pinching = False
                    self._pinch_start_pos = None
                    self._pinch_hold_anchor_pos = None
                    self._left_raw_history.clear()
                    if self._drag_started:
                        result.end_drag = True
                        self._drag_started = False
                        self._drag_source = None
                        self._last_left_click_time = 0.0
                        self._set_flash("Drop", now)

            if self._left_pinching:
                pinch_elapsed = now - self._left_pinch_start_time
                held_long_enough = pinch_elapsed >= config.PINCH_DRAG_HOLD_TIME
                moved_after_hold = False
                if held_long_enough and config.ENABLE_PINCH_DRAG:
                    if self._pinch_hold_anchor_pos is None:
                        self._pinch_hold_anchor_pos = cursor_target
                    if self._pinch_hold_anchor_pos is not None and cursor_target is not None:
                        moved_after_hold = (
                            math.hypot(
                                cursor_target[0] - self._pinch_hold_anchor_pos[0],
                                cursor_target[1] - self._pinch_hold_anchor_pos[1],
                            )
                            > config.DRAG_DEADZONE_PX
                        )

                if (
                    config.ENABLE_PINCH_DRAG
                    and not in_scroll_lockout
                    and not self._drag_started
                    and held_long_enough
                    and moved_after_hold
                ):
                    self._drag_started = True
                    self._drag_source = "pinch"
                    result.start_drag = True
                    if config.DEBUG_CLICK:
                        print(
                            f"[DEBUG_CLICK] DRAG_START t={now:.3f} elapsed={pinch_elapsed:.3f} "
                            f"start_pos={self._pinch_start_pos} curr_pos={cursor_target}"
                        )

                if self._drag_started:
                    result.label = "Dragging"
                    result.allow_cursor_move = True
                else:
                    result.label = self._flash_label if now < self._flash_until else "Pinch Hold"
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
            if pinch_confirmed:
                self._debug_click_log(now, med_left, "disabled", "toggle_off")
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

        # --- 5. Middle Pinch (Thumb + Ring): Middle Click ---
        if config.ENABLE_MIDDLE_CLICK and not in_scroll_lockout:
            if not self._middle_pinching:
                if (
                    middle_ratio < config.MIDDLE_PINCH_START_RATIO
                    and (now - self._last_middle_click_time) >= config.MIDDLE_CLICK_COOLDOWN
                ):
                    self._middle_pinching = True
                    self._middle_pinch_start_time = now
                    result.middle_click = True
                    self._last_middle_click_time = now
                    self._set_flash("Middle Click", now)
            else:
                if middle_ratio > config.MIDDLE_PINCH_RELEASE_RATIO:
                    self._middle_pinching = False

            if self._middle_pinching:
                if (now - self._middle_pinch_start_time) < config.PINCH_FREEZE_TIME:
                    result.allow_cursor_move = False
                result.label = self._flash_label if now < self._flash_until else "Middle Pinch"
                return _with_pinch_info(result)
        else:
            self._middle_pinching = False

        if now < self._flash_until and self._flash_label:
            result.label = self._flash_label

        return _with_pinch_info(result)
