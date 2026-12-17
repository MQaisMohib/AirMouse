"""
UI Overlay Module
-----------------
Draws the active tracking box, FPS counter, active/paused status,
and current gesture label onto the OpenCV preview window.
"""

from typing import Optional, Tuple

import cv2

import config


def draw_hud(
    frame_bgr,
    fps: float,
    is_paused: bool,
    gesture_label: str,
    pause_progress: float = 0.0,
    left_ratio: Optional[float] = None,
    is_left_pinching: bool = False,
    left_click_flash: bool = False,
    pinch_points: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    is_low_light: bool = False,
    latency_ms: Optional[float] = None,
    cursor_hz: Optional[float] = None,
    secondary_label: str = "",
    secondary_ratio: Optional[float] = None,
    secondary_pinching: bool = False,
    primary_anchor: Optional[Tuple[float, float]] = None,
    secondary_anchor: Optional[Tuple[float, float]] = None,
) -> None:
    """Draw the tracking region box and status HUD on the camera frame."""
    height, width = frame_bgr.shape[:2]

    # 1. Draw the inner active tracking box
    x1 = int(config.BOX_MARGIN_LEFT * width)
    y1 = int(config.BOX_MARGIN_TOP * height)
    x2 = int((1.0 - config.BOX_MARGIN_RIGHT) * width)
    y2 = int((1.0 - config.BOX_MARGIN_BOTTOM) * height)

    box_color = config.BOX_COLOR_PAUSED if is_paused else config.BOX_COLOR_ACTIVE
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 2)

    # 2. Semi-transparent top status bar
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (width, 48), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame_bgr, 0.35, 0, frame_bgr)

    # Status badge (ACTIVE / PAUSED)
    state_text = "PAUSED" if is_paused else "ACTIVE"
    state_color = (0, 165, 255) if is_paused else (0, 230, 120)
    cv2.putText(
        frame_bgr,
        f"STATE: {state_text}",
        (14, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        state_color,
        2,
        cv2.LINE_AA,
    )

    # Current gesture label
    cv2.putText(
        frame_bgr,
        f"GESTURE: {gesture_label}",
        (220, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    # FPS counter on top-right
    cv2.putText(
        frame_bgr,
        f"FPS: {fps:.1f}",
        (width - 135, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (200, 230, 255),
        2,
        cv2.LINE_AA,
    )

    # 3. Optional open-palm pause progress bar
    if pause_progress > 0.0:
        bar_width = 220
        bar_x = (width - bar_width) // 2
        bar_y = 62
        cv2.rectangle(
            frame_bgr,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + 12),
            (60, 60, 60),
            -1,
        )
        fill_w = int(bar_width * min(max(pause_progress, 0.0), 1.0))
        cv2.rectangle(
            frame_bgr,
            (bar_x, bar_y),
            (bar_x + fill_w, bar_y + 12),
            (0, 200, 255),
            -1,
        )

    # 4. Live thumb-index pinch line, ratio/threshold readout, and LEFT CLICK flash
    if pinch_points is not None:
        (tx, ty), (ix, iy) = pinch_points
        p_thumb = (int(tx * width), int(ty * height))
        p_index = (int(ix * width), int(iy * height))
        line_color = (0, 255, 0) if is_left_pinching else (0, 200, 255)
        thickness = 3 if is_left_pinching else 2
        cv2.line(frame_bgr, p_thumb, p_index, line_color, thickness, cv2.LINE_AA)

    ratio_text = (
        f"PINCH: {left_ratio:.2f} / THR: {config.PINCH_START_RATIO:.2f}"
        if left_ratio is not None
        else f"PINCH: -- / THR: {config.PINCH_START_RATIO:.2f}"
    )
    ratio_color = (0, 255, 0) if is_left_pinching else (230, 230, 230)
    cv2.putText(
        frame_bgr,
        ratio_text,
        (14, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        ratio_text,
        (14, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        ratio_color,
        2,
        cv2.LINE_AA,
    )

    if left_click_flash:
        badge_text = "CLICK"
        cv2.rectangle(frame_bgr, (width - 170, 56), (width - 14, 94), (0, 140, 0), -1)
        cv2.rectangle(frame_bgr, (width - 170, 56), (width - 14, 94), (0, 255, 0), 2)
        cv2.putText(
            frame_bgr,
            badge_text,
            (width - 145, 83),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    elif "Drag" in gesture_label or "Drag" in secondary_label:
        cv2.rectangle(frame_bgr, (width - 170, 56), (width - 14, 94), (0, 110, 200), -1)
        cv2.rectangle(frame_bgr, (width - 170, 56), (width - 14, 94), (0, 200, 255), 2)
        cv2.putText(
            frame_bgr,
            "DRAG",
            (width - 135, 83),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if config.SHOW_LATENCY and latency_ms is not None:
        hz_part = f" | CUR: {cursor_hz:.0f} Hz" if cursor_hz and cursor_hz > 0 else ""
        lat_text = f"LAT: {latency_ms:.0f} ms{hz_part}"
        cv2.putText(
            frame_bgr,
            lat_text,
            (14, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            lat_text,
            (14, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 230, 255),
            2,
            cv2.LINE_AA,
        )

    if secondary_label:
        sec_ratio_part = f" ({secondary_ratio:.2f})" if secondary_ratio is not None else ""
        sec_text = f"SEC: {secondary_label}{sec_ratio_part}"
        sec_color = (0, 255, 0) if secondary_pinching else (255, 200, 120)
        cv2.putText(
            frame_bgr,
            sec_text,
            (width - 300, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            sec_text,
            (width - 300, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            sec_color,
            2,
            cv2.LINE_AA,
        )

    # Per-hand floating role/gesture/ratio labels near each wrist
    if primary_anchor is not None:
        px = max(10, min(width - 220, int(primary_anchor[0] * width) - 40))
        py = max(60, min(height - 30, int(primary_anchor[1] * height) + 22))
        p_ratio_str = f" {left_ratio:.2f}" if left_ratio is not None else ""
        cv2.putText(
            frame_bgr,
            f"PRI: {gesture_label}{p_ratio_str}",
            (px, py),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            config.PRIMARY_LANDMARK_COLOR,
            2,
            cv2.LINE_AA,
        )

    if secondary_anchor is not None and secondary_label:
        sx = max(10, min(width - 220, int(secondary_anchor[0] * width) - 40))
        sy = max(60, min(height - 30, int(secondary_anchor[1] * height) + 22))
        s_ratio_str = f" {secondary_ratio:.2f}" if secondary_ratio is not None else ""
        cv2.putText(
            frame_bgr,
            f"SEC: {secondary_label}{s_ratio_str}",
            (sx, sy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            config.SECONDARY_LANDMARK_COLOR,
            2,
            cv2.LINE_AA,
        )

    if is_low_light:
        cv2.rectangle(frame_bgr, (14, 114), (168, 146), (0, 60, 180), -1)
        cv2.rectangle(frame_bgr, (14, 114), (168, 146), (0, 165, 255), 2)
        cv2.putText(
            frame_bgr,
            "LOW LIGHT",
            (24, 137),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # 5. Subtle bottom shortcut hint
    cv2.putText(
        frame_bgr,
        "Hotkeys: Ctrl+Alt+P (or P) = Pause/Resume  |  Ctrl+Alt+Q (or Q/Esc) = Quit",
        (14, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
