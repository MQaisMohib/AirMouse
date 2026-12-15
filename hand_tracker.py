"""
Hand Tracker Module
-------------------
Wraps MediaPipe's Tasks API (HandLandmarker in VIDEO mode) to detect
21 hand landmarks in real time and draw them on the preview frame.
"""

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

import config

# Standard 21-landmark hand skeleton connections (wrist -> fingers)
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm knuckles
)

Landmark = Tuple[float, float, float]


def compute_frame_brightness(frame_bgr) -> float:
    """Return the mean grayscale brightness (0-255) of a BGR frame."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def enhance_low_light(
    frame_bgr,
    clip_limit: float = config.CLAHE_CLIP_LIMIT,
    tile_size: int = config.CLAHE_TILE_SIZE,
):
    """Apply CLAHE to the LAB luminance channel without mutating the input frame."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_size, tile_size),
    )
    l_enhanced = clahe.apply(l_chan)
    lab_enhanced = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def prepare_frame_for_detection(frame_bgr):
    """
    Check frame brightness and optionally apply CLAHE for MediaPipe detection.

    Returns (detection_frame_bgr, brightness, is_low_light). The caller's
    original preview frame is never modified.
    """
    brightness = compute_frame_brightness(frame_bgr)
    is_low_light = brightness < config.LOW_LIGHT_THRESHOLD
    if is_low_light and config.LOW_LIGHT_ENHANCE:
        return enhance_low_light(frame_bgr), brightness, True
    return frame_bgr, brightness, is_low_light


def select_preferred_hand(
    hand_landmarks_list: Sequence[Any],
    handedness_list: Optional[Sequence[Any]] = None,
    preference: str = config.HAND_PREFERENCE,
    mirror_frame: bool = config.MIRROR_FRAME,
) -> Optional[List[Landmark]]:
    """
    Select the preferred hand from MediaPipe detection results.

    MediaPipe HandLandmarker expects an unmirrored image. Because AirMouse
    mirrors the webcam frame horizontally when MIRROR_FRAME is True, the
    user's real Right hand appears as "Left" to MediaPipe (and real Left hand
    appears as "Right"). We invert the target label when mirror_frame is True.
    """
    if not hand_landmarks_list:
        return None

    def _to_tuples(hand) -> List[Landmark]:
        return [
            (lm.x, lm.y, lm.z) if hasattr(lm, "x") else tuple(lm)
            for lm in hand
        ]

    if preference == "Any":
        best_idx = 0
        best_score = -1.0
        if handedness_list:
            for idx, cats in enumerate(handedness_list):
                if idx < len(hand_landmarks_list) and cats:
                    score = getattr(cats[0], "score", 0.0)
                    if score > best_score:
                        best_score = score
                        best_idx = idx
        return _to_tuples(hand_landmarks_list[best_idx])

    target_label = preference
    if mirror_frame:
        if preference == "Right":
            target_label = "Left"
        elif preference == "Left":
            target_label = "Right"

    if not handedness_list:
        return None

    best_idx = -1
    best_score = -1.0
    for idx, cats in enumerate(handedness_list):
        if idx >= len(hand_landmarks_list) or not cats:
            continue
        cat = cats[0]
        label = getattr(cat, "category_name", None)
        score = getattr(cat, "score", 0.0)
        if label == target_label and score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        return None
    return _to_tuples(hand_landmarks_list[best_idx])


class HandTracker:
    """Detects a single hand and its 21 landmarks using MediaPipe HandLandmarker."""

    def __init__(self, model_path: str = config.MODEL_PATH) -> None:
        resolved_path = Path(model_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Hand landmarker model not found at '{resolved_path}'.\n"
                "Please download 'hand_landmarker.task' into the 'models/' folder."
            )

        num_hands = (
            max(config.MAX_NUM_HANDS, 2)
            if config.HAND_PREFERENCE != "Any"
            else config.MAX_NUM_HANDS
        )

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        self.last_brightness: float = 255.0
        self.last_is_low_light: bool = False

    def detect(self, frame_bgr, timestamp_ms: int) -> Optional[List[Landmark]]:
        """
        Run hand landmark detection on a BGR frame.

        Returns a list of 21 (x, y, z) normalized landmarks for the preferred
        hand, or None if no matching hand is detected.
        """
        # MediaPipe VIDEO mode requires strictly increasing timestamps
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        detect_frame, brightness, is_low_light = prepare_frame_for_detection(frame_bgr)
        self.last_brightness = brightness
        self.last_is_low_light = is_low_light

        frame_rgb = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        return select_preferred_hand(
            result.hand_landmarks,
            getattr(result, "handedness", None),
            preference=config.HAND_PREFERENCE,
            mirror_frame=config.MIRROR_FRAME,
        )

    @staticmethod
    def draw_landmarks(frame_bgr, landmarks: Optional[List[Landmark]]) -> None:
        """Draw the 21 hand landmarks and skeleton connections onto the frame."""
        if not landmarks:
            return

        height, width = frame_bgr.shape[:2]
        points = [
            (int(lm[0] * width), int(lm[1] * height))
            for lm in landmarks
        ]

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame_bgr,
                points[start_idx],
                points[end_idx],
                config.CONNECTION_COLOR,
                2,
                cv2.LINE_AA,
            )

        for idx, (px, py) in enumerate(points):
            # Highlight fingertips slightly larger for visual clarity
            radius = 6 if idx in (4, 8, 12, 16, 20) else 4
            cv2.circle(
                frame_bgr,
                (px, py),
                radius,
                config.LANDMARK_COLOR,
                -1,
                cv2.LINE_AA,
            )

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
