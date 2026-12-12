"""
Hand Tracker Module
-------------------
Wraps MediaPipe's Tasks API (HandLandmarker in VIDEO mode) to detect
21 hand landmarks in real time and draw them on the preview frame.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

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


class HandTracker:
    """Detects a single hand and its 21 landmarks using MediaPipe HandLandmarker."""

    def __init__(self, model_path: str = config.MODEL_PATH) -> None:
        resolved_path = Path(model_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Hand landmarker model not found at '{resolved_path}'.\n"
                "Please download 'hand_landmarker.task' into the 'models/' folder."
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.MAX_NUM_HANDS,
            min_hand_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr, timestamp_ms: int) -> Optional[List[Landmark]]:
        """
        Run hand landmark detection on a BGR frame.

        Returns a list of 21 (x, y, z) normalized landmarks if a hand is found,
        or None if no hand is detected.
        """
        # MediaPipe VIDEO mode requires strictly increasing timestamps
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return None

        first_hand = result.hand_landmarks[0]
        return [(lm.x, lm.y, lm.z) for lm in first_hand]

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
