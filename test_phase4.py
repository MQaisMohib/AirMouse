import unittest
import numpy as np

import config
from gesture_detector import GestureDetector
from ui_overlay import draw_hud


def make_landmarks(
    thumb_xy=(0.30, 0.50),
    index_tip_xy=(0.50, 0.30),
    index_pip_xy=(0.50, 0.40),
    middle_tip_xy=(0.55, 0.60),
    middle_pip_xy=(0.55, 0.45),
    ring_tip_xy=(0.60, 0.60),
    ring_pip_xy=(0.60, 0.45),
    pinky_tip_xy=(0.65, 0.60),
    pinky_pip_xy=(0.65, 0.45),
    wrist_xy=(0.50, 0.80),
    middle_mcp_xy=(0.55, 0.55),
):
    """Build 21 normalized (x, y, z) landmarks for deterministic gesture tests."""
    pts = [(0.5, 0.5, 0.0)] * 21
    pts[0] = (wrist_xy[0], wrist_xy[1], 0.0)
    pts[4] = (thumb_xy[0], thumb_xy[1], 0.0)
    pts[6] = (index_pip_xy[0], index_pip_xy[1], 0.0)
    pts[8] = (index_tip_xy[0], index_tip_xy[1], 0.0)
    pts[9] = (middle_mcp_xy[0], middle_mcp_xy[1], 0.0)
    pts[10] = (middle_pip_xy[0], middle_pip_xy[1], 0.0)
    pts[12] = (middle_tip_xy[0], middle_tip_xy[1], 0.0)
    pts[14] = (ring_pip_xy[0], ring_pip_xy[1], 0.0)
    pts[16] = (ring_tip_xy[0], ring_tip_xy[1], 0.0)
    pts[18] = (pinky_pip_xy[0], pinky_pip_xy[1], 0.0)
    pts[20] = (pinky_tip_xy[0], pinky_tip_xy[1], 0.0)
    return pts


def make_scroll_landmarks(center_y=0.30):
    """Build landmarks in scroll pose (index + middle up, ring + pinky down)."""
    return make_landmarks(
        thumb_xy=(0.30, 0.60),
        index_tip_xy=(0.50, center_y),
        index_pip_xy=(0.50, center_y + 0.12),
        middle_tip_xy=(0.55, center_y),
        middle_pip_xy=(0.55, center_y + 0.12),
        ring_tip_xy=(0.60, center_y + 0.25),
        ring_pip_xy=(0.60, center_y + 0.12),
        pinky_tip_xy=(0.65, center_y + 0.25),
        pinky_pip_xy=(0.65, center_y + 0.12),
    )


class TestLeftClick(unittest.TestCase):
    def test_quick_pinch_fires_once_and_flashes_half_second(self):
        detector = GestureDetector()
        open_hand = make_landmarks(thumb_xy=(0.30, 0.50), index_tip_xy=(0.50, 0.30))
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )

        r0 = detector.update(open_hand, now=1.0)
        self.assertIsNotNone(r0.left_ratio)
        self.assertFalse(r0.is_left_pinching)

        # Quick pinch (2 stable frames to pass 3-frame median) fires on start and flashes 0.5s
        detector.update(pinched, now=1.01)
        r1 = detector.update(pinched, now=1.02)
        self.assertTrue(r1.is_left_pinching)
        self.assertTrue(r1.left_click)
        self.assertTrue(r1.left_click_flash)
        self.assertEqual(r1.label, "LEFT CLICK")

        # Release ends press state without firing a second click
        detector.update(open_hand, now=1.06)
        r2 = detector.update(open_hand, now=1.09)
        self.assertFalse(r2.is_left_pinching)
        self.assertFalse(r2.left_click)

        # Still flashing at 0.49s after click (1.02 + 0.49 = 1.51)
        r3 = detector.update(open_hand, now=1.51)
        self.assertTrue(r3.left_click_flash)
        self.assertEqual(r3.label, "LEFT CLICK")

        # Flash ends after 0.50s (1.02 + 0.51 = 1.53)
        r4 = detector.update(open_hand, now=1.53)
        self.assertFalse(r4.left_click_flash)

    def test_bounce_after_click_does_not_double_fire(self):
        detector = GestureDetector()
        open_hand = make_landmarks()
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )

        r_click = detector.update(pinched, now=1.00)
        self.assertTrue(r_click.left_click)
        detector.update(open_hand, now=1.03)
        detector.update(open_hand, now=1.06)

        # Bounce within LEFT_CLICK_COOLDOWN should be ignored
        r_bounce_pinch = detector.update(pinched, now=1.10)
        self.assertFalse(r_bounce_pinch.is_left_pinching)
        self.assertFalse(r_bounce_pinch.left_click)
        detector.update(open_hand, now=1.14)
        detector.update(open_hand, now=1.18)

        # Intentional second pinch after cooldown within DOUBLE_CLICK_WINDOW works
        detector.update(pinched, now=1.22)
        r_second_pinch = detector.update(pinched, now=1.25)
        self.assertTrue(r_second_pinch.is_left_pinching)
        self.assertTrue(r_second_pinch.left_click)
        detector.update(open_hand, now=1.28)
        detector.update(open_hand, now=1.31)
        r_second_rel = detector.update(open_hand, now=1.34)
        self.assertFalse(r_second_rel.left_click)


class TestContinuousScroll(unittest.TestCase):
    def test_neutral_zone_and_directional_continuous_scroll(self):
        detector = GestureDetector()
        neutral = make_scroll_landmarks(center_y=0.40)

        # First frame establishes neutral
        r0 = detector.update(neutral, now=1.00)
        self.assertEqual(r0.label, "Scrolling")
        self.assertEqual(r0.scroll_amount, 0)

        # Inside neutral zone -> no scroll
        inside = make_scroll_landmarks(center_y=0.40 - config.SCROLL_NEUTRAL_ZONE * 0.5)
        r1 = detector.update(inside, now=1.10)
        self.assertEqual(r1.scroll_amount, 0)

        # Above neutral -> continuous upward scroll (positive)
        above_near = make_scroll_landmarks(center_y=0.40 - config.SCROLL_NEUTRAL_ZONE - 0.04)
        r_up_near = detector.update(above_near, now=1.20)
        self.assertGreater(r_up_near.scroll_amount, 0)

        # Farther above neutral -> faster upward scroll
        above_far = make_scroll_landmarks(center_y=0.40 - config.SCROLL_FULL_SPEED_OFFSET)
        r_up_far = detector.update(above_far, now=1.30)
        self.assertGreater(r_up_far.scroll_amount, r_up_near.scroll_amount)

        # Below neutral -> continuous downward scroll (negative)
        below = make_scroll_landmarks(center_y=0.40 + config.SCROLL_FULL_SPEED_OFFSET)
        r_down = detector.update(below, now=1.40)
        self.assertLess(r_down.scroll_amount, 0)

    def test_full_speed_one_page_per_second(self):
        detector = GestureDetector()
        neutral = make_scroll_landmarks(center_y=0.50)
        full_up = make_scroll_landmarks(center_y=0.50 - config.SCROLL_FULL_SPEED_OFFSET - 0.02)

        detector.update(neutral, now=0.0)
        # Warm up easing ramp, then measure 1.0s at full speed
        t = 0.0
        for _ in range(10):
            t += 0.05
            detector.update(full_up, now=t)
        total = 0
        for _ in range(20):  # 20 * 0.05s = 1.0s
            t += 0.05
            res = detector.update(full_up, now=t)
            total += res.scroll_amount
        self.assertAlmostEqual(total, config.SCROLL_SPEED, delta=10)

    def test_scroll_stops_on_drop_loss_or_pause(self):
        detector = GestureDetector()
        neutral = make_scroll_landmarks(center_y=0.50)
        full_up = make_scroll_landmarks(center_y=0.30)

        detector.update(neutral, now=1.00)
        self.assertGreater(detector.update(full_up, now=1.10).scroll_amount, 0)

        # 1. Fingers drop
        dropped = make_landmarks()
        r_drop = detector.update(dropped, now=1.15)
        self.assertEqual(r_drop.scroll_amount, 0)

        # Re-entering scroll pose sets fresh neutral (no jump from old neutral)
        r_reenter = detector.update(full_up, now=1.20)
        self.assertEqual(r_reenter.scroll_amount, 0)

        # 2. Hand lost past dropout grace (> 120 ms)
        detector.update(make_scroll_landmarks(center_y=0.10), now=1.25)
        r_lost = detector.update(None, now=1.40)
        self.assertEqual(r_lost.scroll_amount, 0)

        # 3. App paused
        detector.update(neutral, now=2.00)
        self.assertGreater(detector.update(full_up, now=2.10).scroll_amount, 0)
        r_paused = detector.update(full_up, now=2.15, is_paused=True)
        self.assertEqual(r_paused.scroll_amount, 0)


class TestOverlay(unittest.TestCase):
    def test_draw_hud_with_pinch_and_flash(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_hud(
            frame,
            fps=30.0,
            is_paused=False,
            gesture_label="LEFT CLICK",
            pause_progress=0.0,
            left_ratio=0.32,
            is_left_pinching=True,
            left_click_flash=True,
            pinch_points=((0.4, 0.5), (0.45, 0.5)),
        )
        self.assertGreater(int(frame.sum()), 0)


if __name__ == "__main__":
    unittest.main()
