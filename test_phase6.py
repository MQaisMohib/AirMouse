from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

import config
from gesture_detector import GestureDetector
from hand_tracker import (
    compute_frame_brightness,
    prepare_frame_for_detection,
    select_preferred_hand,
)
from mouse_controller import MouseController, OneEuroFilter
from test_phase4 import make_landmarks, make_scroll_landmarks
from ui_overlay import draw_hud


def make_fist_landmarks(curl_offset=0.05):
    """Build landmarks with all 4 fingers curled near their MCP joints."""
    pts = make_landmarks()
    mcps = {8: (0.45, 0.55), 12: (0.52, 0.55), 16: (0.58, 0.55), 20: (0.64, 0.55)}
    pips = {6: (0.45, 0.48), 10: (0.52, 0.48), 14: (0.58, 0.48), 18: (0.64, 0.48)}
    for pip_idx, (px, py) in pips.items():
        pts[pip_idx] = (px, py, 0.0)
    for tip_idx, (mx, my) in mcps.items():
        pts[tip_idx - 3] = (mx, my, 0.0)
        pts[tip_idx] = (mx, my + curl_offset, 0.0)
    # Place thumb close to index to verify fist does not trigger clicks
    pts[4] = (0.45, 0.58, 0.0)
    return pts


def make_open_palm_landmarks():
    """Build landmarks with all 4 fingers clearly extended upward."""
    return make_landmarks(
        thumb_xy=(0.30, 0.50),
        index_tip_xy=(0.45, 0.25),
        index_pip_xy=(0.45, 0.40),
        middle_tip_xy=(0.52, 0.23),
        middle_pip_xy=(0.52, 0.40),
        ring_tip_xy=(0.58, 0.25),
        ring_pip_xy=(0.58, 0.40),
        pinky_tip_xy=(0.64, 0.28),
        pinky_pip_xy=(0.64, 0.42),
    )


class TestScrollClickLockout(unittest.TestCase):
    def test_scroll_blocks_clicks_during_and_for_grace_period(self):
        detector = GestureDetector()
        scroll_pose = make_scroll_landmarks(center_y=0.40)
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        open_hand = make_landmarks()

        # Enter scroll at t=1.00
        r0 = detector.update(scroll_pose, now=1.00)
        self.assertEqual(r0.label, "Scrolling")

        # Try pinching right after scroll ends (inside 0.40s lockout)
        r1 = detector.update(pinched, now=1.10)
        self.assertFalse(r1.is_left_pinching)
        r2 = detector.update(open_hand, now=1.20)
        self.assertFalse(r2.left_click)

        # Even holding pinch inside lockout must not start pinch-drag
        r3 = detector.update(pinched, now=1.25)
        self.assertFalse(r3.is_left_pinching)
        self.assertFalse(r3.start_drag)

        # After SCROLL_CLICK_LOCKOUT (1.00 + 0.40 = 1.40), pinch works again on pinch start
        r4 = detector.update(pinched, now=1.44)
        self.assertTrue(r4.is_left_pinching)
        self.assertTrue(r4.left_click)
        r5 = detector.update(open_hand, now=1.50)
        self.assertFalse(r5.left_click)


class TestOneEuroFilter(unittest.TestCase):
    def test_slow_smoothed_fast_responsive_and_reset(self):
        flt = OneEuroFilter(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
        t = 0.0
        flt.filter(500.0, t)

        # Small jittery step (slow movement) should be strongly smoothed
        t += 0.033
        slow_out = flt.filter(510.0, t)
        slow_ratio = (slow_out - 500.0) / 10.0
        self.assertLess(slow_ratio, 0.35)

        # Large fast jump should track with much higher responsiveness (lower lag)
        t += 0.033
        fast_out = flt.filter(1200.0, t)
        fast_ratio = (fast_out - slow_out) / (1200.0 - slow_out)
        self.assertGreater(fast_ratio, slow_ratio)
        self.assertGreater(fast_ratio, 0.65)

        # Reset makes next sample start fresh with no lag from prior state
        flt.reset()
        t += 0.033
        self.assertEqual(flt.filter(200.0, t), 200.0)


class TestFistDrag(unittest.TestCase):
    def test_fist_hold_grab_drop_and_no_clicks(self):
        detector = GestureDetector()
        fist = make_fist_landmarks()
        open_hand = make_open_palm_landmarks()

        # First frame of fist: freezes cursor, does not grab yet
        r0 = detector.update(fist, now=1.00)
        self.assertEqual(r0.label, "Fist Hold")
        self.assertFalse(r0.start_drag)
        self.assertFalse(r0.allow_cursor_move)
        self.assertFalse(r0.left_click)
        self.assertFalse(r0.right_click)

        # Still holding before FIST_HOLD_TIME (0.15s)
        r1 = detector.update(fist, now=1.10)
        self.assertFalse(r1.start_drag)

        # Cross FIST_HOLD_TIME -> grabs
        r2 = detector.update(fist, now=1.16)
        self.assertTrue(r2.start_drag)
        self.assertEqual(r2.label, "Fist Drag")
        self.assertTrue(r2.allow_cursor_move)

        # Continuing fist stays in Fist Drag
        r3 = detector.update(fist, now=1.30)
        self.assertFalse(r3.start_drag)
        self.assertFalse(r3.end_drag)
        self.assertEqual(r3.label, "Fist Drag")

        # Opening hand drops cleanly without triggering click or pause
        detector.update(open_hand, now=1.38)
        r4 = detector.update(open_hand, now=1.41)
        self.assertTrue(r4.end_drag)
        self.assertEqual(r4.label, "Drop")
        self.assertFalse(r4.left_click)
        self.assertFalse(r4.toggle_pause)

    def test_open_palm_to_fist_transition_does_not_trigger_pause_or_drag(self):
        detector = GestureDetector()
        palm = make_open_palm_landmarks()
        fist = make_fist_landmarks()

        # Brief open palm (< 1.0s)
        r0 = detector.update(palm, now=1.00)
        self.assertFalse(r0.toggle_pause)

        # Brief fist (< 0.15s) then back to palm -> neither drag nor pause triggers
        r1 = detector.update(fist, now=1.05)
        self.assertFalse(r1.start_drag)
        r2 = detector.update(palm, now=1.10)
        self.assertFalse(r2.end_drag)
        self.assertFalse(r2.toggle_pause)

    def test_mouse_release_on_hand_loss_and_pause_during_fist_drag(self):
        detector = GestureDetector()
        with patch("mouse_controller.pyautogui.size", return_value=(1920, 1080)), \
             patch("mouse_controller._send_mouse_event") as mock_send:
            mouse = MouseController()
            fist = make_fist_landmarks()

            detector.update(fist, now=1.00)
            res = detector.update(fist, now=1.20)
            self.assertTrue(res.start_drag)
            mouse.start_drag()
            self.assertTrue(mouse.is_dragging)
            self.assertEqual(mock_send.call_count, 1)

            # Simulate hand loss
            detector.reset()
            mouse.release_all()
            self.assertFalse(mouse.is_dragging)
            self.assertEqual(mock_send.call_count, 2)

            # Re-grab, then simulate pause
            detector.update(fist, now=2.00)
            res2 = detector.update(fist, now=2.20)
            self.assertTrue(res2.start_drag)
            mouse.start_drag()
            self.assertTrue(mouse.is_dragging)

            r_paused = detector.update(fist, now=2.30, is_paused=True)
            self.assertEqual(r_paused.label, "Paused")
            mouse.release_all()
            self.assertFalse(mouse.is_dragging)
            self.assertEqual(mock_send.call_count, 4)


class TestLowLightAndOverlay(unittest.TestCase):
    def test_brightness_and_clahe_trigger(self):
        dark_frame = np.full((64, 64, 3), 20, dtype=np.uint8)
        bright_frame = np.full((64, 64, 3), 180, dtype=np.uint8)

        self.assertLess(compute_frame_brightness(dark_frame), config.LOW_LIGHT_THRESHOLD)
        self.assertGreater(compute_frame_brightness(bright_frame), config.LOW_LIGHT_THRESHOLD)

        # Dark frame triggers low_light=True and returns enhanced copy without mutating input
        dark_copy = dark_frame.copy()
        det_dark, _, is_low = prepare_frame_for_detection(dark_copy)
        self.assertTrue(is_low)
        self.assertTrue(np.array_equal(dark_copy, dark_frame))
        self.assertIsNot(det_dark, dark_copy)

        # Bright frame does not trigger low light
        det_bright, _, is_low_bright = prepare_frame_for_detection(bright_frame)
        self.assertFalse(is_low_bright)
        self.assertIs(det_bright, bright_frame)

    def test_hud_draws_low_light_and_latency(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_hud(
            frame,
            fps=30.0,
            is_paused=False,
            gesture_label="Fist Drag",
            is_low_light=True,
            latency_ms=12.4,
        )
        self.assertGreater(int(frame.sum()), 0)


class TestHandednessFiltering(unittest.TestCase):
    def test_handedness_selection_mirrored_and_unmirrored(self):
        hand_a = [(0.1, 0.1, 0.0)] * 21
        hand_b = [(0.9, 0.9, 0.0)] * 21
        cat_left = [SimpleNamespace(category_name="Left", score=0.95)]
        cat_right = [SimpleNamespace(category_name="Right", score=0.90)]

        # With mirror_frame=True, real Right hand has MediaPipe label "Left"
        selected = select_preferred_hand(
            [hand_a, hand_b],
            [cat_left, cat_right],
            preference="Right",
            mirror_frame=True,
        )
        self.assertEqual(selected[0], (0.1, 0.1, 0.0))

        # With mirror_frame=True, real Left hand has MediaPipe label "Right"
        selected_left = select_preferred_hand(
            [hand_a, hand_b],
            [cat_left, cat_right],
            preference="Left",
            mirror_frame=True,
        )
        self.assertEqual(selected_left[0], (0.9, 0.9, 0.0))

        # With mirror_frame=False, real Right hand matches "Right"
        selected_unmirrored = select_preferred_hand(
            [hand_a, hand_b],
            [cat_left, cat_right],
            preference="Right",
            mirror_frame=False,
        )
        self.assertEqual(selected_unmirrored[0], (0.9, 0.9, 0.0))

        # "Any" picks highest confidence
        selected_any = select_preferred_hand(
            [hand_a, hand_b],
            [cat_left, cat_right],
            preference="Any",
            mirror_frame=True,
        )
        self.assertEqual(selected_any[0], (0.1, 0.1, 0.0))


class TestGestureToggles(unittest.TestCase):
    def test_disabled_gestures_never_fire_and_cursor_stays_active(self):
        detector = GestureDetector()
        scroll_pose = make_scroll_landmarks(center_y=0.30)
        fist = make_fist_landmarks()
        palm = make_open_palm_landmarks()
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        open_hand = make_landmarks()

        with patch.multiple(
            config,
            ENABLE_LEFT_CLICK=False,
            ENABLE_RIGHT_CLICK=False,
            ENABLE_DOUBLE_CLICK=False,
            ENABLE_PINCH_DRAG=False,
            ENABLE_FIST_DRAG=False,
            ENABLE_SCROLL=False,
            ENABLE_PALM_PAUSE=False,
        ):
            r_scroll = detector.update(scroll_pose, now=1.00)
            self.assertEqual(r_scroll.scroll_amount, 0)
            self.assertTrue(r_scroll.allow_cursor_move)

            detector.update(fist, now=1.10)
            r_fist = detector.update(fist, now=1.40)
            self.assertFalse(r_fist.start_drag)
            self.assertTrue(r_fist.allow_cursor_move)

            detector.update(palm, now=2.00)
            r_palm = detector.update(palm, now=3.50)
            self.assertFalse(r_palm.toggle_pause)
            self.assertTrue(r_palm.allow_cursor_move)

            detector.update(pinched, now=4.00)
            r_pinch = detector.update(open_hand, now=4.05)
            self.assertFalse(r_pinch.left_click)
            self.assertTrue(r_pinch.allow_cursor_move)


class TestLeftClickReliability(unittest.TestCase):
    def test_quick_pinch_gives_one_click_and_no_drag(self):
        detector = GestureDetector()
        open_hand = make_landmarks()
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        detector.update(open_hand, now=1.00)
        # Single-frame spike is rejected by 3-frame median; 2nd frame confirms pinch
        r_spike = detector.update(pinched, now=1.02)
        self.assertFalse(r_spike.left_click)
        r_pinch = detector.update(pinched, now=1.04)
        self.assertTrue(r_pinch.left_click)
        self.assertTrue(r_pinch.is_left_pinching)
        self.assertFalse(r_pinch.start_drag)
        detector.update(open_hand, now=1.07)
        r_rel = detector.update(open_hand, now=1.10)
        self.assertFalse(r_rel.left_click)
        self.assertFalse(r_rel.is_left_pinching)
        self.assertFalse(r_rel.start_drag)

    def test_hold_03s_gives_no_drag_when_pinch_drag_disabled(self):
        detector = GestureDetector()
        open_hand = make_landmarks()
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        self.assertFalse(config.ENABLE_PINCH_DRAG)
        detector.update(open_hand, now=0.98, cursor_target=(500.0, 500.0))
        detector.update(pinched, now=1.00, cursor_target=(500.0, 500.0))
        r1 = detector.update(pinched, now=1.03, cursor_target=(500.0, 500.0))
        self.assertTrue(r1.left_click)
        r_hold = detector.update(pinched, now=1.35, cursor_target=(560.0, 500.0))
        self.assertFalse(r_hold.start_drag)
        self.assertIn(r_hold.label, ("LEFT CLICK", "Pinch Hold"))

    def test_pinch_drag_enabled_requires_06s_hold_and_movement(self):
        detector = GestureDetector()
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        with patch.object(config, "ENABLE_PINCH_DRAG", True):
            detector.update(pinched, now=1.00, cursor_target=(500.0, 500.0))
            detector.update(pinched, now=1.02, cursor_target=(500.0, 500.0))
            # Moved >15 px before 0.6s hold -> no drag yet
            r_early = detector.update(pinched, now=1.30, cursor_target=(530.0, 500.0))
            self.assertFalse(r_early.start_drag)

            # Reached 0.6s hold without moving after hold -> no drag yet
            r_hold = detector.update(pinched, now=1.65, cursor_target=(530.0, 500.0))
            self.assertFalse(r_hold.start_drag)

            # Moved >15 px after 0.6s hold -> starts drag
            r_drag = detector.update(pinched, now=1.70, cursor_target=(550.0, 500.0))
            self.assertTrue(r_drag.start_drag)
            self.assertEqual(r_drag.label, "Dragging")

    def test_anchored_click_position_ignores_drift_during_pinch(self):
        with patch("mouse_controller.pyautogui.size", return_value=(1920, 1080)), \
             patch("mouse_controller._win32_set_cursor_pos") as mock_set_pos:
            mouse = MouseController()
            # Steady pre-pinch target around (0.30, 0.30)
            mouse.move_cursor(0.30, 0.30, timestamp=1.00)
            pre_pinch_target = mouse.get_cursor_target()
            mouse.move_cursor(0.30, 0.30, timestamp=1.05)
            # Sudden finger-curl drift right before pinch confirms
            mouse.move_cursor(0.55, 0.55, timestamp=1.15)
            drifted_target = mouse.get_cursor_target()
            self.assertGreater(drifted_target[0], pre_pinch_target[0] + 100)

            mouse.anchor_cursor(now=1.16)
            anchored = mouse.get_cursor_target()
            self.assertAlmostEqual(anchored[0], pre_pinch_target[0], delta=5)
            self.assertAlmostEqual(anchored[1], pre_pinch_target[1], delta=5)
            self.assertGreaterEqual(mock_set_pos.call_count, 1)

    def test_noisy_pinch_does_not_double_fire(self):
        detector = GestureDetector()
        open_hand = make_landmarks()
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        hysteresis_jitter = make_landmarks(
            thumb_xy=(0.40, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        detector.update(open_hand, now=1.00)
        clicks = 0
        for t, lm in [
            (1.03, pinched),
            (1.05, pinched),
            (1.08, hysteresis_jitter),
            (1.11, pinched),
            (1.14, hysteresis_jitter),
            (1.17, open_hand),
            (1.20, open_hand),
        ]:
            if detector.update(lm, now=t).left_click:
                clicks += 1
        self.assertEqual(clicks, 1)

    def test_pinch_with_one_frame_dropout_tolerated(self):
        detector = GestureDetector()
        open_hand = make_landmarks()
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        detector.update(open_hand, now=1.00)
        detector.update(pinched, now=1.02)
        r1 = detector.update(pinched, now=1.04)
        self.assertTrue(r1.left_click)
        self.assertTrue(r1.is_left_pinching)

        # 1-frame hand dropout inside grace keeps pinch active without double-firing
        r_drop = detector.update(None, now=1.07)
        self.assertEqual(r_drop.label, "Dropout Grace")
        self.assertTrue(r_drop.is_left_pinching)
        self.assertFalse(r_drop.left_click)

        # Hand returns still pinched -> no extra click
        r_back = detector.update(pinched, now=1.10)
        self.assertTrue(r_back.is_left_pinching)
        self.assertFalse(r_back.left_click)

    def test_double_click_option_a(self):
        detector = GestureDetector()
        open_hand = make_landmarks()
        pinched = make_landmarks(
            thumb_xy=(0.50, 0.42),
            index_tip_xy=(0.52, 0.42),
            index_pip_xy=(0.50, 0.38),
        )
        detector.update(open_hand, now=1.00)
        detector.update(pinched, now=1.02)
        r1 = detector.update(pinched, now=1.04)
        self.assertTrue(r1.left_click)
        self.assertEqual(r1.label, "LEFT CLICK")

        detector.update(open_hand, now=1.07)
        detector.update(open_hand, now=1.10)
        detector.update(open_hand, now=1.13)

        # Second pinch within DOUBLE_CLICK_WINDOW fires exactly one more click
        detector.update(pinched, now=1.24)
        r2 = detector.update(pinched, now=1.27)
        self.assertTrue(r2.left_click)
        self.assertEqual(r2.label, "Double Click")

        detector.update(open_hand, now=1.30)
        detector.update(open_hand, now=1.33)
        r3 = detector.update(open_hand, now=1.36)
        self.assertFalse(r3.left_click)

    def test_glitch_jump_is_clamped(self):
        with patch("mouse_controller.pyautogui.size", return_value=(1920, 1080)), \
             patch("mouse_controller._win32_set_cursor_pos"):
            mouse = MouseController()
            mouse.move_cursor(0.20, 0.20, timestamp=1.00)
            p1 = mouse.get_cursor_target()
            # Sudden huge jump in 16 ms -> must be clamped to MAX_CURSOR_SPEED_PX_PER_SEC * dt
            mouse.move_cursor(0.90, 0.90, timestamp=1.016)
            p2 = mouse.get_cursor_target()
            step = ((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2) ** 0.5
            self.assertLessEqual(step, config.MAX_CURSOR_SPEED_PX_PER_SEC * 0.016 + 1.0)


if __name__ == "__main__":
    unittest.main()
