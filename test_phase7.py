from types import SimpleNamespace
import unittest
from unittest.mock import patch

import config
from gesture_detector import GestureDetector, RatioSmoother
from hand_tracker import assign_hand_roles
from mouse_controller import MouseController
from test_phase4 import make_landmarks, make_scroll_landmarks
from test_phase6 import make_fist_landmarks, make_open_palm_landmarks


def make_pinch_landmarks(thumb_xy=(0.50, 0.42), index_tip_xy=(0.52, 0.42), wrist_xy=(0.50, 0.80)):
    return make_landmarks(
        thumb_xy=thumb_xy,
        index_tip_xy=index_tip_xy,
        index_pip_xy=(0.50, 0.38),
        wrist_xy=wrist_xy,
    )


def make_middle_pinch_landmarks():
    return make_landmarks(
        thumb_xy=(0.50, 0.42),
        index_tip_xy=(0.45, 0.25),
        index_pip_xy=(0.45, 0.40),
        middle_tip_xy=(0.52, 0.23),
        middle_pip_xy=(0.52, 0.40),
        ring_tip_xy=(0.52, 0.42),
        ring_pip_xy=(0.52, 0.38),
        pinky_tip_xy=(0.65, 0.28),
        pinky_pip_xy=(0.65, 0.42),
    )


class TestSmoothnessPhase7(unittest.TestCase):
    def test_ratio_smoother_rejects_single_frame_spike(self):
        smoother = RatioSmoother()
        self.assertAlmostEqual(smoother.update(0.90, 1.00), 0.90, places=3)
        self.assertAlmostEqual(smoother.update(0.90, 1.03), 0.90, places=3)
        # Single-frame spike to 0.10 should be rejected by 3-frame median
        out = smoother.update(0.10, 1.06)
        self.assertGreater(out, 0.70)

    def test_pinch_anchoring_snaps_to_100ms_earlier(self):
        with patch("mouse_controller.pyautogui.size", return_value=(1920, 1080)), \
             patch("mouse_controller._win32_set_cursor_pos") as mock_set_pos:
            mouse = MouseController()
            # Feed positions from t=1.00 to t=1.15
            mouse.move_cursor(0.30, 0.30, timestamp=1.00)
            target_early = mouse.get_cursor_target()
            mouse.move_cursor(0.35, 0.35, timestamp=1.05)
            mouse.move_cursor(0.55, 0.55, timestamp=1.12)
            mouse.move_cursor(0.60, 0.60, timestamp=1.15)

            mouse.anchor_cursor(now=1.15)
            anchored = mouse.get_cursor_target()
            self.assertIsNotNone(anchored)
            # Anchored position (~100 ms before 1.15 -> ~1.05) is much closer to early than 1.15
            self.assertLess(anchored[0], 1100)
            self.assertGreaterEqual(mock_set_pos.call_count, 1)
            self.assertAlmostEqual(anchored[0], target_early[0], delta=250)

    def test_dropout_grace_holds_drag_inside_120ms_and_releases_after(self):
        detector = GestureDetector()
        fist = make_fist_landmarks()

        detector.update(fist, now=1.00)
        detector.update(fist, now=1.03)
        r_drag = detector.update(fist, now=1.20)
        self.assertTrue(r_drag.start_drag)

        # Missing hand for 80 ms (< 120 ms grace) -> do NOT release drag
        r_grace = detector.update(None, now=1.28)
        self.assertEqual(r_grace.label, "Dropout Grace")
        self.assertFalse(r_grace.end_drag)

        # Missing hand for 150 ms (> 120 ms grace) -> release drag
        r_lost = detector.update(None, now=1.36)
        self.assertEqual(r_lost.label, "No Hand")
        self.assertTrue(r_lost.end_drag)

    def test_drag_deadzone_promotes_to_drag_when_cursor_moves_past_15px(self):
        detector = GestureDetector()
        pinched = make_pinch_landmarks()

        with patch.object(config, "ENABLE_PINCH_DRAG", True):
            detector.update(pinched, now=1.00, cursor_target=(500.0, 500.0))
            r_hold = detector.update(pinched, now=1.62, cursor_target=(505.0, 500.0))
            self.assertTrue(r_hold.is_left_pinching)
            self.assertFalse(r_hold.start_drag)

            # Move > DRAG_DEADZONE_PX (15 px) after 0.6s hold -> starts drag
            r_drag = detector.update(pinched, now=1.68, cursor_target=(530.0, 500.0))
            self.assertTrue(r_drag.start_drag)
            self.assertEqual(r_drag.label, "Dragging")

    def test_acceleration_curve_slow_vs_fast(self):
        slow_gain = MouseController.compute_accel_gain(0.05)
        fast_gain = MouseController.compute_accel_gain(1.50)
        self.assertLess(slow_gain, fast_gain)
        self.assertAlmostEqual(fast_gain, config.ACCEL_FAST_GAIN, places=3)

    def test_scroll_easing_and_fine_zone(self):
        detector = GestureDetector()
        neutral = make_scroll_landmarks(center_y=0.50)
        fine_up = make_scroll_landmarks(center_y=0.50 - (config.SCROLL_NEUTRAL_ZONE + 0.015))
        full_up = make_scroll_landmarks(center_y=0.50 - config.SCROLL_FULL_SPEED_OFFSET - 0.02)

        detector.update(neutral, now=1.00)
        r_fine = detector.update(fine_up, now=1.05)
        r_full_1 = detector.update(full_up, now=1.10)
        r_full_2 = detector.update(full_up, now=1.15)
        self.assertGreaterEqual(r_fine.scroll_amount, 0)
        self.assertGreater(r_full_2.scroll_amount, r_fine.scroll_amount)
        self.assertGreater(r_full_2.scroll_amount, r_full_1.scroll_amount)


class TestTwoHandRolesAndGestures(unittest.TestCase):
    def test_role_assignment_one_two_and_swapped_hands(self):
        hand_a = [(0.2, 0.5, 0.0)] * 21
        hand_b = [(0.8, 0.5, 0.0)] * 21
        # Mirrored frame: MediaPipe "Left" = real Right, MediaPipe "Right" = real Left
        cat_mp_left = [SimpleNamespace(category_name="Left", score=0.95)]
        cat_mp_right = [SimpleNamespace(category_name="Right", score=0.92)]

        # 1 hand visible -> takes primary role
        roles_one = assign_hand_roles([hand_b], [cat_mp_right], two_hand_mode=True)
        self.assertIn("primary", roles_one)
        self.assertNotIn("secondary", roles_one)

        # 2 hands visible, PRIMARY_HAND="Right", SWAP_HANDS=False
        roles_two = assign_hand_roles(
            [hand_a, hand_b],
            [cat_mp_left, cat_mp_right],
            two_hand_mode=True,
            primary_hand="Right",
            swap_hands=False,
            mirror_frame=True,
        )
        self.assertEqual(roles_two["primary"][0], (0.2, 0.5, 0.0))
        self.assertEqual(roles_two["secondary"][0], (0.8, 0.5, 0.0))

        # Swapped hands -> real Left becomes primary
        roles_swapped = assign_hand_roles(
            [hand_a, hand_b],
            [cat_mp_left, cat_mp_right],
            two_hand_mode=True,
            primary_hand="Right",
            swap_hands=True,
            mirror_frame=True,
        )
        self.assertEqual(roles_swapped["primary"][0], (0.8, 0.5, 0.0))
        self.assertEqual(roles_swapped["secondary"][0], (0.2, 0.5, 0.0))

    def test_secondary_priority_pause_over_volume_and_scroll(self):
        detector = GestureDetector()
        pri = make_landmarks()
        sec_palm = make_open_palm_landmarks()
        res = detector.update_hands(pri, sec_palm, now=1.00)
        self.assertEqual(res.secondary_label, "Hold Palm...")
        self.assertGreaterEqual(res.pause_progress, 0.0)

    def test_secondary_volume_neutral_zone_and_steps(self):
        detector = GestureDetector()
        pri = make_landmarks()
        sec_pinch_start = make_pinch_landmarks(thumb_xy=(0.50, 0.50), index_tip_xy=(0.51, 0.50))
        sec_pinch_up = make_pinch_landmarks(thumb_xy=(0.50, 0.40), index_tip_xy=(0.51, 0.40))

        detector.update_hands(pri, sec_pinch_start, now=1.00)
        r_neutral = detector.update_hands(pri, sec_pinch_start, now=1.05)
        self.assertEqual(r_neutral.secondary_label, "Volume")
        self.assertEqual(r_neutral.volume_step, 0)

        # Move above neutral -> volume up (+1)
        r_up = detector.update_hands(pri, sec_pinch_up, now=1.20)
        self.assertEqual(r_up.volume_step, 1)

    def test_two_hand_zoom_direction(self):
        detector = GestureDetector()
        pri_pinch = make_pinch_landmarks(wrist_xy=(0.45, 0.80))
        sec_near = make_pinch_landmarks(wrist_xy=(0.55, 0.80))
        sec_far = make_pinch_landmarks(wrist_xy=(0.75, 0.80))

        # Engage both pinches
        detector.update_hands(pri_pinch, sec_near, now=1.00)
        detector.update_hands(pri_pinch, sec_near, now=1.03)

        # Spread apart -> positive zoom (Ctrl+scroll up)
        r_zoom_in = detector.update_hands(pri_pinch, sec_far, now=1.06)
        self.assertGreater(r_zoom_in.zoom_amount, 0)
        self.assertFalse(r_zoom_in.left_click)

        # Bring closer -> negative zoom (Ctrl+scroll down)
        r_zoom_out = detector.update_hands(pri_pinch, sec_near, now=1.09)
        self.assertLess(r_zoom_out.zoom_amount, 0)

    def test_secondary_drag_lock_grab_and_release(self):
        detector = GestureDetector()
        pri = make_landmarks()
        sec_fist = make_fist_landmarks()
        sec_fist[4] = (0.30, 0.55, 0.0)  # Thumb away from index so it's a fist, not volume pinch
        sec_open = make_open_palm_landmarks()

        detector.update_hands(pri, sec_fist, now=1.00)
        detector.update_hands(pri, sec_fist, now=1.03)
        r_grab = detector.update_hands(pri, sec_fist, now=1.20)
        self.assertTrue(r_grab.start_drag)
        self.assertEqual(r_grab.secondary_label, "Drag Lock")
        self.assertTrue(r_grab.allow_cursor_move)

        # Open secondary hand -> releases drag-lock
        detector.update_hands(pri, sec_open, now=1.30)
        r_drop = detector.update_hands(pri, sec_open, now=1.33)
        self.assertTrue(r_drop.end_drag)

    def test_window_switch_swipe_and_cooldown(self):
        detector = GestureDetector()
        pri = make_landmarks()
        sec_left = make_open_palm_landmarks()
        sec_right = make_open_palm_landmarks()
        sec_right[9] = (0.85, 0.55, 0.0)  # Fast rightward shift of middle_mcp

        detector.update_hands(pri, sec_left, now=1.00)
        r_swipe = detector.update_hands(pri, sec_right, now=1.05)
        self.assertEqual(r_swipe.switch_window, 1)

        # Inside cooldown -> must not re-trigger
        r_cool = detector.update_hands(pri, sec_left, now=1.10)
        self.assertEqual(r_cool.switch_window, 0)

    def test_middle_click_thumb_ring_pinch(self):
        detector = GestureDetector()
        open_hand = make_landmarks()
        mid_pinch = make_middle_pinch_landmarks()

        detector.update(open_hand, now=0.97)
        r_a = detector.update(mid_pinch, now=1.00)
        r_b = detector.update(mid_pinch, now=1.03)
        r_c = detector.update(mid_pinch, now=1.06)
        clicked = next((r for r in (r_a, r_b, r_c) if r.middle_click), None)
        self.assertIsNotNone(clicked)
        self.assertFalse(clicked.left_click)

    def test_release_on_primary_loss_pause_and_thread_stop(self):
        with patch("mouse_controller.pyautogui.size", return_value=(1920, 1080)), \
             patch("mouse_controller._send_mouse_event") as mock_send, \
             patch("mouse_controller._win32_set_cursor_pos"):
            mouse = MouseController()
            mouse.start_cursor_thread()
            mouse.start_drag()
            self.assertTrue(mouse.is_dragging)

            # Stopping cursor thread must release held left button
            mouse.stop_cursor_thread()
            self.assertFalse(mouse.is_dragging)
            self.assertEqual(mock_send.call_count, 2)


if __name__ == "__main__":
    unittest.main()
