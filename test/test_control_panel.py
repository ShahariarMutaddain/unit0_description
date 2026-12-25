import unittest
from pathlib import Path

from unit0_description.control_panel_utils import (
    FLIPPER_UP_MAX,
    FLIPPER_UP_MIN,
    PANEL_BUTTONS,
    PANEL_HEIGHT,
    PANEL_WIDTH,
    ControlPanelState,
    find_button_at,
    key_code_to_action,
)
from unit0_description.nav_utils import RAW_DRIVE_SPEED, RAW_MAX_ANGULAR


REPO_ROOT = Path(__file__).resolve().parents[1]


class ControlPanelUtilsTest(unittest.TestCase):
    def test_buttons_fit_canvas_and_do_not_overlap(self):
        for i, a in enumerate(PANEL_BUTTONS):
            self.assertGreaterEqual(a.x, 0)
            self.assertGreaterEqual(a.y, 0)
            self.assertLessEqual(a.x + a.w, PANEL_WIDTH)
            self.assertLessEqual(a.y + a.h, PANEL_HEIGHT)
            for b in PANEL_BUTTONS[i + 1:]:
                separated = (
                    a.x + a.w <= b.x
                    or b.x + b.w <= a.x
                    or a.y + a.h <= b.y
                    or b.y + b.h <= a.y
                )
                self.assertTrue(separated, f"Buttons overlap: {a.action} and {b.action}")

    def test_button_hit_testing_and_key_bindings(self):
        for btn in PANEL_BUTTONS:
            hit = find_button_at(btn.x + btn.w // 2, btn.y + btn.h // 2)
            self.assertIsNotNone(hit)
            self.assertEqual(hit.action, btn.action)
        self.assertIsNone(find_button_at(5, 5))

        self.assertEqual(key_code_to_action(ord("w")), "forward")
        self.assertEqual(key_code_to_action(ord("S")), "backward")
        self.assertEqual(key_code_to_action(ord("a")), "left")
        self.assertEqual(key_code_to_action(ord("d")), "right")
        self.assertEqual(key_code_to_action(ord("i")), "front_up")
        self.assertEqual(key_code_to_action(ord("k")), "front_down")
        self.assertEqual(key_code_to_action(ord("u")), "rear_up")
        self.assertEqual(key_code_to_action(ord("j")), "rear_down")
        self.assertEqual(key_code_to_action(ord("n")), "toggle_auto")
        self.assertEqual(key_code_to_action(ord(" ")), "stop")
        self.assertEqual(key_code_to_action(ord("r")), "reset")
        self.assertEqual(key_code_to_action(ord("q")), "quit")
        self.assertEqual(key_code_to_action(27), "quit")
        self.assertIsNone(key_code_to_action(-1))

    def test_manual_drive_immediately_overrides_auto_and_clamps_flippers(self):
        st = ControlPanelState(auto_enabled=True)
        self.assertEqual(st.nav_phase, "LANE_A_OUTBOUND")
        self.assertFalse(st.round_complete)
        self.assertEqual(st.elapsed_s, 0.0)
        eff = st.apply_action("forward")
        self.assertFalse(st.auto_enabled)
        self.assertIs(eff["auto_enable"], False)
        self.assertTrue(eff["publish_cmd"])
        self.assertAlmostEqual(st.raw_linear_x, RAW_DRIVE_SPEED, places=4)
        self.assertEqual(st.raw_angular_z, 0.0)

        st.apply_action("left")
        self.assertAlmostEqual(st.raw_angular_z, RAW_MAX_ANGULAR, places=4)

        eff_stop = st.apply_action("stop")
        self.assertTrue(eff_stop["publish_cmd"])
        self.assertEqual(st.raw_linear_x, 0.0)
        self.assertEqual(st.raw_angular_z, 0.0)

        # Toggle Auto back ON clears manual latched velocity
        eff_auto = st.apply_action("toggle_auto")
        self.assertTrue(st.auto_enabled)
        self.assertIs(eff_auto["auto_enable"], True)
        self.assertFalse(st.manual_active)

        # Flipper clamping stays strictly within safe URDF limits
        for _ in range(20):
            st.apply_action("front_up")
            st.apply_action("rear_down")
        self.assertEqual(st.front_up, FLIPPER_UP_MAX)
        self.assertEqual(st.rear_up, FLIPPER_UP_MIN)

        # Reset returns both flippers to neutral and triggers /unit0/reset
        eff_reset = st.apply_action("reset")
        self.assertEqual(st.front_up, 0.0)
        self.assertEqual(st.rear_up, 0.0)
        self.assertTrue(eff_reset["publish_reset"])

        # Quit in active manual mode sends stop command
        st.apply_action("forward")
        eff_q = st.apply_action("quit")
        self.assertTrue(eff_q["quit"])
        self.assertTrue(eff_q["publish_cmd"])
        self.assertEqual(st.raw_linear_x, 0.0)

    def test_launch_file_enables_control_panel_by_default(self):
        launch_text = (REPO_ROOT / "launch" / "gazebo_only_cv_slam.launch.py").read_text(encoding="utf-8")
        self.assertIn("enable_manual_control", launch_text)
        self.assertIn('default_value="true"', launch_text)
        self.assertIn("control_panel_node.py", launch_text)
        self.assertIn("IfCondition", launch_text)


if __name__ == "__main__":
    unittest.main()
