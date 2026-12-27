"""Unit tests for unit_0 real-hardware protocol, Pico logic, bridge, perception helpers, and ESP32 syntax."""

import compileall
import importlib.util
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HW_DIR = REPO_ROOT / "hardware"
PICO_DIR = HW_DIR / "control" / "pico"
ESP32_DIR = HW_DIR / "control" / "esp32"
BRIDGE_PATH = HW_DIR / "ros2_pi5_esp32" / "unit0_serial_bridge.py"
CAMERA_PATH = HW_DIR / "perception" / "camera" / "camera_node.py"
CV_PATH = HW_DIR / "perception" / "cv" / "hardware_cv_detector.py"
LIDAR_PATH = HW_DIR / "perception" / "lidar" / "lidar_processor.py"

if str(PICO_DIR) not in sys.path:
    sys.path.insert(0, str(PICO_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import protocol_logic  # noqa: E402
from unit0_description import nav_utils  # noqa: E402


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bridge_mod = _load_module("unit0_serial_bridge_test", BRIDGE_PATH)
camera_mod = _load_module("unit0_hw_camera_test", CAMERA_PATH)
cv_mod = _load_module("unit0_hw_cv_test", CV_PATH)
lidar_mod = _load_module("unit0_hw_lidar_test", LIDAR_PATH)


class HardwareProtocolLogicTest(unittest.TestCase):
    def test_checksum_roundtrip_and_rejection(self):
        payload = "CMD,42,25.0,-25.0,0.220,-0.100,0"
        framed = protocol_logic.append_checksum(payload)
        ok, body = protocol_logic.verify_and_strip_checksum(framed)
        self.assertTrue(ok)
        self.assertEqual(body, payload)

        # Corrupt checksum must fail
        bad = framed[:-1] + ("0" if framed[-1] != "0" else "1")
        ok_bad, _ = protocol_logic.verify_and_strip_checksum(bad)
        self.assertFalse(ok_bad)

        # Omitted checksum stays allowed for bench serial monitor testing
        ok_plain, plain_body = protocol_logic.verify_and_strip_checksum(payload)
        self.assertTrue(ok_plain)
        self.assertEqual(plain_body, payload)

    def test_cmd_clamping_and_flipper_limits_match_nav_utils(self):
        ctrl = protocol_logic.RoverControlState(max_pwm_duty=0.40, watchdog_ms=500)
        # Command above ±40% PWM and beyond URDF flipper range
        replies = ctrl.process_line("CMD,7,95.0,-85.0,2.50,-2.00,0", now_ms=1000)
        self.assertEqual(replies, [])
        l_pwm, r_pwm, f_pwm, rr_pwm, wd_ok, estop, wd_trip = ctrl.update(1050)
        self.assertTrue(wd_ok)
        self.assertFalse(estop)
        self.assertFalse(wd_trip)
        self.assertAlmostEqual(l_pwm, 40.0, places=3)
        self.assertAlmostEqual(r_pwm, -40.0, places=3)
        self.assertGreater(f_pwm, 0.0)
        self.assertLess(rr_pwm, 0.0)
        self.assertAlmostEqual(ctrl.tgt_front_rad, protocol_logic.FLIPPER_UP_MAX_RAD, places=3)
        self.assertAlmostEqual(ctrl.tgt_rear_rad, protocol_logic.FLIPPER_UP_MIN_RAD, places=3)

        # Confirm exact URDF sign convention agreement with nav_utils
        for up_rad in [-1.5, -1.047, -0.32, 0.0, 0.22, 1.57, 2.0]:
            self.assertAlmostEqual(
                protocol_logic.flipper_up_to_joint_front(up_rad),
                nav_utils.clamp_front_flipper_joint(up_rad),
                places=5,
            )
            self.assertAlmostEqual(
                protocol_logic.flipper_up_to_joint_rear(up_rad),
                nav_utils.clamp_rear_flipper_joint(up_rad),
                places=5,
            )

    def test_watchdog_500ms_timeout_zeroes_outputs(self):
        ctrl = protocol_logic.RoverControlState(max_pwm_duty=0.40, watchdog_ms=500)
        ctrl.process_line("CMD,1,25,25,0.2,0.0,0", now_ms=1000)
        l1, r1, _, _, wd1, _, trip1 = ctrl.update(1499)
        self.assertTrue(wd1)
        self.assertFalse(trip1)
        self.assertAlmostEqual(l1, 25.0, places=1)
        self.assertAlmostEqual(r1, 25.0, places=1)

        # PING must NOT feed the motion watchdog
        ping_replies = ctrl.process_line("PING", now_ms=1499)
        self.assertEqual(len(ping_replies), 1)
        self.assertTrue(ping_replies[0].startswith("TEL,1,25.0,25.0,"))

        # Exceeding 500 ms triggers immediate zero PWM & watchdog_ok=0
        l2, r2, f2, rr2, wd2, _, trip2 = ctrl.update(1501)
        self.assertFalse(wd2)
        self.assertTrue(trip2)
        self.assertEqual((l2, r2, f2, rr2), (0.0, 0.0, 0.0, 0.0))

    def test_malformed_lines_rejected_safely(self):
        ctrl = protocol_logic.RoverControlState()
        bad_cases = [
            ("UNKNOWN,1,2", "ERR,BAD_FORMAT"),
            ("CMD,1,10,10", "ERR,BAD_FORMAT"),
            ("CMD,-1,10,10,0,0,0", "ERR,BAD_FORMAT"),
            ("CMD,1,nan,0,0,0,0", "ERR,BAD_FORMAT"),
            ("CMD,1,inf,0,0,0,0", "ERR,BAD_FORMAT"),
            ("CMD,1,150,0,0,0,0", "ERR,OUT_OF_RANGE"),
            ("CMD,1,0,0,0,0,2", "ERR,OUT_OF_RANGE"),
            ("CMD,1,10,10,0,0,0*FF", "ERR,BAD_CHECKSUM"),
            ("C" * 200, "ERR,LINE_TOO_LONG"),
        ]
        for line, expected_err in bad_cases:
            replies = ctrl.process_line(line, now_ms=100)
            self.assertEqual(replies, [expected_err], f"Failed on {line!r}")

    def test_estop_latch_stop_and_safe_clear(self):
        ctrl = protocol_logic.RoverControlState()
        ctrl.process_line("CMD,1,20,20,0.0,0.0,0", now_ms=100)
        ctrl.update(120)

        # Latch software e-stop
        rep = ctrl.process_line("CMD,2,20,20,0.0,0.0,1", now_ms=150)
        self.assertTrue(rep[0].endswith(",0,1"))
        l_pwm, r_pwm, _, _, wd_ok, estop, _ = ctrl.update(160)
        self.assertEqual((l_pwm, r_pwm, wd_ok, estop), (0.0, 0.0, False, True))

        # STOP does not clear e-stop
        stop_rep = ctrl.process_line("STOP", now_ms=180)
        self.assertTrue(stop_rep[0].endswith(",0,1"))

        # Nonzero CMD while latched must be rejected
        rej = ctrl.process_line("CMD,3,15,15,0.0,0.0,0", now_ms=200)
        self.assertEqual(rej[0], "ERR,ESTOP_LATCHED")
        self.assertTrue(ctrl.estop_latched)

        # Zero-track CMD with estop=0 clears latch cleanly
        clr = ctrl.process_line("CMD,4,0,0,0.0,0.0,0", now_ms=220)
        self.assertEqual(clr, [])
        self.assertFalse(ctrl.estop_latched)

    def test_diff_drive_mixing_matches_unit0_envelope(self):
        pwm_l, pwm_r = protocol_logic.diff_drive_to_pwm(0.289, 0.0, pwm_duty=0.40)
        self.assertAlmostEqual(pwm_l, 40.0, places=1)
        self.assertAlmostEqual(pwm_r, 40.0, places=1)

        # Left turn (positive angular_z): right track faster than left track
        pl_turn, pr_turn = protocol_logic.diff_drive_to_pwm(0.0, 1.20, pwm_duty=0.40)
        self.assertLess(pl_turn, 0.0)
        self.assertGreater(pr_turn, 0.0)
        self.assertAlmostEqual(pl_turn, -pr_turn, places=3)


class SerialBridgeCoreTest(unittest.TestCase):
    def test_bridge_roundtrip_dry_run_and_flipper_sign(self):
        core = bridge_mod.SerialBridgeCore(pwm_duty=0.40, use_checksum=True, cmd_timeout_s=0.50)
        sim = protocol_logic.RoverControlState(max_pwm_duty=0.40)

        core.set_cmd_vel(0.289, 0.0, now_s=10.0)
        # /flipper_front/cmd_pos uses URDF convention (-front_up): -0.22 rad => +0.22 rad UP
        core.set_front_joint_pos(-0.22)
        core.set_rear_joint_pos(-0.10)

        line = core.build_cmd_line(now_s=10.05)
        self.assertIn("*", line)
        replies = sim.process_line(line, now_ms=10050)
        self.assertEqual(replies, [])
        sim.update(10080)
        self.assertAlmostEqual(sim.tgt_front_rad, 0.22, places=3)
        self.assertAlmostEqual(sim.tgt_rear_rad, -0.10, places=3)

        tel_dict = bridge_mod.parse_telemetry_line(sim.format_telemetry())
        self.assertIsNotNone(tel_dict)
        self.assertTrue(tel_dict["watchdog_ok"])
        self.assertAlmostEqual(tel_dict["left_pwm_pct"], 40.0, places=1)

        # Stale twist (>0.50s) forces zero track PWM
        stale_line = core.build_cmd_line(now_s=11.0)
        self.assertIn(",0.0,0.0,", stale_line)

        # E-stop forces zero PWM and estop=1
        core.set_estop(True)
        estop_line = core.build_cmd_line(now_s=11.05)
        self.assertTrue(estop_line.split("*")[0].endswith(",1"))


class PerceptionHelpersTest(unittest.TestCase):
    def test_camera_pinhole_intrinsics(self):
        info = camera_mod.build_pinhole_camera_info_dict(640, 480, horizontal_fov_rad=1.22)
        self.assertEqual(info["width"], 640)
        self.assertEqual(info["height"], 480)
        self.assertEqual(len(info["k"]), 9)
        expected_fx = 320.0 / math.tan(0.61)
        self.assertAlmostEqual(info["k"][0], expected_fx, places=4)
        self.assertAlmostEqual(info["k"][2], 320.0, places=4)
        self.assertAlmostEqual(info["k"][5], 240.0, places=4)

    def test_cv_detector_finds_red_green_blue_with_exact_hsv_defs(self):
        canvas = np.full((480, 640, 3), 240, dtype=np.uint8)
        # Solid BGR rectangles for RED_OBSTACLE, GREEN_TARGET, BLUE_TARGET
        cv2.rectangle(canvas, (40, 120), (140, 220), (0, 0, 220), -1)     # Red
        cv2.rectangle(canvas, (220, 120), (320, 220), (0, 200, 0), -1)    # Green
        cv2.rectangle(canvas, (400, 120), (500, 220), (220, 80, 0), -1)   # Blue

        vis, dets = cv_mod.detect_arena_objects(canvas)
        labels = {d["class"] for d in dets}
        self.assertIn("RED_OBSTACLE", labels)
        self.assertIn("GREEN_TARGET", labels)
        self.assertIn("BLUE_TARGET", labels)
        self.assertEqual(vis.shape, canvas.shape)
        for d in dets:
            self.assertIn("cx_norm", d)
            self.assertIn("cy_norm", d)

        # Wide thin horizontal red bar in upper frame classifies as RED_OVERHEAD_BAR (not floor obstacle)
        bar_canvas = np.full((480, 640, 3), 240, dtype=np.uint8)
        cv2.rectangle(bar_canvas, (0, 80), (639, 112), (0, 0, 220), -1)
        _, bar_dets = cv_mod.detect_arena_objects(bar_canvas)
        self.assertIn("RED_OVERHEAD_BAR", {d["class"] for d in bar_dets})
        self.assertNotIn("RED_OBSTACLE", {d["class"] for d in bar_dets})

    def test_laserscan_to_sectors_computes_clearances(self):
        n = 360
        angle_min = -math.pi
        inc = 2.0 * math.pi / n
        ranges = [3.5] * n
        # Front (0 rad -> index 180)
        ranges[180] = 0.42
        # Left sector matches nav_utils.py (0.42..1.35 rad): +1.0 rad (~57 deg) -> index ~237
        ranges[237] = 0.65
        # Right sector matches nav_utils.py (-1.35..-0.42 rad): -1.0 rad (~-57 deg) -> index ~123
        ranges[123] = 0.85
        # Back (pi -> index 0)
        ranges[0] = 0.55

        sec = lidar_mod.laserscan_to_sectors(ranges, angle_min, inc)
        self.assertAlmostEqual(sec["front_min"], 0.42, places=3)
        self.assertAlmostEqual(sec["left_min"], 0.65, places=3)
        self.assertAlmostEqual(sec["right_min"], 0.85, places=3)
        self.assertAlmostEqual(sec["back_min"], 0.55, places=3)


class FirmwareAndCompilationChecksTest(unittest.TestCase):
    def test_all_hardware_python_files_compile(self):
        ok = compileall.compile_dir(str(HW_DIR), quiet=1, force=True)
        self.assertTrue(ok)

    def test_esp32_ino_structural_and_syntax_check(self):
        ino_path = ESP32_DIR / "esp32_rover_controller.ino"
        cfg_path = ESP32_DIR / "config.h"
        src = ino_path.read_text(encoding="utf-8")
        cfg = cfg_path.read_text(encoding="utf-8")

        # Brace balance and key symbol checks
        self.assertEqual(src.count("{"), src.count("}"))
        self.assertIn('#include "config.h"', src)
        self.assertIn("MAX_PWM_DUTY         = 0.40f", cfg)
        self.assertIn("WATCHDOG_MS          = 500UL", cfg)
        self.assertIn("void setup()", src)
        self.assertIn("void loop()", src)
        for token in ("CMD,", "STOP", "PING", "TEL,", "BAD_CHECKSUM", "ESTOP_LATCHED"):
            self.assertIn(token, src)

        # Ensure no banned ESP32 flash GPIOs (6-11) are assigned as motor pins
        motor_pins = [int(m) for m in re.findall(r"PIN_(?:LEFT|RIGHT|FRONT|REAR)_(?:RPWM|LPWM|EN)\s*=\s*(\d+)", cfg)]
        self.assertEqual(len(motor_pins), 12)
        self.assertEqual(len(set(motor_pins)), 12, "Duplicate ESP32 motor GPIO detected!")
        for pin in motor_pins:
            self.assertNotIn(pin, range(6, 12))
            self.assertNotIn(pin, (34, 35, 36, 39))

        gpp = shutil.which("g++")
        if gpp is None:
            self.skipTest("g++ not available for Arduino stub syntax check")

        # Compile-check with minimal Arduino/LEDC stub headers (v2 and v3 APIs)
        stub_header = """
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#define INPUT 0
#define OUTPUT 1
#define LOW 0
#define HIGH 1
inline void pinMode(uint8_t, uint8_t) {}
inline void digitalWrite(uint8_t, uint8_t) {}
inline int digitalRead(uint8_t) { return HIGH; }
inline uint32_t millis() { return 0; }
inline void ledcSetup(uint8_t, uint32_t, uint8_t) {}
inline void ledcAttachPin(uint8_t, uint8_t) {}
inline bool ledcAttach(uint8_t, uint32_t, uint8_t) { return true; }
inline void ledcWrite(uint8_t, uint32_t) {}
struct MockSerial {
  void begin(uint32_t) {}
  int available() { return 0; }
  int read() { return -1; }
  void print(const char*) {}
  void println(const char*) {}
};
static MockSerial Serial;
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            (td / "Arduino.h").write_text(stub_header, encoding="utf-8")
            shutil.copy2(cfg_path, td / "config.h")
            cpp_copy = td / "esp32_rover_controller.cpp"
            shutil.copy2(ino_path, cpp_copy)

            for major in ("2", "3"):
                proc = subprocess.run(
                    [
                        gpp,
                        "-std=c++17",
                        "-fsyntax-only",
                        "-Wall",
                        "-Wextra",
                        f"-DESP_ARDUINO_VERSION_MAJOR={major}",
                        f"-I{td}",
                        str(cpp_copy),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"g++ syntax check failed (ESP_ARDUINO_VERSION_MAJOR={major}):\n{proc.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
