import math
import unittest
import numpy as np

from unit0_description.nav_utils import (
    LIDAR_HEIGHT_ABOVE_GROUND_M,
    NavStateMachine,
    RAW_DRIVE_SPEED,
    RAW_MAX_ANGULAR,
    RAW_REVERSE_SPEED,
    analyze_terrain_points,
    clamp_drive_command,
    clamp_front_flipper_joint,
    clamp_rear_flipper_joint,
    compute_attitude_stabilization,
    compute_cloud_sectors,
    correlative_scan_match,
    filter_vertical_wall_points,
    quat_to_rpy,
)


def _make_flat_and_wall_cloud(include_ramp=False, include_overhead=False):
    pts = []
    # Flat floor ahead
    for x in np.linspace(0.3, 1.5, 16):
        for y in (-0.2, 0.0, 0.2):
            pts.append((x, y, -LIDAR_HEIGHT_ABOVE_GROUND_M))
    # Vertical wall at x = 2.0 m across heights 0.06..0.22 m above floor
    for z_g in np.linspace(0.06, 0.22, 6):
        for y in np.linspace(-0.2, 0.2, 5):
            pts.append((2.0, y, z_g - LIDAR_HEIGHT_ABOVE_GROUND_M))
    if include_ramp:
        # 15-degree rising ramp starting at x = 0.6 m
        for x in np.linspace(0.6, 1.5, 14):
            z_g = (x - 0.6) * math.tan(math.radians(15.0))
            for y in (-0.2, 0.0, 0.2):
                pts.append((x, y, z_g - LIDAR_HEIGHT_ABOVE_GROUND_M))
    if include_overhead:
        # Overhead Negotiate bar at x = 0.55 m, z_g = 0.265 m
        for y in np.linspace(-0.25, 0.25, 6):
            pts.append((0.55, y, 0.265 - LIDAR_HEIGHT_ABOVE_GROUND_M))
    return np.asarray(pts, dtype=np.float32)


class NavUtilsTest(unittest.TestCase):
    def test_quat_to_rpy_handles_yaw_and_pitch(self):
        half_yaw = math.radians(45.0) * 0.5
        r, p, y = quat_to_rpy(0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw))
        self.assertAlmostEqual(r, 0.0, places=5)
        self.assertAlmostEqual(p, 0.0, places=5)
        self.assertAlmostEqual(y, math.radians(45.0), places=5)

    def test_vertical_wall_filter_rejects_floor_ramp_and_overhead_bar(self):
        cloud = _make_flat_and_wall_cloud(include_ramp=True, include_overhead=True)
        walls = filter_vertical_wall_points(cloud)
        self.assertGreater(walls.shape[0], 0)
        # Only the x=2.0 vertical wall should survive
        self.assertTrue(np.all(np.abs(walls[:, 0] - 2.0) < 0.05))
        sectors = compute_cloud_sectors(walls)
        self.assertAlmostEqual(sectors["front_min"], 2.0, places=2)

    def test_terrain_analysis_detects_ramp_without_fake_overhead_bar(self):
        # Pure 15-degree ramp in forward corridor (no overhead bar)
        pts = []
        for x in np.linspace(0.3, 1.5, 25):
            z_g = (x - 0.2) * math.tan(math.radians(15.0))
            for y in (-0.15, 0.0, 0.15):
                pts.append((x, y, z_g - LIDAR_HEIGHT_ABOVE_GROUND_M))
        res = analyze_terrain_points(np.asarray(pts, dtype=np.float32))
        self.assertAlmostEqual(res["slope_deg"], 15.0, delta=2.0)
        self.assertIsNone(res["overhead_bar_m"])
        self.assertIsNone(res["nearest_krail_m"])
        self.assertIn("RAMP_SUPPORT", res["recommended_flippers"])

    def test_terrain_analysis_ignores_wall_top_for_slope_and_detects_overhead_bar(self):
        pts = []
        for x in np.linspace(0.25, 1.5, 20):
            for y in (-0.15, 0.0, 0.15):
                pts.append((x, y, -LIDAR_HEIGHT_ABOVE_GROUND_M))
        # Low 9 cm K-Rail step at x=0.50 m
        for x in np.linspace(0.48, 0.54, 4):
            for y in (-0.15, 0.0, 0.15):
                pts.append((x, y, 0.09 - LIDAR_HEIGHT_ABOVE_GROUND_M))
        # Overhead bar at x=0.55 m, z_g=0.265 m
        for y in np.linspace(-0.20, 0.20, 5):
            pts.append((0.55, y, 0.265 - LIDAR_HEIGHT_ABOVE_GROUND_M))
        res = analyze_terrain_points(np.asarray(pts, dtype=np.float32))
        self.assertLess(abs(res["slope_deg"]), 4.0)
        self.assertIsNotNone(res["nearest_krail_m"])
        self.assertAlmostEqual(res["nearest_krail_m"], 0.48, delta=0.05)
        self.assertIsNotNone(res["overhead_bar_m"])
        self.assertAlmostEqual(res["overhead_bar_m"], 0.55, delta=0.02)

    def test_correlative_scan_match_locks_pose_during_wheel_slip(self):
        res = 0.05
        ox, oy = -1.0, -1.0
        log_odds = np.zeros((80, 120), dtype=np.float32)

        def to_grid(wx, wy):
            return int(round((wx - ox) / res)), int(round((wy - oy) / res))

        # Populate arena box walls in map: x=2.0, y in [-0.6, 0.6]; y=+-0.6, x in [-0.4, 2.0]
        scan_pts = []
        for y in np.linspace(-0.6, 0.6, 25):
            gx, gy = to_grid(2.0, y)
            log_odds[gy, gx] = 3.0
            scan_pts.append((2.0, y))
        for x in np.linspace(-0.4, 2.0, 35):
            for y in (-0.6, 0.6):
                gx, gy = to_grid(x, y)
                log_odds[gy, gx] = 3.0
                scan_pts.append((x, y))
        scan_xy = np.asarray(scan_pts, dtype=np.float32)

        # Simulate wheel slip: robot stayed at (0.0, 0.0, 0.0) while odom jumped to (0.08, 0.0, 0.0)
        bx, by, byaw, matched, slip = correlative_scan_match(
            log_odds, ox, oy, res,
            pred_x=0.08, pred_y=0.0, pred_yaw=0.0,
            scan_xy=scan_xy,
            prev_pose=(0.0, 0.0, 0.0),
        )
        self.assertTrue(matched)
        self.assertTrue(slip)
        self.assertAlmostEqual(bx, 0.0, delta=0.01)
        self.assertAlmostEqual(by, 0.0, delta=0.01)
        self.assertAlmostEqual(byaw, 0.0, delta=0.01)

    def test_correlative_scan_match_tracks_real_forward_motion(self):
        res = 0.05
        ox, oy = -1.0, -1.0
        log_odds = np.zeros((80, 120), dtype=np.float32)

        def to_grid(wx, wy):
            return int(round((wx - ox) / res)), int(round((wy - oy) / res))

        world_walls = []
        for y in np.linspace(-0.6, 0.6, 25):
            gx, gy = to_grid(2.0, y)
            log_odds[gy, gx] = 3.0
            world_walls.append((2.0, y))
        for x in np.linspace(-0.4, 2.0, 35):
            for y in (-0.6, 0.6):
                gx, gy = to_grid(x, y)
                log_odds[gy, gx] = 3.0
                world_walls.append((x, y))
        # Robot genuinely moved to x=0.10 -> walls shift -0.10 in local frame
        scan_xy = np.asarray([(wx - 0.10, wy) for wx, wy in world_walls], dtype=np.float32)

        bx, by, byaw, matched, slip = correlative_scan_match(
            log_odds, ox, oy, res,
            pred_x=0.10, pred_y=0.0, pred_yaw=0.0,
            scan_xy=scan_xy,
            prev_pose=(0.0, 0.0, 0.0),
        )
        self.assertTrue(matched)
        self.assertFalse(slip)
        self.assertAlmostEqual(bx, 0.10, delta=0.01)

    def test_flipper_and_drive_clamps_match_urdf_limits(self):
        # Front tips UP (+1.50 rad) -> -1.50 rad (must NOT be clipped to -1.047!)
        self.assertAlmostEqual(clamp_front_flipper_joint(1.50), -1.50, places=4)
        self.assertAlmostEqual(clamp_front_flipper_joint(2.50), -1.570, places=4)
        # Front tips DOWN (-1.50 rad) -> clamped at URDF upper +1.047 rad
        self.assertAlmostEqual(clamp_front_flipper_joint(-1.50), 1.047, places=4)
        # Rear mirrors limits: [-1.047, +1.570]
        self.assertAlmostEqual(clamp_rear_flipper_joint(1.50), 1.50, places=4)
        self.assertAlmostEqual(clamp_rear_flipper_joint(-1.50), -1.047, places=4)
        # 40% PWM drive envelope (aligned with DiffDrive max_angular_velocity = 1.20 rad/s)
        vx, wz = clamp_drive_command(0.722, 4.0, 0.40)
        self.assertAlmostEqual(vx, 0.2888, places=4)
        self.assertAlmostEqual(wz, RAW_MAX_ANGULAR * 0.40, places=4)
        self.assertAlmostEqual(wz, 1.20, places=4)

    def test_attitude_stabilization_pitch_and_roll_sign_conventions(self):
        # Climbing uphill (nose UP -> negative pitch): rear flipper braces DOWN, front stays neutral/low
        vx, wz, f_up, r_up, mode = compute_attitude_stabilization(
            roll_rad=0.0, pitch_rad=math.radians(-15.0),
            linear_x=RAW_DRIVE_SPEED, angular_z=0.2, front_up=0.24, rear_up=0.0,
        )
        self.assertEqual(mode, "PITCH_UP_BRACE")
        self.assertLess(r_up, -0.30)
        self.assertLessEqual(f_up, 0.06)

        # Descending downhill (nose DOWN -> positive pitch): front flipper drops DOWN to prevent nose-dive
        vx2, wz2, f_up2, r_up2, mode2 = compute_attitude_stabilization(
            roll_rad=0.0, pitch_rad=math.radians(15.0),
            linear_x=RAW_DRIVE_SPEED, angular_z=0.2, front_up=0.0, rear_up=0.20,
        )
        self.assertEqual(mode2, "PITCH_DOWN_BRACE")
        self.assertLess(f_up2, -0.30)
        self.assertLessEqual(r_up2, 0.08)

        # Moderate lateral roll: both flippers deploy DOWN as outriggers and speed/yaw are damped
        vx3, wz3, f_up3, r_up3, mode3 = compute_attitude_stabilization(
            roll_rad=math.radians(20.0), pitch_rad=0.0,
            linear_x=RAW_DRIVE_SPEED, angular_z=2.0, front_up=0.10, rear_up=0.10,
        )
        self.assertEqual(mode3, "ANTI_TIP_BRACE")
        self.assertLess(vx3, RAW_DRIVE_SPEED * 0.45)
        self.assertLessEqual(abs(wz3), 0.55)
        self.assertLess(f_up3, -0.30)
        self.assertLess(r_up3, -0.30)


class AutonomousNavStateMachineTest(unittest.TestCase):
    def _base_kwargs(self, **overrides):
        kw = dict(
            has_sensors=True,
            pos_x=0.5,
            front_min=2.0,
            cloud_front_min=2.0,
            left_avg=0.45,
            right_avg=0.35,
            slope_deg=0.0,
            nearest_krail_m=None,
            overhead_bar_m=None,
            detections=[],
            scan_signature=tuple([1.5] * 12),
            odom_xy=(0.5, 0.0),
            slip_flag=False,
        )
        kw.update(overrides)
        return kw

    def test_waits_for_sensors_before_driving(self):
        sm = NavStateMachine(enabled=True)
        out = sm.step(**self._base_kwargs(has_sensors=False))
        self.assertEqual(out["state"], "INIT_WAIT_SENSORS")
        self.assertEqual(out["linear_x"], 0.0)

    def test_stall_slip_recovery_triggers_flipper_push_reverse_then_pivot(self):
        sm = NavStateMachine(enabled=True, stall_cycles=6)
        frozen_scan = tuple([1.2] * 12)
        states = []
        push_outs = []
        for i in range(10):
            # Odometry falsely climbs +0.05 m per tick while LiDAR scan stays frozen
            out = sm.step(**self._base_kwargs(odom_xy=(0.5 + 0.05 * i, 0.0), scan_signature=frozen_scan))
            states.append(out["state"])
            if out["state"] == "STALL_RECOVERY_FLIPPER_PUSH":
                push_outs.append(out)
        self.assertIn("STALL_RECOVERY_FLIPPER_PUSH", states)
        # During high-center push-off, at least one flipper must press DOWN against the floor
        self.assertTrue(any(o["flipper_front_up"] < -0.30 or o["flipper_rear_up"] < -0.30 for o in push_outs))
        # Continue ticking through reverse into pivot phase
        for _ in range(18):
            out = sm.step(**self._base_kwargs(scan_signature=frozen_scan))
            states.append(out["state"])
        self.assertIn("STALL_RECOVERY_BACK", states)
        self.assertIn("STALL_RECOVERY_TURN", states)

    def test_moderate_roll_triggers_anti_tip_brace_and_cuts_turn_rate(self):
        sm = NavStateMachine(enabled=True)
        out = sm.step(**self._base_kwargs(roll_rad=math.radians(19.0), left_avg=1.2, right_avg=0.2))
        self.assertEqual(out["state"], "ANTI_TIP_BRACE")
        self.assertEqual(out["stabilization_mode"], "ANTI_TIP_BRACE")
        self.assertLess(abs(out["linear_x"]), 0.15)
        self.assertLess(abs(out["angular_z"]), 0.55)
        self.assertLess(out["flipper_front_up"], -0.30)
        self.assertLess(out["flipper_rear_up"], -0.30)

    def test_critical_roll_triggers_active_flipper_rock_recovery(self):
        sm = NavStateMachine(enabled=True)
        front_cmds, rear_cmds = [], []
        for _ in range(14):
            out = sm.step(**self._base_kwargs(roll_rad=math.radians(-34.0)))
            self.assertEqual(out["state"], "TIP_RECOVERY_FLIPPERS")
            self.assertLessEqual(out["linear_x"], 0.0)
            front_cmds.append(out["flipper_front_up"])
            rear_cmds.append(out["flipper_rear_up"])
            # Always strictly inside URDF limits
            self.assertGreaterEqual(clamp_front_flipper_joint(out["flipper_front_up"]), -1.570)
            self.assertLessEqual(clamp_front_flipper_joint(out["flipper_front_up"]), 1.047)
            self.assertGreaterEqual(clamp_rear_flipper_joint(out["flipper_rear_up"]), -1.047)
            self.assertLessEqual(clamp_rear_flipper_joint(out["flipper_rear_up"]), 1.570)
        # Must rock between strong down-push (<-0.55) and retract (>-0.30)
        self.assertLess(min(front_cmds), -0.55)
        self.assertGreater(max(front_cmds), -0.30)

    def test_critical_pitch_pushes_dipping_end_down(self):
        sm = NavStateMachine(enabled=True)
        nose_down = sm.step(**self._base_kwargs(pitch_rad=math.radians(33.0)))
        self.assertEqual(nose_down["state"], "TIP_RECOVERY_FLIPPERS")
        self.assertLess(nose_down["flipper_front_up"], -0.60)
        self.assertLess(nose_down["linear_x"], 0.0)

        nose_up = sm.step(**self._base_kwargs(pitch_rad=math.radians(-33.0)))
        self.assertEqual(nose_up["state"], "TIP_RECOVERY_FLIPPERS")
        self.assertLess(nose_up["flipper_rear_up"], -0.60)
        self.assertGreater(nose_up["linear_x"], 0.0)

    def test_goal_detection_ignores_distant_or_premature_green_target(self):
        sm = NavStateMachine(enabled=True)
        green = [{"class": "GREEN_TARGET", "distance_m": 0.60, "bbox_px": [250, 260, 80, 80]}]
        # Before goal bay (pos_x=1.2) -> keep exploring, do NOT spin in goal bay
        out = sm.step(**self._base_kwargs(pos_x=1.2, detections=green))
        self.assertEqual(out["state"], "EXPLORE_SLAM")
        # Inside goal bay (pos_x=2.6) -> enter GOAL_GREEN_SCAN
        out2 = sm.step(**self._base_kwargs(pos_x=2.6, detections=green))
        self.assertEqual(out2["state"], "GOAL_GREEN_SCAN")
        self.assertEqual(out2["linear_x"], 0.0)

    def test_pinch_point_steers_away_from_red_block_even_with_distant_overhead_bar(self):
        sm = NavStateMachine(enabled=True)
        red_left = [{"class": "RED_OBSTACLE", "distance_m": 0.45, "bbox_px": [80, 260, 100, 100]}]
        out = sm.step(**self._base_kwargs(
            front_min=0.48, cloud_front_min=0.48,
            overhead_bar_m=1.20,  # distant overhead bar must NOT suppress pinch avoidance
            detections=red_left,
        ))
        self.assertEqual(out["state"], "AVOID_PINCH_POINT")
        self.assertLess(out["angular_z"], 0.0)  # obstacle on left -> steer right

    def test_ramp_and_krail_keep_gentle_lane_centering_and_lift_flippers(self):
        sm = NavStateMachine(enabled=True)
        out_ramp = sm.step(**self._base_kwargs(slope_deg=15.0, left_avg=0.55, right_avg=0.25))
        self.assertEqual(out_ramp["state"], "CLIMB_15DEG_RAMP")
        self.assertAlmostEqual(out_ramp["linear_x"], RAW_DRIVE_SPEED * 0.92, places=4)
        self.assertGreater(out_ramp["angular_z"], 0.0)  # center away from closer right wall
        self.assertGreaterEqual(out_ramp["flipper_front_up"], 0.20)
        self.assertLess(out_ramp["flipper_rear_up"], -0.10)  # rear touches down for longitudinal stability

        out_krail = sm.step(**self._base_kwargs(nearest_krail_m=0.35, left_avg=0.25, right_avg=0.55))
        self.assertEqual(out_krail["state"], "CROSS_KRAIL_10CM")
        self.assertLess(out_krail["angular_z"], 0.0)
        self.assertGreaterEqual(out_krail["flipper_front_up"], 0.40)
        self.assertLess(out_krail["flipper_rear_up"], -0.10)

    def test_avoid_wall_holds_turn_direction_to_prevent_oscillation(self):
        sm = NavStateMachine(enabled=True)
        out1 = sm.step(**self._base_kwargs(cloud_front_min=0.28, left_avg=0.8, right_avg=0.2))
        self.assertEqual(out1["state"], "AVOID_WALL")
        self.assertGreater(out1["angular_z"], 0.0)
        # Even if right side suddenly reads wider on the next tick, hold timer keeps turning left
        out2 = sm.step(**self._base_kwargs(cloud_front_min=0.36, left_avg=0.2, right_avg=0.8))
        self.assertEqual(out2["state"], "AVOID_WALL")
        self.assertGreater(out2["angular_z"], 0.0)


if __name__ == "__main__":
    unittest.main()
