import math
import unittest
import numpy as np

from unit0_description.nav_utils import (
    FLIPPER_TRACK_SEPARATION_M,
    FLIPPER_WHEEL_RADIUS_M,
    LIDAR_HEIGHT_ABOVE_GROUND_M,
    MAIN_WHEEL_RADIUS_M,
    NavStateMachine,
    RAW_DRIVE_SPEED,
    RAW_MAX_ANGULAR,
    analyze_terrain_points,
    clamp_drive_command,
    clamp_front_flipper_joint,
    clamp_rear_flipper_joint,
    compute_attitude_stabilization,
    compute_cloud_sectors,
    compute_flipper_wheel_velocities,
    correlative_scan_match,
    filter_vertical_wall_points,
    level_point_cloud,
    quat_to_rpy,
    wrap_angle,
)


def _make_flat_and_wall_cloud(include_ramp=False, include_overhead=False):
    pts = []
    for x in np.linspace(0.3, 1.5, 16):
        for y in (-0.2, 0.0, 0.2):
            pts.append((x, y, -LIDAR_HEIGHT_ABOVE_GROUND_M))
    for z_g in np.linspace(0.06, 0.22, 6):
        for y in np.linspace(-0.2, 0.2, 5):
            pts.append((2.0, y, z_g - LIDAR_HEIGHT_ABOVE_GROUND_M))
    if include_ramp:
        for x in np.linspace(0.6, 1.5, 14):
            z_g = (x - 0.6) * math.tan(math.radians(15.0))
            for y in (-0.2, 0.0, 0.2):
                pts.append((x, y, z_g - LIDAR_HEIGHT_ABOVE_GROUND_M))
    if include_overhead:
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

    def test_level_point_cloud_eliminates_false_walls_on_descending_ramp(self):
        # Flat floor ahead seen from a +15 deg nose-down rover (previously hit wall band!)
        pitch = math.radians(15.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        tilted = []
        for x_w in np.linspace(0.25, 1.2, 20):
            for y_w in (-0.15, 0.0, 0.15):
                z_w = -LIDAR_HEIGHT_ABOVE_GROUND_M
                # Sensor frame = R_y(-pitch) @ p_world
                x_s = cp * x_w - sp * z_w
                z_s = sp * x_w + cp * z_w
                tilted.append((x_s, y_w, z_s))
        tilted_arr = np.asarray(tilted, dtype=np.float32)
        leveled = level_point_cloud(tilted_arr, roll_rad=0.0, pitch_rad=pitch)
        self.assertTrue(np.allclose(leveled[:, 2], -LIDAR_HEIGHT_ABOVE_GROUND_M, atol=1e-4))
        self.assertEqual(filter_vertical_wall_points(leveled).shape[0], 0)

    def test_vertical_wall_filter_rejects_floor_ramp_and_overhead_bar(self):
        cloud = _make_flat_and_wall_cloud(include_ramp=True, include_overhead=True)
        walls = filter_vertical_wall_points(cloud)
        self.assertGreater(walls.shape[0], 0)
        self.assertTrue(np.all(np.abs(walls[:, 0] - 2.0) < 0.05))
        sectors = compute_cloud_sectors(walls)
        self.assertAlmostEqual(sectors["front_min"], 2.0, places=2)

    def test_terrain_analysis_detects_ramp_without_fake_overhead_bar(self):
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
        for x in np.linspace(0.48, 0.54, 4):
            for y in (-0.15, 0.0, 0.15):
                pts.append((x, y, 0.09 - LIDAR_HEIGHT_ABOVE_GROUND_M))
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

    def test_correlative_scan_match_no_false_slip_on_normal_10hz_step(self):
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
        # Normal 10 Hz step at 0.289 m/s is 0.029 m (below 0.05 m grid spacing)
        scan_xy = np.asarray([(wx - 0.029, wy) for wx, wy in world_walls], dtype=np.float32)
        _, _, _, matched, slip = correlative_scan_match(
            log_odds, ox, oy, res,
            pred_x=0.029, pred_y=0.0, pred_yaw=0.0,
            scan_xy=scan_xy,
            prev_pose=(0.0, 0.0, 0.0),
        )
        self.assertTrue(matched)
        self.assertFalse(slip)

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

    def test_flipper_and_drive_clamps_and_synced_wheel_speeds(self):
        self.assertAlmostEqual(clamp_front_flipper_joint(1.50), -1.50, places=4)
        self.assertAlmostEqual(clamp_front_flipper_joint(2.50), -1.570, places=4)
        self.assertAlmostEqual(clamp_front_flipper_joint(-1.50), 1.047, places=4)
        self.assertAlmostEqual(clamp_rear_flipper_joint(1.50), 1.50, places=4)
        self.assertAlmostEqual(clamp_rear_flipper_joint(-1.50), -1.047, places=4)

        vx, wz = clamp_drive_command(0.722, 4.0, 0.40)
        self.assertAlmostEqual(vx, 0.2888, places=4)
        self.assertAlmostEqual(wz, RAW_MAX_ANGULAR * 0.40, places=4)
        self.assertAlmostEqual(wz, 1.20, places=4)

        # Straight drive: flipper wheel surface speed == main wheel surface speed
        w_l, w_r = compute_flipper_wheel_velocities(0.2888, 0.0)
        main_w = 0.2888 / MAIN_WHEEL_RADIUS_M
        self.assertAlmostEqual(w_l, w_r, places=5)
        self.assertAlmostEqual(w_l * FLIPPER_WHEEL_RADIUS_M, main_w * MAIN_WHEEL_RADIUS_M, places=4)
        self.assertGreater(w_l, main_w)  # smaller flipper roller spins faster in rad/s

        # Left turn in place: right side drives forward (+), left side reverses (-)
        wl_t, wr_t = compute_flipper_wheel_velocities(0.0, 1.0)
        expected_v = 0.5 * 1.0 * FLIPPER_TRACK_SEPARATION_M
        self.assertAlmostEqual(wr_t, expected_v / FLIPPER_WHEEL_RADIUS_M, places=4)
        self.assertAlmostEqual(wl_t, -expected_v / FLIPPER_WHEEL_RADIUS_M, places=4)

    def test_attitude_stabilization_keeps_wheels_planted_on_normal_ramps(self):
        # Normal 15-deg uphill climb (nose UP -> negative pitch):
        # rear kisses gently (does NOT slam -0.41 rad below wheels!) and front keeps climbing ski angle
        vx, wz, f_up, r_up, mode = compute_attitude_stabilization(
            roll_rad=0.0, pitch_rad=math.radians(-15.0),
            linear_x=RAW_DRIVE_SPEED, angular_z=0.2, front_up=0.22, rear_up=-0.10,
        )
        self.assertEqual(mode, "PITCH_UP_BRACE")
        self.assertGreaterEqual(r_up, -0.20)
        self.assertLessEqual(r_up, -0.08)
        self.assertGreaterEqual(f_up, 0.15)  # climbing ski stays up, no sudden slam down!

        # Normal 15-deg downhill descent: gentle front catch preserves overhead bar clearance
        vx2, wz2, f_up2, r_up2, mode2 = compute_attitude_stabilization(
            roll_rad=0.0, pitch_rad=math.radians(15.0),
            linear_x=RAW_DRIVE_SPEED, angular_z=0.2, front_up=0.0, rear_up=0.0,
        )
        self.assertEqual(mode2, "PITCH_DOWN_BRACE")
        self.assertGreaterEqual(f_up2, -0.20)
        self.assertLessEqual(f_up2, -0.08)

        # Steep near-tip pitch (-28 deg): rear braces deeper to prevent back-flip
        _, _, _, r_steep, _ = compute_attitude_stabilization(
            roll_rad=0.0, pitch_rad=math.radians(-28.0),
            linear_x=RAW_DRIVE_SPEED, angular_z=0.0, front_up=0.22, rear_up=0.0,
        )
        self.assertLess(r_steep, -0.25)

        # Moderate lateral roll: strong outriggers and damped speed/yaw
        vx3, wz3, f_up3, r_up3, mode3 = compute_attitude_stabilization(
            roll_rad=math.radians(20.0), pitch_rad=0.0,
            linear_x=RAW_DRIVE_SPEED, angular_z=2.0, front_up=0.10, rear_up=0.10,
        )
        self.assertEqual(mode3, "ANTI_TIP_BRACE")
        self.assertLess(vx3, RAW_DRIVE_SPEED * 0.45)
        self.assertLessEqual(abs(wz3), 0.55)
        self.assertLess(f_up3, -0.28)
        self.assertLess(r_up3, -0.28)


class AutonomousNavStateMachineTest(unittest.TestCase):
    def _base_kwargs(self, **overrides):
        kw = dict(
            has_sensors=True,
            pos_x=0.5,
            pos_y=0.0,
            yaw_rad=0.0,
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

    def test_full_round_completes_lane_a_turnaround_lane_b_and_stops(self):
        sm = NavStateMachine(enabled=True, stall_cycles=28)
        x, y, yaw = 0.0, 0.0, 0.0
        dt = 0.10
        duty = 0.40
        phases_seen = []
        max_x_in_turn = -1.0
        green_det = [{"class": "GREEN_TARGET", "distance_m": 0.55, "bbox_px": [250, 260, 80, 80]}]

        for step_idx in range(900):
            # Simple terrain profile along Lane A & Lane B
            slope_deg = 0.0
            pitch_rad = 0.0
            krail_m = None
            if sm.phase == "LANE_A_OUTBOUND":
                if 0.60 <= x < 1.50:
                    slope_deg = 15.0
                    pitch_rad = math.radians(-15.0)
                elif 1.50 <= x < 2.40:
                    slope_deg = -15.0
                    pitch_rad = math.radians(15.0)
                if 1.00 <= x <= 1.25:
                    krail_m = 0.35
                # Front wall clearance to goal_red_pinch / east fence
                front_d = max(0.25, 3.15 - x)
            elif sm.phase == "TURNAROUND_TO_LANE_B":
                front_d = max(0.25, 1.15 - y) if abs(wrap_angle(yaw - 0.5 * math.pi)) < 0.6 else 0.60
                max_x_in_turn = max(max_x_in_turn, x)
            elif sm.phase == "LANE_B_RETURN":
                if 1.95 <= x <= 2.25 or 0.95 <= x <= 1.25:
                    krail_m = 0.35
                front_d = max(0.25, x + 0.55)
            else:
                front_d = 1.2

            dets = green_det if (x > 2.30 and sm.phase != "LANE_B_RETURN") else []
            out = sm.step(
                has_sensors=True,
                pos_x=x,
                pos_y=y,
                yaw_rad=yaw,
                front_min=front_d,
                cloud_front_min=front_d,
                left_avg=0.40,
                right_avg=0.40,
                slope_deg=slope_deg,
                nearest_krail_m=krail_m,
                overhead_bar_m=0.55 if (2.1 < x < 2.35 and sm.phase == "LANE_A_OUTBOUND") else None,
                detections=dets,
                scan_signature=tuple([1.0 + 0.1 * (step_idx % 7)] * 12),
                odom_xy=(x, y),
                slip_flag=False,
                roll_rad=0.0,
                pitch_rad=pitch_rad,
                dt=dt,
            )
            if not phases_seen or phases_seen[-1] != out["phase"]:
                phases_seen.append(out["phase"])

            vx, wz = clamp_drive_command(out["linear_x"], out["angular_z"], duty)
            x += vx * math.cos(yaw) * dt
            y += vx * math.sin(yaw) * dt
            yaw = wrap_angle(yaw + wz * dt)

            if out["round_complete"]:
                self.assertEqual(out["state"], "ROUND_COMPLETE")
                self.assertEqual(out["linear_x"], 0.0)
                self.assertEqual(out["angular_z"], 0.0)
                self.assertEqual(out["flipper_front_up"], 0.0)
                self.assertEqual(out["flipper_rear_up"], 0.0)
                break

        self.assertTrue(sm.round_complete, f"Round did not finish; ended in {sm.phase}/{sm.state} at ({x:.2f},{y:.2f})")
        self.assertEqual(
            phases_seen,
            ["LANE_A_OUTBOUND", "TURNAROUND_TO_LANE_B", "LANE_B_RETURN", "RETURN_TO_START", "ROUND_COMPLETE"],
        )
        # Green turnaround must stay cleanly west of goal_red_pinch_1/2 (x=3.153)
        self.assertLess(max_x_in_turn, 3.00)
        # Final resting position must be inside the Blue Start/End bay near center
        self.assertLessEqual(x, 0.30)
        self.assertGreaterEqual(y, 0.05)
        self.assertLessEqual(y, 0.75)

        # Staying latched in ROUND_COMPLETE emits zero commands
        hold = sm.step(**self._base_kwargs(pos_x=x, pos_y=y, yaw_rad=yaw))
        self.assertEqual(hold["state"], "ROUND_COMPLETE")
        self.assertEqual(hold["linear_x"], 0.0)
        self.assertEqual(hold["angular_z"], 0.0)

    def test_crest_crossing_no_oscillation_and_no_vaulting_flipper_commands(self):
        sm = NavStateMachine(enabled=True, stall_cycles=28)
        profile = [
            # (pos_x, slope_deg, pitch_deg, krail_m)
            (0.75, 15.0, -15.0, None),
            (1.10, 15.0, -15.0, 0.38),
            (1.25, 22.0, -24.7, 0.25),
            (1.48, 0.0, 0.0, None),
            (1.65, -22.0, 24.7, None),
            (1.95, -15.0, 15.0, None),
            (2.25, -15.0, 15.0, None),
            (2.45, 0.0, 0.0, None),
        ]
        for idx, (px, sl, pi, kr) in enumerate(profile):
            for sub in range(4):
                out = sm.step(**self._base_kwargs(
                    pos_x=px + 0.02 * sub,
                    slope_deg=sl,
                    pitch_rad=math.radians(pi),
                    nearest_krail_m=kr,
                    scan_signature=tuple([1.5 - 0.08 * (idx * 4 + sub) * 0.1] * 12),
                ))
                # NEVER reverse forward/backward over the bump!
                self.assertGreater(out["linear_x"], 0.0, f"Reversed at x={px} pitch={pi} state={out['state']}")
                # Normal 15-deg ramp must keep flippers near wheel plane (no vaulting!)
                if abs(pi) <= 16.0:
                    self.assertGreaterEqual(out["flipper_rear_up"], -0.22)
                    self.assertGreaterEqual(out["flipper_front_up"], -0.22)
                    if pi < -10.0:
                        self.assertGreater(out["flipper_front_up"], 0.12)

    def test_green_bay_overshoot_backs_west_before_pivoting_north(self):
        sm = NavStateMachine(enabled=True)
        out = sm.step(**self._base_kwargs(pos_x=3.02, pos_y=0.0, yaw_rad=0.0, front_min=0.25, cloud_front_min=0.25))
        self.assertEqual(out["phase"], "TURNAROUND_TO_LANE_B")
        self.assertEqual(out["state"], "TURNAROUND_CLEAR_PINCH")
        self.assertLess(out["linear_x"], 0.0)
        # Once clear of pinch blocks, pivots north
        out2 = sm.step(**self._base_kwargs(pos_x=2.78, pos_y=0.0, yaw_rad=0.0, front_min=0.38, cloud_front_min=0.38))
        self.assertEqual(out2["state"], "TURNAROUND_TO_NORTH")
        self.assertEqual(out2["linear_x"], 0.0)
        self.assertGreater(out2["angular_z"], 0.0)

    def test_stall_recovery_debounces_slip_and_escalates_with_cooldown(self):
        sm = NavStateMachine(enabled=True, stall_cycles=6, slip_debounce_ticks=5)
        frozen_scan = tuple([1.2] * 12)
        # Brief single-tick slip spikes must NOT trigger reverse oscillation
        for i in range(4):
            out = sm.step(**self._base_kwargs(odom_xy=(0.5 + 0.02 * i, 0.0), scan_signature=tuple([1.5 - 0.05 * i] * 12), slip_flag=(i % 2 == 0)))
            self.assertNotIn("STALL_RECOVERY", out["state"])

        # Persistent genuine stall triggers gentle reverse -> pivot (NO aggressive flipper push on 1st stall!)
        states_1 = []
        for i in range(12):
            out = sm.step(**self._base_kwargs(odom_xy=(0.5 + 0.05 * i, 0.0), scan_signature=frozen_scan))
            states_1.append(out["state"])
        self.assertIn("STALL_RECOVERY_BACK", states_1)
        self.assertNotIn("STALL_RECOVERY_FLIPPER_PUSH", states_1)

        # Finish reverse + pivot into cooldown
        for _ in range(15):
            sm.step(**self._base_kwargs(scan_signature=frozen_scan))
        self.assertGreater(sm.recovery_cooldown, 20)

        # During cooldown, Rover drives forward again without immediately ping-ponging into reverse
        cd_out = sm.step(**self._base_kwargs(scan_signature=frozen_scan))
        self.assertEqual(cd_out["state"], "LANE_A_OUTBOUND")
        self.assertGreater(cd_out["linear_x"], 0.0)

        # Wait out cooldown and confirm 2nd consecutive stall escalates to moderate flipper push-off
        states_2 = []
        for _ in range(sm.recovery_cooldown + 10):
            out = sm.step(**self._base_kwargs(scan_signature=frozen_scan))
            states_2.append(out["state"])
        self.assertIn("STALL_RECOVERY_FLIPPER_PUSH", states_2)

    def test_waits_for_sensors_before_driving(self):
        sm = NavStateMachine(enabled=True)
        out = sm.step(**self._base_kwargs(has_sensors=False))
        self.assertEqual(out["state"], "INIT_WAIT_SENSORS")
        self.assertEqual(out["linear_x"], 0.0)

    def test_moderate_roll_triggers_anti_tip_brace_and_cuts_turn_rate(self):
        sm = NavStateMachine(enabled=True)
        out = sm.step(**self._base_kwargs(roll_rad=math.radians(19.0), left_avg=1.2, right_avg=0.2))
        self.assertEqual(out["state"], "ANTI_TIP_BRACE")
        self.assertEqual(out["stabilization_mode"], "ANTI_TIP_BRACE")
        self.assertLess(abs(out["linear_x"]), 0.15)
        self.assertLess(abs(out["angular_z"]), 0.55)
        self.assertLess(out["flipper_front_up"], -0.28)
        self.assertLess(out["flipper_rear_up"], -0.28)

    def test_critical_roll_triggers_active_flipper_rock_recovery(self):
        sm = NavStateMachine(enabled=True)
        front_cmds = []
        for _ in range(14):
            out = sm.step(**self._base_kwargs(roll_rad=math.radians(-34.0)))
            self.assertEqual(out["state"], "TIP_RECOVERY_FLIPPERS")
            self.assertLessEqual(out["linear_x"], 0.0)
            front_cmds.append(out["flipper_front_up"])
            self.assertGreaterEqual(clamp_front_flipper_joint(out["flipper_front_up"]), -1.570)
            self.assertLessEqual(clamp_front_flipper_joint(out["flipper_front_up"]), 1.047)
            self.assertGreaterEqual(clamp_rear_flipper_joint(out["flipper_rear_up"]), -1.047)
            self.assertLessEqual(clamp_rear_flipper_joint(out["flipper_rear_up"]), 1.570)
        self.assertLess(min(front_cmds), -0.45)
        self.assertGreater(max(front_cmds), -0.20)

    def test_critical_pitch_never_drives_forward_into_wheelie(self):
        sm = NavStateMachine(enabled=True)
        nose_down = sm.step(**self._base_kwargs(pitch_rad=math.radians(33.0)))
        self.assertEqual(nose_down["state"], "TIP_RECOVERY_FLIPPERS")
        self.assertLess(nose_down["flipper_front_up"], -0.40)
        self.assertLess(nose_down["linear_x"], 0.0)

        nose_up = sm.step(**self._base_kwargs(pitch_rad=math.radians(-33.0)))
        self.assertEqual(nose_up["state"], "TIP_RECOVERY_FLIPPERS")
        self.assertLess(nose_up["flipper_rear_up"], -0.40)
        self.assertEqual(nose_up["linear_x"], 0.0)

    def test_green_target_triggers_turnaround_in_goal_bay_not_infinite_spin(self):
        sm = NavStateMachine(enabled=True)
        green = [{"class": "GREEN_TARGET", "distance_m": 0.60, "bbox_px": [250, 260, 80, 80]}]
        out = sm.step(**self._base_kwargs(pos_x=1.2, detections=green))
        self.assertEqual(out["state"], "LANE_A_OUTBOUND")
        out2 = sm.step(**self._base_kwargs(pos_x=2.76, pos_y=0.0, yaw_rad=0.0, detections=green))
        self.assertEqual(out2["phase"], "TURNAROUND_TO_LANE_B")
        self.assertEqual(out2["state"], "TURNAROUND_TO_NORTH")

    def test_pinch_point_steers_away_from_red_block_without_reversing(self):
        sm = NavStateMachine(enabled=True)
        red_left = [{"class": "RED_OBSTACLE", "distance_m": 0.45, "bbox_px": [80, 260, 100, 100]}]
        out = sm.step(**self._base_kwargs(
            front_min=0.48, cloud_front_min=0.48,
            overhead_bar_m=1.20,
            detections=red_left,
        ))
        self.assertEqual(out["state"], "AVOID_PINCH_POINT")
        self.assertGreater(out["linear_x"], 0.0)
        self.assertLess(out["angular_z"], 0.0)

    def test_avoid_wall_holds_turn_direction_and_skips_unnecessary_reverse(self):
        sm = NavStateMachine(enabled=True)
        out1 = sm.step(**self._base_kwargs(cloud_front_min=0.28, left_avg=0.8, right_avg=0.2))
        self.assertEqual(out1["state"], "AVOID_WALL")
        self.assertEqual(out1["linear_x"], 0.0)  # no reverse unless bumper-close < 0.20 m
        self.assertGreater(out1["angular_z"], 0.0)
        out2 = sm.step(**self._base_kwargs(cloud_front_min=0.36, left_avg=0.2, right_avg=0.8))
        self.assertEqual(out2["state"], "AVOID_WALL")
        self.assertGreater(out2["angular_z"], 0.0)


if __name__ == "__main__":
    unittest.main()
