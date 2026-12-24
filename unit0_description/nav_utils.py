"""Pure Python/NumPy navigation, terrain, and SLAM utilities for unit_0.

Kept free of rclpy imports so all geometry, filtering, scan-matching, and
state-machine logic can be unit-tested directly without a live ROS 2 runtime.
"""

import math
from collections import deque
import numpy as np


# Exact sensor height derived from unit_0_gazebo.urdf:
#   lidar_link (0.146) + sensor offset (0.0325) - wheel bottom (0.042 - 0.035)
LIDAR_HEIGHT_ABOVE_GROUND_M = 0.1715

# Vertical obstacle bands relative to nominal wheel ground plane (meters)
WALL_MIN_Z_M = 0.145
WALL_MAX_Z_M = 0.235          # Below overhead Negotiate bar bottom (0.2475 m)
OVERHEAD_BAR_MIN_Z_M = 0.22
OVERHEAD_BAR_MAX_Z_M = 0.34

# Full-scale raw velocity commands (scaled by 0.40 inside pwm_limiter_node.py)
RAW_DRIVE_SPEED = 0.722       # -> 0.289 m/s @ 40% PWM
RAW_REVERSE_SPEED = -0.45     # -> -0.180 m/s @ 40% PWM
RAW_MAX_ANGULAR = 3.00        # -> 1.20 rad/s @ 40% PWM (matches DiffDrive max_angular_velocity)
RAW_TURN_AVOID = 2.00         # -> 0.80 rad/s @ 40% PWM (gentle to prevent sideways snap-tipping)
RAW_TURN_RECOVERY = 1.65      # -> 0.66 rad/s @ 40% PWM
RAW_TURN_PINCH = 1.65         # -> 0.66 rad/s @ 40% PWM
RAW_TURN_GOAL_SCAN = 0.80     # -> 0.32 rad/s @ 40% PWM

# Closed-loop roll/pitch stability thresholds (radians derived from degrees)
ROLL_CAUTION_DEG = 10.0
ROLL_BRACE_DEG = 16.0
ROLL_CRITICAL_DEG = 28.0
PITCH_SUPPORT_DEG = 8.0
PITCH_CRITICAL_DEG = 30.0

# Flipper posture presets in user convention (+ = tips UP, - = tips DOWN against ground):
# At -0.15 rad (-8.6 deg) the flipper bottom kisses the wheel ground plane.
# At -0.32 rad (-18.3 deg) the flipper extends ~19 mm below wheels to brace at y = ±0.1275 m.
# At -0.58..-0.65 rad the flipper pushes down firmly (~41..48 mm) to right/unstick the chassis.
FLIPPER_TOUCH_DOWN = -0.16
FLIPPER_BRACE_DOWN = -0.34
FLIPPER_PUSH_DOWN = -0.62
FLIPPER_RECOVERY_RETRACT = -0.20

FRONT_JOINT_LOWER = -1.570  # +90 deg tips UP  (Rev_CrossShaft_Front URDF lower=-1.570796)
FRONT_JOINT_UPPER = 1.047   # -60 deg tips DOWN (Rev_CrossShaft_Front URDF upper=+1.047198)
REAR_JOINT_LOWER = -1.047   # -60 deg tips DOWN (Rev_CrossShaft_Rear URDF lower=-1.047198)
REAR_JOINT_UPPER = 1.570    # +90 deg tips UP   (Rev_CrossShaft_Rear URDF upper=+1.570796)


def clamp_front_flipper_joint(front_up_rad: float) -> float:
    """Map user convention (+ = tips UP) to Rev_CrossShaft_Front angle within URDF limits."""
    return max(FRONT_JOINT_LOWER, min(FRONT_JOINT_UPPER, -float(front_up_rad)))


def clamp_rear_flipper_joint(rear_up_rad: float) -> float:
    """Map user convention (+ = tips UP) to Rev_CrossShaft_Rear angle within URDF limits."""
    return max(REAR_JOINT_LOWER, min(REAR_JOINT_UPPER, float(rear_up_rad)))


def clamp_drive_command(linear_x: float, angular_z: float, pwm_duty: float):
    """Scale and clamp raw velocity commands to the PWM-capped envelope."""
    duty = max(0.10, min(1.00, float(pwm_duty)))
    max_v = RAW_DRIVE_SPEED * duty
    max_w = RAW_MAX_ANGULAR * duty
    vx = max(-max_v, min(max_v, float(linear_x) * duty))
    wz = max(-max_w, min(max_w, float(angular_z) * duty))
    return vx, wz


def compute_attitude_stabilization(
    roll_rad: float,
    pitch_rad: float,
    linear_x: float,
    angular_z: float,
    front_up: float,
    rear_up: float,
):
    """Apply closed-loop roll/pitch flipper support and anti-tip velocity damping.

    Conventions (verified against unit_0_gazebo.urdf and quat_to_rpy):
      - roll_rad  > 0: right side (-Y) dips down; roll_rad < 0: left side (+Y) dips down.
      - pitch_rad > 0: nose (+X) dips down (downhill / nose-dive).
      - pitch_rad < 0: nose (+X) tilts up (uphill / wheelie).
      - flipper_*_up > 0: tips UP; flipper_*_up < 0: tips DOWN into the floor/ramp to brace.

    Returns (linear_x, angular_z, front_up, rear_up, mode_tag).
    """
    roll_deg = abs(math.degrees(roll_rad))
    pitch_deg = math.degrees(pitch_rad)
    abs_pitch_deg = abs(pitch_deg)
    mode = None

    # 1. Pitch support on slopes / crests (nose-down or nose-up tipping prevention)
    if pitch_deg <= -PITCH_SUPPORT_DEG:
        # Climbing / nose UP: lower rear flippers strongly as an anti-wheelie tail brace,
        # keep front low/neutral so the rover tracks smoothly over crests instead of flipping back.
        depth = min(0.18, 0.010 * (abs_pitch_deg - PITCH_SUPPORT_DEG))
        rear_up = min(rear_up, FLIPPER_BRACE_DOWN - depth)
        front_up = min(front_up, 0.06)
        # Gentle speed reduction on steep climbs (> 20 deg)
        if abs_pitch_deg > 20.0 and linear_x > 0.0:
            linear_x *= 0.65
        mode = "PITCH_UP_BRACE"
    elif pitch_deg >= PITCH_SUPPORT_DEG:
        # Descending / nose DOWN: drop front flippers to catch and widen longitudinal support.
        depth = min(0.18, 0.010 * (pitch_deg - PITCH_SUPPORT_DEG))
        front_up = min(front_up, FLIPPER_BRACE_DOWN - depth)
        rear_up = min(rear_up, 0.08)
        if pitch_deg > 20.0 and linear_x > 0.0:
            linear_x *= 0.55
        mode = "PITCH_DOWN_BRACE"

    # 2. Lateral roll damping and outrigger flipper deployment
    if roll_deg >= ROLL_BRACE_DEG:
        # Moderate-to-high roll: deploy both flippers DOWN as wide outriggers (y=±0.1275 m),
        # cut forward drive sharply, and suppress turning torque so we stop tipping further.
        severity = min(1.0, (roll_deg - ROLL_BRACE_DEG) / max(1.0, ROLL_CRITICAL_DEG - ROLL_BRACE_DEG))
        brace = FLIPPER_BRACE_DOWN - 0.14 * severity
        front_up = min(front_up, brace)
        rear_up = min(rear_up, brace)
        v_scale = max(0.20, 0.40 * (1.0 - 0.5 * severity))
        if abs(linear_x) > 0.0:
            linear_x *= v_scale
        # Gentle stabilizing bias only if driving: steer slightly downhill? No, cut aggressive yaw
        # torque and damp angular velocity to <= 0.55 raw so lateral scrub stops rolling the body.
        angular_z = max(-0.55, min(0.55, angular_z * 0.25))
        mode = "ANTI_TIP_BRACE"
    elif roll_deg >= ROLL_CAUTION_DEG:
        # Mild roll caution: linearly taper speed & turn rate and lower flippers to touch down.
        t = (roll_deg - ROLL_CAUTION_DEG) / max(1.0, ROLL_BRACE_DEG - ROLL_CAUTION_DEG)
        linear_x *= (1.0 - 0.45 * t)
        angular_z *= (1.0 - 0.55 * t)
        front_up = min(front_up, FLIPPER_TOUCH_DOWN - 0.10 * t)
        rear_up = min(rear_up, FLIPPER_TOUCH_DOWN - 0.10 * t)
        if mode is None:
            mode = "ROLL_CAUTION"

    # Clamp flippers strictly inside URDF user-convention envelope [-1.047, +1.570]
    front_up = max(-1.00, min(1.50, float(front_up)))
    rear_up = max(-1.00, min(1.50, float(rear_up)))
    return float(linear_x), float(angular_z), front_up, rear_up, mode


def quat_to_rpy(qx: float, qy: float, qz: float, qw: float):
    """Convert quaternion (x, y, z, w) to (roll, pitch, yaw) radians."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def filter_vertical_wall_points(
    pts: np.ndarray,
    lidar_height_m: float = LIDAR_HEIGHT_ABOVE_GROUND_M,
    min_dist: float = 0.20,
    max_dist: float = 4.5,
    z_min: float = 0.04,
    z_max: float = WALL_MAX_Z_M,
    min_vertical_span: float = 0.05,
    az_bin_deg: float = 2.0,
    range_bin_m: float = 0.08,
) -> np.ndarray:
    """Return subset of 3D lidar_scan_frame points belonging to vertical walls/barriers.

    Groups hits by (azimuth_bin, range_bin) and keeps only clusters whose vertical
    height span meets `min_vertical_span` with at least 2 hits. This rejects:
      - flat floor (z_span ~ 0)
      - 15-deg wooden ramps (dz/dr = 0.27 -> 0.021 m over 0.08 m bin)
      - 21.8-deg K-Rail wedges (dz/dr = 0.40 -> 0.032 m over 0.08 m bin)
      - overhead Negotiate bars (z_g > z_max)
    while retaining outer fences, center lane divider, red V-pinch blocks, and targets.
    """
    if pts is None or pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)

    xs = pts[:, 0]
    ys = pts[:, 1]
    zs = pts[:, 2]
    dist = np.hypot(xs, ys)
    z_g = zs + lidar_height_m
    keep = np.isfinite(dist) & np.isfinite(z_g) & (dist > min_dist) & (dist < max_dist) & (z_g > z_min) & (z_g < z_max)
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float32)

    cand = pts[keep]
    cdist = dist[keep]
    cz = z_g[keep]
    az_bin = np.floor((np.degrees(np.arctan2(cand[:, 1], cand[:, 0])) + 180.0) / az_bin_deg).astype(np.int32)
    r_bin = np.floor(cdist / range_bin_m).astype(np.int32)
    keys = (az_bin << 16) + r_bin

    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    z_s = cz[order]
    change = np.empty(keys_s.shape[0], dtype=bool)
    change[0] = True
    change[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], keys_s.shape[0])

    mask_sorted = np.zeros(keys_s.shape[0], dtype=bool)
    for s, e in zip(starts, ends):
        if e - s >= 2:
            seg = z_s[s:e]
            if float(np.max(seg) - np.min(seg)) >= min_vertical_span:
                mask_sorted[s:e] = True

    if not np.any(mask_sorted):
        return np.empty((0, 3), dtype=np.float32)
    return cand[order[mask_sorted]]


def compute_cloud_sectors(wall_pts: np.ndarray, default_dist: float = 4.0):
    """Compute front/left/right clearance statistics from filtered vertical-wall points."""
    if wall_pts is None or wall_pts.shape[0] == 0:
        return {
            "front_min": default_dist,
            "left_min": default_dist,
            "right_min": default_dist,
            "left_avg": 2.0,
            "right_avg": 2.0,
        }
    xs = wall_pts[:, 0]
    ys = wall_pts[:, 1]
    dists = np.minimum(np.hypot(xs, ys), default_dist)
    angs = np.arctan2(ys, xs)

    front_mask = (xs > 0.18) & (xs <= 2.5) & (np.abs(ys) < 0.24)
    left_mask = (angs > 0.42) & (angs <= 1.35)
    right_mask = (angs >= -1.35) & (angs < -0.42)

    front_min = float(np.min(xs[front_mask])) if np.any(front_mask) else default_dist
    left_min = float(np.min(dists[left_mask])) if np.any(left_mask) else default_dist
    right_min = float(np.min(dists[right_mask])) if np.any(right_mask) else default_dist
    left_avg = float(np.mean(dists[left_mask])) if np.any(left_mask) else 2.0
    right_avg = float(np.mean(dists[right_mask])) if np.any(right_mask) else 2.0
    return {
        "front_min": front_min,
        "left_min": left_min,
        "right_min": right_min,
        "left_avg": left_avg,
        "right_avg": right_avg,
    }


def analyze_terrain_points(pts: np.ndarray, lidar_height_m: float = LIDAR_HEIGHT_ABOVE_GROUND_M):
    """Analyze forward terrain corridor in lidar_scan_frame.

    Returns dict with keys:
      roi, z_ground_rel, slope_deg, max_step_m, nearest_krail_m,
      overhead_bar_m, recommended_flippers
    """
    if pts is None or pts.shape[0] == 0:
        return {
            "roi": np.empty((0, 3), dtype=np.float32),
            "z_ground_rel": np.empty((0,), dtype=np.float32),
            "slope_deg": 0.0,
            "max_step_m": 0.0,
            "nearest_krail_m": None,
            "overhead_bar_m": None,
            "recommended_flippers": "LEVEL (0.00 rad)",
        }

    roi = pts[(pts[:, 0] > 0.14) & (pts[:, 0] < 1.80) & (np.abs(pts[:, 1]) < 0.38)]
    z_ground_rel = roi[:, 2] + lidar_height_m

    ground_mask = z_ground_rel < 0.25
    ground_pts = roi[ground_mask]
    ground_z = z_ground_rel[ground_mask]

    slope_deg = 0.0
    max_step_m = 0.0
    nearest_krail_m = None
    has_plane = False
    a, b = 0.0, 0.0

    if ground_pts.shape[0] >= 10:
        xs = ground_pts[:, 0]
        if float(np.ptp(xs)) > 0.20:
            # Fit lower-envelope ground plane across range bins (20th percentile per 0.12 m bin)
            # so K-Rail tops, pinch points, and fence posts do not skew slope_deg.
            bin_edges = np.arange(float(np.min(xs)), float(np.max(xs)) + 0.12, 0.12)
            env_x, env_z = [], []
            for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
                in_bin = (xs >= lo) & (xs < hi)
                if np.count_nonzero(in_bin) >= 2:
                    env_x.append(float(np.median(xs[in_bin])))
                    env_z.append(float(np.percentile(ground_z[in_bin], 20)))

            if len(env_x) >= 3 and (max(env_x) - min(env_x)) > 0.20:
                a, b = np.polyfit(np.asarray(env_x), np.asarray(env_z), 1)
                has_plane = True
            else:
                q_med = float(np.percentile(ground_z, 50))
                low = ground_z <= q_med + 0.02
                if np.count_nonzero(low) >= 4 and float(np.ptp(xs[low])) > 0.20:
                    a, b = np.polyfit(xs[low], ground_z[low], 1)
                    has_plane = True

            if has_plane:
                raw_slope = float(math.degrees(math.atan(a)))
                if abs(raw_slope) <= 40.0:
                    slope_deg = raw_slope
                else:
                    has_plane = False
                    a, b = 0.0, 0.0

        if has_plane:
            plane_z = a * xs + b
            dz = ground_z - plane_z
            step_mask = (dz > 0.04) & (dz < 0.14)
            steps = ground_pts[step_mask]
            if steps.shape[0] >= 3:
                max_step_m = float(np.max(dz[step_mask]))
                nearest_krail_m = float(np.min(steps[:, 0]))

    # Overhead Negotiate bar check (must sit inside [0.22, 0.34] m AND well above the fitted ramp plane!)
    ov_mask = (roi[:, 0] > 0.20) & (z_ground_rel >= OVERHEAD_BAR_MIN_Z_M) & (z_ground_rel <= OVERHEAD_BAR_MAX_Z_M)
    if has_plane:
        ov_mask &= (z_ground_rel - (a * roi[:, 0] + b)) > 0.08
    overhead = roi[ov_mask]
    overhead_m = float(np.min(overhead[:, 0])) if overhead.shape[0] >= 3 else None

    if nearest_krail_m is not None and nearest_krail_m < 0.55:
        flipper_rec = "CLIMB_APPROACH (+0.45 rad UP)"
    elif abs(slope_deg) > 6.0:
        flipper_rec = "RAMP_SUPPORT (+0.24 rad)"
    else:
        flipper_rec = "LEVEL (0.00 rad)"

    return {
        "roi": roi,
        "z_ground_rel": z_ground_rel,
        "slope_deg": slope_deg,
        "max_step_m": max_step_m,
        "nearest_krail_m": nearest_krail_m,
        "overhead_bar_m": overhead_m,
        "recommended_flippers": flipper_rec,
    }


def correlative_scan_match(
    log_odds: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    pred_x: float,
    pred_y: float,
    pred_yaw: float,
    scan_xy: np.ndarray,
    prev_pose=None,
    search_xy_m: float = 0.15,
    step_m: float = 0.05,
    search_yaw_rad: float = 0.08,
    yaw_step_rad: float = 0.04,
):
    """Align a 2D local wall scan `(N, 2)` against an existing log-odds map.

    Also explicitly evaluates `prev_pose` so severe wheel slip (where odometry
    jumps ahead while the LiDAR sees unchanged walls) snaps back to the true
    stationary pose instead of dragging the corridor across the map.

    Returns `(best_x, best_y, best_yaw, matched, slip_detected)`.
    """
    h, w = log_odds.shape
    occ_count = int(np.count_nonzero(log_odds > 0.6))
    if occ_count < 25 or scan_xy is None or scan_xy.shape[0] < 10:
        return pred_x, pred_y, pred_yaw, False, False

    lx = scan_xy[:, 0]
    ly = scan_xy[:, 1]
    score_map = np.clip(log_odds, -1.0, 2.5)

    n_xy = int(round(search_xy_m / step_m))
    dxs = [i * step_m for i in range(-n_xy, n_xy + 1)]
    dys = [i * step_m for i in range(-n_xy, n_xy + 1)]
    n_yaw = int(round(search_yaw_rad / yaw_step_rad))
    dyaws = [i * yaw_step_rad for i in range(-n_yaw, n_yaw + 1)]

    candidates = []
    seen = set()

    def add_cand(cx, cy, cyaw):
        key = (round(cx, 3), round(cy, 3), round(cyaw, 3))
        if key not in seen:
            seen.add(key)
            candidates.append((cx, cy, cyaw))

    for dyaw in dyaws:
        cyaw = pred_yaw + dyaw
        for dx in dxs:
            for dy in dys:
                add_cand(pred_x + dx, pred_y + dy, cyaw)

    if prev_pose is not None:
        add_cand(prev_pose[0], prev_pose[1], prev_pose[2])

    best_score = -1e18
    best_pose = (pred_x, pred_y, pred_yaw)
    for cx, cy, cyaw in candidates:
        c = math.cos(cyaw)
        s = math.sin(cyaw)
        wx = cx + lx * c - ly * s
        wy = cy + lx * s + ly * c
        gx = np.rint((wx - ox) / res).astype(np.int32)
        gy = np.rint((wy - oy) / res).astype(np.int32)
        inside = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        if not np.any(inside):
            continue
        match_score = float(np.sum(score_map[gy[inside], gx[inside]]))
        # Tiny prior toward odometry breaks ties in open corridors without overriding real wall matches.
        prior = 0.08 * (((cx - pred_x) / step_m) ** 2 + ((cy - pred_y) / step_m) ** 2)
        prior += 0.05 * ((cyaw - pred_yaw) / yaw_step_rad) ** 2
        total = match_score - prior
        if total > best_score:
            best_score = total
            best_pose = (cx, cy, cyaw)

    slip_detected = False
    if prev_pose is not None:
        odom_step = math.hypot(pred_x - prev_pose[0], pred_y - prev_pose[1])
        match_step = math.hypot(best_pose[0] - prev_pose[0], best_pose[1] - prev_pose[1])
        if odom_step > 0.015 and match_step < 0.008 and math.hypot(best_pose[0] - pred_x, best_pose[1] - pred_y) > 0.012:
            slip_detected = True

    return best_pose[0], best_pose[1], best_pose[2], True, slip_detected


class NavStateMachine:
    """Testable autonomous navigation decision engine for unit_0."""

    def __init__(self, enabled: bool = True, stall_cycles: int = 18):
        self.enabled = bool(enabled)
        self.stall_cycles = int(stall_cycles)
        self.state = "INIT"
        self.target_note = "none"

        self.avoid_hold_ticks = 0
        self.avoid_turn_dir = 1.0
        self.recovery_phase = None   # None, "FLIPPER_PUSH", "REVERSE", "PIVOT", "TIP_ROCK"
        self.recovery_ticks = 0
        self.recovery_turn_dir = 1.0
        self.recovery_cooldown = 0
        self.stuck_count = 0
        self.tip_recovery_ticks = 0
        self.tip_count = 0

        self._forward_ticks = 0
        self._scan_history = deque(maxlen=max(4, stall_cycles + 2))
        self._odom_history = deque(maxlen=max(4, stall_cycles + 2))

    def set_enabled(self, enabled: bool):
        self.enabled = bool(enabled)
        if not self.enabled:
            self.recovery_phase = None
            self.recovery_ticks = 0
            self.avoid_hold_ticks = 0
            self.tip_recovery_ticks = 0
            self._forward_ticks = 0
            self._scan_history.clear()
            self._odom_history.clear()

    def _reset_stall_window(self):
        self._forward_ticks = 0
        self._scan_history.clear()
        self._odom_history.clear()

    def _check_stall(self, scan_sig, odom_xy) -> bool:
        """Detect forward stall OR wheel-slip (odom advancing while LiDAR view stays frozen)."""
        if self.recovery_cooldown > 0 or scan_sig is None or odom_xy is None:
            return False
        self._forward_ticks += 1
        self._scan_history.append(scan_sig)
        self._odom_history.append(odom_xy)
        if self._forward_ticks < self.stall_cycles or len(self._scan_history) < self.stall_cycles:
            return False

        old_sig = self._scan_history[0]
        new_sig = self._scan_history[-1]
        diffs = [abs(a - b) for a, b in zip(old_sig, new_sig) if math.isfinite(a) and math.isfinite(b)]
        if not diffs:
            return False
        median_range_change = float(np.median(diffs))
        if median_range_change < 0.04:
            return True
        # Real physical movement occurred; decay stuck counter.
        if median_range_change > 0.10:
            self.stuck_count = 0
        return False

    def step(
        self,
        *,
        has_sensors: bool,
        pos_x: float,
        front_min: float,
        cloud_front_min: float,
        left_avg: float,
        right_avg: float,
        slope_deg: float,
        nearest_krail_m,
        overhead_bar_m,
        detections,
        scan_signature=None,
        odom_xy=None,
        slip_flag: bool = False,
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
        image_width: float = 640.0,
    ):
        """Run one navigation cycle with closed-loop roll/pitch/stall flipper recovery.

        Returns dict:
          state, linear_x, angular_z, flipper_front_up, flipper_rear_up,
          target_note, stabilization_mode
        """
        if not self.enabled:
            self.state = "MANUAL"
            return {
                "state": self.state,
                "linear_x": 0.0,
                "angular_z": 0.0,
                "flipper_front_up": 0.0,
                "flipper_rear_up": 0.0,
                "target_note": self.target_note,
                "stabilization_mode": "manual",
            }

        if not has_sensors:
            self.state = "INIT_WAIT_SENSORS"
            return {
                "state": self.state,
                "linear_x": 0.0,
                "angular_z": 0.0,
                "flipper_front_up": 0.0,
                "flipper_rear_up": 0.0,
                "target_note": "waiting_sensors",
                "stabilization_mode": "waiting",
            }

        if self.recovery_cooldown > 0:
            self.recovery_cooldown -= 1

        roll_deg = abs(math.degrees(roll_rad))
        pitch_deg = math.degrees(pitch_rad)
        abs_pitch_deg = abs(pitch_deg)

        # Ignore overhead red Negotiate bars (bounding box center in upper 48% of 480px frame)
        red_near = [
            d for d in (detections or [])
            if d.get("class") == "RED_OBSTACLE"
            and d.get("distance_m") is not None
            and d["distance_m"] < 0.58
            and d.get("bbox_px")
            and len(d["bbox_px"]) == 4
            and (d["bbox_px"][1] + 0.5 * d["bbox_px"][3]) > 230
        ]
        green_seen = [
            d for d in (detections or [])
            if d.get("class") == "GREEN_TARGET" and d.get("distance_m") is not None
        ]

        if green_seen:
            gd = min(d["distance_m"] for d in green_seen)
            self.target_note = f"GREEN_TARGET@{gd:.2f}m"
        elif red_near:
            rd = min(d["distance_m"] for d in red_near)
            self.target_note = f"RED_OBSTACLE@{rd:.2f}m"
        else:
            self.target_note = "scanning"

        eff_front = min(front_min, cloud_front_min)

        def _finalize(state, vx, wz, f_up, r_up, stab_override=None, apply_att=True):
            stab = stab_override
            if apply_att:
                vx, wz, f_up, r_up, att_mode = compute_attitude_stabilization(
                    roll_rad, pitch_rad, vx, wz, f_up, r_up
                )
                if att_mode is not None:
                    stab = att_mode
            self.state = state
            return {
                "state": state,
                "linear_x": float(vx),
                "angular_z": float(wz),
                "flipper_front_up": float(f_up),
                "flipper_rear_up": float(r_up),
                "target_note": self.target_note,
                "stabilization_mode": stab or "nominal",
            }

        # Highest priority: severe roll or extreme pitch -> active flipper push-off / self-righting.
        # Stops forward drive immediately and rocks flippers down-to-retract to lever off the ground.
        if roll_deg >= ROLL_CRITICAL_DEG or abs_pitch_deg >= PITCH_CRITICAL_DEG:
            if self.tip_recovery_ticks == 0:
                self.tip_count += 1
            self.tip_recovery_ticks += 1
            self._reset_stall_window()
            # 12-tick rock cycle: push strongly down for 6 ticks, then retract slightly to reset grip
            phase = self.tip_recovery_ticks % 12
            if roll_deg >= ROLL_CRITICAL_DEG:
                if phase < 6:
                    f_cmd = FLIPPER_PUSH_DOWN - 0.12 if (self.tip_count % 2 == 1) else -0.50
                    r_cmd = -0.50 if (self.tip_count % 2 == 1) else FLIPPER_PUSH_DOWN - 0.12
                    vx = -0.25
                    wz = 0.0
                else:
                    f_cmd = FLIPPER_RECOVERY_RETRACT
                    r_cmd = FLIPPER_RECOVERY_RETRACT
                    vx = 0.0
                    # Gentle roll-relief nudge alternating direction if stuck on side
                    sign = 1.0 if roll_rad < 0.0 else -1.0
                    wz = sign * 0.45 * (1.0 if (self.tip_recovery_ticks // 12) % 2 == 0 else -1.0)
                return _finalize("TIP_RECOVERY_FLIPPERS", vx, wz, f_cmd, r_cmd, "TIP_ROCK_PUSH", apply_att=False)
            else:
                # Extreme pitch: push the dipping end down strongly and gently back out
                if pitch_deg > 0.0:  # nose dipping DOWN -> front pushes down hard
                    f_cmd = max(-0.90, FLIPPER_PUSH_DOWN - 0.16)
                    r_cmd = FLIPPER_RECOVERY_RETRACT if phase < 6 else 0.05
                    vx = -0.28
                else:  # nose tilted UP (wheelie / backward tip) -> rear pushes down hard
                    f_cmd = FLIPPER_TOUCH_DOWN if phase < 6 else 0.0
                    r_cmd = max(-0.90, FLIPPER_PUSH_DOWN - 0.16)
                    vx = 0.18
                return _finalize("TIP_RECOVERY_FLIPPERS", vx, 0.0, f_cmd, r_cmd, "PITCH_RECOVERY_PUSH", apply_att=False)
        else:
            self.tip_recovery_ticks = 0

        # Active stall/slip/high-centering recovery sequence takes precedence until complete
        if self.recovery_phase == "FLIPPER_PUSH":
            self.recovery_ticks -= 1
            # Alternate firm down-push & slight retract to free a high-centered belly or K-Rail snag
            push_deep = (self.recovery_ticks % 4) >= 2
            f_cmd = FLIPPER_PUSH_DOWN if push_deep else FLIPPER_BRACE_DOWN
            r_cmd = FLIPPER_BRACE_DOWN if push_deep else FLIPPER_PUSH_DOWN
            if self.recovery_ticks <= 0:
                self.recovery_phase = "REVERSE"
                self.recovery_ticks = 7
            return _finalize("STALL_RECOVERY_FLIPPER_PUSH", RAW_REVERSE_SPEED * 0.65, 0.0, f_cmd, r_cmd, "HIGH_CENTER_PUSH")

        if self.recovery_phase == "REVERSE":
            self.recovery_ticks -= 1
            if self.recovery_ticks <= 0:
                self.recovery_phase = "PIVOT"
                self.recovery_ticks = 8
            return _finalize("STALL_RECOVERY_BACK", RAW_REVERSE_SPEED, 0.0, FLIPPER_BRACE_DOWN, FLIPPER_BRACE_DOWN, "STALL_BACK_BRACE")

        if self.recovery_phase == "PIVOT":
            self.recovery_ticks -= 1
            if self.recovery_ticks <= 0:
                self.recovery_phase = None
                self.recovery_cooldown = 15
                self._reset_stall_window()
            return _finalize(
                "STALL_RECOVERY_TURN", 0.0, self.recovery_turn_dir * RAW_TURN_RECOVERY,
                FLIPPER_TOUCH_DOWN, FLIPPER_TOUCH_DOWN, "STALL_PIVOT_BRACE"
            )

        # Moderate lateral roll: immediately brake and deploy wide outrigger flippers
        if roll_deg >= ROLL_BRACE_DEG:
            self._reset_stall_window()
            gentle_v = 0.14 if eff_front > 0.35 else -0.14
            # Very gentle turn damping; do NOT snap-turn while rolled!
            gentle_w = max(-0.45, min(0.45, 0.25 * (left_avg - right_avg)))
            return _finalize("ANTI_TIP_BRACE", gentle_v, gentle_w, FLIPPER_BRACE_DOWN, FLIPPER_BRACE_DOWN)

        # Check active wall-avoidance hold timer to avoid left/right oscillation
        if self.avoid_hold_ticks > 0:
            self.avoid_hold_ticks -= 1
            if eff_front < 0.45 or self.avoid_hold_ticks > 0:
                self._reset_stall_window()
                return _finalize(
                    "AVOID_WALL",
                    -0.15 if eff_front < 0.30 else 0.0,
                    self.avoid_turn_dir * RAW_TURN_AVOID,
                    FLIPPER_TOUCH_DOWN,
                    FLIPPER_TOUCH_DOWN,
                )

        # Main navigation state machine
        stalled = slip_flag and self._forward_ticks >= 4
        if not stalled and self.state in ("EXPLORE_SLAM", "CLIMB_15DEG_RAMP", "CROSS_KRAIL_10CM", "AVOID_PINCH_POINT"):
            stalled = self._check_stall(scan_signature, odom_xy)

        if stalled:
            self.stuck_count += 1
            # Pick wider corridor initially, alternating direction on repeated stalls
            base_dir = 1.0 if left_avg >= right_avg else -1.0
            self.recovery_turn_dir = base_dir if (self.stuck_count % 2 == 1) else -base_dir
            self.recovery_phase = "FLIPPER_PUSH"
            self.recovery_ticks = 6
            self._reset_stall_window()
            return _finalize(
                "STALL_RECOVERY_FLIPPER_PUSH",
                RAW_REVERSE_SPEED * 0.65,
                0.0,
                FLIPPER_PUSH_DOWN,
                FLIPPER_BRACE_DOWN,
                "HIGH_CENTER_PUSH",
            )

        overhead_close = overhead_bar_m is not None and overhead_bar_m < 0.65

        if pos_x > 2.25 and green_seen and min(d["distance_m"] for d in green_seen) < 0.75:
            self._reset_stall_window()
            return _finalize("GOAL_GREEN_SCAN", 0.0, RAW_TURN_GOAL_SCAN, 0.0, 0.0)

        if cloud_front_min < 0.32 or front_min < 0.26:
            self.avoid_turn_dir = 1.0 if left_avg >= right_avg else -1.0
            self.avoid_hold_ticks = 6
            self._reset_stall_window()
            return _finalize(
                "AVOID_WALL", -0.15, self.avoid_turn_dir * RAW_TURN_AVOID,
                FLIPPER_TOUCH_DOWN, FLIPPER_TOUCH_DOWN
            )

        if red_near and not overhead_close and eff_front < 0.58:
            closest = min(red_near, key=lambda d: d["distance_m"])
            bx, _, bw, _ = closest["bbox_px"]
            cx = bx + 0.5 * bw
            if abs(cx - 0.5 * image_width) > 30.0:
                # Obstacle visibly left -> steer right (-1), right -> steer left (+1)
                turn_dir = -1.0 if cx < 0.5 * image_width else 1.0
            else:
                turn_dir = 1.0 if left_avg >= right_avg else -1.0
            return _finalize(
                "AVOID_PINCH_POINT", 0.30, turn_dir * RAW_TURN_PINCH,
                FLIPPER_TOUCH_DOWN, FLIPPER_TOUCH_DOWN
            )

        if nearest_krail_m is not None and nearest_krail_m < 0.55:
            # Lift front flippers slightly to catch the K-Rail wedge while bracing rear slightly down
            # so longitudinal support polygon stays wide during entry.
            turn_bias = max(-0.35, min(0.35, 0.45 * (left_avg - right_avg)))
            return _finalize("CROSS_KRAIL_10CM", RAW_DRIVE_SPEED * 0.90, turn_bias, 0.42, FLIPPER_TOUCH_DOWN)

        if abs(slope_deg) > 6.0 or abs_pitch_deg >= PITCH_SUPPORT_DEG:
            # Keep turning gentle on slopes so the rover does not roll sideways on a ramp crest!
            turn_bias = max(-0.35, min(0.35, 0.45 * (left_avg - right_avg)))
            f_nom = 0.22 if slope_deg > 6.0 and abs_pitch_deg < PITCH_SUPPORT_DEG else 0.0
            r_nom = FLIPPER_TOUCH_DOWN
            return _finalize("CLIMB_15DEG_RAMP", RAW_DRIVE_SPEED * 0.92, turn_bias, f_nom, r_nom)

        turn_bias = max(-0.90, min(0.90, 0.75 * (left_avg - right_avg)))
        return _finalize("EXPLORE_SLAM", RAW_DRIVE_SPEED, turn_bias, 0.0, 0.0)
