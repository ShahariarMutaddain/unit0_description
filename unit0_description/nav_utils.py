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

# Drive & flipper wheel physical dimensions (verified against unit_0_gazebo.urdf)
MAIN_WHEEL_RADIUS_M = 0.035
FLIPPER_WHEEL_RADIUS_M = 0.0245
MAIN_TRACK_SEPARATION_M = 0.160
FLIPPER_TRACK_SEPARATION_M = 0.255   # flippers mounted at y = ±0.1275 m
MAX_FLIPPER_WHEEL_RAD_S = 18.5       # covers outer flipper wheel at 40% PWM max v+w

# Full-scale raw velocity commands (scaled by 0.40 inside pwm_limiter_node.py)
RAW_DRIVE_SPEED = 0.722       # -> 0.289 m/s @ 40% PWM
RAW_REVERSE_SPEED = -0.38     # -> -0.152 m/s @ 40% PWM (gentle backup, prevents violent pitching)
RAW_MAX_ANGULAR = 3.00        # -> 1.20 rad/s @ 40% PWM (matches DiffDrive max_angular_velocity)
RAW_TURN_AVOID = 1.65         # -> 0.66 rad/s @ 40% PWM (gentle to prevent sideways snap-tipping)
RAW_TURN_RECOVERY = 1.45      # -> 0.58 rad/s @ 40% PWM
RAW_TURN_PINCH = 1.35         # -> 0.54 rad/s @ 40% PWM
RAW_TURN_ALIGN = 1.25         # -> 0.50 rad/s @ 40% PWM (smooth turnaround pivot)
RAW_TURN_GOAL_SCAN = 0.80     # kept for backwards compatibility

# Closed-loop roll/pitch stability thresholds (degrees)
ROLL_CAUTION_DEG = 10.0
ROLL_BRACE_DEG = 16.0
ROLL_CRITICAL_DEG = 28.0
PITCH_SUPPORT_DEG = 8.0
PITCH_STEEP_DEG = 20.0
PITCH_CRITICAL_DEG = 30.0

# Flipper posture presets in user convention (+ = tips UP, - = tips DOWN against ground).
# Verified against unit_0_gazebo.urdf (pivot z=0.042, wheel bottom z=0.007, track box half-h=0.0245, L=0.0987):
#   +0.22 rad (+12.6 deg): tips UP ~34 mm above ground (smooth climbing ski, clears steps without vaulting)
#    0.00 rad (  0.0 deg): bottom sits 10.5 mm above ground (clean travel, zero drag)
#   -0.10 rad ( -5.7 deg): bottom kisses the wheel ground plane (~0 mm below -> all 4 drive wheels stay planted!)
#   -0.14 rad ( -8.0 deg): light ground touch (~5 mm below wheel plane)
#   -0.32 rad (-18.3 deg): firm outrigger brace (~19 mm below wheels at y=±0.1275 m)
#   -0.46 rad (-26.4 deg): moderate push-off (~31 mm below wheels) for stuck/tip recovery without catapulting
FLIPPER_SKI_UP = 0.22
FLIPPER_KISS_GROUND = -0.10
FLIPPER_TOUCH_DOWN = -0.14
FLIPPER_BRACE_DOWN = -0.32
FLIPPER_PUSH_DOWN = -0.46
FLIPPER_RECOVERY_RETRACT = -0.12

FRONT_JOINT_LOWER = -1.570  # +90 deg tips UP  (Rev_CrossShaft_Front URDF lower=-1.570796)
FRONT_JOINT_UPPER = 1.047   # -60 deg tips DOWN (Rev_CrossShaft_Front URDF upper=+1.047198)
REAR_JOINT_LOWER = -1.047   # -60 deg tips DOWN (Rev_CrossShaft_Rear URDF lower=-1.047198)
REAR_JOINT_UPPER = 1.570    # +90 deg tips UP   (Rev_CrossShaft_Rear URDF upper=+1.570796)

# Arena waypoints in odom-initialized SLAM map frame.
# Launch spawns unit_0 at world (0.0, -0.40, yaw=0.0) -> map/odom (0.0, 0.0, 0.0).
LANE_A_CENTER_Y = 0.00          # world y = -0.40
LANE_B_CENTER_Y = 0.80          # world y = +0.40
GREEN_TURN_X_MIN = 2.72         # divider ends at x=2.40; rover diagonal radius is 0.237 m
GREEN_TURN_X_TARGET = 2.78      # midway between divider (2.40) and goal_red_pinch (3.153)
GREEN_TURN_X_MAX = 2.94         # keeps >0.21 m margin west of goal_red_pinch_1/2
LANE_B_EXIT_X = 0.45            # safely west of divider end (x=0.60)
RETURN_TARGET_XY = (0.00, 0.40) # Blue Start/End bay yellow marker center (world 0.0, 0.0)


def wrap_angle(angle_rad: float) -> float:
    """Normalize an angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def level_point_cloud(pts: np.ndarray, roll_rad: float = 0.0, pitch_rad: float = 0.0) -> np.ndarray:
    """Rotate sensor-frame XYZ points by R_y(pitch) @ R_x(roll) into gravity-aligned frame.

    Keeps the rover's current heading (+X forward, +Y left, +Z up) while removing
    chassis pitch/roll so descending a 15-deg ramp does not make the flat bay floor
    look like a vertical wall ahead of the robot.
    """
    if pts is None or pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)
    if abs(roll_rad) < 1e-4 and abs(pitch_rad) < 1e-4:
        return pts

    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]

    y1 = cr * y - sr * z
    z1 = sr * y + cr * z
    x2 = cp * x + sp * z1
    z2 = -sp * x + cp * z1
    return np.column_stack((x2, y1, z2)).astype(np.float32, copy=False)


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


def compute_flipper_wheel_velocities(linear_x: float, angular_z: float):
    """Compute linear-velocity-matched flipper wheel angular speeds (rad/s).

    Returns (omega_left, omega_right) for Rev_Flipper_Wheel_* joints (axis +Y),
    matching the ground speed at the flipper track centerline (y = ±0.1275 m) so
    the smaller flipper wheels (r=0.0245 m) roll in sync with the larger main
    wheels (r=0.0350 m) without dragging or fighting during climbs or turns.
    """
    v_l = float(linear_x) - 0.5 * float(angular_z) * FLIPPER_TRACK_SEPARATION_M
    v_r = float(linear_x) + 0.5 * float(angular_z) * FLIPPER_TRACK_SEPARATION_M
    w_l = max(-MAX_FLIPPER_WHEEL_RAD_S, min(MAX_FLIPPER_WHEEL_RAD_S, v_l / FLIPPER_WHEEL_RADIUS_M))
    w_r = max(-MAX_FLIPPER_WHEEL_RAD_S, min(MAX_FLIPPER_WHEEL_RAD_S, v_r / FLIPPER_WHEEL_RADIUS_M))
    return w_l, w_r


def compute_attitude_stabilization(
    roll_rad: float,
    pitch_rad: float,
    linear_x: float,
    angular_z: float,
    front_up: float,
    rear_up: float,
):
    """Apply smooth closed-loop roll/pitch flipper support and anti-tip velocity damping.

    Conventions (verified against unit_0_gazebo.urdf and quat_to_rpy):
      - roll_rad  > 0: right side (-Y) dips down; roll_rad < 0: left side (+Y) dips down.
      - pitch_rad > 0: nose (+X) dips down (downhill / nose-dive).
      - pitch_rad < 0: nose (+X) tilts up (uphill / wheelie).
      - flipper_*_up > 0: tips UP; flipper_*_up < 0: tips DOWN into the floor/ramp to brace.

    On normal 15-deg ramps (|pitch| <= 20 deg), flippers stay close to the wheel plane
    so all 4 driven wheels keep traction instead of being levered off the deck or vaulted
    over crests. Deeper bracing engages progressively past 20 deg pitch or 16 deg roll.

    Returns (linear_x, angular_z, front_up, rear_up, mode_tag).
    """
    roll_deg = abs(math.degrees(roll_rad))
    pitch_deg = math.degrees(pitch_rad)
    abs_pitch_deg = abs(pitch_deg)
    mode = None

    # 1. Pitch support on slopes / crests (smooth, wheel-keeping bracing)
    if pitch_deg <= -PITCH_SUPPORT_DEG:
        if abs_pitch_deg <= PITCH_STEEP_DEG:
            # Normal uphill climb (e.g. 15-deg ramp): kiss rear ground lightly to prevent wheelie
            # without levering rear drive wheels off the deck; keep front up as climbing ski.
            t = (abs_pitch_deg - PITCH_SUPPORT_DEG) / max(1.0, PITCH_STEEP_DEG - PITCH_SUPPORT_DEG)
            rear_target = FLIPPER_KISS_GROUND - 0.08 * t      # -0.10 .. -0.18 rad
            front_cap = 0.24 - 0.06 * t                       # +0.24 .. +0.18 rad (smooth ski!)
        else:
            # Steep crest / near-wheelie (>20 deg): deploy rear deeper as anti-flip tail brace
            t = min(1.0, (abs_pitch_deg - PITCH_STEEP_DEG) / max(1.0, PITCH_CRITICAL_DEG - PITCH_STEEP_DEG))
            rear_target = -0.18 - 0.18 * t                    # -0.18 .. -0.36 rad
            front_cap = 0.18 - 0.12 * t                       # +0.18 .. +0.06 rad
            if linear_x > 0.0:
                linear_x *= (0.85 - 0.22 * t)
        rear_up = min(rear_up, rear_target)
        front_up = min(front_up, front_cap)
        mode = "PITCH_UP_BRACE"
    elif pitch_deg >= PITCH_SUPPORT_DEG:
        if pitch_deg <= PITCH_STEEP_DEG:
            # Normal downhill descent (-15 deg ramp): light front catch to keep drive wheels planted
            # and maintain clearance under overhead Negotiate bars.
            t = (pitch_deg - PITCH_SUPPORT_DEG) / max(1.0, PITCH_STEEP_DEG - PITCH_SUPPORT_DEG)
            front_target = FLIPPER_KISS_GROUND - 0.06 * t     # -0.10 .. -0.16 rad
            rear_cap = 0.08
        else:
            # Steep crest exit / nose-dive (>20 deg): firm front catch & slow down smoothly
            t = min(1.0, (pitch_deg - PITCH_STEEP_DEG) / max(1.0, PITCH_CRITICAL_DEG - PITCH_STEEP_DEG))
            front_target = -0.16 - 0.20 * t                   # -0.16 .. -0.36 rad
            rear_cap = 0.04
            if linear_x > 0.0:
                linear_x *= (0.80 - 0.25 * t)
        front_up = min(front_up, front_target)
        rear_up = min(rear_up, rear_cap)
        mode = "PITCH_DOWN_BRACE"

    # 2. Lateral roll damping and outrigger flipper deployment
    if roll_deg >= ROLL_BRACE_DEG:
        severity = min(1.0, (roll_deg - ROLL_BRACE_DEG) / max(1.0, ROLL_CRITICAL_DEG - ROLL_BRACE_DEG))
        brace = FLIPPER_BRACE_DOWN - 0.12 * severity
        front_up = min(front_up, brace)
        rear_up = min(rear_up, brace)
        v_scale = max(0.20, 0.40 * (1.0 - 0.5 * severity))
        if abs(linear_x) > 0.0:
            linear_x *= v_scale
        angular_z = max(-0.55, min(0.55, angular_z * 0.25))
        mode = "ANTI_TIP_BRACE"
    elif roll_deg >= ROLL_CAUTION_DEG:
        t = (roll_deg - ROLL_CAUTION_DEG) / max(1.0, ROLL_BRACE_DEG - ROLL_CAUTION_DEG)
        linear_x *= (1.0 - 0.40 * t)
        angular_z *= (1.0 - 0.50 * t)
        front_up = min(front_up, FLIPPER_TOUCH_DOWN - 0.10 * t)
        rear_up = min(rear_up, FLIPPER_TOUCH_DOWN - 0.10 * t)
        if mode is None:
            mode = "ROLL_CAUTION"

    # Clamp flippers strictly inside URDF user-convention envelope [-1.00, +1.50]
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
    """Return subset of 3D lidar points belonging to vertical walls/barriers.

    Expects gravity-aligned points (use `level_point_cloud` when chassis roll/pitch
    is non-zero) so descending ramps do not alias flat floor hits into the wall band.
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
    """Analyze forward terrain corridor in (ideally gravity-aligned) lidar frame.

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

    ov_mask = (roi[:, 0] > 0.20) & (z_ground_rel >= OVERHEAD_BAR_MIN_Z_M) & (z_ground_rel <= OVERHEAD_BAR_MAX_Z_M)
    if has_plane:
        ov_mask &= (z_ground_rel - (a * roi[:, 0] + b)) > 0.08
    overhead = roi[ov_mask]
    overhead_m = float(np.min(overhead[:, 0])) if overhead.shape[0] >= 3 else None

    if nearest_krail_m is not None and nearest_krail_m < 0.55:
        flipper_rec = f"CLIMB_APPROACH (+{FLIPPER_SKI_UP:.2f} rad UP)"
    elif abs(slope_deg) > 6.0:
        flipper_rec = f"RAMP_SUPPORT (+{FLIPPER_SKI_UP:.2f} rad)"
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
    jumps ahead by > 0.045 m while the LiDAR sees unchanged walls) snaps back to
    the true stationary pose without false-triggering on normal 10 Hz motion
    (~0.029 m per frame at 40% PWM on a 0.05 m grid).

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
        # Require odom_step > 0.045 m so normal 0.029 m/frame steps on a 0.05 m grid never false-trigger slip
        if odom_step > 0.045 and match_step < 0.008 and math.hypot(best_pose[0] - pred_x, best_pose[1] - pred_y) > 0.030:
            slip_detected = True

    return best_pose[0], best_pose[1], best_pose[2], True, slip_detected


class NavStateMachine:
    """Deterministic, SLAM-pose-guided full-round autonomous navigation engine for unit_0.

    Mission phases (odom-initialized map frame; spawn (0, 0) = world (0, -0.40)):
      1. LANE_A_OUTBOUND      : Blue Start -> Lane A ramp -> crest K-Rail -> Green bay (x >= 2.72)
      2. TURNAROUND_TO_LANE_B : Pivot north cleanly inside Green bay (x in [2.40, 3.15]), cross to Lane B (y >= 0.72), align west (yaw ~ pi)
      3. LANE_B_RETURN        : Drive west through Lane B (K-Rails + red V-pinch blocks) into Blue bay (x <= 0.45)
      4. RETURN_TO_START      : Drive smoothly to Blue bay center yellow marker (0.00, 0.40)
      5. ROUND_COMPLETE       : Clean stop (v=0, w=0, flippers neutral), latched until reset_round()
    """

    def __init__(
        self,
        enabled: bool = True,
        stall_cycles: int = 28,
        slip_debounce_ticks: int = 6,
        lane_a_y: float = LANE_A_CENTER_Y,
        lane_b_y: float = LANE_B_CENTER_Y,
        green_turn_x_min: float = GREEN_TURN_X_MIN,
        green_turn_x_target: float = GREEN_TURN_X_TARGET,
        green_turn_x_max: float = GREEN_TURN_X_MAX,
        lane_b_exit_x: float = LANE_B_EXIT_X,
        return_target_xy=RETURN_TARGET_XY,
        goal_tol_m: float = 0.22,
    ):
        self.enabled = bool(enabled)
        self.stall_cycles = max(4, int(stall_cycles))
        self.slip_debounce_ticks = max(2, int(slip_debounce_ticks))

        self.lane_a_y = float(lane_a_y)
        self.lane_b_y = float(lane_b_y)
        self.green_turn_x_min = float(green_turn_x_min)
        self.green_turn_x_target = float(green_turn_x_target)
        self.green_turn_x_max = float(green_turn_x_max)
        self.lane_b_exit_x = float(lane_b_exit_x)
        self.return_target_xy = (float(return_target_xy[0]), float(return_target_xy[1]))
        self.goal_tol_m = float(goal_tol_m)

        self.state = "INIT"
        self.phase = "LANE_A_OUTBOUND"
        self.turn_subphase = None  # None, "BACK_CLEAR_PINCH", "TURN_TO_NORTH", "CROSS_GREEN_BAY", "ALIGN_TO_LANE_B"
        self.round_complete = False
        self.green_bay_visited = False
        self.elapsed_s = 0.0
        self.target_note = "none"

        self.avoid_hold_ticks = 0
        self.avoid_turn_dir = 1.0
        self.recovery_phase = None   # None, "FLIPPER_PUSH", "REVERSE", "PIVOT"
        self.recovery_ticks = 0
        self.recovery_turn_dir = 1.0
        self.recovery_cooldown = 0
        self.stuck_count = 0
        self.tip_recovery_ticks = 0
        self.tip_count = 0
        self._turn_backup_ticks = 0

        self._slip_streak = 0
        self._forward_ticks = 0
        self._scan_history = deque(maxlen=max(4, self.stall_cycles + 2))
        self._odom_history = deque(maxlen=max(4, self.stall_cycles + 2))

    def reset_round(self):
        """Reset mission progress back to the start of Lane A."""
        self.phase = "LANE_A_OUTBOUND"
        self.turn_subphase = None
        self.round_complete = False
        self.green_bay_visited = False
        self.elapsed_s = 0.0
        self.avoid_hold_ticks = 0
        self.recovery_phase = None
        self.recovery_ticks = 0
        self.recovery_cooldown = 0
        self.stuck_count = 0
        self.tip_recovery_ticks = 0
        self._turn_backup_ticks = 0
        self._slip_streak = 0
        self._reset_stall_window()

    def set_enabled(self, enabled: bool):
        self.enabled = bool(enabled)
        if not self.enabled:
            self.recovery_phase = None
            self.recovery_ticks = 0
            self.avoid_hold_ticks = 0
            self.tip_recovery_ticks = 0
            self._slip_streak = 0
            self._reset_stall_window()

    def _reset_stall_window(self):
        self._forward_ticks = 0
        self._scan_history.clear()
        self._odom_history.clear()

    def _check_stall(self, scan_sig, odom_xy) -> bool:
        """Detect genuine forward stall (LiDAR view stays frozen across stall_cycles)."""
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
        if median_range_change < 0.035:
            return True
        if median_range_change > 0.09:
            self.stuck_count = 0
        return False

    @staticmethod
    def _pivot_cmd(yaw_err: float, max_turn: float = RAW_TURN_ALIGN, min_turn: float = 0.50) -> float:
        w = max(-max_turn, min(max_turn, 1.8 * yaw_err))
        if abs(w) < min_turn and abs(yaw_err) > 0.05:
            w = min_turn if yaw_err >= 0.0 else -min_turn
        return w

    def _enter_turnaround(self, pos_x: float):
        self.phase = "TURNAROUND_TO_LANE_B"
        self.green_bay_visited = True
        self.avoid_hold_ticks = 0
        self._turn_backup_ticks = 0
        self._reset_stall_window()
        if pos_x > self.green_turn_x_max:
            self.turn_subphase = "BACK_CLEAR_PINCH"
        else:
            self.turn_subphase = "TURN_TO_NORTH"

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
        pos_y: float = 0.0,
        yaw_rad: float = 0.0,
        dt: float = 0.10,
    ):
        """Run one navigation cycle with smooth attitude bracing and full-round state tracking.

        Returns dict:
          state, phase, round_complete, elapsed_s, linear_x, angular_z,
          flipper_front_up, flipper_rear_up, target_note, stabilization_mode
        """
        if not self.enabled:
            self.state = "MANUAL"
            return {
                "state": self.state,
                "phase": self.phase,
                "round_complete": self.round_complete,
                "elapsed_s": round(self.elapsed_s, 1),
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
                "phase": self.phase,
                "round_complete": self.round_complete,
                "elapsed_s": round(self.elapsed_s, 1),
                "linear_x": 0.0,
                "angular_z": 0.0,
                "flipper_front_up": 0.0,
                "flipper_rear_up": 0.0,
                "target_note": "waiting_sensors",
                "stabilization_mode": "waiting",
            }

        if not self.round_complete:
            self.elapsed_s += max(0.0, float(dt))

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
                "phase": self.phase,
                "round_complete": self.round_complete,
                "elapsed_s": round(self.elapsed_s, 1),
                "linear_x": float(vx),
                "angular_z": float(wz),
                "flipper_front_up": float(f_up),
                "flipper_rear_up": float(r_up),
                "target_note": self.target_note,
                "stabilization_mode": stab or "nominal",
            }

        # Latched clean stop once the entire round is finished.
        if self.phase == "ROUND_COMPLETE" or self.round_complete:
            self.phase = "ROUND_COMPLETE"
            self.round_complete = True
            self.target_note = f"done@{self.elapsed_s:.1f}s"
            self._reset_stall_window()
            return _finalize("ROUND_COMPLETE", 0.0, 0.0, 0.0, 0.0, "complete", apply_att=False)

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
            if pos_x > 2.25:
                self.green_bay_visited = True
        elif red_near:
            rd = min(d["distance_m"] for d in red_near)
            self.target_note = f"RED_OBSTACLE@{rd:.2f}m"
        else:
            self.target_note = "scanning"

        eff_front = min(front_min, cloud_front_min)

        # Track debounced wheel-slip streak (only while actively driving forward outside cooldown).
        if slip_flag and self.recovery_cooldown == 0 and self.recovery_phase is None:
            self._slip_streak += 1
        else:
            self._slip_streak = max(0, self._slip_streak - 1)

        # 1. Highest priority: severe roll or extreme pitch -> active controlled recovery.
        if roll_deg >= ROLL_CRITICAL_DEG or abs_pitch_deg >= PITCH_CRITICAL_DEG:
            if self.tip_recovery_ticks == 0:
                self.tip_count += 1
            self.tip_recovery_ticks += 1
            self._reset_stall_window()
            phase_tick = self.tip_recovery_ticks % 12
            if roll_deg >= ROLL_CRITICAL_DEG:
                if phase_tick < 6:
                    f_cmd = FLIPPER_PUSH_DOWN - 0.10 if (self.tip_count % 2 == 1) else FLIPPER_BRACE_DOWN
                    r_cmd = FLIPPER_BRACE_DOWN if (self.tip_count % 2 == 1) else FLIPPER_PUSH_DOWN - 0.10
                    vx = -0.18
                    wz = 0.0
                else:
                    f_cmd = FLIPPER_RECOVERY_RETRACT
                    r_cmd = FLIPPER_RECOVERY_RETRACT
                    vx = 0.0
                    sign = 1.0 if roll_rad < 0.0 else -1.0
                    wz = sign * 0.45 * (1.0 if (self.tip_recovery_ticks // 12) % 2 == 0 else -1.0)
                return _finalize("TIP_RECOVERY_FLIPPERS", vx, wz, f_cmd, r_cmd, "TIP_ROCK_PUSH", apply_att=False)
            else:
                if pitch_deg > 0.0:  # nose dipping DOWN -> front braces down moderately, gentle reverse
                    f_cmd = max(-0.56, FLIPPER_PUSH_DOWN)
                    r_cmd = FLIPPER_RECOVERY_RETRACT if phase_tick < 6 else 0.05
                    vx = -0.20
                else:  # nose pitched UP (wheelie) -> STOP forward drive so wheels don't keep wheelie alive!
                    f_cmd = 0.0 if phase_tick < 6 else 0.08
                    r_cmd = max(-0.52, FLIPPER_PUSH_DOWN)
                    vx = 0.0
                return _finalize("TIP_RECOVERY_FLIPPERS", vx, 0.0, f_cmd, r_cmd, "PITCH_RECOVERY_PUSH", apply_att=False)
        else:
            self.tip_recovery_ticks = 0

        # 2. Active stall recovery sequence (runs to completion with cooldown & escalation).
        if self.recovery_phase == "FLIPPER_PUSH":
            self.recovery_ticks -= 1
            push_deep = (self.recovery_ticks % 4) >= 2
            f_cmd = FLIPPER_PUSH_DOWN if push_deep else FLIPPER_BRACE_DOWN
            r_cmd = FLIPPER_BRACE_DOWN if push_deep else FLIPPER_PUSH_DOWN
            if self.recovery_ticks <= 0:
                self.recovery_phase = "REVERSE"
                self.recovery_ticks = 6
            return _finalize("STALL_RECOVERY_FLIPPER_PUSH", RAW_REVERSE_SPEED * 0.55, 0.0, f_cmd, r_cmd, "HIGH_CENTER_PUSH")

        if self.recovery_phase == "REVERSE":
            self.recovery_ticks -= 1
            if self.recovery_ticks <= 0:
                self.recovery_phase = "PIVOT"
                self.recovery_ticks = 7
            # Keep flippers gently touching down (not deeply levered!) while backing off a bump
            return _finalize("STALL_RECOVERY_BACK", RAW_REVERSE_SPEED, 0.0, FLIPPER_KISS_GROUND, FLIPPER_KISS_GROUND, "STALL_BACK_BRACE")

        if self.recovery_phase == "PIVOT":
            self.recovery_ticks -= 1
            if self.recovery_ticks <= 0:
                self.recovery_phase = None
                self.recovery_cooldown = min(55, 25 + 10 * min(self.stuck_count, 3))
                self._slip_streak = 0
                self._reset_stall_window()
            return _finalize(
                "STALL_RECOVERY_TURN", 0.0, self.recovery_turn_dir * RAW_TURN_RECOVERY,
                FLIPPER_KISS_GROUND, FLIPPER_KISS_GROUND, "STALL_PIVOT_BRACE"
            )

        # 3. Moderate lateral roll: brake and deploy wide outrigger flippers
        if roll_deg >= ROLL_BRACE_DEG:
            self._reset_stall_window()
            gentle_v = 0.14 if eff_front > 0.35 else 0.0
            gentle_w = max(-0.45, min(0.45, 0.25 * (left_avg - right_avg)))
            return _finalize("ANTI_TIP_BRACE", gentle_v, gentle_w, FLIPPER_BRACE_DOWN, FLIPPER_BRACE_DOWN)

        # 4. Deterministic phase transitions (evaluated BEFORE obstacle avoidance so entering the
        # Green bay transitions cleanly into turnaround instead of reversing into the divider).
        if self.phase == "LANE_A_OUTBOUND":
            if pos_x >= self.green_turn_x_min or (pos_x >= 2.52 and eff_front < 0.48):
                self._enter_turnaround(pos_x)
        elif self.phase == "LANE_B_RETURN":
            if pos_x <= self.lane_b_exit_x:
                self.phase = "RETURN_TO_START"
                self.avoid_hold_ticks = 0
                self._reset_stall_window()

        # 5. Handle Phase 2: TURNAROUND_TO_LANE_B (pivot north, cross green bay, align west)
        if self.phase == "TURNAROUND_TO_LANE_B":
            self._reset_stall_window()
            # Slightly above zero keeps outer flipper tips completely clear while turning on flat floor
            f_turn, r_turn = 0.05, 0.05

            if self.turn_subphase == "BACK_CLEAR_PINCH":
                self._turn_backup_ticks += 1
                if pos_x <= self.green_turn_x_target + 0.06 or self._turn_backup_ticks >= 25:
                    self.turn_subphase = "TURN_TO_NORTH"
                else:
                    return _finalize("TURNAROUND_CLEAR_PINCH", -0.24, 0.0, f_turn, r_turn, "turn_backup")

            if self.turn_subphase == "TURN_TO_NORTH":
                err = wrap_angle(0.5 * math.pi - yaw_rad)
                if abs(err) < 0.24:
                    self.turn_subphase = "CROSS_GREEN_BAY"
                else:
                    # Prefer turning left (+w) away from the south fence & pinch blocks on large error
                    wz = self._pivot_cmd(err if abs(err) < 2.5 else 1.0)
                    return _finalize("TURNAROUND_TO_NORTH", 0.0, wz, f_turn, r_turn, "turn_north")

            if self.turn_subphase == "CROSS_GREEN_BAY":
                if pos_y >= self.lane_b_y - 0.08 or (eff_front < 0.26 and pos_y >= self.lane_b_y - 0.22):
                    self.turn_subphase = "ALIGN_TO_LANE_B"
                else:
                    # Stay centered around x = GREEN_TURN_X_TARGET (2.78) between divider (2.40) and pinches (3.15)
                    x_corr = max(-0.45, min(0.45, 1.3 * (pos_x - self.green_turn_x_target)))
                    target_yaw = 0.5 * math.pi + x_corr
                    err = wrap_angle(target_yaw - yaw_rad)
                    if abs(err) > 0.70:
                        return _finalize("TURNAROUND_TO_NORTH", 0.0, self._pivot_cmd(err), f_turn, r_turn, "turn_north")
                    wz = max(-0.90, min(0.90, 1.3 * err))
                    vx = RAW_DRIVE_SPEED * 0.72
                    return _finalize("CROSS_GREEN_BAY", vx, wz, f_turn, r_turn, "cross_bay")

            if self.turn_subphase == "ALIGN_TO_LANE_B":
                err = wrap_angle(math.pi - yaw_rad)
                if abs(err) < 0.22:
                    self.phase = "LANE_B_RETURN"
                    self.turn_subphase = None
                    self.avoid_hold_ticks = 0
                    self._reset_stall_window()
                else:
                    wz = self._pivot_cmd(err if abs(err) < 2.5 else 1.0)
                    return _finalize("ALIGN_TO_LANE_B", 0.0, wz, f_turn, r_turn, "align_lane_b")

        # 6. Handle Phase 4: RETURN_TO_START (approach Blue bay center marker & stop cleanly)
        if self.phase == "RETURN_TO_START":
            tx, ty = self.return_target_xy
            dx = tx - pos_x
            dy = ty - pos_y
            dist = math.hypot(dx, dy)
            in_blue_center = (pos_x <= 0.08 and -0.08 <= pos_y <= 0.88)
            if dist <= self.goal_tol_m or in_blue_center:
                self.phase = "ROUND_COMPLETE"
                self.round_complete = True
                self.target_note = f"done@{self.elapsed_s:.1f}s"
                self._reset_stall_window()
                return _finalize("ROUND_COMPLETE", 0.0, 0.0, 0.0, 0.0, "complete", apply_att=False)

            goal_yaw = math.atan2(dy, dx)
            err = wrap_angle(goal_yaw - yaw_rad)
            if abs(err) > 0.45:
                self._reset_stall_window()
                return _finalize("RETURN_TO_START", 0.0, self._pivot_cmd(err, max_turn=RAW_TURN_ALIGN), 0.0, 0.0, "return_align")
            if eff_front < 0.22:
                self.avoid_turn_dir = 1.0 if left_avg >= right_avg else -1.0
                return _finalize("AVOID_WALL", 0.0, self.avoid_turn_dir * RAW_TURN_AVOID, 0.0, 0.0, "return_avoid")
            speed_scale = max(0.38, min(0.78, dist / 0.50))
            wz = max(-0.75, min(0.75, 1.2 * err))
            return _finalize("RETURN_TO_START", RAW_DRIVE_SPEED * speed_scale, wz, 0.0, 0.0, "return_home")

        # 7. Active wall-avoidance hold with hysteresis (no reverse unless bumper-close < 0.20 m!)
        if self.avoid_hold_ticks > 0:
            self.avoid_hold_ticks -= 1
            if eff_front < 0.44 or self.avoid_hold_ticks > 0:
                self._reset_stall_window()
                vx = -0.14 if eff_front < 0.20 else 0.0
                return _finalize(
                    "AVOID_WALL",
                    vx,
                    self.avoid_turn_dir * RAW_TURN_AVOID,
                    FLIPPER_KISS_GROUND,
                    FLIPPER_KISS_GROUND,
                )

        # 8. Stall detection (only during genuine forward drive states in Lane A / Lane B)
        driving_states = ("EXPLORE_SLAM", "LANE_A_OUTBOUND", "LANE_B_RETURN", "CLIMB_15DEG_RAMP", "CROSS_KRAIL_10CM", "AVOID_PINCH_POINT")
        stalled = self._slip_streak >= self.slip_debounce_ticks and self._forward_ticks >= 6
        if not stalled and self.state in driving_states:
            stalled = self._check_stall(scan_signature, odom_xy)

        if stalled:
            self.stuck_count += 1
            base_dir = 1.0 if left_avg >= right_avg else -1.0
            self.recovery_turn_dir = base_dir if (self.stuck_count % 2 == 1) else -base_dir
            self._slip_streak = 0
            self._reset_stall_window()
            # On 1st stall try gentle reverse + pivot without aggressive flipper push;
            # escalate to moderate flipper push-off only on repeated stalls (stuck_count >= 2).
            if self.stuck_count >= 2:
                self.recovery_phase = "FLIPPER_PUSH"
                self.recovery_ticks = 4
                return _finalize(
                    "STALL_RECOVERY_FLIPPER_PUSH",
                    RAW_REVERSE_SPEED * 0.55,
                    0.0,
                    FLIPPER_PUSH_DOWN,
                    FLIPPER_BRACE_DOWN,
                    "HIGH_CENTER_PUSH",
                )
            self.recovery_phase = "REVERSE"
            self.recovery_ticks = 6
            return _finalize(
                "STALL_RECOVERY_BACK",
                RAW_REVERSE_SPEED,
                0.0,
                FLIPPER_KISS_GROUND,
                FLIPPER_KISS_GROUND,
                "STALL_BACK_BRACE",
            )

        overhead_close = overhead_bar_m is not None and overhead_bar_m < 0.65

        # 9. Wall collision guard (enter < 0.28 front / < 0.32 cloud; reverse only if < 0.20 m)
        if cloud_front_min < 0.32 or front_min < 0.26:
            self.avoid_turn_dir = 1.0 if left_avg >= right_avg else -1.0
            self.avoid_hold_ticks = 7
            self._reset_stall_window()
            vx = -0.14 if eff_front < 0.20 else 0.0
            return _finalize(
                "AVOID_WALL", vx, self.avoid_turn_dir * RAW_TURN_AVOID,
                FLIPPER_KISS_GROUND, FLIPPER_KISS_GROUND
            )

        # 10. Red V-pinch obstacle avoidance (gentle forward weave, NO reverse ping-pong)
        if red_near and not overhead_close and eff_front < 0.58:
            closest = min(red_near, key=lambda d: d["distance_m"])
            bx, _, bw, _ = closest["bbox_px"]
            cx = bx + 0.5 * bw
            if abs(cx - 0.5 * image_width) > 30.0:
                turn_dir = -1.0 if cx < 0.5 * image_width else 1.0
            else:
                turn_dir = 1.0 if left_avg >= right_avg else -1.0
            return _finalize(
                "AVOID_PINCH_POINT", RAW_DRIVE_SPEED * 0.45, turn_dir * RAW_TURN_PINCH,
                0.0, 0.0
            )

        # 11. Lane heading & lateral centering for Lane A (+X) and Lane B (-X)
        if self.phase == "LANE_B_RETURN":
            y_corr = max(-0.35, min(0.35, 1.0 * (pos_y - self.lane_b_y)))
            target_yaw = wrap_angle(math.pi + y_corr)
            heading_turn = 0.85 * wrap_angle(target_yaw - yaw_rad)
            lane_state = "LANE_B_RETURN"
        else:
            y_corr = max(-0.35, min(0.35, 1.0 * (self.lane_a_y - pos_y)))
            target_yaw = y_corr
            heading_turn = 0.85 * wrap_angle(target_yaw - yaw_rad)
            lane_state = "LANE_A_OUTBOUND"

        lidar_turn = 0.40 * (left_avg - right_avg)

        # 12. K-Rail crossing: smooth ski angle (+0.22 rad front) & controlled speed (0.72x)
        if nearest_krail_m is not None and nearest_krail_m < 0.55:
            turn_bias = max(-0.35, min(0.35, heading_turn + lidar_turn))
            return _finalize("CROSS_KRAIL_10CM", RAW_DRIVE_SPEED * 0.72, turn_bias, FLIPPER_SKI_UP, FLIPPER_KISS_GROUND)

        # 13. Ramp climb / descent: gentle ski on ascent, level on descent, smooth steering
        if abs(slope_deg) > 6.0 or abs_pitch_deg >= PITCH_SUPPORT_DEG:
            turn_bias = max(-0.35, min(0.35, heading_turn + lidar_turn))
            f_nom = FLIPPER_SKI_UP if slope_deg > 6.0 and pitch_deg < PITCH_SUPPORT_DEG else 0.0
            r_nom = FLIPPER_KISS_GROUND
            return _finalize("CLIMB_15DEG_RAMP", RAW_DRIVE_SPEED * 0.82, turn_bias, f_nom, r_nom)

        turn_bias = max(-0.75, min(0.75, heading_turn + lidar_turn))
        return _finalize(lane_state, RAW_DRIVE_SPEED, turn_bias, 0.0, 0.0)
