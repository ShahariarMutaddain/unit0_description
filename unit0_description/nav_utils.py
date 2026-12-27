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
RAW_TURN_BOOST = 2.95         # -> 1.18 rad/s @ 40% PWM (yaw-stall escape pivot burst)
RAW_TURN_RECOVERY = 2.55      # -> 1.02 rad/s @ 40% PWM (breaks static scrub during recovery pivot)
RAW_TURN_AVOID = 2.35         # -> 0.94 rad/s @ 40% PWM (crisp wall-avoidance pivot)
RAW_TURN_ALIGN = 2.35         # -> 0.94 rad/s @ 40% PWM (reliable turnaround pivot past scrub friction)
RAW_TURN_ALIGN_MIN = 1.65     # -> 0.66 rad/s @ 40% PWM (minimum floor so pivot never stalls weakly)
RAW_TURN_PINCH = 1.60         # -> 0.64 rad/s @ 40% PWM (smooth forward weave around V-pinch blocks)
RAW_TURN_GOAL_SCAN = 0.80     # kept for backwards compatibility

# Closed-loop roll/pitch stability thresholds (degrees)
ROLL_CAUTION_DEG = 10.0
ROLL_BRACE_DEG = 16.0
ROLL_CRITICAL_DEG = 28.0
PITCH_SUPPORT_DEG = 8.0
PITCH_STEEP_DEG = 18.0
PITCH_CRITICAL_DEG = 32.0

# Flipper posture presets in user convention (+ = tips UP, - = tips DOWN against ground).
# Verified against unit_0_gazebo.urdf (pivot z=0.042, wheel bottom z=0.007, track box half-h=0.017,
# L=0.098736 m, driven flipper wheel R=0.0245 m, deck z=0.010 m, overhead bar bottom z=0.2575 m):
#   +0.60 rad (+34.4 deg): front UP climb / rear UP descent (matches user screenshot cmd +0.60;
#                          outer wheel top z=0.1252 m on flat -> +132.3 mm under overhead bars!)
#   -0.65 rad (-37.2 deg): rear DOWN climb / front DOWN descent (matches user screenshot cmd -0.65)
#   +0.34 rad (+19.5 deg): overhead-bar capped front UP (+156 mm clearance flat under z=0.2575 m)
#   +0.28 rad (+16.0 deg): tips UP ~46 mm above ground (flat pure-pivot lift -> cuts lateral scrub!)
#   +0.22 rad (+12.6 deg): tips UP ~34 mm above ground (gentle step/ski base)
#    0.00 rad (  0.0 deg): bottom sits 10.5 mm above ground (clean travel, zero drag)
#   -0.10 rad ( -5.7 deg): bottom kisses the wheel ground plane (~0 mm below -> all 4 drive wheels stay planted!)
#   -0.14 rad ( -8.0 deg): light ground touch (~5 mm below wheel plane)
#   -0.32 rad (-18.3 deg): firm outrigger brace (~19 mm below wheels at y=±0.1275 m)
#   -0.46 rad (-26.4 deg): moderate push-off (~31 mm below wheels) for stuck/tip recovery without catapulting
FLIPPER_STEEP_CLIMB_FRONT_UP = 0.60
FLIPPER_STEEP_CLIMB_REAR_DOWN = -0.65
FLIPPER_STEEP_DESCEND_FRONT_DOWN = -0.65
FLIPPER_STEEP_DESCEND_REAR_UP = 0.60
FLIPPER_STEEP_SKI_UP = 0.60
FLIPPER_OVERHEAD_CAP_UP = 0.34
FLIPPER_PIVOT_LIFT = 0.28
FLIPPER_SKI_UP = 0.22
FLIPPER_KISS_GROUND = -0.10
FLIPPER_TOUCH_DOWN = -0.14
FLIPPER_BRACE_DOWN = -0.32
FLIPPER_PUSH_DOWN = -0.46
FLIPPER_RECOVERY_RETRACT = -0.12
OVERHEAD_CAP_DIST_M = 0.60

# LiDAR clearance margins for pivoting & backing (sensor sits at x=+0.058 m in base_footprint;
# front flipper tips reach +0.188 m -> +0.130 m ahead of LiDAR; rear tips reach -0.246 m behind LiDAR).
PIVOT_FRONT_CLEAR_M = 0.36
PIVOT_FRONT_SAFE_M = 0.44
PIVOT_BACK_CLEAR_M = 0.32
PIVOT_SIDE_CLEAR_M = 0.30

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


def _is_overhead_red_det(det, image_width: float = 640.0, image_height: float = 480.0) -> bool:
    """Return True when a vision detection represents an overhead red Negotiate bar."""
    cls = det.get("class")
    if cls == "RED_OVERHEAD_BAR":
        return True
    if cls != "RED_OBSTACLE":
        return False
    bbox = det.get("bbox_px")
    if not bbox or len(bbox) != 4:
        return False
    bx, by, bw, bh = [float(v) for v in bbox]
    iw = max(1.0, float(image_width))
    ih = max(1.0, float(image_height))
    aspect = bw / max(1.0, bh)
    h_frac = bh / ih
    w_frac = bw / iw
    cy_frac = (by + 0.5 * bh) / ih
    bottom_frac = (by + bh) / ih
    if aspect >= 2.8 and h_frac <= 0.22 and cy_frac <= 0.60:
        return True
    if bottom_frac <= 0.42 and h_frac <= 0.18 and w_frac >= 0.25:
        return True
    # Legacy vertical-center fallback (upper 48% of frame)
    if cy_frac <= 0.48:
        return True
    return False


def compute_climb_flipper_pose(
    slope_deg: float,
    pitch_rad: float,
    overhead_dist_m=None,
    krail_dist_m=None,
    descent_ahead: bool = False,
    ascent_ahead: bool = False,
):
    """Compute exact opposite climb-up / climb-down flipper posture.

    User rule (matches unit_0 Control Panel reference: Front +34.0d / Rear -35.3d):
      - Climbing UP  : Front flippers UP (+0.26..+0.60 rad), Rear flippers DOWN (-0.26..-0.65 rad)
      - Climbing DOWN: Front flippers DOWN (-0.26..-0.65 rad), Rear flippers UP (+0.26..+0.60 rad)
      - Flat pre-approach keeps the ground-pushing end lighter so main wheels stay planted
        before hitting the slope transition, then ramps smoothly into full opposite posture.
      - Low overhead bar (< 0.60 m ahead) caps positive front_up at +0.34 rad for extra headroom.

    Returns (front_up, rear_up, flipper_mode).
    """
    imu_climb_deg = -math.degrees(pitch_rad)  # >0 nose UP (ascending), <0 nose DOWN (descending)
    sl = float(slope_deg or 0.0)
    krail_close = krail_dist_m is not None and float(krail_dist_m) < 0.55
    overhead_close = overhead_dist_m is not None and float(overhead_dist_m) < OVERHEAD_CAP_DIST_M

    def _ramp_t(angle_mag_deg: float) -> float:
        return max(0.0, min(1.0, (float(angle_mag_deg) - 6.0) / 21.0))  # 6 deg -> 0.0, 27 deg -> 1.0

    front_up = 0.0
    rear_up = 0.0
    mode = "LEVEL"

    if imu_climb_deg >= PITCH_SUPPORT_DEG:
        # Actively ascending: Front UP, Rear DOWN (scaled smoothly up to +0.60 / -0.65 rad at 27 deg)
        mag = max(imu_climb_deg, sl if sl > 0.0 else 0.0)
        s = _ramp_t(mag)
        front_up = min(0.62, 0.26 + 0.34 * s)
        rear_up = max(-0.65, -(0.26 + 0.39 * s))
        mode = "CLIMB_UP"
    elif imu_climb_deg <= -PITCH_SUPPORT_DEG:
        # Actively descending: EXACT OPPOSITE — Front DOWN, Rear UP
        mag = max(-imu_climb_deg, -sl if sl < 0.0 else 0.0)
        s = _ramp_t(mag)
        front_up = max(-0.65, -(0.26 + 0.39 * s))
        rear_up = min(0.62, 0.26 + 0.34 * s)
        mode = "DESCEND_OPPOSITE"
    elif sl > 6.0 or ascent_ahead:
        # Flat pre-approach to ascending slope: Front pre-lifts UP; Rear stays lighter to avoid vaulting
        mag = max(sl, 12.0 if ascent_ahead else sl)
        s = _ramp_t(mag)
        front_up = min(0.60, 0.24 + 0.36 * s)
        rear_up = max(-0.22, -0.10 - 0.12 * s)
        mode = "CLIMB_UP_PRE"
    elif sl < -6.0 or descent_ahead:
        # Flat crest pre-approach to descending slope: Front dips gently DOWN; Rear pre-lifts UP
        mag = max(-sl, 12.0 if descent_ahead else -sl)
        s = _ramp_t(mag)
        front_up = max(-0.40, -0.16 - 0.24 * s)
        rear_up = min(0.48, 0.20 + 0.28 * s)
        mode = "DESCEND_PRE"

    if krail_close and mode not in ("DESCEND_OPPOSITE", "DESCEND_PRE"):
        if mode == "LEVEL":
            front_up = 0.38
            rear_up = -0.14
            mode = "KRAIL_CLIMB_UP"
        else:
            front_up = max(front_up, 0.38)
            rear_up = min(rear_up, -0.14)
    elif krail_close and mode in ("DESCEND_OPPOSITE", "DESCEND_PRE"):
        mode = "KRAIL_DESCEND_OPP"

    if overhead_close and front_up > FLIPPER_OVERHEAD_CAP_UP:
        front_up = FLIPPER_OVERHEAD_CAP_UP
        mode = "CLIMB_UP_OVERHEAD_CAP"

    return float(front_up), float(rear_up), mode


def compute_attitude_stabilization(
    roll_rad: float,
    pitch_rad: float,
    linear_x: float,
    angular_z: float,
    front_up: float,
    rear_up: float,
    overhead_bar_m=None,
):
    """Apply smooth closed-loop roll/pitch flipper support and anti-tip velocity damping.

    Conventions (verified against unit_0_gazebo.urdf and quat_to_rpy):
      - roll_rad  > 0: right side (-Y) dips down; roll_rad < 0: left side (+Y) dips down.
      - pitch_rad > 0: nose (+X) dips down (downhill / nose-dive).
      - pitch_rad < 0: nose (+X) tilts up (uphill / wheelie).
      - flipper_*_up > 0: tips UP; flipper_*_up < 0: tips DOWN into the floor/ramp to brace.

    Pitch support preserves the exact opposite climb-up / climb-down rule:
      - Ascending  (pitch_deg <= -8): Front UP (+0.26..+0.60 rad), Rear DOWN (-0.26..-0.65 rad).
      - Descending (pitch_deg >= +8): Front DOWN (-0.26..-0.65 rad), Rear UP (+0.26..+0.60 rad).
    Roll anti-tip bracing overrides pitch posture when lateral tilt exceeds 16 deg.

    Returns (linear_x, angular_z, front_up, rear_up, mode_tag).
    """
    roll_deg = abs(math.degrees(roll_rad))
    pitch_deg = math.degrees(pitch_rad)
    abs_pitch_deg = abs(pitch_deg)
    mode = None
    overhead_close = overhead_bar_m is not None and float(overhead_bar_m) < OVERHEAD_CAP_DIST_M

    # 1. Pitch support on slopes / crests (preserves exact opposite climb-up / climb-down rule!)
    if pitch_deg <= -PITCH_SUPPORT_DEG:
        s = max(0.0, min(1.0, (abs_pitch_deg - 6.0) / 21.0))
        front_min = 0.26 + 0.34 * s                      # +0.26 .. +0.60 rad (15d: +0.41, 27d: +0.60)
        front_cap = FLIPPER_OVERHEAD_CAP_UP if overhead_close else 0.62
        rear_target = max(-0.65, -(0.26 + 0.39 * s))     # -0.26 .. -0.65 rad (15d: -0.43, 27d: -0.65)
        if abs_pitch_deg > PITCH_STEEP_DEG:
            t = min(1.0, (abs_pitch_deg - PITCH_STEEP_DEG) / max(1.0, PITCH_CRITICAL_DEG - PITCH_STEEP_DEG))
            if linear_x > 0.0:
                linear_x *= (0.90 - 0.16 * t)
        front_up = max(min(front_up, front_cap), min(front_min, front_cap))
        rear_up = max(-0.65, min(rear_up, rear_target))
        mode = "PITCH_UP_CLIMB_CAP" if overhead_close else "PITCH_UP_BRACE"
    elif pitch_deg >= PITCH_SUPPORT_DEG:
        s = max(0.0, min(1.0, (pitch_deg - 6.0) / 21.0))
        front_target = max(-0.65, -(0.26 + 0.39 * s))    # -0.26 .. -0.65 rad (15d: -0.43, 27d: -0.65)
        rear_min = 0.26 + 0.34 * s                       # +0.26 .. +0.60 rad (15d: +0.41, 27d: +0.60)
        if pitch_deg > PITCH_STEEP_DEG:
            t = min(1.0, (pitch_deg - PITCH_STEEP_DEG) / max(1.0, PITCH_CRITICAL_DEG - PITCH_STEEP_DEG))
            if linear_x > 0.0:
                linear_x *= (0.82 - 0.20 * t)
        front_up = max(-0.65, min(front_up, front_target))
        rear_up = max(rear_min, min(rear_up, 0.62))
        mode = "PITCH_DOWN_BRACE"

    # 2. Lateral roll damping and outrigger flipper deployment (overrides pitch posture for safety)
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
        if abs_pitch_deg < PITCH_SUPPORT_DEG:
            front_up = min(front_up, FLIPPER_TOUCH_DOWN - 0.10 * t)
            rear_up = min(rear_up, FLIPPER_TOUCH_DOWN - 0.10 * t)
        else:
            # Blend smoothly toward outrigger brace only on the higher severity edge
            brace_lim = 0.62 * (1.0 - 0.65 * t)
            front_up = min(front_up, brace_lim)
            rear_up = min(rear_up, brace_lim)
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
    """Compute front/back/left/right clearance statistics from filtered vertical-wall points."""
    if wall_pts is None or wall_pts.shape[0] == 0:
        return {
            "front_min": default_dist,
            "back_min": default_dist,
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
    back_mask = (xs < -0.20) & (xs >= -2.5) & (np.abs(ys) < 0.24)
    left_mask = (angs > 0.42) & (angs <= 1.35)
    right_mask = (angs >= -1.35) & (angs < -0.42)

    front_min = float(np.min(xs[front_mask])) if np.any(front_mask) else default_dist
    back_min = float(np.min(-xs[back_mask])) if np.any(back_mask) else default_dist
    left_min = float(np.min(dists[left_mask])) if np.any(left_mask) else default_dist
    right_min = float(np.min(dists[right_mask])) if np.any(right_mask) else default_dist
    left_avg = float(np.mean(dists[left_mask])) if np.any(left_mask) else 2.0
    right_avg = float(np.mean(dists[right_mask])) if np.any(right_mask) else 2.0
    return {
        "front_min": front_min,
        "back_min": back_min,
        "left_min": left_min,
        "right_min": right_min,
        "left_avg": left_avg,
        "right_avg": right_avg,
    }


def analyze_terrain_points(pts: np.ndarray, lidar_height_m: float = LIDAR_HEIGHT_ABOVE_GROUND_M):
    """Analyze forward terrain corridor in (ideally gravity-aligned) lidar frame.

    Returns dict with keys:
      roi, z_ground_rel, slope_deg, far_slope_deg, ascent_ahead, descent_ahead,
      step_ahead, overhead_ahead, max_step_m, nearest_krail_m, overhead_bar_m,
      recommended_front_up, recommended_rear_up, recommended_flippers
    """
    if pts is None or pts.shape[0] == 0:
        return {
            "roi": np.empty((0, 3), dtype=np.float32),
            "z_ground_rel": np.empty((0,), dtype=np.float32),
            "slope_deg": 0.0,
            "far_slope_deg": 0.0,
            "ascent_ahead": False,
            "descent_ahead": False,
            "step_ahead": False,
            "overhead_ahead": False,
            "max_step_m": 0.0,
            "nearest_krail_m": None,
            "overhead_bar_m": None,
            "recommended_front_up": 0.0,
            "recommended_rear_up": 0.0,
            "recommended_flippers": "LEVEL (0.00 rad)",
        }

    roi = pts[(pts[:, 0] > 0.14) & (pts[:, 0] < 1.80) & (np.abs(pts[:, 1]) < 0.38)]
    z_ground_rel = roi[:, 2] + lidar_height_m

    ground_mask = z_ground_rel < 0.25
    ground_pts = roi[ground_mask]
    ground_z = z_ground_rel[ground_mask]

    slope_deg = 0.0
    far_slope_deg = 0.0
    has_far = False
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

            # Lookahead far-segment slope detects crest drops / ramp feet earlier when near ground is flat
            far_mask = xs >= 0.50
            if np.count_nonzero(far_mask) >= 6 and float(np.ptp(xs[far_mask])) > 0.20:
                fx_arr = xs[far_mask]
                fz_arr = ground_z[far_mask]
                f_edges = np.arange(float(np.min(fx_arr)), float(np.max(fx_arr)) + 0.12, 0.12)
                f_ex, f_ez = [], []
                for lo, hi in zip(f_edges[:-1], f_edges[1:]):
                    in_bin = (fx_arr >= lo) & (fx_arr < hi)
                    if np.count_nonzero(in_bin) >= 2:
                        f_ex.append(float(np.median(fx_arr[in_bin])))
                        f_ez.append(float(np.percentile(fz_arr[in_bin], 20)))
                if len(f_ex) >= 3 and (max(f_ex) - min(f_ex)) > 0.20:
                    fa, _ = np.polyfit(np.asarray(f_ex), np.asarray(f_ez), 1)
                    f_raw = float(math.degrees(math.atan(fa)))
                    if abs(f_raw) <= 40.0:
                        far_slope_deg = f_raw
                        has_far = True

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

    ascent_ahead = bool(slope_deg >= 6.0 or (has_far and far_slope_deg >= 10.0))
    descent_ahead = bool(slope_deg <= -6.0 or (has_far and far_slope_deg <= -10.0))
    step_ahead = bool(nearest_krail_m is not None and nearest_krail_m < 0.55)
    overhead_ahead = bool(overhead_m is not None and overhead_m < OVERHEAD_CAP_DIST_M)

    lookahead_slope = slope_deg
    if abs(slope_deg) <= 6.0 and has_far:
        if far_slope_deg <= -10.0 or far_slope_deg >= 10.0:
            lookahead_slope = far_slope_deg

    rec_f, rec_r, _ = compute_climb_flipper_pose(
        slope_deg=lookahead_slope,
        pitch_rad=0.0,
        overhead_dist_m=overhead_m,
        krail_dist_m=nearest_krail_m,
        descent_ahead=descent_ahead,
        ascent_ahead=ascent_ahead,
    )

    if step_ahead and not descent_ahead:
        flipper_rec = f"CLIMB_APPROACH (F:{rec_f:+.2f} R:{rec_r:+.2f} rad)"
    elif slope_deg >= PITCH_STEEP_DEG or (has_far and far_slope_deg >= PITCH_STEEP_DEG and not descent_ahead):
        flipper_rec = f"STEEP_CLIMB (F:{rec_f:+.2f} R:{rec_r:+.2f} rad)"
    elif slope_deg <= -PITCH_STEEP_DEG or (has_far and far_slope_deg <= -PITCH_STEEP_DEG and not ascent_ahead):
        flipper_rec = f"STEEP_DESCEND (F:{rec_f:+.2f} R:{rec_r:+.2f} rad)"
    elif ascent_ahead:
        flipper_rec = f"RAMP_SUPPORT (F:{rec_f:+.2f} R:{rec_r:+.2f} rad)"
    elif descent_ahead:
        flipper_rec = f"DESCEND_SUPPORT (F:{rec_f:+.2f} R:{rec_r:+.2f} rad)"
    else:
        flipper_rec = "LEVEL (0.00 rad)"
    if overhead_ahead:
        flipper_rec += " [BAR_CAP]"

    return {
        "roi": roi,
        "z_ground_rel": z_ground_rel,
        "slope_deg": slope_deg,
        "far_slope_deg": far_slope_deg,
        "ascent_ahead": ascent_ahead,
        "descent_ahead": descent_ahead,
        "step_ahead": step_ahead,
        "overhead_ahead": overhead_ahead,
        "max_step_m": max_step_m,
        "nearest_krail_m": nearest_krail_m,
        "overhead_bar_m": overhead_m,
        "recommended_front_up": round(rec_f, 3),
        "recommended_rear_up": round(rec_r, 3),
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
        yaw_stall_cycles: int = 20,
        yaw_stall_min_rad: float = 0.12,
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
        self.yaw_stall_cycles = max(6, int(yaw_stall_cycles))
        self.yaw_stall_min_rad = float(yaw_stall_min_rad)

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
        self.recovery_phase = None   # None, "FLIPPER_PUSH", "REVERSE", "PIVOT", "YAW_ESCAPE_BACK", "YAW_ESCAPE_TURN"
        self.recovery_ticks = 0
        self.recovery_turn_dir = 1.0
        self.recovery_cooldown = 0
        self.stuck_count = 0
        self.yaw_stuck_count = 0
        self.tip_recovery_ticks = 0
        self.tip_count = 0
        self._turn_backup_ticks = 0
        self._turn_wall_backoff_ticks = 0
        self._yaw_escape_forward = False

        self._slip_streak = 0
        self._forward_ticks = 0
        self._scan_history = deque(maxlen=max(4, self.stall_cycles + 2))
        self._odom_history = deque(maxlen=max(4, self.stall_cycles + 2))
        self._pivot_ticks = 0
        self._pivot_start_yaw = None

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
        self.yaw_stuck_count = 0
        self.tip_recovery_ticks = 0
        self._turn_backup_ticks = 0
        self._turn_wall_backoff_ticks = 0
        self._yaw_escape_forward = False
        self._slip_streak = 0
        self._reset_stall_window()
        self._reset_yaw_stall_window()

    def set_enabled(self, enabled: bool):
        self.enabled = bool(enabled)
        if not self.enabled:
            self.recovery_phase = None
            self.recovery_ticks = 0
            self.avoid_hold_ticks = 0
            self.tip_recovery_ticks = 0
            self._turn_wall_backoff_ticks = 0
            self._slip_streak = 0
            self._reset_stall_window()
            self._reset_yaw_stall_window()

    def _reset_stall_window(self):
        self._forward_ticks = 0
        self._scan_history.clear()
        self._odom_history.clear()

    def _reset_yaw_stall_window(self):
        self._pivot_ticks = 0
        self._pivot_start_yaw = None

    def _check_yaw_stall(self, yaw_rad: float) -> bool:
        """Detect pure-pivot yaw stalls (wedged against fence or stalled by lateral scrub)."""
        if self._pivot_start_yaw is None:
            self._pivot_start_yaw = float(yaw_rad)
            self._pivot_ticks = 1
            return False
        delta = abs(wrap_angle(float(yaw_rad) - self._pivot_start_yaw))
        if delta >= self.yaw_stall_min_rad:
            self._pivot_start_yaw = float(yaw_rad)
            self._pivot_ticks = 1
            self.yaw_stuck_count = 0
            return False
        self._pivot_ticks += 1
        return self._pivot_ticks >= self.yaw_stall_cycles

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
    def _choose_pivot_dir(yaw_err: float, left_clear: float, right_clear: float) -> float:
        """Pick pivot direction using both target yaw error and side LiDAR clearances."""
        # Near-180 deg ambiguity: always pivot toward the more open side.
        if abs(yaw_err) >= 2.4:
            return 1.0 if left_clear >= right_clear else -1.0
        want_dir = 1.0 if yaw_err >= 0.0 else -1.0
        want_clear = left_clear if want_dir > 0 else right_clear
        opp_clear = right_clear if want_dir > 0 else left_clear
        # Avoid blindly pivoting into a tight fence/pinch when the opposite side is clearly open.
        if want_clear < PIVOT_SIDE_CLEAR_M and opp_clear > want_clear + 0.08:
            return -want_dir
        return want_dir

    @staticmethod
    def _pivot_cmd(
        yaw_err: float,
        max_turn: float = RAW_TURN_ALIGN,
        min_turn: float = RAW_TURN_ALIGN_MIN,
        forced_dir=None,
    ) -> float:
        if forced_dir is not None:
            mag = max(min_turn, min(max_turn, max(min_turn, 2.2 * abs(yaw_err))))
            return mag if forced_dir >= 0.0 else -mag
        w = max(-max_turn, min(max_turn, 2.2 * yaw_err))
        if abs(w) < min_turn and abs(yaw_err) > 0.05:
            w = min_turn if yaw_err >= 0.0 else -min_turn
        return w

    def _enter_yaw_escape(self, eff_front: float, back_min: float, left_clear: float, right_clear: float):
        """Start back-and-pivot (or forward-nudge-and-pivot) escape when a pure pivot stalls."""
        self.yaw_stuck_count += 1
        base_dir = 1.0 if left_clear >= right_clear else -1.0
        self.recovery_turn_dir = base_dir if (self.yaw_stuck_count % 2 == 1) else -base_dir
        self._reset_yaw_stall_window()
        self._reset_stall_window()
        # Move away from whichever end is closer (prefer reversing when front is close & back is clear).
        if eff_front <= back_min and back_min > 0.24:
            self._yaw_escape_forward = False
        elif eff_front > 0.34:
            self._yaw_escape_forward = True
        else:
            self._yaw_escape_forward = False
        self.recovery_phase = "YAW_ESCAPE_BACK"
        self.recovery_ticks = 8

    def _enter_turnaround(self, pos_x: float):
        self.phase = "TURNAROUND_TO_LANE_B"
        self.green_bay_visited = True
        self.avoid_hold_ticks = 0
        self._turn_backup_ticks = 0
        self._turn_wall_backoff_ticks = 0
        self._reset_stall_window()
        self._reset_yaw_stall_window()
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
        left_min=None,
        right_min=None,
        back_min: float = 4.0,
        descent_ahead: bool = False,
        ascent_ahead: bool = False,
    ):
        """Run one navigation cycle with smooth attitude bracing and full-round state tracking.

        Returns dict:
          state, phase, round_complete, elapsed_s, linear_x, angular_z,
          flipper_front_up, flipper_rear_up, target_note, stabilization_mode,
          cv_action, overhead_cv, terrain_slope_deg, flipper_mode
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
                "cv_action": "none",
                "overhead_cv": False,
                "terrain_slope_deg": round(float(slope_deg or 0.0), 1),
                "flipper_mode": "MANUAL",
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
                "cv_action": "none",
                "overhead_cv": False,
                "terrain_slope_deg": 0.0,
                "flipper_mode": "LEVEL",
            }

        if not self.round_complete:
            self.elapsed_s += max(0.0, float(dt))

        cv_action = "none"
        overhead_cv = False
        eff_overhead_m = float(overhead_bar_m) if overhead_bar_m is not None else None

        def _finalize(state, vx, wz, f_up, r_up, stab_override=None, apply_att=True, flip_mode=None):
            stab = stab_override
            fm = flip_mode
            if apply_att:
                vx, wz, f_up, r_up, att_mode = compute_attitude_stabilization(
                    roll_rad, pitch_rad, vx, wz, f_up, r_up, overhead_bar_m=eff_overhead_m
                )
                if att_mode is not None:
                    stab = att_mode
                    if att_mode == "ANTI_TIP_BRACE":
                        fm = "ANTI_TIP_BRACE"
                    elif att_mode == "PITCH_UP_CLIMB_CAP" and fm is None:
                        fm = "CLIMB_UP_OVERHEAD_CAP"
                    elif att_mode == "PITCH_UP_BRACE" and fm is None:
                        fm = "CLIMB_UP"
                    elif att_mode == "PITCH_DOWN_BRACE" and fm is None:
                        fm = "DESCEND_OPPOSITE"
            if fm is None:
                if abs(f_up) < 0.02 and abs(r_up) < 0.02:
                    fm = "LEVEL"
                elif f_up > 0.20 and r_up < -0.20:
                    fm = "CLIMB_UP"
                elif f_up < -0.20 and r_up > 0.20:
                    fm = "DESCEND_OPPOSITE"
                elif f_up > 0.20 and r_up > 0.20:
                    fm = "PIVOT_LIFT"
                else:
                    fm = "ACTIVE"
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
                "cv_action": cv_action,
                "overhead_cv": bool(overhead_cv),
                "terrain_slope_deg": round(float(slope_deg or 0.0), 1),
                "flipper_mode": fm,
            }

        # Latched clean stop once the entire round is finished.
        if self.phase == "ROUND_COMPLETE" or self.round_complete:
            self.phase = "ROUND_COMPLETE"
            self.round_complete = True
            self.target_note = f"done@{self.elapsed_s:.1f}s"
            self._reset_stall_window()
            return _finalize("ROUND_COMPLETE", 0.0, 0.0, 0.0, 0.0, "complete", apply_att=False, flip_mode="COMPLETE")

        if self.recovery_cooldown > 0:
            self.recovery_cooldown -= 1

        roll_deg = abs(math.degrees(roll_rad))
        pitch_deg = math.degrees(pitch_rad)
        abs_pitch_deg = abs(pitch_deg)

        def _det_cx_norm(d):
            if d.get("cx_norm") is not None:
                return max(-1.0, min(1.0, float(d["cx_norm"])))
            bbox = d.get("bbox_px")
            if bbox and len(bbox) == 4:
                bx, _, bw, _ = bbox
                return max(-1.0, min(1.0, ((bx + 0.5 * bw) - 0.5 * image_width) / (0.5 * image_width)))
            return 0.0

        # Separate overhead red Negotiate bars from floor-mounted V-pinch blocks
        red_overhead = []
        red_blocks = []
        green_seen = []
        blue_seen = []
        for d in (detections or []):
            cls = d.get("class")
            dist_m = d.get("distance_m")
            if cls == "RED_OVERHEAD_BAR" or (cls == "RED_OBSTACLE" and _is_overhead_red_det(d, image_width)):
                red_overhead.append(d)
                if dist_m is not None:
                    overhead_cv = True
                    d_ov = float(dist_m)
                    eff_overhead_m = d_ov if eff_overhead_m is None else min(eff_overhead_m, d_ov)
            elif cls == "RED_OBSTACLE":
                red_blocks.append(d)
            elif cls == "GREEN_TARGET" and dist_m is not None:
                green_seen.append(d)
            elif cls == "BLUE_TARGET" and dist_m is not None:
                blue_seen.append(d)

        red_near = [
            d for d in red_blocks
            if d.get("distance_m") is not None and float(d["distance_m"]) < 0.58
        ]
        red_mid = [
            d for d in red_blocks
            if d.get("distance_m") is not None and 0.58 <= float(d["distance_m"]) < 1.15
        ]

        if green_seen:
            gd = min(float(d["distance_m"]) for d in green_seen)
            self.target_note = f"GREEN_TARGET@{gd:.2f}m"
            if pos_x > 2.25:
                self.green_bay_visited = True
        elif blue_seen and self.phase == "RETURN_TO_START":
            bd = min(float(d["distance_m"]) for d in blue_seen)
            self.target_note = f"BLUE_TARGET@{bd:.2f}m"
        elif red_near:
            rd = min(float(d["distance_m"]) for d in red_near)
            self.target_note = f"RED_OBSTACLE@{rd:.2f}m"
        elif overhead_cv and eff_overhead_m is not None:
            self.target_note = f"RED_OVERHEAD_BAR@{eff_overhead_m:.2f}m"
        else:
            self.target_note = "scanning"

        eff_front = min(front_min, cloud_front_min)
        eff_back = float(back_min)
        eff_left_min = float(left_min) if left_min is not None else float(left_avg)
        eff_right_min = float(right_min) if right_min is not None else float(right_avg)
        left_score = min(float(left_avg), eff_left_min + 0.15)
        right_score = min(float(right_avg), eff_right_min + 0.15)
        # On flat ground, lift flippers cleanly during pure in-place pivots to slash lateral scrub drag
        # and slightly shorten diagonal sweep radius (attitude stabilizer still overrides if tilted).
        is_flat = (roll_deg < ROLL_CAUTION_DEG and abs_pitch_deg < PITCH_SUPPORT_DEG)
        pivot_flip = FLIPPER_PIVOT_LIFT if is_flat else 0.05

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

        # 2. Active stall / yaw-stall recovery sequences (run to completion with LiDAR checks).
        if self.recovery_phase == "YAW_ESCAPE_BACK":
            self.recovery_ticks -= 1
            if self._yaw_escape_forward:
                blocked = eff_front <= 0.28
                vx_esc = 0.0 if blocked else 0.28
                state_esc = "YAW_STALL_ESCAPE_FWD"
            else:
                blocked = eff_back <= 0.24
                vx_esc = 0.0 if blocked else RAW_REVERSE_SPEED
                state_esc = "YAW_STALL_ESCAPE_BACK"
            if self.recovery_ticks <= 0 or blocked:
                self.recovery_phase = "YAW_ESCAPE_TURN"
                self.recovery_ticks = 10
            return _finalize(state_esc, vx_esc, 0.0, pivot_flip, pivot_flip, "YAW_ESCAPE_CLEAR")

        if self.recovery_phase == "YAW_ESCAPE_TURN":
            self.recovery_ticks -= 1
            if self.recovery_ticks <= 0:
                self.recovery_phase = None
                self._reset_yaw_stall_window()
                self._reset_stall_window()
            return _finalize(
                "YAW_STALL_ESCAPE_TURN", 0.0, self.recovery_turn_dir * RAW_TURN_BOOST,
                pivot_flip, pivot_flip, "YAW_ESCAPE_PIVOT"
            )

        if self.recovery_phase == "FLIPPER_PUSH":
            self.recovery_ticks -= 1
            push_deep = (self.recovery_ticks % 4) >= 2
            f_cmd = FLIPPER_PUSH_DOWN if push_deep else FLIPPER_BRACE_DOWN
            r_cmd = FLIPPER_BRACE_DOWN if push_deep else FLIPPER_PUSH_DOWN
            if self.recovery_ticks <= 0 or eff_back <= 0.22:
                self.recovery_phase = "REVERSE"
                self.recovery_ticks = 6
            vx_push = 0.0 if eff_back <= 0.22 else RAW_REVERSE_SPEED * 0.55
            return _finalize("STALL_RECOVERY_FLIPPER_PUSH", vx_push, 0.0, f_cmd, r_cmd, "HIGH_CENTER_PUSH")

        if self.recovery_phase == "REVERSE":
            self.recovery_ticks -= 1
            if self.recovery_ticks <= 0 or eff_back <= 0.26:
                self.recovery_phase = "PIVOT"
                self.recovery_ticks = 7
            vx_rev = 0.0 if eff_back <= 0.26 else RAW_REVERSE_SPEED
            # Keep flippers gently touching down (not deeply levered!) while backing off a bump
            return _finalize("STALL_RECOVERY_BACK", vx_rev, 0.0, FLIPPER_KISS_GROUND, FLIPPER_KISS_GROUND, "STALL_BACK_BRACE")

        if self.recovery_phase == "PIVOT":
            self.recovery_ticks -= 1
            if self.recovery_ticks <= 0:
                self.recovery_phase = None
                self.recovery_cooldown = min(55, 25 + 10 * min(self.stuck_count, 3))
                self._slip_streak = 0
                self._reset_stall_window()
                self._reset_yaw_stall_window()
            return _finalize(
                "STALL_RECOVERY_TURN", 0.0, self.recovery_turn_dir * RAW_TURN_RECOVERY,
                pivot_flip, pivot_flip, "STALL_PIVOT_LIFT"
            )

        # 3. Moderate lateral roll: brake and deploy wide outrigger flippers
        if roll_deg >= ROLL_BRACE_DEG:
            self._reset_stall_window()
            self._reset_yaw_stall_window()
            gentle_v = 0.14 if eff_front > 0.35 else 0.0
            gentle_w = max(-0.45, min(0.45, 0.25 * (left_score - right_score)))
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
                self._turn_wall_backoff_ticks = 0
                self._reset_stall_window()
                self._reset_yaw_stall_window()

        # 5. Handle Phase 2: TURNAROUND_TO_LANE_B (LiDAR-aware pivot north, cross green bay, align west)
        if self.phase == "TURNAROUND_TO_LANE_B":
            self._reset_stall_window()

            if self.turn_subphase == "BACK_CLEAR_PINCH":
                self._reset_yaw_stall_window()
                self._turn_backup_ticks += 1
                if pos_x <= self.green_turn_x_target + 0.06 or self._turn_backup_ticks >= 25 or eff_back <= 0.26:
                    self.turn_subphase = "TURN_TO_NORTH"
                else:
                    return _finalize("TURNAROUND_CLEAR_PINCH", -0.24, 0.0, pivot_flip, pivot_flip, "turn_backup")

            if self.turn_subphase == "TURN_TO_NORTH":
                err = wrap_angle(0.5 * math.pi - yaw_rad)
                if abs(err) < 0.24:
                    self.turn_subphase = "CROSS_GREEN_BAY"
                    self._turn_wall_backoff_ticks = 0
                    self._reset_yaw_stall_window()
                else:
                    # Back away before pivoting if too close to a wall/fence ahead and rear is open
                    if eff_front < PIVOT_FRONT_CLEAR_M and eff_back > PIVOT_BACK_CLEAR_M and self._turn_wall_backoff_ticks < 10:
                        self._turn_wall_backoff_ticks += 1
                        self._reset_yaw_stall_window()
                        return _finalize("TURNAROUND_BACK_OFF", RAW_REVERSE_SPEED, 0.0, pivot_flip, pivot_flip, "lidar_backoff")
                    if eff_front >= PIVOT_FRONT_SAFE_M:
                        self._turn_wall_backoff_ticks = 0
                    if self._check_yaw_stall(yaw_rad):
                        self._enter_yaw_escape(eff_front, eff_back, eff_left_min, eff_right_min)
                        return _finalize(
                            "YAW_STALL_ESCAPE_BACK" if not self._yaw_escape_forward else "YAW_STALL_ESCAPE_FWD",
                            0.0 if (not self._yaw_escape_forward and eff_back <= 0.24) else (RAW_REVERSE_SPEED if not self._yaw_escape_forward else 0.28),
                            0.0, pivot_flip, pivot_flip, "YAW_ESCAPE_CLEAR"
                        )
                    turn_dir = self._choose_pivot_dir(err, eff_left_min, eff_right_min)
                    max_w = RAW_TURN_BOOST if (eff_front < PIVOT_FRONT_CLEAR_M and eff_back <= PIVOT_BACK_CLEAR_M) else RAW_TURN_ALIGN
                    wz = self._pivot_cmd(err, max_turn=max_w, forced_dir=turn_dir)
                    return _finalize("TURNAROUND_TO_NORTH", 0.0, wz, pivot_flip, pivot_flip, "turn_north")

            if self.turn_subphase == "CROSS_GREEN_BAY":
                if (
                    pos_y >= self.lane_b_y - 0.10
                    or (eff_front < 0.40 and pos_y >= self.lane_b_y - 0.25)
                    or eff_front < 0.34
                ):
                    self.turn_subphase = "ALIGN_TO_LANE_B"
                    self._turn_wall_backoff_ticks = 0
                    self._reset_yaw_stall_window()
                else:
                    # Stay centered around x = GREEN_TURN_X_TARGET (2.78) between divider (2.40) and pinches (3.15)
                    x_corr = max(-0.45, min(0.45, 1.3 * (pos_x - self.green_turn_x_target)))
                    target_yaw = 0.5 * math.pi + x_corr
                    err = wrap_angle(target_yaw - yaw_rad)
                    if abs(err) > 0.70:
                        if self._check_yaw_stall(yaw_rad):
                            self._enter_yaw_escape(eff_front, eff_back, eff_left_min, eff_right_min)
                            return _finalize("YAW_STALL_ESCAPE_BACK", RAW_REVERSE_SPEED if eff_back > 0.24 else 0.0, 0.0, pivot_flip, pivot_flip, "YAW_ESCAPE_CLEAR")
                        turn_dir = self._choose_pivot_dir(err, eff_left_min, eff_right_min)
                        return _finalize("TURNAROUND_TO_NORTH", 0.0, self._pivot_cmd(err, forced_dir=turn_dir), pivot_flip, pivot_flip, "turn_north")
                    self._reset_yaw_stall_window()
                    cv_green_bias = 0.0
                    if green_seen and eff_left_min > 0.30 and eff_right_min > 0.30 and eff_front > 0.45:
                        g_best = min(green_seen, key=lambda d: float(d["distance_m"]))
                        if float(g_best["distance_m"]) < 1.80:
                            cv_green_bias = max(-0.20, min(0.20, -0.25 * _det_cx_norm(g_best)))
                            cv_action = "ALIGN_GREEN"
                    wz = max(-1.10, min(1.10, 1.5 * err + cv_green_bias))
                    vx = RAW_DRIVE_SPEED * 0.72
                    return _finalize("CROSS_GREEN_BAY", vx, wz, 0.05, 0.05, "cross_bay")

            if self.turn_subphase == "ALIGN_TO_LANE_B":
                err = wrap_angle(math.pi - yaw_rad)
                if abs(err) < 0.22:
                    self.phase = "LANE_B_RETURN"
                    self.turn_subphase = None
                    self.avoid_hold_ticks = 0
                    self._turn_wall_backoff_ticks = 0
                    self._reset_stall_window()
                    self._reset_yaw_stall_window()
                else:
                    # Never spin nose-first into the north fence: back off first if front is tight & back is clear!
                    if eff_front < PIVOT_FRONT_CLEAR_M and eff_back > PIVOT_BACK_CLEAR_M and self._turn_wall_backoff_ticks < 10:
                        self._turn_wall_backoff_ticks += 1
                        self._reset_yaw_stall_window()
                        return _finalize("ALIGN_BACK_OFF", RAW_REVERSE_SPEED, 0.0, pivot_flip, pivot_flip, "lidar_backoff")
                    if eff_front >= PIVOT_FRONT_SAFE_M:
                        self._turn_wall_backoff_ticks = 0
                    if self._check_yaw_stall(yaw_rad):
                        self._enter_yaw_escape(eff_front, eff_back, eff_left_min, eff_right_min)
                        return _finalize(
                            "YAW_STALL_ESCAPE_BACK" if not self._yaw_escape_forward else "YAW_STALL_ESCAPE_FWD",
                            0.0 if (not self._yaw_escape_forward and eff_back <= 0.24) else (RAW_REVERSE_SPEED if not self._yaw_escape_forward else 0.28),
                            0.0, pivot_flip, pivot_flip, "YAW_ESCAPE_CLEAR"
                        )
                    turn_dir = self._choose_pivot_dir(err, eff_left_min, eff_right_min)
                    max_w = RAW_TURN_BOOST if (eff_front < PIVOT_FRONT_CLEAR_M and eff_back <= PIVOT_BACK_CLEAR_M) else RAW_TURN_ALIGN
                    wz = self._pivot_cmd(err, max_turn=max_w, forced_dir=turn_dir)
                    return _finalize("ALIGN_TO_LANE_B", 0.0, wz, pivot_flip, pivot_flip, "align_lane_b")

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
                self._reset_yaw_stall_window()
                return _finalize("ROUND_COMPLETE", 0.0, 0.0, 0.0, 0.0, "complete", apply_att=False)

            goal_yaw = math.atan2(dy, dx)
            err = wrap_angle(goal_yaw - yaw_rad)
            if abs(err) > 0.45:
                self._reset_stall_window()
                if eff_front < PIVOT_FRONT_CLEAR_M and eff_back > PIVOT_BACK_CLEAR_M and self._turn_wall_backoff_ticks < 8:
                    self._turn_wall_backoff_ticks += 1
                    self._reset_yaw_stall_window()
                    return _finalize("RETURN_BACK_OFF", RAW_REVERSE_SPEED, 0.0, pivot_flip, pivot_flip, "lidar_backoff")
                if eff_front >= PIVOT_FRONT_SAFE_M:
                    self._turn_wall_backoff_ticks = 0
                if self._check_yaw_stall(yaw_rad):
                    self._enter_yaw_escape(eff_front, eff_back, eff_left_min, eff_right_min)
                    return _finalize("YAW_STALL_ESCAPE_BACK", RAW_REVERSE_SPEED if eff_back > 0.24 else 0.0, 0.0, pivot_flip, pivot_flip, "YAW_ESCAPE_CLEAR")
                turn_dir = self._choose_pivot_dir(err, eff_left_min, eff_right_min)
                return _finalize("RETURN_TO_START", 0.0, self._pivot_cmd(err, max_turn=RAW_TURN_ALIGN, forced_dir=turn_dir), pivot_flip, pivot_flip, "return_align")
            self._reset_yaw_stall_window()
            if eff_front < 0.24:
                self.avoid_turn_dir = 1.0 if left_score >= right_score else -1.0
                vx_av = RAW_REVERSE_SPEED * 0.65 if (eff_front < 0.20 and eff_back > 0.30) else 0.0
                return _finalize("AVOID_WALL", vx_av, self.avoid_turn_dir * RAW_TURN_AVOID, pivot_flip, pivot_flip, "return_avoid")
            speed_scale = max(0.38, min(0.78, dist / 0.50))
            cv_blue_bias = 0.0
            if blue_seen and eff_left_min > 0.28 and eff_right_min > 0.28 and abs(err) < 0.65:
                b_best = min(blue_seen, key=lambda d: float(d["distance_m"]))
                if float(b_best["distance_m"]) < 1.80:
                    cv_blue_bias = max(-0.25, min(0.25, -0.30 * _det_cx_norm(b_best)))
                    cv_action = "ALIGN_BLUE"
            wz = max(-0.85, min(0.85, 1.3 * err + cv_blue_bias))
            return _finalize("RETURN_TO_START", RAW_DRIVE_SPEED * speed_scale, wz, 0.0, 0.0, "return_home")

        # 7. Active wall-avoidance hold with hysteresis + yaw-stall detection (only reverse if back is clear!)
        if self.avoid_hold_ticks > 0:
            self.avoid_hold_ticks -= 1
            if eff_front < 0.44 or self.avoid_hold_ticks > 0:
                self._reset_stall_window()
                if self._check_yaw_stall(yaw_rad):
                    self._enter_yaw_escape(eff_front, eff_back, eff_left_min, eff_right_min)
                    return _finalize("YAW_STALL_ESCAPE_BACK", RAW_REVERSE_SPEED if eff_back > 0.24 else 0.0, 0.0, pivot_flip, pivot_flip, "YAW_ESCAPE_CLEAR")
                vx = -0.18 if (eff_front < 0.20 and eff_back > 0.30) else 0.0
                return _finalize(
                    "AVOID_WALL",
                    vx,
                    self.avoid_turn_dir * RAW_TURN_AVOID,
                    pivot_flip,
                    pivot_flip,
                )

        # 8. Stall detection (only during genuine forward drive states in Lane A / Lane B)
        driving_states = (
            "EXPLORE_SLAM", "LANE_A_OUTBOUND", "LANE_B_RETURN",
            "CLIMB_15DEG_RAMP", "CLIMB_STEEP_RAMP", "DESCEND_RAMP", "CROSS_KRAIL_10CM", "AVOID_PINCH_POINT",
        )
        self._reset_yaw_stall_window()
        stalled = self._slip_streak >= self.slip_debounce_ticks and self._forward_ticks >= 6
        if not stalled and self.state in driving_states:
            stalled = self._check_stall(scan_signature, odom_xy)

        if stalled:
            self.stuck_count += 1
            base_dir = 1.0 if left_score >= right_score else -1.0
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
                    0.0 if eff_back <= 0.24 else RAW_REVERSE_SPEED * 0.55,
                    0.0,
                    FLIPPER_PUSH_DOWN,
                    FLIPPER_BRACE_DOWN,
                    "HIGH_CENTER_PUSH",
                )
            self.recovery_phase = "REVERSE"
            self.recovery_ticks = 6
            return _finalize(
                "STALL_RECOVERY_BACK",
                0.0 if eff_back <= 0.26 else RAW_REVERSE_SPEED,
                0.0,
                FLIPPER_KISS_GROUND,
                FLIPPER_KISS_GROUND,
                "STALL_BACK_BRACE",
            )

        overhead_close = eff_overhead_m is not None and eff_overhead_m < OVERHEAD_CAP_DIST_M
        if overhead_close and cv_action == "none":
            cv_action = "OVERHEAD_BAR_CLEAR"

        # 9. Wall collision guard (enter < 0.26 front / < 0.32 cloud; reverse only if bumper-close & back is clear)
        if cloud_front_min < 0.32 or front_min < 0.26:
            self.avoid_turn_dir = 1.0 if left_score >= right_score else -1.0
            self.avoid_hold_ticks = 7
            self._reset_stall_window()
            self._reset_yaw_stall_window()
            vx = -0.18 if (eff_front < 0.20 and eff_back > 0.30) else 0.0
            return _finalize(
                "AVOID_WALL", vx, self.avoid_turn_dir * RAW_TURN_AVOID,
                pivot_flip, pivot_flip
            )

        # 10. Red V-pinch obstacle avoidance (floor blocks ONLY; overhead bars never trigger wall dodge)
        if red_near and eff_front < 0.65:
            closest = min(red_near, key=lambda d: float(d["distance_m"]))
            cx_n = _det_cx_norm(closest)
            if abs(cx_n) > 0.10:
                want_dir = -1.0 if cx_n < 0.0 else 1.0
                # Respect LiDAR safety: don't steer into a tight side wall
                if (want_dir > 0 and eff_left_min < 0.26 and eff_right_min > 0.34):
                    turn_dir = -1.0
                elif (want_dir < 0 and eff_right_min < 0.26 and eff_left_min > 0.34):
                    turn_dir = 1.0
                else:
                    turn_dir = want_dir
            else:
                turn_dir = 1.0 if left_score >= right_score else -1.0
            cv_action = "AVOID_PINCH"
            f_p, r_p, fm_p = compute_climb_flipper_pose(
                slope_deg, pitch_rad, eff_overhead_m, nearest_krail_m,
                descent_ahead=descent_ahead, ascent_ahead=ascent_ahead,
            )
            return _finalize(
                "AVOID_PINCH_POINT", RAW_DRIVE_SPEED * 0.45, turn_dir * RAW_TURN_PINCH,
                f_p, r_p, flip_mode=fm_p
            )

        # 11. Lane heading & lateral centering for Lane A (+X) and Lane B (-X) + cooperative CV bias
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

        lidar_turn = 0.40 * (left_score - right_score)
        cv_turn_bias = 0.0
        if red_mid and eff_left_min > 0.28 and eff_right_min > 0.28:
            # Steer gently away from the closer mid-range red V-pinch block toward the open gap
            closest_mid = min(red_mid, key=lambda d: float(d["distance_m"]))
            d_mid = float(closest_mid["distance_m"])
            cx_n = _det_cx_norm(closest_mid)
            prox = max(0.2, min(1.0, (1.15 - d_mid) / 0.57))
            if abs(cx_n) > 0.08:
                away = -1.0 if cx_n < 0.0 else 1.0
                cv_turn_bias = max(-0.30, min(0.30, away * (0.14 + 0.16 * prox)))
                # Guard against biasing into a close LiDAR side wall
                if (cv_turn_bias > 0.0 and eff_left_min < 0.30) or (cv_turn_bias < 0.0 and eff_right_min < 0.30):
                    cv_turn_bias = 0.0
                else:
                    cv_action = "BIAS_GAP_LEFT" if cv_turn_bias > 0.0 else "BIAS_GAP_RIGHT"
        elif (
            self.phase == "LANE_A_OUTBOUND"
            and pos_x > 2.00
            and green_seen
            and eff_left_min > 0.30
            and eff_right_min > 0.30
            and eff_front > 0.45
        ):
            g_best = min(green_seen, key=lambda d: float(d["distance_m"]))
            if float(g_best["distance_m"]) < 1.80:
                cv_turn_bias = max(-0.20, min(0.20, -0.25 * _det_cx_norm(g_best)))
                cv_action = "ALIGN_GREEN"

        # Compute exact opposite climb-up / climb-down flipper posture from LiDAR + IMU + overhead bar
        f_nom, r_nom, fm_nom = compute_climb_flipper_pose(
            slope_deg=slope_deg,
            pitch_rad=pitch_rad,
            overhead_dist_m=eff_overhead_m,
            krail_dist_m=nearest_krail_m,
            descent_ahead=descent_ahead,
            ascent_ahead=ascent_ahead,
        )
        bar_speed_scale = 0.85 if overhead_close else 1.0

        # 12. K-Rail crossing: front UP / rear light DOWN (or opposite if descending over K-Rail)
        if nearest_krail_m is not None and nearest_krail_m < 0.55:
            turn_bias = max(-0.35, min(0.35, heading_turn + lidar_turn + cv_turn_bias))
            return _finalize(
                "CROSS_KRAIL_10CM", RAW_DRIVE_SPEED * 0.72 * bar_speed_scale, turn_bias,
                f_nom, r_nom, flip_mode=fm_nom
            )

        imu_climb_deg = -pitch_deg

        # 13. Active / lookahead DESCENT (15-deg or 27-deg): EXACT OPPOSITE (Front DOWN, Rear UP)
        if imu_climb_deg <= -PITCH_SUPPORT_DEG or (
            abs(imu_climb_deg) < PITCH_SUPPORT_DEG and (slope_deg < -6.0 or descent_ahead)
        ):
            turn_bias = max(-0.32, min(0.32, heading_turn + lidar_turn + cv_turn_bias))
            steep_desc = (imu_climb_deg <= -PITCH_STEEP_DEG or slope_deg <= -PITCH_STEEP_DEG)
            v_nom = RAW_DRIVE_SPEED * (0.68 if steep_desc else 0.78) * bar_speed_scale
            stab_lbl = "STEEP_FLIPPER_DESCEND" if steep_desc else "DESCEND_OPPOSITE"
            return _finalize("DESCEND_RAMP", v_nom, turn_bias, f_nom, r_nom, stab_lbl, flip_mode=fm_nom)

        # 14. Steep uphill climb (>= 18 deg slope or pitch): Front UP (+0.55..+0.62), Rear DOWN (-0.55..-0.65)
        if slope_deg >= PITCH_STEEP_DEG or imu_climb_deg >= PITCH_STEEP_DEG:
            turn_bias = max(-0.28, min(0.28, heading_turn + lidar_turn + cv_turn_bias))
            v_nom = RAW_DRIVE_SPEED * (0.84 if imu_climb_deg >= PITCH_STEEP_DEG else 0.78) * bar_speed_scale
            return _finalize("CLIMB_STEEP_RAMP", v_nom, turn_bias, f_nom, r_nom, "STEEP_FLIPPER_CLIMB", flip_mode=fm_nom)

        # 15. Moderate uphill ramp climb (e.g. 15-deg Lane A ramp or lookahead ascent)
        if slope_deg > 6.0 or imu_climb_deg >= PITCH_SUPPORT_DEG or ascent_ahead:
            turn_bias = max(-0.35, min(0.35, heading_turn + lidar_turn + cv_turn_bias))
            return _finalize(
                "CLIMB_15DEG_RAMP", RAW_DRIVE_SPEED * 0.82 * bar_speed_scale, turn_bias,
                f_nom, r_nom, flip_mode=fm_nom
            )

        turn_bias = max(-0.75, min(0.75, heading_turn + lidar_turn + cv_turn_bias))
        return _finalize(lane_state, RAW_DRIVE_SPEED * bar_speed_scale, turn_bias, f_nom, r_nom, flip_mode=fm_nom)
