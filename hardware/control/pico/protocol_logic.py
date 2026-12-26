"""Pure-Python control protocol logic shared by Pico MicroPython & unit tests.

Zero hardware/RTOS/ROS dependencies so this exact module runs both on RP2040
MicroPython (imported by hardware/control/pico/main.py) and under CPython 3
unittest (imported by test/test_hardware_protocol.py).

Implements hardware/control/PROTOCOL.md:
  CMD,<seq>,<left_pwm>,<right_pwm>,<front_flipper_rad>,<rear_flipper_rad>,<estop>[*XX]
  STOP[*XX]
  PING[*XX]
  TEL,<seq>,<left_pwm>,<right_pwm>,<front_rad>,<rear_rad>,<watchdog_ok>,<estop>
"""

import math

# Constants verified against urdf/unit_0_gazebo.urdf and unit0_description/nav_utils.py
DEFAULT_MAX_PWM_DUTY = 0.40
DEFAULT_WATCHDOG_MS = 500
DEFAULT_MAX_LINE_LEN = 128

MAIN_TRACK_SEPARATION_M = 0.160
MAIN_WHEEL_RADIUS_M = 0.035
RAW_DRIVE_SPEED_M_S = 0.722  # 500 RPM @ 100% PWM; 0.289 m/s @ 40% PWM
RAW_MAX_ANGULAR_RAD_S = 3.00  # 1.20 rad/s @ 40% PWM

# URDF joint limits (Rev_CrossShaft_Front: -front_up, Rev_CrossShaft_Rear: +rear_up)
FRONT_JOINT_LOWER = -1.570
FRONT_JOINT_UPPER = 1.047
REAR_JOINT_LOWER = -1.047
REAR_JOINT_UPPER = 1.570
FLIPPER_UP_MIN_RAD = -1.047  # -60 deg tips DOWN
FLIPPER_UP_MAX_RAD = 1.570   # +90 deg tips UP


def clamp_float(value, lo, hi):
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def clamp_pwm_pct(pwm_pct, max_pwm_duty=DEFAULT_MAX_PWM_DUTY):
    cap = abs(float(max_pwm_duty)) * 100.0
    if cap > 100.0:
        cap = 100.0
    return clamp_float(float(pwm_pct), -cap, cap)


def clamp_flipper_up_rad(angle_rad):
    """Clamp user-convention flipper angle (+UP / -DOWN) to unit_0 URDF envelope."""
    return clamp_float(float(angle_rad), FLIPPER_UP_MIN_RAD, FLIPPER_UP_MAX_RAD)


def flipper_up_to_joint_front(front_up_rad):
    """Convert +UP/-DOWN convention to Rev_CrossShaft_Front joint angle."""
    return clamp_float(-float(front_up_rad), FRONT_JOINT_LOWER, FRONT_JOINT_UPPER)


def flipper_up_to_joint_rear(rear_up_rad):
    """Convert +UP/-DOWN convention to Rev_CrossShaft_Rear joint angle."""
    return clamp_float(float(rear_up_rad), REAR_JOINT_LOWER, REAR_JOINT_UPPER)


def diff_drive_to_pwm(
    linear_x,
    angular_z,
    pwm_duty=DEFAULT_MAX_PWM_DUTY,
    track_sep=MAIN_TRACK_SEPARATION_M,
    max_no_load_v=RAW_DRIVE_SPEED_M_S,
):
    """Mix chassis (linear_x m/s, angular_z rad/s) to capped (left_pwm%, right_pwm%)."""
    duty = clamp_float(float(pwm_duty), 0.10, 1.00)
    cap_pct = duty * 100.0
    v_l = float(linear_x) - 0.5 * float(angular_z) * float(track_sep)
    v_r = float(linear_x) + 0.5 * float(angular_z) * float(track_sep)
    pwm_l = clamp_float(100.0 * v_l / float(max_no_load_v), -cap_pct, cap_pct)
    pwm_r = clamp_float(100.0 * v_r / float(max_no_load_v), -cap_pct, cap_pct)
    return pwm_l, pwm_r


def compute_checksum(payload):
    """Return 2-char uppercase hex XOR checksum over ASCII payload bytes."""
    acc = 0
    for ch in payload:
        acc ^= ord(ch) & 0xFF
    return "%02X" % acc


def append_checksum(payload):
    return "%s*%s" % (payload, compute_checksum(payload))


def verify_and_strip_checksum(line):
    """Validate optional '*XX' XOR suffix. Returns (ok, body_without_checksum)."""
    idx = line.rfind("*")
    if idx < 0:
        return True, line
    suffix = line[idx + 1:]
    if len(suffix) != 2:
        return False, ""
    try:
        expected = int(suffix, 16)
    except ValueError:
        return False, ""
    body = line[:idx]
    calc = 0
    for ch in body:
        calc ^= ord(ch) & 0xFF
    if calc != expected:
        return False, ""
    return True, body


def _parse_uint_strict(token):
    if not token:
        return None
    for ch in token:
        if ch < "0" or ch > "9":
            return None
    val = int(token, 10)
    if val < 0 or val > 4294967295:
        return None
    return val


def _parse_float_strict(token):
    if not token:
        return None
    try:
        val = float(token)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def _ticks_diff(now_ms, past_ms):
    # Compatible with both MicroPython wrapped ticks and CPython monotonic ms
    diff = int(now_ms) - int(past_ms)
    if diff < -0x20000000:
        diff += 0x40000000
    elif diff > 0x20000000:
        diff -= 0x40000000
    return diff


class RoverControlState:
    """Shared protocol parser, safety clamps, e-stop latch, and 500 ms watchdog."""

    def __init__(
        self,
        max_pwm_duty=DEFAULT_MAX_PWM_DUTY,
        watchdog_ms=DEFAULT_WATCHDOG_MS,
        max_line_len=DEFAULT_MAX_LINE_LEN,
        flipper_rad_s_at_max=1.20,
        flipper_deadband_rad=0.02,
        flipper_kp_pct_per_rad=120.0,
        flipper_min_active_pct=12.0,
    ):
        self.max_pwm_duty = clamp_float(float(max_pwm_duty), 0.10, 1.00)
        self.max_pwm_pct = self.max_pwm_duty * 100.0
        self.watchdog_ms = int(watchdog_ms)
        self.max_line_len = int(max_line_len)

        self.flipper_rad_s_at_max = float(flipper_rad_s_at_max)
        self.flipper_deadband_rad = float(flipper_deadband_rad)
        self.flipper_kp_pct_per_rad = float(flipper_kp_pct_per_rad)
        self.flipper_min_active_pct = float(flipper_min_active_pct)

        self.seq = 0
        self.cmd_left_pct = 0.0
        self.cmd_right_pct = 0.0
        self.tgt_front_rad = 0.0
        self.tgt_rear_rad = 0.0

        self.applied_left_pct = 0.0
        self.applied_right_pct = 0.0
        self.applied_front_pct = 0.0
        self.applied_rear_pct = 0.0
        self.est_front_rad = 0.0
        self.est_rear_rad = 0.0

        self.has_valid_cmd = False
        self.watchdog_ok = False
        self.estop_latched = False
        self.hw_estop_active = False
        self.last_valid_cmd_ms = 0
        self.last_update_ms = None

    def set_hw_estop(self, active):
        """Latch e-stop immediately if optional physical NC switch opens."""
        was_latched = self.estop_latched
        self.hw_estop_active = bool(active)
        if self.hw_estop_active:
            self.estop_latched = True
            self.watchdog_ok = False
            self._zero_outputs()
            return not was_latched
        return False

    def _zero_outputs(self):
        self.cmd_left_pct = 0.0
        self.cmd_right_pct = 0.0
        self.applied_left_pct = 0.0
        self.applied_right_pct = 0.0
        self.applied_front_pct = 0.0
        self.applied_rear_pct = 0.0

    def _compute_flipper_pwm(self, target_rad, est_rad):
        err = target_rad - est_rad
        if abs(err) <= self.flipper_deadband_rad:
            return 0.0
        pct = err * self.flipper_kp_pct_per_rad
        if abs(pct) < self.flipper_min_active_pct:
            pct = self.flipper_min_active_pct if err > 0.0 else -self.flipper_min_active_pct
        return clamp_float(pct, -self.max_pwm_pct, self.max_pwm_pct)

    def format_telemetry(self):
        return "TEL,%d,%.1f,%.1f,%.3f,%.3f,%d,%d" % (
            self.seq,
            self.applied_left_pct,
            self.applied_right_pct,
            self.est_front_rad,
            self.est_rear_rad,
            1 if self.watchdog_ok else 0,
            1 if self.estop_latched else 0,
        )

    def process_line(self, raw_line, now_ms):
        """Parse and validate one newline-stripped ASCII frame.

        Returns list of response lines (without trailing newline).
        """
        line = raw_line.strip("\r\n")
        if not line:
            return []
        if len(line) > self.max_line_len:
            return ["ERR,LINE_TOO_LONG"]

        ok, body = verify_and_strip_checksum(line)
        if not ok:
            return ["ERR,BAD_CHECKSUM"]

        if body == "PING":
            # PING never feeds the track-motion watchdog.
            return [self.format_telemetry()]

        if body == "STOP":
            self.tgt_front_rad = self.est_front_rad
            self.tgt_rear_rad = self.est_rear_rad
            self.watchdog_ok = False
            self._zero_outputs()
            return [self.format_telemetry()]

        if not body.startswith("CMD,"):
            return ["ERR,BAD_FORMAT"]

        parts = body.split(",")
        if len(parts) != 7:
            return ["ERR,BAD_FORMAT"]

        seq = _parse_uint_strict(parts[1])
        left_pct = _parse_float_strict(parts[2])
        right_pct = _parse_float_strict(parts[3])
        front_rad = _parse_float_strict(parts[4])
        rear_rad = _parse_float_strict(parts[5])
        estop_val = _parse_uint_strict(parts[6])

        if (
            seq is None
            or left_pct is None
            or right_pct is None
            or front_rad is None
            or rear_rad is None
            or estop_val is None
        ):
            return ["ERR,BAD_FORMAT"]

        if left_pct < -100.0 or left_pct > 100.0 or right_pct < -100.0 or right_pct > 100.0 or estop_val > 1:
            return ["ERR,OUT_OF_RANGE"]

        self.seq = seq

        if estop_val == 1:
            self.estop_latched = True
            self.tgt_front_rad = self.est_front_rad
            self.tgt_rear_rad = self.est_rear_rad
            self.watchdog_ok = False
            self._zero_outputs()
            return [self.format_telemetry()]

        if self.hw_estop_active:
            self.estop_latched = True
            self._zero_outputs()
            return ["ERR,ESTOP_LATCHED", self.format_telemetry()]

        if self.estop_latched:
            if abs(left_pct) > 0.05 or abs(right_pct) > 0.05:
                self._zero_outputs()
                return ["ERR,ESTOP_LATCHED", self.format_telemetry()]
            # Clear software e-stop latch only on explicit zero-track CMD with estop=0
            self.estop_latched = False

        self.cmd_left_pct = clamp_pwm_pct(left_pct, self.max_pwm_duty)
        self.cmd_right_pct = clamp_pwm_pct(right_pct, self.max_pwm_duty)
        self.tgt_front_rad = clamp_flipper_up_rad(front_rad)
        self.tgt_rear_rad = clamp_flipper_up_rad(rear_rad)

        self.has_valid_cmd = True
        self.watchdog_ok = True
        self.last_valid_cmd_ms = int(now_ms)
        return []

    def update(self, now_ms):
        """Enforce watchdog and compute applied motor PWM outputs.

        Returns tuple:
          (left_pwm, right_pwm, front_pwm, rear_pwm, watchdog_ok, estop, watchdog_tripped)
        """
        if self.last_update_ms is None:
            dt = 0.0
        else:
            dt = _ticks_diff(now_ms, self.last_update_ms) * 0.001
            dt = clamp_float(dt, 0.0, 0.1)
        self.last_update_ms = int(now_ms)

        prev_wd = self.watchdog_ok
        if not self.has_valid_cmd or _ticks_diff(now_ms, self.last_valid_cmd_ms) > self.watchdog_ms:
            self.watchdog_ok = False

        watchdog_tripped = prev_wd and (not self.watchdog_ok)

        if self.estop_latched or not self.watchdog_ok:
            self._zero_outputs()
        else:
            self.applied_left_pct = clamp_pwm_pct(self.cmd_left_pct, self.max_pwm_duty)
            self.applied_right_pct = clamp_pwm_pct(self.cmd_right_pct, self.max_pwm_duty)
            self.applied_front_pct = self._compute_flipper_pwm(self.tgt_front_rad, self.est_front_rad)
            self.applied_rear_pct = self._compute_flipper_pwm(self.tgt_rear_rad, self.est_rear_rad)

            front_rate = (self.applied_front_pct / self.max_pwm_pct) * self.flipper_rad_s_at_max
            rear_rate = (self.applied_rear_pct / self.max_pwm_pct) * self.flipper_rad_s_at_max
            self.est_front_rad = clamp_flipper_up_rad(self.est_front_rad + front_rate * dt)
            self.est_rear_rad = clamp_flipper_up_rad(self.est_rear_rad + rear_rate * dt)

        return (
            self.applied_left_pct,
            self.applied_right_pct,
            self.applied_front_pct,
            self.applied_rear_pct,
            self.watchdog_ok,
            self.estop_latched,
            watchdog_tripped,
        )
