"""Pure-Python state and button layout logic for unit_0's GUI control panel.

Kept free of rclpy and cv2 imports so key bindings, button hit-testing, Auto/Manual
overrides, and safe angle clamping can be unit-tested in headless environments.
"""

from dataclasses import dataclass

try:
    from .nav_utils import RAW_DRIVE_SPEED, RAW_MAX_ANGULAR
except ImportError:
    from nav_utils import RAW_DRIVE_SPEED, RAW_MAX_ANGULAR


PANEL_WIDTH = 560
PANEL_HEIGHT = 470

FLIPPER_STEP_RAD = 0.15
FLIPPER_UP_MIN = -0.95   # safely inside URDF down limit (-1.047 rad)
FLIPPER_UP_MAX = 1.50    # safely inside URDF up limit (+1.570 rad)


@dataclass(frozen=True)
class PanelButton:
    action: str
    label: str
    x: int
    y: int
    w: int
    h: int
    accent: str = "neutral"  # neutral, drive, stop, flipper, auto, danger

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


PANEL_BUTTONS = (
    # Drive D-pad (manual overrides Auto OFF)
    PanelButton("forward", "W  FWD", 100, 248, 86, 40, "drive"),
    PanelButton("left", "A  LEFT", 14, 296, 80, 40, "drive"),
    PanelButton("stop", "STOP", 100, 296, 86, 40, "stop"),
    PanelButton("right", "D  RIGHT", 192, 296, 80, 40, "drive"),
    PanelButton("backward", "S  BACK", 100, 344, 86, 40, "drive"),
    # Flipper controls
    PanelButton("front_up", "I  F-UP", 302, 248, 114, 40, "flipper"),
    PanelButton("front_down", "K  F-DN", 426, 248, 114, 40, "flipper"),
    PanelButton("rear_up", "U  R-UP", 302, 296, 114, 40, "flipper"),
    PanelButton("rear_down", "J  R-DN", 426, 296, 114, 40, "flipper"),
    PanelButton("reset", "R  RESET FLIPPERS", 302, 344, 238, 40, "neutral"),
    # Mode & close
    PanelButton("toggle_auto", "N  TOGGLE AUTO ON / OFF", 14, 400, 340, 40, "auto"),
    PanelButton("quit", "Q  CLOSE PANEL", 368, 400, 178, 40, "danger"),
)

KEY_TO_ACTION = {
    "w": "forward",
    "s": "backward",
    "a": "left",
    "d": "right",
    " ": "stop",
    "i": "front_up",
    "k": "front_down",
    "u": "rear_up",
    "j": "rear_down",
    "n": "toggle_auto",
    "r": "reset",
    "q": "quit",
}


def key_code_to_action(keycode: int):
    """Map an OpenCV waitKey code to a control panel action name, or None."""
    if keycode is None or keycode < 0:
        return None
    if keycode == 27:  # Esc closes panel safely
        return "quit"
    ch = keycode & 0xFF
    try:
        key = chr(ch).lower()
    except ValueError:
        return None
    return KEY_TO_ACTION.get(key)


def find_button_at(px: int, py: int):
    """Return the PanelButton containing pixel (px, py), or None."""
    for btn in PANEL_BUTTONS:
        if btn.contains(px, py):
            return btn
    return None


def _clamp_flipper_up(val: float) -> float:
    return max(FLIPPER_UP_MIN, min(FLIPPER_UP_MAX, round(float(val), 4)))


class ControlPanelState:
    """Headless-testable state machine backing the GUI manual control panel."""

    def __init__(self, auto_enabled: bool = True):
        self.auto_enabled = bool(auto_enabled)
        self.manual_active = False
        self.raw_linear_x = 0.0
        self.raw_angular_z = 0.0
        self.front_up = 0.0
        self.rear_up = 0.0
        self.last_action = "ready"
        self.should_quit = False

        # Live telemetry updated from ROS subscriptions
        self.nav_state = "INIT"
        self.nav_phase = "LANE_A_OUTBOUND"
        self.round_complete = False
        self.elapsed_s = 0.0
        self.stab_mode = "nominal"
        self.flipper_mode = "LEVEL"
        self.cv_action = "none"
        self.terrain_slope_deg = 0.0
        self.pwm_text = "PWM=40%"
        self.roll_deg = 0.0
        self.pitch_deg = 0.0
        self.yaw_deg = 0.0
        self.actual_front_up = 0.0
        self.actual_rear_up = 0.0
        self.meas_v = 0.0
        self.meas_w = 0.0

    def sync_auto_state(self, enabled: bool):
        """Synchronize Auto flag from /auto/status or /unit0/auto_enable."""
        enabled = bool(enabled)
        if enabled != self.auto_enabled:
            self.auto_enabled = enabled
            if enabled:
                self.manual_active = False
                self.raw_linear_x = 0.0
                self.raw_angular_z = 0.0

    def apply_action(self, action: str):
        """Process one action and return a dict describing ROS messages to publish.

        Keys in returned dict:
          auto_enable (bool|None), publish_cmd (bool), publish_front (bool),
          publish_rear (bool), publish_reset (bool), quit (bool)
        """
        out = {
            "auto_enable": None,
            "publish_cmd": False,
            "publish_front": False,
            "publish_rear": False,
            "publish_reset": False,
            "quit": False,
        }
        if not action:
            return out

        self.last_action = action

        if action == "quit":
            self.should_quit = True
            if self.manual_active and not self.auto_enabled:
                self.raw_linear_x = 0.0
                self.raw_angular_z = 0.0
                out["publish_cmd"] = True
            out["quit"] = True
            return out

        if action == "toggle_auto":
            self.auto_enabled = not self.auto_enabled
            out["auto_enable"] = self.auto_enabled
            self.manual_active = False
            self.raw_linear_x = 0.0
            self.raw_angular_z = 0.0
            out["publish_cmd"] = True
            return out

        if action in ("forward", "backward", "left", "right", "stop"):
            if self.auto_enabled:
                self.auto_enabled = False
                out["auto_enable"] = False
            self.manual_active = True
            if action == "forward":
                self.raw_linear_x, self.raw_angular_z = RAW_DRIVE_SPEED, 0.0
            elif action == "backward":
                self.raw_linear_x, self.raw_angular_z = -RAW_DRIVE_SPEED, 0.0
            elif action == "left":
                self.raw_linear_x, self.raw_angular_z = 0.0, RAW_MAX_ANGULAR
            elif action == "right":
                self.raw_linear_x, self.raw_angular_z = 0.0, -RAW_MAX_ANGULAR
            else:
                self.raw_linear_x, self.raw_angular_z = 0.0, 0.0
            out["publish_cmd"] = True
            return out

        if action == "front_up":
            self.front_up = _clamp_flipper_up(self.front_up + FLIPPER_STEP_RAD)
            out["publish_front"] = True
            return out

        if action == "front_down":
            self.front_up = _clamp_flipper_up(self.front_up - FLIPPER_STEP_RAD)
            out["publish_front"] = True
            return out

        if action == "rear_up":
            self.rear_up = _clamp_flipper_up(self.rear_up + FLIPPER_STEP_RAD)
            out["publish_rear"] = True
            return out

        if action == "rear_down":
            self.rear_up = _clamp_flipper_up(self.rear_up - FLIPPER_STEP_RAD)
            out["publish_rear"] = True
            return out

        if action == "reset":
            self.front_up = 0.0
            self.rear_up = 0.0
            out["publish_front"] = True
            out["publish_rear"] = True
            out["publish_reset"] = True
            return out

        return out
