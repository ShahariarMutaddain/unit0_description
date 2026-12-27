#!/usr/bin/env python3
"""
Zero-extra-dependency GUI Manual Control Panel for unit_0.

Uses OpenCV (python3-opencv, already required by unit0_description) to render a
compact single-window dashboard with clickable buttons and keyboard bindings so
`ros2 launch unit0_description gazebo_only_cv_slam.launch.py` provides full
manual + autonomous control from a single command in a single terminal.

Publishes (through pwm_limiter_node.py for 40% PWM capping):
  /cmd_vel_raw            (geometry_msgs/Twist)
  /flipper_front/cmd_raw  (std_msgs/Float64)
  /flipper_rear/cmd_raw   (std_msgs/Float64)
  /unit0/auto_enable      (std_msgs/Bool)
  /unit0/reset            (std_msgs/Empty)

Subscribes (live status sync):
  /odom                   (nav_msgs/Odometry)
  /auto/status            (std_msgs/String JSON)
  /unit0/auto_enable      (std_msgs/Bool)
  /gz/joint_states        (sensor_msgs/JointState)
  /motor/pwm_status       (std_msgs/String)
"""

import json
import math
import os
import queue
import sys
import threading

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, Float64, String

try:
    from .control_panel_utils import (
        PANEL_BUTTONS,
        PANEL_HEIGHT,
        PANEL_WIDTH,
        ControlPanelState,
        find_button_at,
        key_code_to_action,
    )
    from .nav_utils import (
        ROLL_BRACE_DEG,
        ROLL_CAUTION_DEG,
        ROLL_CRITICAL_DEG,
        quat_to_rpy,
    )
except ImportError:
    from control_panel_utils import (
        PANEL_BUTTONS,
        PANEL_HEIGHT,
        PANEL_WIDTH,
        ControlPanelState,
        find_button_at,
        key_code_to_action,
    )
    from nav_utils import (
        ROLL_BRACE_DEG,
        ROLL_CAUTION_DEG,
        ROLL_CRITICAL_DEG,
        quat_to_rpy,
    )


WINDOW_TITLE = "unit_0 Control Panel"


def _has_gui_display() -> bool:
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _angle_color(abs_deg: float):
    """Return BGR color for roll/pitch indicator bars."""
    if abs_deg >= ROLL_CRITICAL_DEG:
        return (60, 70, 240)   # red
    if abs_deg >= ROLL_BRACE_DEG:
        return (40, 155, 250)  # orange
    if abs_deg >= ROLL_CAUTION_DEG:
        return (50, 215, 245)  # amber
    return (80, 210, 110)      # green


def _draw_angle_bar(img, x, y, w, h, label, deg, max_deg=45.0):
    cv2.putText(img, f"{label}: {deg:+5.1f} deg", (x, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 226, 234), 1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + w, y + h), (42, 48, 58), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (75, 84, 98), 1)
    mid = x + w // 2
    cv2.line(img, (mid, y), (mid, y + h), (130, 138, 150), 1)
    frac = max(-1.0, min(1.0, deg / max_deg))
    bar_x = int(mid + frac * (w // 2 - 2))
    col = _angle_color(abs(deg))
    x0, x1 = (mid, bar_x) if bar_x >= mid else (bar_x, mid)
    if x1 > x0:
        cv2.rectangle(img, (x0, y + 2), (x1, y + h - 2), col, -1)


def _draw_flipper_diagram(img, cx, cy, front_up_rad, rear_up_rad):
    """Draw compact side-view flipper orientation schematic (front right, rear left)."""
    body_w, body_h = 84, 24
    bx0, by0 = cx - body_w // 2, cy - body_h // 2
    bx1, by1 = cx + body_w // 2, cy + body_h // 2

    # Ground line
    cv2.line(img, (cx - 104, by1 + 10), (cx + 104, by1 + 10), (70, 78, 92), 1)
    # Main chassis + wheels
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (58, 70, 88), -1)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (150, 165, 185), 1)
    cv2.circle(img, (bx0 + 10, by1 + 2), 8, (110, 120, 132), 2)
    cv2.circle(img, (bx1 - 10, by1 + 2), 8, (110, 120, 132), 2)

    arm_len = 32
    # Front flipper (+X right; +front_up tips UP on screen -> -dy)
    fx0, fy0 = bx1 - 10, by1 + 2
    fx1 = int(fx0 + arm_len * math.cos(front_up_rad))
    fy1 = int(fy0 - arm_len * math.sin(front_up_rad))
    cv2.line(img, (fx0, fy0), (fx1, fy1), (40, 200, 255), 5, cv2.LINE_AA)
    cv2.circle(img, (fx1, fy1), 4, (100, 230, 255), -1)

    # Rear flipper (-X left; +rear_up tips UP on screen -> -dy)
    rx0, ry0 = bx0 + 10, by1 + 2
    rx1 = int(rx0 - arm_len * math.cos(rear_up_rad))
    ry1 = int(ry0 - arm_len * math.sin(rear_up_rad))
    cv2.line(img, (rx0, ry0), (rx1, ry1), (110, 215, 145), 5, cv2.LINE_AA)
    cv2.circle(img, (rx1, ry1), 4, (150, 240, 180), -1)

    cv2.putText(img, "REAR", (cx - 102, by0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150, 190, 165), 1, cv2.LINE_AA)
    cv2.putText(img, "FRONT", (cx + 66, by0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 205, 235), 1, cv2.LINE_AA)


def render_panel(state: ControlPanelState, hover_action=None) -> np.ndarray:
    img = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), (26, 30, 38), dtype=np.uint8)

    # Header bar
    cv2.rectangle(img, (0, 0), (PANEL_WIDTH, 48), (18, 21, 28), -1)
    cv2.putText(img, "unit_0  CONTROL PANEL", (16, 31),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (238, 242, 248), 2, cv2.LINE_AA)
    if state.round_complete and state.auto_enabled:
        pill_bg, pill_txt = (46, 152, 72), "ROUND DONE"
    elif state.auto_enabled:
        pill_bg, pill_txt = (46, 152, 72), "AUTO ON"
    else:
        pill_bg, pill_txt = (36, 138, 212), "MANUAL"
    cv2.rectangle(img, (398, 9), (546, 39), pill_bg, -1)
    (ptw, pth), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
    cv2.putText(img, pill_txt, (398 + (148 - ptw) // 2, 9 + (30 + pth) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

    # Telemetry card
    cv2.rectangle(img, (14, 58), (546, 218), (34, 39, 49), -1)
    cv2.rectangle(img, (14, 58), (546, 218), (62, 70, 84), 1)
    pwm_short = state.pwm_text.split("|")[0].strip() if "|" in state.pwm_text else state.pwm_text
    nav_disp = state.nav_state if len(state.nav_state) <= 27 else state.nav_state[:26] + "."
    cv2.putText(img, f"STATE: {nav_disp}", (26, 77),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (230, 236, 244), 1, cv2.LINE_AA)
    stab_disp = state.stab_mode.replace("PITCH_UP_CLIMB_CAP", "PITCH_UP_CAP")
    stab_disp = stab_disp if len(stab_disp) <= 17 else stab_disp[:16] + "."
    cv2.putText(img, f"STAB: {stab_disp}", (294, 77),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (170, 210, 245), 1, cv2.LINE_AA)
    cv2.putText(img, pwm_short, (466, 77),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 200, 218), 1, cv2.LINE_AA)
    phase_col = (95, 225, 130) if state.round_complete else (175, 190, 208)
    phase_txt = f"PHASE: {state.nav_phase}  |  t={state.elapsed_s:.1f}s  |  SLOPE: {state.terrain_slope_deg:+.1f}d"
    cv2.putText(img, phase_txt, (26, 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, phase_col, 1, cv2.LINE_AA)

    _draw_angle_bar(img, 26, 114, 232, 16, "ROLL", state.roll_deg)
    _draw_angle_bar(img, 294, 114, 238, 16, "PITCH", state.pitch_deg)

    _draw_flipper_diagram(img, 142, 168, state.actual_front_up, state.actual_rear_up)
    cv2.putText(
        img,
        f"Front: {math.degrees(state.actual_front_up):+5.1f}d  (cmd {state.front_up:+.2f})",
        (294, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (120, 215, 245), 1, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"Rear:  {math.degrees(state.actual_rear_up):+5.1f}d  (cmd {state.rear_up:+.2f})",
        (294, 171), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (130, 225, 160), 1, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"Drive: v={state.meas_v:+.2f} m/s  w={state.meas_w:+.2f} r/s",
        (294, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (205, 212, 224), 1, cv2.LINE_AA,
    )
    fm_disp = state.flipper_mode.replace("CLIMB_UP_OVERHEAD_CAP", "CLIMB_BAR_CAP")
    fm_disp = fm_disp if len(fm_disp) <= 16 else fm_disp[:15] + "."
    cv_disp = state.cv_action.replace("OVERHEAD_BAR_CLEAR", "BAR_CLEAR")
    cv_disp = cv_disp if len(cv_disp) <= 16 else cv_disp[:15] + "."
    cv2.putText(
        img,
        f"Flip: {fm_disp} | CV: {cv_disp}",
        (294, 208), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (175, 205, 235), 1, cv2.LINE_AA,
    )

    # Section labels
    cv2.putText(img, "DRIVE (overrides Auto)", (16, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 176, 192), 1, cv2.LINE_AA)
    cv2.putText(img, "FLIPPERS (+UP / -DOWN)", (302, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 176, 192), 1, cv2.LINE_AA)

    # Buttons
    palette = {
        "neutral": (64, 72, 86),
        "drive": (122, 84, 48),
        "stop": (58, 60, 176),
        "flipper": (72, 102, 88),
        "auto": (46, 140, 68) if state.auto_enabled else (36, 130, 196),
        "danger": (68, 68, 92),
    }
    for btn in PANEL_BUTTONS:
        bg = palette.get(btn.accent, (64, 72, 86))
        if hover_action == btn.action:
            bg = tuple(min(255, c + 28) for c in bg)
        if state.manual_active and (
            (btn.action == "forward" and state.raw_linear_x > 0)
            or (btn.action == "backward" and state.raw_linear_x < 0)
            or (btn.action == "left" and state.raw_angular_z > 0)
            or (btn.action == "right" and state.raw_angular_z < 0)
        ):
            bg = (180, 128, 52)

        cv2.rectangle(img, (btn.x, btn.y), (btn.x + btn.w, btn.y + btn.h), bg, -1)
        cv2.rectangle(img, (btn.x, btn.y), (btn.x + btn.w, btn.y + btn.h), (125, 136, 152), 1)
        label = btn.label
        if btn.action == "toggle_auto":
            label = "N  AUTO: ON  (click to pause)" if state.auto_enabled else "N  AUTO: OFF (click to resume)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        tx = btn.x + (btn.w - tw) // 2
        ty = btn.y + (btn.h + th) // 2
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 248, 252), 1, cv2.LINE_AA)

    cv2.putText(
        img,
        "Keys (focus): W/S/A/D Drive | I/K Front | U/J Rear | N Auto | Space Stop | R Reset | Q Close",
        (14, 458), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 160, 176), 1, cv2.LINE_AA,
    )
    return img


class ControlPanelNode(Node):
    def __init__(self):
        super().__init__("unit0_control_panel")
        self.declare_parameter("auto_start", True)
        auto_start = bool(self.get_parameter("auto_start").value)
        self.state = ControlPanelState(auto_enabled=auto_start)
        self.lock = threading.Lock()
        self.action_queue = queue.Queue()

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel_raw", 10)
        self.front_pub = self.create_publisher(Float64, "/flipper_front/cmd_raw", 10)
        self.rear_pub = self.create_publisher(Float64, "/flipper_rear/cmd_raw", 10)
        self.auto_pub = self.create_publisher(Bool, "/unit0/auto_enable", 10)
        self.reset_pub = self.create_publisher(Empty, "/unit0/reset", 10)

        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(String, "/auto/status", self.on_auto_status, 10)
        self.create_subscription(Bool, "/unit0/auto_enable", self.on_auto_enable, 10)
        self.create_subscription(JointState, "/gz/joint_states", self.on_joint_states, 10)
        self.create_subscription(String, "/motor/pwm_status", self.on_pwm_status, 10)

        self.create_timer(0.08, self.step_ros)
        self.get_logger().info(f"unit0_control_panel ready (auto_start={auto_start})")

    def on_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        roll, pitch, yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
        with self.lock:
            self.state.roll_deg = math.degrees(roll)
            self.state.pitch_deg = math.degrees(pitch)
            self.state.yaw_deg = math.degrees(yaw)
            self.state.meas_v = float(msg.twist.twist.linear.x)
            self.state.meas_w = float(msg.twist.twist.angular.z)

    def on_auto_status(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        with self.lock:
            if "enabled" in data:
                self.state.sync_auto_state(bool(data["enabled"]))
            self.state.nav_state = str(data.get("state", self.state.nav_state))
            self.state.nav_phase = str(data.get("phase", self.state.nav_phase))
            self.state.round_complete = bool(data.get("round_complete", self.state.round_complete))
            if "elapsed_s" in data:
                try:
                    self.state.elapsed_s = float(data["elapsed_s"])
                except (TypeError, ValueError):
                    pass
            self.state.stab_mode = str(data.get("stabilization_mode", self.state.stab_mode))
            self.state.flipper_mode = str(data.get("flipper_mode", self.state.flipper_mode))
            self.state.cv_action = str(data.get("cv_action", self.state.cv_action))
            if "terrain_slope_deg" in data or "slope_deg" in data:
                try:
                    self.state.terrain_slope_deg = float(data.get("terrain_slope_deg", data.get("slope_deg", 0.0)))
                except (TypeError, ValueError):
                    pass
            # Sync commanded flipper angles while Auto is ON so the readout reflects live Auto posture
            if self.state.auto_enabled:
                if "flipper_front_up" in data:
                    try:
                        self.state.front_up = float(data["flipper_front_up"])
                    except (TypeError, ValueError):
                        pass
                if "flipper_rear_up" in data:
                    try:
                        self.state.rear_up = float(data["flipper_rear_up"])
                    except (TypeError, ValueError):
                        pass

    def on_auto_enable(self, msg: Bool):
        with self.lock:
            self.state.sync_auto_state(bool(msg.data))

    def on_joint_states(self, msg: JointState):
        with self.lock:
            for name, pos in zip(msg.name, msg.position):
                # Convert URDF joint angle back to user convention (+ = tips UP)
                if name == "Rev_CrossShaft_Front":
                    self.state.actual_front_up = -float(pos)
                elif name == "Rev_CrossShaft_Rear":
                    self.state.actual_rear_up = float(pos)

    def on_pwm_status(self, msg: String):
        with self.lock:
            self.state.pwm_text = msg.data

    def step_ros(self):
        while not self.action_queue.empty():
            try:
                action = self.action_queue.get_nowait()
            except queue.Empty:
                break
            with self.lock:
                effect = self.state.apply_action(action)
                vx, wz = self.state.raw_linear_x, self.state.raw_angular_z
                f_up, r_up = self.state.front_up, self.state.rear_up
            if effect["auto_enable"] is not None:
                self.auto_pub.publish(Bool(data=bool(effect["auto_enable"])))
            if effect["publish_front"]:
                self.front_pub.publish(Float64(data=float(f_up)))
            if effect["publish_rear"]:
                self.rear_pub.publish(Float64(data=float(r_up)))
            if effect["publish_reset"]:
                self.reset_pub.publish(Empty())
            if effect["publish_cmd"]:
                tw = Twist()
                tw.linear.x = float(vx)
                tw.angular.z = float(wz)
                self.cmd_pub.publish(tw)

        # Keep publishing latched manual drive velocity (overrides autonomy cleanly)
        with self.lock:
            manual_pub = self.state.manual_active and not self.state.auto_enabled and not self.state.should_quit
            vx, wz = self.state.raw_linear_x, self.state.raw_angular_z
        if manual_pub:
            tw = Twist()
            tw.linear.x = float(vx)
            tw.angular.z = float(wz)
            self.cmd_pub.publish(tw)


def main():
    if not _has_gui_display():
        print(
            "[unit0_control_panel] No DISPLAY/WAYLAND_DISPLAY detected; "
            "skipping GUI control panel (use `ros2 run unit0_description teleop_panel.py` for CLI control).",
            file=sys.stderr,
        )
        return

    rclpy.init()
    node = ControlPanelNode()
    hover_state = {"action": None}

    def on_mouse(event, x, y, _flags, _param):
        btn = find_button_at(x, y)
        hover_state["action"] = btn.action if btn is not None else None
        if event == cv2.EVENT_LBUTTONDOWN and btn is not None:
            node.action_queue.put(btn.action)

    gui_ok = True
    try:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_TITLE, on_mouse)
    except Exception as exc:
        node.get_logger().warn(f"Control panel GUI unavailable ({exc}); exiting panel safely without affecting Gazebo.")
        gui_ok = False

    try:
        while gui_ok and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            with node.lock:
                frame = render_panel(node.state, hover_action=hover_state["action"])
                quit_req = node.state.should_quit
            if quit_req:
                break
            try:
                cv2.imshow(WINDOW_TITLE, frame)
                key = cv2.waitKey(40)
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    node.action_queue.put("quit")
                    rclpy.spin_once(node, timeout_sec=0.02)
                    break
            except Exception as exc:
                node.get_logger().warn(f"Control panel display closed ({exc}); exiting panel cleanly.")
                break

            action = key_code_to_action(key)
            if action is not None:
                node.action_queue.put(action)
                if action == "quit":
                    node.step_ros()
                    break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyWindow(WINDOW_TITLE)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
