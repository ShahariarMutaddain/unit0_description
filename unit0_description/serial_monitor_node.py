#!/usr/bin/env python3
"""
Terminal 5: Live Gazebo Telemetry & Motor PWM Serial Monitor for unit_0.

Prints a clean real-time serial-monitor dashboard (4 Hz) showing:
  - Gazebo sim time (/clock) & live Pose (X, Y, Z, Yaw deg)
  - Track speeds (v_L, v_R m/s) & signed PWM % output per motor (capped at 40% PWM)
  - Estimated 25GA370 motor voltage & RPM
  - Flipper joint targets (Front°, Rear°)
  - LiDAR terrain slope, K-Rail step, overhead clearance
  - CV object detections & SLAM map progress & Autonomous state
"""

import json
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64, String


TRACK_SEP = 0.160
MAX_NO_LOAD_V = 0.722  # 500 RPM @ 100% PWM (12V)


class SerialMonitorNode(Node):
    def __init__(self):
        super().__init__("unit0_serial_monitor")
        self.sim_t = 0.0
        self.has_clock = False
        self.x = self.y = self.z = self.yaw = 0.0
        self.v = self.w = 0.0
        self.cmd_v = self.cmd_w = 0.0
        self.f_cmd = self.r_cmd = 0.0
        self.pwm_line = "PWM=40% | V_eff=4.8V | Motor=200RPM"
        self.terrain = {}
        self.cv_objs = []
        self.auto = {"state": "INIT", "enabled": False, "target": "none"}
        self.slam = {"mapped_cells": 0, "explored_pct": 0.0}

        self.create_subscription(Clock, "/clock", self.on_clock, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.create_subscription(Float64, "/flipper_front/cmd_pos", self.on_f, 10)
        self.create_subscription(Float64, "/flipper_rear/cmd_pos", self.on_r, 10)
        self.create_subscription(String, "/motor/pwm_status", self.on_pwm, 10)
        self.create_subscription(String, "/terrain/status", self.on_terrain, 10)
        self.create_subscription(String, "/vision/detections", self.on_cv, 10)
        self.create_subscription(String, "/auto/status", self.on_auto, 10)
        self.create_subscription(String, "/slam/status", self.on_slam, 10)

        self.create_timer(0.25, self.print_frame)

    def on_clock(self, msg: Clock):
        self.has_clock = True
        self.sim_t = msg.clock.sec + msg.clock.nanosec * 1e-9

    def on_odom(self, msg: Odometry):
        self.x = float(msg.pose.pose.position.x)
        self.y = float(msg.pose.pose.position.y)
        self.z = float(msg.pose.pose.position.z)
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.degrees(math.atan2(siny, cosy))
        self.v = float(msg.twist.twist.linear.x)
        self.w = float(msg.twist.twist.angular.z)

    def on_cmd(self, msg: Twist):
        self.cmd_v = float(msg.linear.x)
        self.cmd_w = float(msg.angular.z)

    def on_f(self, msg: Float64):
        self.f_cmd = math.degrees(-float(msg.data))  # + = UP

    def on_r(self, msg: Float64):
        self.r_cmd = math.degrees(float(msg.data))   # + = UP

    def on_pwm(self, msg: String):
        self.pwm_line = msg.data

    def on_terrain(self, msg: String):
        try:
            self.terrain = json.loads(msg.data)
        except Exception:
            pass

    def on_cv(self, msg: String):
        try:
            self.cv_objs = json.loads(msg.data)
        except Exception:
            pass

    def on_auto(self, msg: String):
        try:
            self.auto = json.loads(msg.data)
        except Exception:
            pass

    def on_slam(self, msg: String):
        try:
            self.slam = json.loads(msg.data)
        except Exception:
            pass

    def print_frame(self):
        v_r = self.cmd_v + 0.5 * self.cmd_w * TRACK_SEP
        v_l = self.cmd_v - 0.5 * self.cmd_w * TRACK_SEP
        pwm_l = max(-40.0, min(40.0, 100.0 * v_l / MAX_NO_LOAD_V))
        pwm_r = max(-40.0, min(40.0, 100.0 * v_r / MAX_NO_LOAD_V))
        rpm_l = 5.0 * pwm_l
        rpm_r = 5.0 * pwm_r

        cv_txt = ", ".join(
            f"{o['class']}({o['distance_m']}m)" for o in self.cv_objs[:4]
        ) or "none"
        gz_state = "LIVE" if self.has_clock else "WAIT"
        slope = self.terrain.get("slope_deg", 0.0)
        krail = self.terrain.get("nearest_krail_m")
        oh = self.terrain.get("overhead_bar_m")

        line = (
            f"[{gz_state} t={self.sim_t:6.2f}s] "
            f"POSE=({self.x:+.2f},{self.y:+.2f},{self.z:+.2f}m yaw={self.yaw:+5.1f}deg) | "
            f"PWM L:{pwm_l:+5.1f}%({rpm_l:+4.0f}rpm) R:{pwm_r:+5.1f}%({rpm_r:+4.0f}rpm) | "
            f"FLIP F:{self.f_cmd:+5.1f}d R:{self.r_cmd:+5.1f}d | "
            f"AUTO:{self.auto.get('state','?')} | "
            f"TERR slope={slope:+.1f}d step={krail} over={oh} | "
            f"SLAM={self.slam.get('mapped_cells',0)}c({self.slam.get('explored_pct',0.0)}%) | "
            f"CV:[{cv_txt}]"
        )
        print(line, flush=True)


def main():
    rclpy.init()
    node = SerialMonitorNode()
    print("=== unit_0 SERIAL MONITOR (Gazebo Telemetry + 40% PWM + SLAM + CV) ===", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
