#!/usr/bin/env python3
"""
Autonomous Navigation & Hazard Handling Node for unit_0 in RMRC 2026C Arena.

Fuses:
  - /lidar/scan        (LaserScan)        : obstacle clearance & left/center/right corridor scoring
  - /terrain/status    (String JSON)      : slope deg, 10 cm K-Rail steps, overhead Negotiate bar
  - /vision/detections (String JSON)      : RED_OBSTACLE, GREEN_TARGET, BLUE_TARGET, WOOD_KRAIL
  - /odom              (Odometry)         : arena progression & goal zone detection

Publishes (throttled via pwm_limiter_node.py to 40% PWM):
  - /cmd_vel_raw           (Twist)
  - /flipper_front/cmd_raw (Float64)
  - /flipper_rear/cmd_raw  (Float64)
  - /auto/status           (String JSON)
"""

import json
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, PointCloud2
import numpy as np
from std_msgs.msg import Bool, Float64, String


class AutonomousNavNode(Node):
    def __init__(self):
        super().__init__("unit0_autonomous_nav")
        self.declare_parameter("auto_start", True)
        self.enabled = bool(self.get_parameter("auto_start").value)

        self.rx = 0.0
        self.ry = -0.40
        self.ryaw = 0.0

        self.front_min = 9.0
        self.left_min = 9.0
        self.right_min = 9.0
        self.left_avg = 1.5
        self.right_avg = 1.5

        self.terrain = {"slope_deg": 0.0, "nearest_krail_m": None, "overhead_bar_m": None}
        self.detections = []
        self.state = "INIT"
        self.target_note = "none"
        self.last_flip_f = -99.0
        self.last_flip_r = -99.0

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel_raw", 10)
        self.front_pub = self.create_publisher(Float64, "/flipper_front/cmd_raw", 10)
        self.rear_pub = self.create_publisher(Float64, "/flipper_rear/cmd_raw", 10)
        self.status_pub = self.create_publisher(String, "/auto/status", 10)

        self.create_subscription(Bool, "/unit0/auto_enable", self.on_enable, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "/lidar", self.on_scan, 10)
        self.create_subscription(LaserScan, "/lidar/scan", self.on_scan, 10)
        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, 10)
        self.create_subscription(String, "/terrain/status", self.on_terrain, 10)
        self.create_subscription(String, "/vision/detections", self.on_vision, 10)

        self.last_logged_state = ""
        self.cloud_front_min = 9.0
        self.create_timer(0.10, self.step)
        self.get_logger().info(f"unit0_autonomous_nav ready (auto_start={self.enabled})")

    def on_cloud(self, msg: PointCloud2):
        offs = {f.name: f.offset for f in msg.fields}
        if not {"x", "y", "z"}.issubset(offs):
            return
        n_pts = msg.width * msg.height
        if n_pts == 0:
            return
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(n_pts, msg.point_step)
        xs = buf[:, offs["x"]:offs["x"] + 4].view(np.float32).ravel()
        ys = buf[:, offs["y"]:offs["y"] + 4].view(np.float32).ravel()
        zs = buf[:, offs["z"]:offs["z"] + 4].view(np.float32).ravel()
        valid = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs)
        xs, ys, zs = xs[valid], ys[valid], zs[valid]
        zg = zs + 0.1785
        # Only treat tall VERTICAL barriers/walls (0.17..0.24 m above floor) as blocking walls!
        # Low <=0.13 m K-Rails and rising 15-deg ramps are CLIMBABLE, and >=0.24 m overhead bars fit above rover.
        wall = (xs > 0.20) & (xs < 1.50) & (np.abs(ys) < 0.26) & (zg > 0.165) & (zg < 0.24)
        self.cloud_front_min = float(np.min(xs[wall])) if np.any(wall) else 4.0

    def on_enable(self, msg: Bool):
        self.enabled = bool(msg.data)
        self.get_logger().info(f"Autonomous mode -> {'ENABLED' if self.enabled else 'MANUAL/PAUSED'}")
        if not self.enabled:
            self.cmd_pub.publish(Twist())

    def on_odom(self, msg: Odometry):
        self.rx = float(msg.pose.pose.position.x)
        self.ry = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.ryaw = math.atan2(siny, cosy)

    def on_scan(self, msg: LaserScan):
        front, left, right = [], [], []
        for i, r in enumerate(msg.ranges):
            if not math.isfinite(r) or r < max(0.08, msg.range_min):
                continue
            d = min(r, 4.0)
            a = msg.angle_min + i * msg.angle_increment
            if abs(a) <= 0.42:
                front.append(d)
            elif 0.42 < a <= 1.35:
                left.append(d)
            elif -1.35 <= a < -0.42:
                right.append(d)
        self.front_min = min(front) if front else 4.0
        self.left_min = min(left) if left else 4.0
        self.right_min = min(right) if right else 4.0
        self.left_avg = sum(left) / len(left) if left else 2.0
        self.right_avg = sum(right) / len(right) if right else 2.0

    def on_terrain(self, msg: String):
        try:
            self.terrain = json.loads(msg.data)
        except Exception:
            pass

    def on_vision(self, msg: String):
        try:
            self.detections = json.loads(msg.data)
        except Exception:
            self.detections = []

    def send_flippers(self, front_up: float, rear_up: float):
        if abs(front_up - self.last_flip_f) > 0.03:
            self.front_pub.publish(Float64(data=front_up))
            self.last_flip_f = front_up
        if abs(rear_up - self.last_flip_r) > 0.03:
            self.rear_pub.publish(Float64(data=rear_up))
            self.last_flip_r = rear_up

    def step(self):
        if not self.enabled:
            self.status_pub.publish(String(data=json.dumps({
                "enabled": False, "state": "MANUAL", "target": self.target_note
            })))
            return

        tw = Twist()
        slope = float(self.terrain.get("slope_deg") or 0.0)
        krail = self.terrain.get("nearest_krail_m")
        overhead = self.terrain.get("overhead_bar_m")

        # Ignore overhead red Negotiate bars (bounding box center in upper 48% of 480px camera frame)
        red_near = [
            d for d in self.detections
            if d.get("class") == "RED_OBSTACLE"
            and d.get("distance_m") is not None
            and d["distance_m"] < 0.58
            and (d["bbox_px"][1] + 0.5 * d["bbox_px"][3]) > 230
        ]
        green_seen = [
            d for d in self.detections
            if d.get("class") == "GREEN_TARGET" and d.get("distance_m") is not None
        ]

        # Decide target note
        if green_seen:
            gd = min(d["distance_m"] for d in green_seen)
            self.target_note = f"GREEN_TARGET@{gd:.2f}m"
        elif red_near:
            rd = min(d["distance_m"] for d in red_near)
            self.target_note = f"RED_OBSTACLE@{rd:.2f}m"
        else:
            self.target_note = "scanning"

        eff_front = min(self.front_min, self.cloud_front_min)

        # State machine (note: cmd_vel_raw gets scaled by 0.40 inside pwm_limiter_node.py)
        if self.rx > 2.65 and green_seen and min(d["distance_m"] for d in green_seen) < 0.85:
            self.state = "GOAL_GREEN_SCAN"
            tw.linear.x = 0.0
            tw.angular.z = 0.90  # gentle scan to finish mapping goal bay
            self.send_flippers(0.0, 0.0)
        elif self.cloud_front_min < 0.32 or self.front_min < 0.26:
            self.state = "AVOID_WALL"
            tw.linear.x = -0.15
            tw.angular.z = 2.80 if self.left_avg >= self.right_avg else -2.80
            self.send_flippers(0.15, 0.10)
        elif red_near and overhead is None and self.cloud_front_min < 0.55:
            self.state = "AVOID_PINCH_POINT"
            tw.linear.x = 0.30
            tw.angular.z = 2.20 if self.left_avg >= self.right_avg else -2.20
            self.send_flippers(0.10, 0.10)
        elif krail is not None and krail < 0.55:
            self.state = "CROSS_KRAIL_10CM"
            tw.linear.x = 0.722  # full 40% PWM climb thrust (0.289 m/s)
            tw.angular.z = 0.0
            self.send_flippers(0.48, 0.18)
        elif abs(slope) > 6.0:
            self.state = "CLIMB_15DEG_RAMP"
            tw.linear.x = 0.722
            tw.angular.z = 0.0
            self.send_flippers(0.22, 0.22)
        else:
            self.state = "EXPLORE_SLAM"
            # Mild centering away from closer side wall
            turn_bias = max(-1.2, min(1.2, 1.0 * (self.left_avg - self.right_avg)))
            tw.linear.x = 0.722  # full 40% PWM (0.289 m/s)
            tw.angular.z = turn_bias
            self.send_flippers(0.12, 0.08)

        if self.state != self.last_logged_state:
            self.get_logger().info(f"[AUTO] {self.state} | front={eff_front:.2f}m slope={slope:+.1f}d target={self.target_note}")
            self.last_logged_state = self.state

        self.cmd_pub.publish(tw)
        self.status_pub.publish(String(data=json.dumps({
            "enabled": True,
            "state": self.state,
            "target": self.target_note,
            "front_m": round(self.front_min, 2),
            "left_m": round(self.left_avg, 2),
            "right_m": round(self.right_avg, 2),
            "slope_deg": round(slope, 1),
        })))


def main():
    rclpy.init()
    node = AutonomousNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
