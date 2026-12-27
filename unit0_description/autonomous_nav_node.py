#!/usr/bin/env python3
"""
Autonomous Full-Round Navigation & Hazard Handling Node for unit_0 in RMRC 2026C Arena.

Fuses:
  - /lidar, /lidar/scan (LaserScan)       : fallback obstacle clearance & stall signature
  - /lidar/points       (PointCloud2)     : gravity-leveled, vertical-wall filtered 3D clearances
  - /terrain/status     (String JSON)     : slope deg, K-Rail steps, overhead bar
  - /slam/status        (String JSON)     : scan-matched (x, y, yaw) pose & wheel-slip flag
  - /vision/detections  (String JSON)     : RED_OBSTACLE, GREEN_TARGET, BLUE_TARGET, WOOD_KRAIL
  - /odom               (Odometry)        : attitude (roll/pitch) & fallback progression pose

Mission phases:
  LANE_A_OUTBOUND -> TURNAROUND_TO_LANE_B -> LANE_B_RETURN -> RETURN_TO_START -> ROUND_COMPLETE

Publishes (throttled via pwm_limiter_node.py to 40% PWM):
  - /cmd_vel_raw           (Twist)
  - /flipper_front/cmd_raw (Float64)
  - /flipper_rear/cmd_raw  (Float64)
  - /auto/status           (String JSON)
"""

import json
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Bool, Empty, Float64, String

try:
    from .nav_utils import (
        LIDAR_HEIGHT_ABOVE_GROUND_M,
        NavStateMachine,
        compute_cloud_sectors,
        filter_vertical_wall_points,
        level_point_cloud,
        quat_to_rpy,
    )
except ImportError:
    from nav_utils import (
        LIDAR_HEIGHT_ABOVE_GROUND_M,
        NavStateMachine,
        compute_cloud_sectors,
        filter_vertical_wall_points,
        level_point_cloud,
        quat_to_rpy,
    )


class AutonomousNavNode(Node):
    def __init__(self):
        super().__init__("unit0_autonomous_nav")
        self.declare_parameter("auto_start", True)
        self.enabled = bool(self.get_parameter("auto_start").value)
        self.sm = NavStateMachine(enabled=self.enabled, stall_cycles=28)

        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_roll = 0.0
        self.odom_pitch = 0.0
        self.odom_yaw = 0.0
        self.has_odom = False

        self.slam_x = None
        self.slam_y = None
        self.slam_yaw = None
        self.slip_flag = False

        self.has_scan = False
        self.has_cloud = False
        self.front_min = 4.0
        self.back_min = 4.0
        self.left_min = 4.0
        self.right_min = 4.0
        self.left_avg = 2.0
        self.right_avg = 2.0
        self.scan_signature = None

        self.cloud_sectors = {
            "front_min": 4.0,
            "back_min": 4.0,
            "left_min": 4.0,
            "right_min": 4.0,
            "left_avg": 2.0,
            "right_avg": 2.0,
        }

        self.terrain = {
            "slope_deg": 0.0,
            "descent_ahead": False,
            "ascent_ahead": False,
            "nearest_krail_m": None,
            "overhead_bar_m": None,
        }
        self.detections = []
        self.last_flip_f = -99.0
        self.last_flip_r = -99.0
        self.flip_heartbeat_ticks = 0
        self.last_logged_state = ""
        self.last_logged_phase = ""
        self.last_step_t = time.monotonic()

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel_raw", 10)
        self.front_pub = self.create_publisher(Float64, "/flipper_front/cmd_raw", 10)
        self.rear_pub = self.create_publisher(Float64, "/flipper_rear/cmd_raw", 10)
        self.status_pub = self.create_publisher(String, "/auto/status", 10)

        self.create_subscription(Bool, "/unit0/auto_enable", self.on_enable, 10)
        self.create_subscription(Empty, "/unit0/reset", self.on_reset, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "/lidar", self.on_scan, 10)
        self.create_subscription(LaserScan, "/lidar/scan", self.on_scan, 10)
        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, 10)
        self.create_subscription(String, "/terrain/status", self.on_terrain, 10)
        self.create_subscription(String, "/slam/status", self.on_slam, 10)
        self.create_subscription(String, "/vision/detections", self.on_vision, 10)

        self.create_timer(0.10, self.step)
        self.get_logger().info(f"unit0_autonomous_nav ready (auto_start={self.enabled})")

    def on_cloud(self, msg: PointCloud2):
        offs = {f.name: f.offset for f in msg.fields}
        if not {"x", "y", "z"}.issubset(offs):
            return
        n_pts = msg.width * msg.height
        step = msg.point_step
        if n_pts == 0 or step < 12 or len(msg.data) < n_pts * step:
            return
        buf = np.frombuffer(msg.data, dtype=np.uint8)[:n_pts * step].reshape(n_pts, step)
        xs = buf[:, offs["x"]:offs["x"] + 4].view(np.float32).ravel()
        ys = buf[:, offs["y"]:offs["y"] + 4].view(np.float32).ravel()
        zs = buf[:, offs["z"]:offs["z"] + 4].view(np.float32).ravel()
        pts = np.column_stack((xs, ys, zs))
        pts = pts[np.isfinite(pts).all(axis=1)]
        # Gravity-align before wall filtering so descending ramps do not alias floor into walls
        pts_level = level_point_cloud(pts, self.odom_roll, self.odom_pitch)
        wall_pts = filter_vertical_wall_points(pts_level, lidar_height_m=LIDAR_HEIGHT_ABOVE_GROUND_M)
        self.cloud_sectors = compute_cloud_sectors(wall_pts)
        self.has_cloud = True

    def on_enable(self, msg: Bool):
        self.enabled = bool(msg.data)
        self.sm.set_enabled(self.enabled)
        self.last_flip_f = -99.0
        self.last_flip_r = -99.0
        self.last_step_t = time.monotonic()
        self.get_logger().info(f"Autonomous mode -> {'ENABLED' if self.enabled else 'MANUAL/PAUSED'}")
        if not self.enabled:
            self.cmd_pub.publish(Twist())

    def on_reset(self, _msg: Empty):
        self.last_flip_f = -99.0
        self.last_flip_r = -99.0
        if not self.enabled:
            self.front_pub.publish(Float64(data=0.0))
            self.rear_pub.publish(Float64(data=0.0))
        elif self.sm.round_complete:
            # Explicit reset after round completion arms a fresh round.
            self.sm.reset_round()
            self.get_logger().info("[AUTO] Round state reset to LANE_A_OUTBOUND")

    def on_odom(self, msg: Odometry):
        self.has_odom = True
        self.odom_x = float(msg.pose.pose.position.x)
        self.odom_y = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        self.odom_roll, self.odom_pitch, self.odom_yaw = quat_to_rpy(q.x, q.y, q.z, q.w)

    def on_slam(self, msg: String):
        try:
            data = json.loads(msg.data)
            if "pose_x" in data:
                self.slam_x = float(data["pose_x"])
            if "pose_y" in data:
                self.slam_y = float(data["pose_y"])
            if "pose_yaw_deg" in data:
                self.slam_yaw = math.radians(float(data["pose_yaw_deg"]))
            self.slip_flag = bool(data.get("slip_detected", False))
        except Exception:
            pass

    def on_scan(self, msg: LaserScan):
        front, back, left, right, sig = [], [], [], [], []
        stride = max(1, len(msg.ranges) // 24)
        for i, r in enumerate(msg.ranges):
            if not math.isfinite(r) or r < max(0.08, msg.range_min):
                continue
            d = min(r, 4.0)
            if i % stride == 0:
                sig.append(d)
            a = msg.angle_min + i * msg.angle_increment
            if abs(a) <= 0.42:
                front.append(d)
            elif abs(a) >= 2.65:
                back.append(d)
            elif 0.42 < a <= 1.35:
                left.append(d)
            elif -1.35 <= a < -0.42:
                right.append(d)
        self.front_min = min(front) if front else 4.0
        self.back_min = min(back) if back else 4.0
        self.left_min = min(left) if left else 4.0
        self.right_min = min(right) if right else 4.0
        self.left_avg = sum(left) / len(left) if left else 2.0
        self.right_avg = sum(right) / len(right) if right else 2.0
        if sig:
            self.scan_signature = tuple(sig)
        self.has_scan = True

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
        self.flip_heartbeat_ticks += 1
        force = self.flip_heartbeat_ticks >= 15
        if force:
            self.flip_heartbeat_ticks = 0
        if force or abs(front_up - self.last_flip_f) > 0.03:
            self.front_pub.publish(Float64(data=front_up))
            self.last_flip_f = front_up
        if force or abs(rear_up - self.last_flip_r) > 0.03:
            self.rear_pub.publish(Float64(data=rear_up))
            self.last_flip_r = rear_up

    def step(self):
        now = time.monotonic()
        dt = max(0.02, min(0.25, now - self.last_step_t))
        self.last_step_t = now

        roll_deg = math.degrees(self.odom_roll)
        pitch_deg = math.degrees(self.odom_pitch)
        tilted = abs(roll_deg) >= 10.0 or abs(pitch_deg) >= 10.0

        # Fuse 2D LaserScan sectors with gravity-leveled, vertical-wall-filtered 3D cloud sectors.
        # While pitched/rolled on ramps or crests, ignore un-leveled 2D LaserScan hits so the
        # flat bay floor does not trigger false reverse AVOID_WALL oscillation.
        if self.has_cloud:
            left_avg = self.cloud_sectors["left_avg"] if tilted else min(self.left_avg, self.cloud_sectors["left_avg"])
            right_avg = self.cloud_sectors["right_avg"] if tilted else min(self.right_avg, self.cloud_sectors["right_avg"])
            left_min = self.cloud_sectors["left_min"] if tilted else min(self.left_min, self.cloud_sectors["left_min"])
            right_min = self.cloud_sectors["right_min"] if tilted else min(self.right_min, self.cloud_sectors["right_min"])
            back_min = self.cloud_sectors["back_min"] if tilted else min(self.back_min, self.cloud_sectors["back_min"])
            cloud_front = self.cloud_sectors["front_min"]
            front_min = cloud_front if tilted else self.front_min
        else:
            left_avg = self.left_avg
            right_avg = self.right_avg
            left_min = self.left_min
            right_min = self.right_min
            back_min = self.back_min
            cloud_front = 4.0
            front_min = self.front_min

        pos_x = self.slam_x if self.slam_x is not None else self.odom_x
        pos_y = self.slam_y if self.slam_y is not None else self.odom_y
        yaw_rad = self.slam_yaw if self.slam_yaw is not None else self.odom_yaw
        slope = float(self.terrain.get("slope_deg") or 0.0)
        descent_ahead = bool(self.terrain.get("descent_ahead", False))
        ascent_ahead = bool(self.terrain.get("ascent_ahead", False))
        krail = self.terrain.get("nearest_krail_m")
        overhead = self.terrain.get("overhead_bar_m")

        sig = self.scan_signature
        if sig is None and self.has_cloud:
            sig = (
                self.cloud_sectors["front_min"],
                self.cloud_sectors["back_min"],
                self.cloud_sectors["left_min"],
                self.cloud_sectors["right_min"],
                self.cloud_sectors["left_avg"],
                self.cloud_sectors["right_avg"],
            )

        decision = self.sm.step(
            has_sensors=self.has_odom and (self.has_scan or self.has_cloud),
            pos_x=pos_x,
            pos_y=pos_y,
            yaw_rad=yaw_rad,
            front_min=front_min,
            cloud_front_min=cloud_front,
            left_avg=left_avg,
            right_avg=right_avg,
            left_min=left_min,
            right_min=right_min,
            back_min=back_min,
            slope_deg=slope,
            nearest_krail_m=krail,
            overhead_bar_m=overhead,
            detections=self.detections,
            scan_signature=sig,
            odom_xy=(self.odom_x, self.odom_y) if self.has_odom else None,
            slip_flag=self.slip_flag,
            roll_rad=self.odom_roll,
            pitch_rad=self.odom_pitch,
            dt=dt,
            descent_ahead=descent_ahead,
            ascent_ahead=ascent_ahead,
        )

        if not self.enabled:
            self.status_pub.publish(String(data=json.dumps({
                "enabled": False,
                "state": decision["state"],
                "phase": decision.get("phase", "LANE_A_OUTBOUND"),
                "round_complete": bool(decision.get("round_complete", False)),
                "elapsed_s": float(decision.get("elapsed_s", 0.0)),
                "target": decision["target_note"],
                "roll_deg": round(roll_deg, 1),
                "pitch_deg": round(pitch_deg, 1),
                "stabilization_mode": decision.get("stabilization_mode", "manual"),
                "flipper_mode": decision.get("flipper_mode", "MANUAL"),
                "cv_action": decision.get("cv_action", "none"),
                "overhead_cv": bool(decision.get("overhead_cv", False)),
                "terrain_slope_deg": round(slope, 1),
            })))
            return

        tw = Twist()
        tw.linear.x = float(decision["linear_x"])
        tw.angular.z = float(decision["angular_z"])
        f_cmd = float(decision["flipper_front_up"])
        r_cmd = float(decision["flipper_rear_up"])
        self.send_flippers(f_cmd, r_cmd)

        eff_front = min(front_min, cloud_front)
        phase = decision.get("phase", "LANE_A_OUTBOUND")
        if decision["state"] != self.last_logged_state or phase != self.last_logged_phase:
            self.get_logger().info(
                f"[AUTO] {phase} | {decision['state']} | ({pos_x:+.2f},{pos_y:+.2f}m yaw={math.degrees(yaw_rad):+.0f}d) "
                f"f={eff_front:.2f}m b={back_min:.2f}m l={left_min:.2f}m r={right_min:.2f}m "
                f"roll={roll_deg:+.1f}d p={pitch_deg:+.1f}d "
                f"flip=({f_cmd:+.2f},{r_cmd:+.2f}:{decision.get('flipper_mode')}) "
                f"slope={slope:+.1f}d slip={self.slip_flag} "
                f"cv={decision.get('cv_action')} ov_cv={decision.get('overhead_cv')} "
                f"stab={decision.get('stabilization_mode')} t={decision.get('elapsed_s', 0.0):.1f}s "
                f"target={decision['target_note']}"
            )
            self.last_logged_state = decision["state"]
            self.last_logged_phase = phase

        self.cmd_pub.publish(tw)
        self.status_pub.publish(String(data=json.dumps({
            "enabled": True,
            "state": decision["state"],
            "phase": phase,
            "round_complete": bool(decision.get("round_complete", False)),
            "elapsed_s": float(decision.get("elapsed_s", 0.0)),
            "target": decision["target_note"],
            "stabilization_mode": decision.get("stabilization_mode", "nominal"),
            "pos_x": round(pos_x, 2),
            "pos_y": round(pos_y, 2),
            "yaw_deg": round(math.degrees(yaw_rad), 1),
            "front_m": round(eff_front, 2),
            "back_m": round(back_min, 2),
            "left_m": round(left_avg, 2),
            "right_m": round(right_avg, 2),
            "slope_deg": round(slope, 1),
            "terrain_slope_deg": round(float(decision.get("terrain_slope_deg", slope)), 1),
            "descent_ahead": descent_ahead,
            "ascent_ahead": ascent_ahead,
            "roll_deg": round(roll_deg, 1),
            "pitch_deg": round(pitch_deg, 1),
            "flipper_front_up": round(f_cmd, 2),
            "flipper_rear_up": round(r_cmd, 2),
            "flipper_mode": decision.get("flipper_mode", "LEVEL"),
            "cv_action": decision.get("cv_action", "none"),
            "overhead_cv": bool(decision.get("overhead_cv", False)),
            "slip_detected": bool(self.slip_flag),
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
