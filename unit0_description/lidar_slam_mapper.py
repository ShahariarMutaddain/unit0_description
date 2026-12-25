#!/usr/bin/env python3
"""
Lightweight 2D Occupancy-Grid SLAM Mapper for unit_0 (zero extra apt dependencies).

Features:
  - Filters 3D `/lidar/points` for real vertical walls/barriers (rejects flat floor,
    15-deg ramps, K-Rail wedges, and overhead Negotiate bars).
  - Performs correlative 2D scan-to-map alignment against the log-odds grid so
    wheel slip against a ramp lip or obstacle cannot drag the robot pose away from
    the mapped walls.
  - Publishes `/map` (nav_msgs/OccupancyGrid), `map -> odom` TF, and `/slam/status`
    (JSON including corrected pose and `slip_detected`).
"""

import json
import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

try:
    from .nav_utils import (
        LIDAR_HEIGHT_ABOVE_GROUND_M,
        correlative_scan_match,
        filter_vertical_wall_points,
        level_point_cloud,
        quat_to_rpy,
    )
except ImportError:
    from nav_utils import (
        LIDAR_HEIGHT_ABOVE_GROUND_M,
        correlative_scan_match,
        filter_vertical_wall_points,
        level_point_cloud,
        quat_to_rpy,
    )


def bresenham(x0, y0, x1, y1):
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    pts = []
    while True:
        pts.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return pts


class LidarSlamMapper(Node):
    def __init__(self):
        super().__init__("unit0_lidar_slam_mapper")
        self.declare_parameter("show_window", False)
        self.show_window = bool(self.get_parameter("show_window").value)
        self.res = 0.05
        self.width = 160    # 8.0 m
        self.height = 120   # 6.0 m
        self.ox = -1.8
        self.oy = -2.2
        self.trail = []

        # Log-odds grid (0 = unknown, <0 = free, >0 = occupied)
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)

        # Raw odometry pose (starts at (0, 0, 0) in Gazebo DiffDrive odom frame)
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_roll = 0.0
        self.odom_pitch = 0.0
        self.odom_yaw = 0.0
        self.has_odom = False
        self.has_cloud = False

        # Corrected map -> odom rigid transform and robot pose in map frame
        self.map_to_odom_x = 0.0
        self.map_to_odom_y = 0.0
        self.map_to_odom_yaw = 0.0
        self.rx = 0.0
        self.ry = 0.0
        self.ryaw = 0.0
        self.slip_detected = False
        self._slip_streak = 0
        self.scan_matched = False

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", map_qos)
        self.status_pub = self.create_publisher(String, "/slam/status", 10)
        self.tf_br = TransformBroadcaster(self)

        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "/lidar", self.on_scan, 10)
        self.create_subscription(LaserScan, "/lidar/scan", self.on_scan, 10)
        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, 10)
        self.create_timer(0.4, self.publish_map)
        self.get_logger().info("unit0_lidar_slam_mapper active (publishing /map & map->odom TF)")

    def _predict_map_pose(self):
        c = math.cos(self.map_to_odom_yaw)
        s = math.sin(self.map_to_odom_yaw)
        px = self.map_to_odom_x + self.odom_x * c - self.odom_y * s
        py = self.map_to_odom_y + self.odom_x * s + self.odom_y * c
        pyaw = self.map_to_odom_yaw + self.odom_yaw
        return px, py, pyaw

    def _update_map_to_odom(self, mx: float, my: float, myaw: float):
        self.rx = mx
        self.ry = my
        self.ryaw = myaw
        self.map_to_odom_yaw = myaw - self.odom_yaw
        c = math.cos(self.map_to_odom_yaw)
        s = math.sin(self.map_to_odom_yaw)
        self.map_to_odom_x = mx - (self.odom_x * c - self.odom_y * s)
        self.map_to_odom_y = my - (self.odom_x * s + self.odom_y * c)

    def world_to_grid(self, wx, wy):
        gx = int(round((wx - self.ox) / self.res))
        gy = int(round((wy - self.oy) / self.res))
        return gx, gy

    def on_odom(self, msg: Odometry):
        ox = float(msg.pose.pose.position.x)
        oy = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        oroll, opitch, oyaw = quat_to_rpy(q.x, q.y, q.z, q.w)
        self.odom_x = ox
        self.odom_y = oy
        self.odom_roll = oroll
        self.odom_pitch = opitch
        self.odom_yaw = oyaw
        if not self.has_odom:
            self.has_odom = True
            self.rx, self.ry, self.ryaw = ox, oy, oyaw
            self.map_to_odom_x = 0.0
            self.map_to_odom_y = 0.0
            self.map_to_odom_yaw = 0.0

    def _integrate_wall_hits(self, scan_xy: np.ndarray, hit_gain: float = 0.75, free_gain: float = 0.25):
        gx0, gy0 = self.world_to_grid(self.rx, self.ry)
        if not (0 <= gx0 < self.width and 0 <= gy0 < self.height):
            return
        cy, sy = math.cos(self.ryaw), math.sin(self.ryaw)
        for lx, ly in scan_xy:
            wx = self.rx + float(lx) * cy - float(ly) * sy
            wy = self.ry + float(lx) * sy + float(ly) * cy
            gx1, gy1 = self.world_to_grid(wx, wy)
            cells = bresenham(gx0, gy0, gx1, gy1)
            for cx, cy_idx in cells[:-1]:
                if 0 <= cx < self.width and 0 <= cy_idx < self.height:
                    self.log_odds[cy_idx, cx] = max(-4.0, self.log_odds[cy_idx, cx] - free_gain)
            if 0 <= gx1 < self.width and 0 <= gy1 < self.height:
                self.log_odds[gy1, gx1] = min(5.0, self.log_odds[gy1, gx1] + hit_gain)

    def on_cloud(self, msg: PointCloud2):
        if not self.has_odom:
            return
        offs = {f.name: f.offset for f in msg.fields}
        if not {"x", "y", "z"}.issubset(offs):
            return
        n_pts = msg.width * msg.height
        step = msg.point_step
        if n_pts == 0 or step < 12 or len(msg.data) < n_pts * step:
            return
        self.has_cloud = True
        buf = np.frombuffer(msg.data, dtype=np.uint8)[:n_pts * step].reshape(n_pts, step)
        xs = buf[:, offs["x"]:offs["x"] + 4].view(np.float32).ravel()
        ys = buf[:, offs["y"]:offs["y"] + 4].view(np.float32).ravel()
        zs = buf[:, offs["z"]:offs["z"] + 4].view(np.float32).ravel()
        pts = np.column_stack((xs, ys, zs))
        pts = pts[np.isfinite(pts).all(axis=1)]
        pts_level = level_point_cloud(pts, self.odom_roll, self.odom_pitch)
        wall_pts = filter_vertical_wall_points(pts_level, lidar_height_m=LIDAR_HEIGHT_ABOVE_GROUND_M)
        if wall_pts.shape[0] == 0:
            return

        # Subsample evenly to ~160 points for responsive real-time matching & raycasting
        stride = max(1, wall_pts.shape[0] // 160)
        scan_xy = wall_pts[::stride, :2]

        prev_pose = (self.rx, self.ry, self.ryaw)
        pred_x, pred_y, pred_yaw = self._predict_map_pose()
        bx, by, byaw, matched, slip = correlative_scan_match(
            self.log_odds, self.ox, self.oy, self.res,
            pred_x, pred_y, pred_yaw, scan_xy, prev_pose=prev_pose,
        )
        self.scan_matched = matched
        if slip:
            self._slip_streak += 1
        else:
            self._slip_streak = 0
        self.slip_detected = self._slip_streak >= 3
        self._update_map_to_odom(bx, by, byaw)
        self._integrate_wall_hits(scan_xy, hit_gain=0.65, free_gain=0.20)

    def on_scan(self, msg: LaserScan):
        if not self.has_odom or self.has_cloud:
            # Prefer vertical-wall-filtered 3D cloud when active so the 2D ring does not
            # stamp the 15-deg ramp face as a false wall in the occupancy map.
            return
        gx0, gy0 = self.world_to_grid(self.rx, self.ry)
        if not (0 <= gx0 < self.width and 0 <= gy0 < self.height):
            return

        pts_xy = []
        free_rays = []
        stride = max(1, len(msg.ranges) // 120)
        for i in range(0, len(msg.ranges), stride):
            r = msg.ranges[i]
            if not math.isfinite(r) or r < max(0.08, msg.range_min):
                continue
            hit = r < min(6.0, msg.range_max - 0.05)
            d = min(r, 6.0)
            a = msg.angle_min + i * msg.angle_increment
            lx, ly = d * math.cos(a), d * math.sin(a)
            if hit:
                pts_xy.append((lx, ly))
            else:
                free_rays.append((lx, ly))

        scan_xy = np.asarray(pts_xy, dtype=np.float32) if pts_xy else np.empty((0, 2), dtype=np.float32)
        prev_pose = (self.rx, self.ry, self.ryaw)
        pred_x, pred_y, pred_yaw = self._predict_map_pose()
        bx, by, byaw, matched, slip = correlative_scan_match(
            self.log_odds, self.ox, self.oy, self.res,
            pred_x, pred_y, pred_yaw, scan_xy, prev_pose=prev_pose,
        )
        self.scan_matched = matched
        if slip:
            self._slip_streak += 1
        else:
            self._slip_streak = 0
        self.slip_detected = self._slip_streak >= 3
        self._update_map_to_odom(bx, by, byaw)

        gx0, gy0 = self.world_to_grid(self.rx, self.ry)
        cy, sy = math.cos(self.ryaw), math.sin(self.ryaw)
        for lx, ly in free_rays:
            wx = self.rx + lx * cy - ly * sy
            wy = self.ry + lx * sy + ly * cy
            gx1, gy1 = self.world_to_grid(wx, wy)
            for cx, cy_idx in bresenham(gx0, gy0, gx1, gy1)[:-1]:
                if 0 <= cx < self.width and 0 <= cy_idx < self.height:
                    self.log_odds[cy_idx, cx] = max(-4.0, self.log_odds[cy_idx, cx] - 0.35)
        self._integrate_wall_hits(scan_xy, hit_gain=0.85, free_gain=0.35)

    def publish_map(self):
        stamp = self.get_clock().now().to_msg()
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "map"
        t.child_frame_id = "odom"
        t.transform.translation.x = float(self.map_to_odom_x)
        t.transform.translation.y = float(self.map_to_odom_y)
        half_yaw = 0.5 * self.map_to_odom_yaw
        t.transform.rotation.z = math.sin(half_yaw)
        t.transform.rotation.w = math.cos(half_yaw)
        self.tf_br.sendTransform(t)

        # Convert log-odds to ROS OccupancyGrid [-1, 0..100]
        grid = np.full(self.log_odds.shape, -1, dtype=np.int8)
        known = np.abs(self.log_odds) > 0.25
        occ_prob = 1.0 / (1.0 + np.exp(-self.log_odds[known]))
        grid[known] = np.clip((occ_prob * 100.0).astype(np.int8), 0, 100)

        msg = OccupancyGrid()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.info.resolution = self.res
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.ox
        msg.info.origin.position.y = self.oy
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.ravel().tolist()
        self.map_pub.publish(msg)

        known_cnt = int(np.sum(known))
        occ_cnt = int(np.sum(grid > 65))
        pct = 100.0 * known_cnt / grid.size
        self.status_pub.publish(String(data=json.dumps({
            "mapped_cells": known_cnt,
            "occupied_cells": occ_cnt,
            "explored_pct": round(pct, 1),
            "pose_x": round(self.rx, 3),
            "pose_y": round(self.ry, 3),
            "pose_yaw_deg": round(math.degrees(self.ryaw), 1),
            "odom_x": round(self.odom_x, 3),
            "odom_y": round(self.odom_y, 3),
            "slip_detected": bool(self.slip_detected),
            "scan_matched": bool(self.scan_matched),
        })))

        if self.show_window:
            try:
                if self.has_odom:
                    gx_r, gy_r = self.world_to_grid(self.rx, self.ry)
                    if not self.trail or math.hypot(gx_r - self.trail[-1][0], gy_r - self.trail[-1][1]) >= 1.0:
                        self.trail.append((gx_r, gy_r))
                        if len(self.trail) > 600:
                            self.trail.pop(0)
                else:
                    gx_r, gy_r = self.world_to_grid(0.0, 0.0)

                # Build crisp BGR map image (gray unknown, white free, dark walls)
                img = np.full((self.height, self.width, 3), 128, dtype=np.uint8)
                free_mask = grid == 0
                free_soft = (grid > 0) & (grid < 45)
                occ_mask = grid >= 55
                img[free_mask | free_soft] = (238, 240, 242)
                img[occ_mask] = (20, 22, 26)
                img = np.flipud(img)
                scale = 4
                big = cv2.resize(img, (self.width * scale, self.height * scale), interpolation=cv2.INTER_NEAREST)

                def to_px(gx, gy):
                    return int(gx * scale), int((self.height - 1 - gy) * scale)

                if len(self.trail) > 1:
                    for p0, p1 in zip(self.trail[:-1], self.trail[1:]):
                        cv2.line(big, to_px(*p0), to_px(*p1), (40, 190, 60), 2)

                rp = to_px(gx_r, gy_r)
                cv2.circle(big, rp, 7, (0, 180, 255), -1)
                hx = int(rp[0] + 18 * math.cos(self.ryaw))
                hy = int(rp[1] - 18 * math.sin(self.ryaw))
                cv2.arrowedLine(big, rp, (hx, hy), (0, 90, 255), 3, tipLength=0.35)

                cv2.rectangle(big, (0, 0), (big.shape[1], 30), (24, 28, 34), -1)
                slip_txt = " | SLIP" if self.slip_detected else ""
                hdr_col = (80, 110, 255) if self.slip_detected else (235, 240, 245)
                cv2.putText(
                    big,
                    f"SLAM | {pct:.1f}% | {known_cnt}c | Pose:({self.rx:+.2f},{self.ry:+.2f}m){slip_txt}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, hdr_col, 1, cv2.LINE_AA
                )
                cv2.imshow("unit_0 LiDAR SLAM Map", big)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warn(f"SLAM window unavailable ({e}); disabling display")
                self.show_window = False


def main():
    rclpy.init()
    node = LidarSlamMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
