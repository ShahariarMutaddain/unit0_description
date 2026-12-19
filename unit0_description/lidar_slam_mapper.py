#!/usr/bin/env python3
"""
Lightweight 2D Occupancy-Grid SLAM Mapper for unit_0 (zero extra apt dependencies).

Performs Bresenham log-odds raycasting from `/lidar/scan` + `/odom` pose:
  - Publishes `/map` (nav_msgs/OccupancyGrid) at 2.5 Hz for live RViz2 mapping
  - Broadcasts `map -> odom` TF
  - Publishes `/slam/status` (std_msgs/String) JSON stats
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
        self.rx = 0.0
        self.ry = -0.40
        self.ryaw = 0.0
        self.has_odom = False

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

    def on_cloud(self, msg: PointCloud2):
        # Project 3D obstacle hits (0.04m..0.34m above ground) directly into occupancy grid
        # so 10 cm K-Rails and Pinch Points are ALWAYS mapped even below horizontal LaserScan plane!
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
        dist = np.hypot(xs, ys)
        z_g = zs + 0.1785  # relative to floor
        # Mark walls / 10cm K-Rails / Pinch Points (ignore floor & far points)
        obs = (dist > 0.20) & (dist < 4.5) & (z_g > 0.05) & (z_g < 0.34)
        xs, ys = xs[obs][::6], ys[obs][::6]
        cy, sy = math.cos(self.ryaw), math.sin(self.ryaw)
        gx0, gy0 = self.world_to_grid(self.rx, self.ry)
        for lx, ly in zip(xs, ys):
            wx = self.rx + lx * cy - ly * sy
            wy = self.ry + lx * sy + ly * cy
            gx1, gy1 = self.world_to_grid(wx, wy)
            if 0 <= gx1 < self.width and 0 <= gy1 < self.height:
                self.log_odds[gy1, gx1] = min(5.0, self.log_odds[gy1, gx1] + 0.65)
            # Clear free space midpoint
            mx = (gx0 + gx1) // 2
            my = (gy0 + gy1) // 2
            if 0 <= mx < self.width and 0 <= my < self.height:
                self.log_odds[my, mx] = max(-4.0, self.log_odds[my, mx] - 0.10)

    def world_to_grid(self, wx, wy):
        gx = int(round((wx - self.ox) / self.res))
        gy = int(round((wy - self.oy) / self.res))
        return gx, gy

    def on_odom(self, msg: Odometry):
        self.has_odom = True
        self.rx = float(msg.pose.pose.position.x)
        self.ry = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.ryaw = math.atan2(siny, cosy)

    def on_scan(self, msg: LaserScan):
        gx0, gy0 = self.world_to_grid(self.rx, self.ry)
        if not (0 <= gx0 < self.width and 0 <= gy0 < self.height):
            return

        # Subsample rays for smooth real-time CPU usage (~120 rays/scan)
        stride = max(1, len(msg.ranges) // 120)
        for i in range(0, len(msg.ranges), stride):
            r = msg.ranges[i]
            if not math.isfinite(r) or r < max(0.08, msg.range_min):
                continue
            hit = r < min(6.0, msg.range_max - 0.05)
            d = min(r, 6.0)
            ang = self.ryaw + msg.angle_min + i * msg.angle_increment
            wx = self.rx + d * math.cos(ang)
            wy = self.ry + d * math.sin(ang)
            gx1, gy1 = self.world_to_grid(wx, wy)
            cells = bresenham(gx0, gy0, gx1, gy1)
            for cx, cy in cells[:-1]:
                if 0 <= cx < self.width and 0 <= cy < self.height:
                    self.log_odds[cy, cx] = max(-4.0, self.log_odds[cy, cx] - 0.35)
            if hit and 0 <= gx1 < self.width and 0 <= gy1 < self.height:
                self.log_odds[gy1, gx1] = min(5.0, self.log_odds[gy1, gx1] + 0.85)

    def publish_map(self):
        stamp = self.get_clock().now().to_msg()
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "map"
        t.child_frame_id = "odom"
        t.transform.rotation.w = 1.0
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
        })))

        if self.show_window:
            try:
                gx_r, gy_r = self.world_to_grid(self.rx, self.ry)
                if not self.trail or math.hypot(gx_r - self.trail[-1][0], gy_r - self.trail[-1][1]) >= 1.0:
                    self.trail.append((gx_r, gy_r))
                    if len(self.trail) > 600:
                        self.trail.pop(0)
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
                cv2.putText(
                    big,
                    f"SLAM Map | Explored: {pct:.1f}% | Cells: {known_cnt} | Pose: ({self.rx:+.2f},{self.ry:+.2f}m)",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA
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
