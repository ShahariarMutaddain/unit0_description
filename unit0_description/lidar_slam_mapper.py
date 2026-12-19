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
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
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
        self.res = 0.05
        self.width = 160    # 8.0 m
        self.height = 120   # 6.0 m
        self.ox = -1.8
        self.oy = -2.2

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
        self.create_subscription(LaserScan, "/lidar/scan", self.on_scan, 10)
        self.create_timer(0.4, self.publish_map)
        self.get_logger().info("unit0_lidar_slam_mapper active (publishing /map & map->odom TF)")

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
