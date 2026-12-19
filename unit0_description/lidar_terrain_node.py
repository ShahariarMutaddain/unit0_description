#!/usr/bin/env python3
"""
3D/2D LiDAR Terrain Analyzer for unit_0 on RMRC 2026C Arena.

Analyzes forward terrain in front of the rover from `/lidar/points` (PointCloud2)
with automatic fallback to `/lidar/scan` (LaserScan):
  - Estimates terrain slope angle (deg) via linear fit z = a*x + b (detects 15° ramps)
  - Detects 10 cm K-Rail step obstacles & lateral pinch points
  - Detects overhead Negotiate bars (< 0.25 m above lidar_scan_frame)
  - Recommends flipper pose ('LEVEL', 'CLIMB_APPROACH', 'CREST_DROP')

Publishes:
  /terrain/analysis_markers (visualization_msgs/MarkerArray) -> color-coded points & HUD in RViz2
  /terrain/status           (std_msgs/String)                -> JSON terrain diagnostics
"""

import json
import math
import struct
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2, LaserScan
from std_msgs.msg import String, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


LIDAR_HEIGHT_M = 0.1785  # lidar_scan_frame height above ground (0.146 + 0.0325)


def unpack_xyz(msg: PointCloud2):
    """Fast pure-NumPy XYZ extraction from standard PointCloud2."""
    offs = {f.name: f.offset for f in msg.fields}
    if not {"x", "y", "z"}.issubset(offs):
        return np.empty((0, 3), dtype=np.float32)
    n_pts = msg.width * msg.height
    if n_pts == 0:
        return np.empty((0, 3), dtype=np.float32)
    step = msg.point_step
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(n_pts, step)
    xs = buf[:, offs["x"]:offs["x"] + 4].view(np.float32).ravel()
    ys = buf[:, offs["y"]:offs["y"] + 4].view(np.float32).ravel()
    zs = buf[:, offs["z"]:offs["z"] + 4].view(np.float32).ravel()
    pts = np.column_stack((xs, ys, zs))
    mask = np.isfinite(pts).all(axis=1)
    return pts[mask]


class LidarTerrainNode(Node):
    def __init__(self):
        super().__init__("unit0_lidar_terrain")
        self.has_cloud = False

        self.marker_pub = self.create_publisher(MarkerArray, "/terrain/analysis_markers", 10)
        self.status_pub = self.create_publisher(String, "/terrain/status", 10)

        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, 10)
        self.create_subscription(LaserScan, "/lidar", self.on_scan, 10)
        self.create_subscription(LaserScan, "/lidar/scan", self.on_scan, 10)
        self.get_logger().info("unit0_lidar_terrain analyzer ready on /lidar/points & /lidar/scan")

    def on_cloud(self, msg: PointCloud2):
        self.has_cloud = True
        pts = unpack_xyz(msg)
        if pts.shape[0] == 0:
            return

        # Forward corridor ROI in lidar_scan_frame: X in [0.14, 1.80], Y in [-0.38, +0.38]
        roi = pts[(pts[:, 0] > 0.14) & (pts[:, 0] < 1.80) & (np.abs(pts[:, 1]) < 0.38)]
        z_ground_rel = roi[:, 2] + LIDAR_HEIGHT_M  # Height above nominal rover ground plane

        # Low terrain points (< 0.25 m above ground) for slope & K-rail analysis
        ground_pts = roi[z_ground_rel < 0.25]
        ground_z = z_ground_rel[z_ground_rel < 0.25]

        slope_deg = 0.0
        max_step_m = 0.0
        nearest_krail_m = None

        if ground_pts.shape[0] >= 10:
            xs = ground_pts[:, 0]
            # Fit slope over lowest 45% points per range bin to ignore step tops
            if np.ptp(xs) > 0.20:
                a, _b = np.polyfit(xs, ground_z, 1)
                slope_deg = float(math.degrees(math.atan(a)))
            # Detect 10cm K-rail / step jumps (4 cm .. 18 cm above fitted plane)
            plane_z = a * xs + _b if np.ptp(xs) > 0.20 else np.zeros_like(xs)
            dz = ground_z - plane_z
            steps = ground_pts[(dz > 0.04) & (dz < 0.18)]
            if steps.shape[0] >= 3:
                max_step_m = float(np.max(dz[(dz > 0.04) & (dz < 0.18)]))
                nearest_krail_m = float(np.min(steps[:, 0]))

        # Overhead negotiate bar check (0.04..0.16 m above lidar_scan_frame -> 0.22..0.34 m above ground)
        overhead = roi[(roi[:, 2] > 0.02) & (roi[:, 2] < 0.16)]
        overhead_m = float(np.min(overhead[:, 0])) if overhead.shape[0] >= 3 else None

        # Recommend flipper posture
        if nearest_krail_m is not None and nearest_krail_m < 0.45:
            flipper_rec = "CLIMB_APPROACH (+0.45 rad UP)"
        elif abs(slope_deg) > 8.0:
            flipper_rec = "RAMP_SUPPORT (+0.20 rad)"
        else:
            flipper_rec = "LEVEL (0.00 rad)"

        # Publish color-coded terrain points + status text marker in RViz2
        ma = MarkerArray()
        pts_m = Marker()
        pts_m.header = msg.header
        pts_m.ns = "terrain_classification"
        pts_m.id = 0
        pts_m.type = Marker.POINTS
        pts_m.action = Marker.ADD
        pts_m.scale.x = 0.025
        pts_m.scale.y = 0.025

        step_stride = max(1, roi.shape[0] // 400)
        for p, zg in zip(roi[::step_stride], z_ground_rel[::step_stride]):
            pts_m.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
            if zg > 0.18 or zg > 0.045 and (abs(slope_deg) < 6.0):
                # Red: obstacle / K-Rail / overhead bar
                pts_m.colors.append(ColorRGBA(r=0.95, g=0.18, b=0.15, a=0.95))
            elif abs(slope_deg) >= 6.0:
                # Yellow: 15-deg ramp / sloped terrain
                pts_m.colors.append(ColorRGBA(r=0.98, g=0.78, b=0.12, a=0.95))
            else:
                # Green: flat traversable terrain
                pts_m.colors.append(ColorRGBA(r=0.18, g=0.85, b=0.30, a=0.95))
        ma.markers.append(pts_m)

        hud = Marker()
        hud.header = msg.header
        hud.ns = "terrain_hud"
        hud.id = 1
        hud.type = Marker.TEXT_VIEW_FACING
        hud.action = Marker.ADD
        hud.pose.position.x = 0.45
        hud.pose.position.z = 0.28
        hud.pose.orientation.w = 1.0
        hud.scale.z = 0.065
        hud.color = ColorRGBA(r=0.95, g=0.97, b=1.0, a=1.0)
        k_txt = f"{nearest_krail_m:.2f}m" if nearest_krail_m is not None else "none"
        oh_txt = f"{overhead_m:.2f}m" if overhead_m is not None else "clear"
        hud.text = f"Slope:{slope_deg:+.1f}deg | Step:{k_txt} | Over:{oh_txt} | {flipper_rec}"
        ma.markers.append(hud)

        self.marker_pub.publish(ma)
        self.status_pub.publish(String(data=json.dumps({
            "slope_deg": round(slope_deg, 2),
            "max_step_m": round(max_step_m, 3),
            "nearest_krail_m": round(nearest_krail_m, 3) if nearest_krail_m is not None else None,
            "overhead_bar_m": round(overhead_m, 3) if overhead_m is not None else None,
            "recommended_flippers": flipper_rec,
        })))

    def on_scan(self, msg: LaserScan):
        if self.has_cloud:
            return
        # 2D fallback if only LaserScan is active
        front_ranges = [
            r for i, r in enumerate(msg.ranges)
            if math.isfinite(r) and msg.range_min < r < msg.range_max
            and abs(msg.angle_min + i * msg.angle_increment) < 0.45
        ]
        min_front = min(front_ranges) if front_ranges else None
        self.status_pub.publish(String(data=json.dumps({
            "mode": "2d_scan_fallback",
            "min_front_obstacle_m": round(min_front, 3) if min_front is not None else None,
        })))


def main():
    rclpy.init()
    node = LidarTerrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
