#!/usr/bin/env python3
"""Hardware-ready LiDAR terrain & sector-clearance processor for unit_0 (ROS 2 Jazzy).

Subscribes to `/scan` (`LaserScan`, standard for 2D USB LiDARs like RPLIDAR / LD19)
and optionally `/lidar/points` (`PointCloud2`, for 3D LiDARs). Reuses unit_0's
exact gravity-leveled terrain & wall-filtering math from `unit0_description/nav_utils.py`.

Publishes:
  /terrain/status           (std_msgs/String) -> JSON terrain diagnostics
  /lidar/sector_clearances  (std_msgs/String) -> JSON front/back/left/right clearances
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from unit0_description.nav_utils import (
        LIDAR_HEIGHT_ABOVE_GROUND_M,
        analyze_terrain_points,
        compute_cloud_sectors,
        filter_vertical_wall_points,
        level_point_cloud,
        quat_to_rpy,
    )
except ImportError:
    from nav_utils import (  # type: ignore
        LIDAR_HEIGHT_ABOVE_GROUND_M,
        analyze_terrain_points,
        compute_cloud_sectors,
        filter_vertical_wall_points,
        level_point_cloud,
        quat_to_rpy,
    )


def unpack_xyz_pointcloud2(msg):
    """Pure-NumPy XYZ extraction from standard sensor_msgs/PointCloud2."""
    offs = {f.name: f.offset for f in msg.fields}
    if not {"x", "y", "z"}.issubset(offs):
        return np.empty((0, 3), dtype=np.float32)
    n_pts = msg.width * msg.height
    step = msg.point_step
    if n_pts == 0 or step < 12 or len(msg.data) < n_pts * step:
        return np.empty((0, 3), dtype=np.float32)
    buf = np.frombuffer(msg.data, dtype=np.uint8)[: n_pts * step].reshape(n_pts, step)
    xs = buf[:, offs["x"] : offs["x"] + 4].view(np.float32).ravel()
    ys = buf[:, offs["y"] : offs["y"] + 4].view(np.float32).ravel()
    zs = buf[:, offs["z"] : offs["z"] + 4].view(np.float32).ravel()
    pts = np.column_stack((xs, ys, zs))
    return pts[np.isfinite(pts).all(axis=1)]


def laserscan_to_sectors(ranges, angle_min, angle_increment, range_min=0.12, range_max=8.0, default_dist=4.0):
    """Compute front/back/left/right sector clearances from a 2D LaserScan."""
    front_vals, back_vals, left_vals, right_vals = [], [], [], []
    for i, r in enumerate(ranges):
        if not math.isfinite(r) or r <= max(0.05, range_min) or r >= range_max:
            continue
        ang = math.atan2(
            math.sin(angle_min + i * angle_increment),
            math.cos(angle_min + i * angle_increment),
        )
        d = min(float(r), default_dist)
        if abs(ang) <= 0.45:
            front_vals.append(d)
        elif abs(ang) >= math.pi - 0.45:
            back_vals.append(d)
        elif 0.42 < ang <= 1.35:
            left_vals.append(d)
        elif -1.35 <= ang < -0.42:
            right_vals.append(d)

    return {
        "front_min": round(min(front_vals), 3) if front_vals else default_dist,
        "back_min": round(min(back_vals), 3) if back_vals else default_dist,
        "left_min": round(min(left_vals), 3) if left_vals else default_dist,
        "right_min": round(min(right_vals), 3) if right_vals else default_dist,
        "left_avg": round(float(np.mean(left_vals)), 3) if left_vals else 2.0,
        "right_avg": round(float(np.mean(right_vals)), 3) if right_vals else 2.0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="unit_0 real-hardware LiDAR terrain & clearance processor")
    parser.add_argument("--scan-topic", default="/scan", help="Primary 2D LaserScan topic (default: /scan)")
    parser.add_argument("--cloud-topic", default="/lidar/points", help="Optional 3D PointCloud2 topic")
    parser.add_argument(
        "--lidar-height-m",
        type=float,
        default=LIDAR_HEIGHT_ABOVE_GROUND_M,
        help="lidar_scan_frame height above ground (default: 0.1715 m from URDF)",
    )
    args, ros_args = parser.parse_known_args(argv)

    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan, PointCloud2
    from std_msgs.msg import String

    class HardwareLidarProcessor(Node):
        def __init__(self):
            super().__init__("unit0_hw_lidar_processor")
            self.lidar_height_m = float(args.lidar_height_m)
            self.odom_roll = 0.0
            self.odom_pitch = 0.0
            self.has_cloud = False

            self.terrain_pub = self.create_publisher(String, "/terrain/status", 10)
            self.sector_pub = self.create_publisher(String, "/lidar/sector_clearances", 10)

            self.create_subscription(Odometry, "/odom", self.on_odom, 10)
            self.create_subscription(LaserScan, args.scan_topic, self.on_scan, 10)
            if args.cloud_topic:
                self.create_subscription(PointCloud2, args.cloud_topic, self.on_cloud, 10)

            self.get_logger().info(
                f"unit0_hw_lidar_processor ready: scan={args.scan_topic}, cloud={args.cloud_topic}, "
                f"lidar_height_m={self.lidar_height_m:.4f}"
            )

        def on_odom(self, msg):
            q = msg.pose.pose.orientation
            self.odom_roll, self.odom_pitch, _ = quat_to_rpy(q.x, q.y, q.z, q.w)

        def on_cloud(self, msg):
            pts = unpack_xyz_pointcloud2(msg)
            if pts.shape[0] == 0:
                return
            self.has_cloud = True
            pts_level = level_point_cloud(pts, self.odom_roll, self.odom_pitch)
            wall_pts = filter_vertical_wall_points(pts_level, lidar_height_m=self.lidar_height_m)
            sectors = compute_cloud_sectors(wall_pts)
            sectors_out = {k: round(float(v), 3) for k, v in sectors.items()}
            sectors_out["mode"] = "3d_cloud_leveled"
            self.sector_pub.publish(String(data=json.dumps(sectors_out)))

            res = analyze_terrain_points(pts_level, lidar_height_m=self.lidar_height_m)
            self.terrain_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "mode": "3d_cloud_leveled",
                            "slope_deg": round(res["slope_deg"], 2),
                            "descent_ahead": bool(res.get("descent_ahead", False)),
                            "ascent_ahead": bool(res.get("ascent_ahead", False)),
                            "step_ahead": bool(res.get("step_ahead", False)),
                            "overhead_ahead": bool(res.get("overhead_ahead", False)),
                            "max_step_m": round(res["max_step_m"], 3),
                            "nearest_krail_m": round(res["nearest_krail_m"], 3)
                            if res["nearest_krail_m"] is not None
                            else None,
                            "overhead_bar_m": round(res["overhead_bar_m"], 3)
                            if res["overhead_bar_m"] is not None
                            else None,
                            "recommended_front_up": round(float(res.get("recommended_front_up", 0.0)), 3),
                            "recommended_rear_up": round(float(res.get("recommended_rear_up", 0.0)), 3),
                            "recommended_flippers": res["recommended_flippers"],
                        }
                    )
                )
            )

        def on_scan(self, msg):
            sectors = laserscan_to_sectors(
                msg.ranges,
                msg.angle_min,
                msg.angle_increment,
                range_min=msg.range_min,
                range_max=msg.range_max,
            )
            sectors["mode"] = "2d_scan"
            self.sector_pub.publish(String(data=json.dumps(sectors)))
            if not self.has_cloud:
                self.terrain_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "mode": "2d_scan_fallback",
                                "min_front_obstacle_m": sectors["front_min"],
                                "min_back_obstacle_m": sectors["back_min"],
                            }
                        )
                    )
                )

    rclpy.init(args=ros_args)
    node = HardwareLidarProcessor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
