"""Example ROS 2 Jazzy launch for unit_0 static sensor TF + LiDAR processor.

This launch file does NOT hard-code a vendor-specific LiDAR driver node because
your exact driver package depends on your purchased scanner (e.g. `sllidar_ros2`
for Slamtec RPLIDAR, or `ldlidar_stl_ros2` for LDROBOT LD19).

Run your vendor LiDAR driver node publishing `/scan` in frame `lidar_scan_frame`
(check `hardware/perception/lidar/lidar_params.yaml`), then launch:
  ros2 launch hardware/perception/lidar/lidar_launch_example.launch.py
"""

import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    lidar_dir = Path(__file__).resolve().parent
    processor_script = str(lidar_dir / "lidar_processor.py")

    scan_topic_arg = DeclareLaunchArgument(
        "scan_topic",
        default_value="/scan",
        description="Input 2D LaserScan topic published by your LiDAR driver",
    )
    cloud_topic_arg = DeclareLaunchArgument(
        "cloud_topic",
        default_value="/lidar/points",
        description="Optional 3D PointCloud2 topic (empty string if using 2D LiDAR only)",
    )

    # Exact static TFs verified against urdf/unit_0.urdf:
    #   base_link -> lidar_link:        xyz=(0.058, 0.000, 0.146), rpy=(0, 0, 0)
    #   lidar_link -> lidar_scan_frame: xyz=(0.000, 0.000, 0.0325), rpy=(0, 0, 0)
    tf_base_to_lidar = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="tf_base_to_lidar_link",
        arguments=[
            "--x", "0.058", "--y", "0.0", "--z", "0.146",
            "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0",
            "--frame-id", "base_link",
            "--child-frame-id", "lidar_link",
        ],
    )
    tf_lidar_to_scan = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="tf_lidar_to_scan_frame",
        arguments=[
            "--x", "0.0", "--y", "0.0", "--z", "0.0325",
            "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0",
            "--frame-id", "lidar_link",
            "--child-frame-id", "lidar_scan_frame",
        ],
    )

    lidar_processor = ExecuteProcess(
        cmd=[
            sys.executable,
            processor_script,
            "--scan-topic", LaunchConfiguration("scan_topic"),
            "--cloud-topic", LaunchConfiguration("cloud_topic"),
        ],
        output="screen",
    )

    return LaunchDescription([
        scan_topic_arg,
        cloud_topic_arg,
        tf_base_to_lidar,
        tf_lidar_to_scan,
        lidar_processor,
    ])
