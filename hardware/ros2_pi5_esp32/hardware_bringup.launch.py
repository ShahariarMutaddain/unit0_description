"""Integrated ROS 2 Jazzy hardware bringup launch for unit_0 (Pi 5 8GB + ESP32/Pico).

Wires:
  - unit0_description/pwm_limiter_node.py  (/cmd_vel_raw -> capped /cmd_vel)
  - hardware/ros2_pi5_esp32/unit0_serial_bridge.py  (PROTOCOL.md <-> ESP32 or Pico)
  - hardware/perception/camera/camera_node.py       (V4L2 UVC rgb8 + CameraInfo)
  - hardware/perception/cv/hardware_cv_detector.py  (exact HSV detector)
  - hardware/perception/lidar/lidar_processor.py    (optional, /scan & /lidar/points)
  - unit0_description/control_panel_node.py         (optional GUI, auto_start=false!)

Example:
  source /opt/ros/jazzy/setup.bash
  source ~/unit0_ws/install/setup.bash
  ros2 launch hardware/ros2_pi5_esp32/hardware_bringup.launch.py \
      serial_port:=/dev/unit0_esp32 pwm_duty:=0.40 camera_device:=/dev/video0
"""

import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    repo_root = Path(__file__).resolve().parents[2]
    bridge_script = str(repo_root / "hardware" / "ros2_pi5_esp32" / "unit0_serial_bridge.py")
    camera_script = str(repo_root / "hardware" / "perception" / "camera" / "camera_node.py")
    cv_script = str(repo_root / "hardware" / "perception" / "cv" / "hardware_cv_detector.py")
    lidar_script = str(repo_root / "hardware" / "perception" / "lidar" / "lidar_processor.py")

    serial_port_arg = DeclareLaunchArgument(
        "serial_port",
        default_value="/dev/unit0_esp32",
        description="Serial device for ESP32 (/dev/unit0_esp32) or Pico (/dev/unit0_pico)",
    )
    baud_arg = DeclareLaunchArgument(
        "baud",
        default_value="115200",
        description="Serial baud rate matching hardware/control/PROTOCOL.md",
    )
    pwm_duty_arg = DeclareLaunchArgument(
        "pwm_duty",
        default_value="0.40",
        description="Motor PWM duty cap (0.40 = 40% default, 0.289 m/s max linear)",
    )
    camera_device_arg = DeclareLaunchArgument(
        "camera_device",
        default_value="/dev/video0",
        description="USB/UVC camera device path or index",
    )
    enable_gui_arg = DeclareLaunchArgument(
        "enable_gui",
        default_value="true",
        description="Launch unit_0 Control Panel GUI (false for headless SSH runs)",
    )
    enable_lidar_arg = DeclareLaunchArgument(
        "enable_lidar_processor",
        default_value="true",
        description="Launch hardware/perception/lidar/lidar_processor.py",
    )
    dry_run_arg = DeclareLaunchArgument(
        "dry_run",
        default_value="false",
        description="Pass --dry-run to unit0_serial_bridge.py when testing without MCU",
    )

    pwm_limiter = Node(
        package="unit0_description",
        executable="pwm_limiter_node.py",
        name="unit0_pwm_limiter",
        output="screen",
        parameters=[{"pwm_duty": LaunchConfiguration("pwm_duty")}],
    )

    control_panel = Node(
        package="unit0_description",
        executable="control_panel_node.py",
        name="unit0_control_panel",
        output="screen",
        condition=IfCondition(LaunchConfiguration("enable_gui")),
        # Safety: always boot real hardware in MANUAL mode!
        parameters=[{"auto_start": False}],
    )

    serial_bridge_hw = ExecuteProcess(
        cmd=[
            sys.executable,
            bridge_script,
            "--port", LaunchConfiguration("serial_port"),
            "--baud", LaunchConfiguration("baud"),
            "--pwm-duty", LaunchConfiguration("pwm_duty"),
        ],
        output="screen",
        condition=UnlessCondition(LaunchConfiguration("dry_run")),
    )
    serial_bridge_dry = ExecuteProcess(
        cmd=[
            sys.executable,
            bridge_script,
            "--dry-run",
            "--pwm-duty", LaunchConfiguration("pwm_duty"),
        ],
        output="screen",
        condition=IfCondition(LaunchConfiguration("dry_run")),
    )

    camera_node = ExecuteProcess(
        cmd=[
            sys.executable,
            camera_script,
            "--device", LaunchConfiguration("camera_device"),
            "--topic", "/camera/image_raw",
            "--frame-id", "depth_camera_optical_frame",
            "--width", "640",
            "--height", "480",
            "--fps", "15",
        ],
        output="screen",
    )

    cv_detector = ExecuteProcess(
        cmd=[
            sys.executable,
            cv_script,
            "--source", "ros2",
            "--image-topic", "/camera/image_raw",
            "--depth-topic", "",
        ],
        output="screen",
    )

    lidar_processor = ExecuteProcess(
        cmd=[
            sys.executable,
            lidar_script,
            "--scan-topic", "/scan",
            "--cloud-topic", "/lidar/points",
        ],
        output="screen",
        condition=IfCondition(LaunchConfiguration("enable_lidar_processor")),
    )

    return LaunchDescription([
        serial_port_arg,
        baud_arg,
        pwm_duty_arg,
        camera_device_arg,
        enable_gui_arg,
        enable_lidar_arg,
        dry_run_arg,
        pwm_limiter,
        serial_bridge_dry,
        serial_bridge_hw,
        camera_node,
        cv_detector,
        lidar_processor,
        control_panel,
    ])
