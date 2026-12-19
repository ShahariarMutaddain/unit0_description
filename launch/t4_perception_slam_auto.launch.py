from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    auto_arg = DeclareLaunchArgument(
        "auto_start", default_value="true",
        description="Start autonomous SLAM navigation automatically (toggle anytime with N in Terminal 3)",
    )

    return LaunchDescription([
        auto_arg,
        Node(
            package="unit0_description",
            executable="vision_detector_node.py",
            name="unit0_vision_detector",
            output="screen",
            parameters=[{"use_sim_time": True, "show_window": False}],
        ),
        Node(
            package="unit0_description",
            executable="lidar_terrain_node.py",
            name="unit0_lidar_terrain",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="unit0_description",
            executable="lidar_slam_mapper.py",
            name="unit0_lidar_slam_mapper",
            output="screen",
            parameters=[{"use_sim_time": True, "show_window": True}],
        ),
        Node(
            package="unit0_description",
            executable="autonomous_nav_node.py",
            name="unit0_autonomous_nav",
            output="screen",
            parameters=[
                {"use_sim_time": True},
                {"auto_start": LaunchConfiguration("auto_start")},
            ],
        ),
    ])
