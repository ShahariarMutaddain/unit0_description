from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = Path(get_package_share_directory("unit0_description"))
    urdf_text = (pkg_dir / "urdf" / "unit_0.urdf").read_text()
    rviz_cfg = str(pkg_dir / "rviz" / "unit_0.rviz")

    demo_arg = DeclareLaunchArgument(
        "demo_mode",
        default_value="true",
        description="Run built-in demo motion sequence on startup (yields immediately to /cmd_vel)",
    )

    return LaunchDescription([
        demo_arg,
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": urdf_text}],
        ),
        Node(
            package="unit0_description",
            executable="rviz_sim_node.py",
            name="unit0_rviz_sim",
            output="screen",
            parameters=[{"demo_mode": LaunchConfiguration("demo_mode")}],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", rviz_cfg],
        ),
    ])
