from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = Path(get_package_share_directory("unit0_description"))
    gz_urdf_text = (pkg_dir / "urdf" / "unit_0_gazebo.urdf").read_text()
    rviz_cfg = str(pkg_dir / "rviz" / "unit_0_gazebo.rviz")

    return LaunchDescription([
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": gz_urdf_text, "use_sim_time": True}],
        ),
        Node(
            package="unit0_description",
            executable="gazebo_mimic_bridge.py",
            name="unit0_gazebo_mimic_bridge",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", rviz_cfg],
            parameters=[{"use_sim_time": True}],
        ),
    ])
