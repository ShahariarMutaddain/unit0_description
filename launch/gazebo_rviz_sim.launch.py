from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = Path(get_package_share_directory("unit0_description"))
    gz_urdf_path = str(pkg_dir / "urdf" / "unit_0_gazebo.urdf")
    gz_urdf_text = Path(gz_urdf_path).read_text()
    world_path = str(pkg_dir / "worlds" / "rmrc_2026_arena.sdf")
    rviz_cfg = str(pkg_dir / "rviz" / "unit_0_gazebo.rviz")
    gz_pkg = Path(get_package_share_directory("ros_gz_sim"))

    pwm_arg = DeclareLaunchArgument(
        "pwm_duty", default_value="0.40",
        description="Motor PWM duty ratio (0.40 = 40% PWM output)",
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(gz_pkg / "launch" / "gz_sim.launch.py")),
        launch_arguments={"gz_args": f"-r {world_path}"}.items(),
    )

    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name", "unit_0",
            "-file", gz_urdf_path,
            # Place the lowest wheel collision on the start-bay deck.
            "-x", "0.0", "-y", "-0.40", "-z", "0.0105", "-Y", "0.0",
        ],
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        output="screen",
        arguments=[
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/gz/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
            "/flipper_front/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
            "/flipper_rear/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
            "/flipper_wheels_left/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
            "/flipper_wheels_right/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
            "/depth_camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/depth_camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/depth_camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
            "/lidar@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked",
            "/vision/annotated_image@sensor_msgs/msg/Image]gz.msgs.Image",
        ],
        remappings=[
            ("/depth_camera/image", "/depth_camera/image_raw"),
            ("/depth_camera/depth_image", "/depth_camera/depth/image_raw"),
            ("/lidar", "/lidar/scan"),
        ],
    )

    return LaunchDescription([
        pwm_arg,
        gazebo,
        spawn_robot,
        bridge,
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": gz_urdf_text, "use_sim_time": True}],
        ),
        Node(
            package="unit0_description",
            executable="pwm_limiter_node.py",
            name="unit0_pwm_limiter",
            output="screen",
            parameters=[{"pwm_duty": LaunchConfiguration("pwm_duty")}],
        ),
        Node(
            package="unit0_description",
            executable="gazebo_mimic_bridge.py",
            name="unit0_gazebo_mimic_bridge",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="unit0_description",
            executable="vision_detector_node.py",
            name="unit0_vision_detector",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="unit0_description",
            executable="lidar_terrain_node.py",
            name="unit0_lidar_terrain",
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
