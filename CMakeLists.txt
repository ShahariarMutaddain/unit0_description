cmake_minimum_required(VERSION 3.8)
project(unit0_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY urdf launch rviz worlds scripts
  DESTINATION share/${PROJECT_NAME}
)

install(
  FILES
    unit0_description/image_message_utils.py
    unit0_description/nav_utils.py
    unit0_description/control_panel_utils.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  PROGRAMS
    unit0_description/rviz_sim_node.py
    unit0_description/teleop_panel.py
    unit0_description/control_panel_node.py
    unit0_description/pwm_limiter_node.py
    unit0_description/gazebo_mimic_bridge.py
    unit0_description/vision_detector_node.py
    unit0_description/lidar_terrain_node.py
    unit0_description/lidar_slam_mapper.py
    unit0_description/autonomous_nav_node.py
    unit0_description/serial_monitor_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
