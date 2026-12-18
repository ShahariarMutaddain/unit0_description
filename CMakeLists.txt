cmake_minimum_required(VERSION 3.8)
project(unit0_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY urdf launch rviz scripts
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    unit0_description/rviz_sim_node.py
    unit0_description/teleop_panel.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
