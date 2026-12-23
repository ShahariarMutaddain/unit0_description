# unit_0 Tracked Flipper Rover (ROS 2 Jazzy / Gazebo Harmonic / RViz2 / SLAM)

5-terminal workflow for **`unit_0`** in the **RoboCup Rescue (RMRC) 2026C Arena** with **40% PWM motor limiting**, **OpenCV RGB-D object detection**, **3D LiDAR terrain slope/K-Rail analysis**, **live occupancy-grid SLAM (`/map`)**, **autonomous navigation**, and a **serial monitor**.

See [RUN_GUIDE.md](RUN_GUIDE.md) for prerequisites, workspace setup, the recommended combined launch, the split-terminal alternative, topic checks, and troubleshooting.

## Update & Build
```bash
source /opt/ros/jazzy/setup.bash
cd ~/unit0_ws/src/unit0_description && git pull --ff-only
cd ~/unit0_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --base-paths src --packages-select unit0_description
source install/setup.bash
```

`--base-paths src` keeps colcon discovery scoped to the workspace source tree. If a duplicate-package error remains, run `colcon list --base-paths src` and keep only one `unit0_description` package under `src`; restricting the search path cannot resolve two actual copies inside that tree.

## 5-Terminal Launch Workflow

### Terminal 1 — RViz2 (Robot Model + Gears + Live SLAM Map + CV Feed + LiDAR)
```bash
source ~/unit0_ws/install/setup.bash
ros2 launch unit0_description t1_rviz.launch.py
```

### Terminal 2 — Gazebo Harmonic (RMRC 2026C Arena + `unit_0` Spawn + Sensor Bridge + 40% PWM)
```bash
source ~/unit0_ws/install/setup.bash
ros2 launch unit0_description t2_gazebo.launch.py
```

### Terminal 3 — Control (40% PWM Manual Teleop & Auto-SLAM Toggle)
```bash
source ~/unit0_ws/install/setup.bash
ros2 run unit0_description teleop_panel.py
```
Keys: `W/S` Forward/Back (`40%` PWM, `0.289 m/s`), `A/D` Pivot Left/Right, `I/K` Front Flippers UP/DOWN, `U/J` Rear Flippers UP/DOWN, **`N`** Toggle Autonomous SLAM ON/OFF, `Space` Stop, `R` Reset flippers, `Q` Quit.

### Terminal 4 — Computer Vision + LiDAR Terrain + SLAM Mapping + Autonomous Navigation
```bash
source ~/unit0_ws/install/setup.bash
ros2 launch unit0_description t4_perception_slam_auto.launch.py
```
*(Set `auto_start:=false` to inspect vision/mapping before enabling auto drive with `N` in Terminal 3.)*

### Terminal 5 — Serial Monitor (Live Gazebo Telemetry & Motor PWM %)
```bash
source ~/unit0_ws/install/setup.bash
ros2 run unit0_description serial_monitor_node.py
```
Displays live Gazebo sim time, 3D pose `(x, y, z, yaw)`, signed Left/Right **PWM %** & RPM (`±40%` max, `4.8 V`), flipper angles, LiDAR slope/step/overhead status, SLAM map progress, autonomous state, and CV object detections.
