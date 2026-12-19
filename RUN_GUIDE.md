# ROS 2 Jazzy + Gazebo Harmonic run guide

This guide covers the `unit0_description` package on `main`. The recommended launch runs Gazebo Harmonic, the sensor bridge, PWM limiter, camera detector, LiDAR terrain/SLAM nodes, and autonomous navigation together.

## Prerequisites

- A ROS 2 Jazzy environment (Ubuntu 24.04 is the standard binary-install platform) and Gazebo Harmonic, with the ROS-Gazebo packages `ros_gz_sim` and `ros_gz_bridge` available.
- `colcon` and `rosdep` for building and resolving the runtime dependencies declared in `package.xml`. Those include ROS message/client packages, `robot_state_publisher`, `rviz2`, `cv_bridge`, Python OpenCV, and NumPy.
- A desktop GUI session to see the Gazebo panels and the OpenCV SLAM map window. ROS topics, including `/map`, are still published without those windows.

## Clone, build, and source

Open a terminal with ROS 2 Jazzy installed. If `rosdep` has not been initialized on this machine, run `sudo rosdep init` once first:

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/unit0_ws/src
cd ~/unit0_ws/src
git clone --branch main https://github.com/ShahariarMutaddain/unit0_description.git
cd ~/unit0_ws
rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select unit0_description
source install/setup.bash
```

After opening any new terminal, source both underlays before using the package:

```bash
source /opt/ros/jazzy/setup.bash
source ~/unit0_ws/install/setup.bash
```

## Recommended: one simulation/perception launch

With both setup files sourced, run:

```bash
ros2 launch unit0_description gazebo_only_cv_slam.launch.py
```

This launch starts the arena and robot, ROS-Gazebo bridge, 40% PWM limiter, RGB-D detector, terrain analysis, LiDAR SLAM mapper, and autonomous navigation. `auto_start` defaults to `true`, so autonomous exploration begins at startup. `pwm_duty` defaults to `0.40` (40%); both arguments are declared by this launch. To begin in manual mode instead:

```bash
ros2 launch unit0_description gazebo_only_cv_slam.launch.py auto_start:=false
```

The launch does not start the keyboard teleop panel or serial monitor. For keyboard control, open another sourced terminal and run:

```bash
ros2 run unit0_description teleop_panel.py
```

Controls in that terminal:

| Key | Action |
|---|---|
| `W` / `S` | Forward / backward; switches navigation to manual |
| `A` / `D` | Pivot left / right; switches navigation to manual |
| `I` / `K` | Front flipper up / down |
| `U` / `J` | Rear flipper up / down |
| `N` | Toggle autonomous navigation on / off |
| `Space` | Stop tracks and switch to manual |
| `R` | Reset both flippers |
| `Q` | Quit the teleop node |

Drive commands are passed through the launch's 40% PWM limiter. With the default autonomous startup, press `N` once to pause autonomy for manual driving and again to resume. With `auto_start:=false`, the teleop panel initially assumes autonomy is on: a first `N` re-sends OFF and a second `N` enables it. Pressing a drive key also sends OFF before manual motion.

## Expected Gazebo and SLAM displays

The world opens Gazebo Sim unpaused with its configured floating ImageDisplay panels:

- **`unit_0 RGB-D Camera`** displays Gazebo Transport topic `depth_camera/image` (raw color image).
- **`unit_0 Computer Vision`** displays `/vision/annotated_image` (detector overlay). Before the first camera frame, the detector publishes a “Waiting for Gazebo RGB-D frames...” placeholder; after frames arrive it shows the annotated feed.
- **`unit_0 LiDAR SLAM Map`** is a separate OpenCV window from the mapper. `/map` and `/slam/status` are published even if a GUI window cannot open.

The `gazebo_only_cv_slam.launch.py` launch bridges the annotated ROS image back to Gazebo for the Computer Vision panel. The detector's own OpenCV display is intentionally disabled in this launch to avoid a duplicate image window.

## Supported split, multi-terminal workflow

The package also supports the README's five-terminal layout. Source `/opt/ros/jazzy/setup.bash` and `~/unit0_ws/install/setup.bash` in **each** terminal, then run:

1. RViz robot/map view: `ros2 launch unit0_description t1_rviz.launch.py`
2. Gazebo arena, robot, bridge, PWM limiter: `ros2 launch unit0_description t2_gazebo.launch.py`
3. Keyboard controls: `ros2 run unit0_description teleop_panel.py`
4. Vision, terrain, SLAM, and autonomy: `ros2 launch unit0_description t4_perception_slam_auto.launch.py`
5. Optional serial/status monitor: `ros2 run unit0_description serial_monitor_node.py`

The split workflow starts autonomy by default in terminal 4; pass `auto_start:=false` to that launch to defer it. Terminal 2 remaps the ROS RGB stream to `/depth_camera/image_raw` and LiDAR scan to `/lidar/scan`; those differ from the unremapped `/depth_camera/image` and `/lidar` ROS names in the recommended combined launch. Do not run the combined launch at the same time as the split workflow.

## Useful topic checks

Run these from a sourced terminal while the corresponding launch is active:

```bash
ros2 topic list
ros2 topic hz /depth_camera/image
ros2 topic hz /vision/annotated_image
ros2 topic hz /lidar
ros2 topic hz /odom
ros2 topic hz /map
ros2 topic echo /slam/status --once
ros2 topic echo /auto/status --once
```

For the split workflow, check `/depth_camera/image_raw` instead of `/depth_camera/image`, and `/lidar/scan` instead of `/lidar`. `/vision/detections` and `/terrain/status` are also published by the perception nodes.

## Troubleshooting

- **No raw camera frames:** confirm the Gazebo world is open and not paused, then check `ros2 topic hz /depth_camera/image` (combined launch) or `/depth_camera/image_raw` (split launch). The detector logs `[CV] 0 camera frames received yet on /depth_camera/image (check Gazebo sensors)` while waiting. The Gazebo raw panel uses Gazebo topic `depth_camera/image`.
- **No annotated Computer Vision output:** check `ros2 topic hz /vision/annotated_image` and confirm the `unit0_vision_detector` node is running (`ros2 node list`). Its waiting placeholder should be published even before raw frames arrive. If ROS messages are present but Gazebo's panel is blank, use the combined launch or the supported split workflow: both bridge `/vision/annotated_image` to Gazebo and use the world ImageDisplay panel configured for that topic.
- **No SLAM view or a static map:** the combined and split launchers set the mapper's `show_window` parameter true; the OpenCV window needs a desktop GUI. Check `ros2 topic hz /odom`, the active launch's LiDAR name (`/lidar` combined, `/lidar/scan` split), `ros2 topic hz /map`, and `ros2 topic echo /slam/status --once`. For the split RViz view, keep terminals 1, 2, and 4 running; the configured RViz map display subscribes to `/map`.
