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
colcon build --base-paths src --packages-select unit0_description
source install/setup.bash
```

After opening any new terminal, source both underlays before using the package:

```bash
source /opt/ros/jazzy/setup.bash
source ~/unit0_ws/install/setup.bash
```

## Reference ROV procedure: what transfers and what does not

The companion [`sub_unit_0_2_rov` README](https://github.com/ShahariarMutaddain/sub_unit_0_2_rov) documents a standalone Gazebo workflow, not a ROS 2 package build. Its documented order is:

1. **Terminal 1 — world:** the README starts with `rm -rf sub_unit_0_2_rov && git clone https://github.com/ShahariarMutaddain/sub_unit_0_2_rov.git` (the `rm -rf` is destructive; do not run it in an existing checkout), then:
   ```bash
   cd sub_unit_0_2_rov
   export GZ_SIM_RESOURCE_PATH="$PWD:${GZ_SIM_RESOURCE_PATH}"
   gz sim -r robosub_pond.sdf
   ```
2. **Terminal 2 — manual/auto controller:** `python3 sub_control.py`.
3. **Terminal 3 — vision:** `pip install -r requirements_vision.txt`; optionally `sudo apt install -y python3-gz-transport13 python3-gz-msgs10`; then `python3 sub_vision.py --source gazebo`.
4. **Controls and camera:** `W/S`, `A/D`, `1`–`4`, hold `Q/E` to dive/rise, `R`, `O/C`, `P` to toggle that ROV's manual/autonomous mission, `Space/X` to stop, and `Ctrl+C/Esc` to quit. For its raw image, the README says to open Gazebo's Plugins menu → **Image Display** and select `/sub_unit_0_2/camera/image`.

These are not Gazebo-version failures: the reference README targets WSL2/Ubuntu 24.04 and Gazebo Harmonic. They are not this package's workflow, however. For this rover, use the ROS 2 Jazzy workspace below: `gazebo_only_cv_slam.launch.py` calls the installed `ros_gz_sim` launch, starts the RMRC world unpaused, spawns `unit_0`, configures `ros_gz_bridge`, and starts the PWM, camera, LiDAR, SLAM, and autonomy nodes. `teleop_panel.py` is a ROS node using `/cmd_vel_raw` and flipper command topics—not the reference `sub_control.py`. Target controls are the separate `W/S`, `A/D`, `I/K`, `U/J`, `N`, `Space`, `R`, and `Q` keys documented below. Do not run `robosub_pond.sdf`, `sub_control.py`, `sub_vision.py`, or copy the ROV's topic names into this package.

The reference world uses `ogre2` for Gazebo sensor rendering but does not package ImageDisplay panels or a `MinimalScene`/`GzSceneManager`/`InteractiveViewControl` GUI sequence; its README's GUI advice is to add Image Display manually. This target already declares those scene plugins in the tested order and docks its panels in `worlds/rmrc_2026_arena.sdf`. Keep that target-side viewport setup. The raw panel listens to Gazebo Transport `depth_camera/image`; the annotated panel requires the launch's ROS-to-Gazebo bridge on `/vision/annotated_image`. If a custom GUI config hides the packaged panels, use Gazebo's Plugins menu to add Image Display and select the target Gazebo topic, not the reference ROV topic.

The reference's `GZ_SIM_RESOURCE_PATH="$PWD:..."` is needed for its checkout-local URDF/mesh resources; the target world contains no external SDF `<uri>` resources and the target URDF has no external mesh references, so the variable is not needed for the packaged target world/URDF. The reference's bare `pip install -r requirements_vision.txt` is also not a target setup step: this package resolves declared ROS/system dependencies with `rosdep`. Ubuntu 24.04 may reject system-wide `pip` installs into its externally managed Python; isolate optional Python-only experiments in a virtual environment. The supported target launch does not require the reference's standalone vision requirements.

The committed `urdf/unit_0.urdf`, `urdf/unit_0_gazebo.urdf`, and `worlds/rmrc_2026_arena.sdf` are runtime inputs installed by `CMakeLists.txt`; `colcon build` does not regenerate them. `scripts/generate_unit0_gazebo_urdf.py` can regenerate the Gazebo-specific URDF from the committed base URDF; `scripts/generate_rmrc_arena.py` regenerates the arena. `scripts/generate_unit0_urdf.py` is an upstream Fusion-data export generator and requires Fusion output JSON that is not included in this repository, so do not treat it as a routine workspace build step.

## Recommended: one simulation/perception launch

With both setup files sourced, run:

```bash
ros2 launch unit0_description gazebo_only_cv_slam.launch.py
```

This launch starts the arena and robot, ROS-Gazebo bridge, 40% PWM limiter, RGB-D detector, terrain analysis, LiDAR SLAM mapper, and autonomous navigation. `auto_start` defaults to `true`, so autonomous exploration begins at startup. `pwm_duty` defaults to `0.40` (40%); both arguments are declared by this launch. To begin in manual mode instead:

```bash
ros2 launch unit0_description gazebo_only_cv_slam.launch.py auto_start:=false
```

`auto_start:=false` still spawns the robot and starts its sensors, but intentionally disables autonomous motion. The combined launch does **not** start keyboard teleop, so the rover will stay still until you start the teleop node. For immediate manual driving, open a second sourced terminal, run the command below, focus that terminal, then press `W` once; press `Space` to stop:

```bash
ros2 run unit0_description teleop_panel.py
```

Controls in the teleop terminal:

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

Drive commands are passed through the launch's 40% PWM limiter. With the default autonomous startup, press `N` once to pause autonomy for manual driving and again to resume. With `auto_start:=false`, the teleop panel initially assumes autonomy is on: a first `N` re-sends OFF and a second `N` enables it. Pressing a drive key also sends OFF before manual motion, so `W` is the direct first movement command in manual mode.

## Expected Gazebo and SLAM displays

The world opens Gazebo Sim unpaused with its configured docked ImageDisplay panels. The viewport is declared as `MinimalScene` and followed by Harmonic's `GzSceneManager` and `InteractiveViewControl` GUI plugins; the manager is what mirrors simulation entities into the rendered scene. The RGB-D and Computer Vision ImageDisplay panels remain `state=docked` in the side dock, not floating over the 3D view, following the official [Gazebo Harmonic SDF world guide](https://gazebosim.org/docs/harmonic/sdf_worlds/) and [Gazebo Sim 8 minimal-scene example](https://github.com/gazebosim/gz-sim/blob/gz-sim8/examples/worlds/minimal_scene.sdf):

- **`unit_0 RGB-D Camera`** displays Gazebo Transport topic `depth_camera/image` (raw color image).
- **`unit_0 Computer Vision`** displays `/vision/annotated_image` (detector overlay). Before the first camera frame, the detector publishes a “Waiting for Gazebo RGB-D frames...” placeholder; after frames arrive it shows the annotated feed. Frames are published as `rgb8` (required by Gazebo Harmonic's `gz-gui8` `ImageDisplay`, which drops `BGR_INT8` frames) and decoded/encoded directly in NumPy without depending on `cv_bridge`. Both `ImageDisplay` dropdowns may appear blank until you click the circular refresh button because Gazebo pre-subscribes from SDF `<topic>` without populating the combo box.
- **`unit_0 LiDAR SLAM Map`** is a separate OpenCV window from the mapper. It filters the 3D LiDAR for vertical walls (ignoring flat floor, 15° ramps, K-Rail wedges, and overhead bars) and runs correlative 2D scan-to-map alignment so wheel slip cannot drag the pose past the mapped walls; if slip is detected, `SLIP` appears in the window header and `slip_detected` is set in `/slam/status`. `/map` and `/slam/status` are published even if a GUI window cannot open.

The `gazebo_only_cv_slam.launch.py` launch bridges the annotated ROS image back to Gazebo for the Computer Vision panel. The detector's own OpenCV display is intentionally disabled in this launch to avoid a duplicate image window. The world camera starts at `(-4, 0, 3)` m with a `0.5` rad pitch, aimed down the course toward its center; the launch places the rover in the start bay at `(x=0, y=-0.40, z=0.0105)` m with zero yaw. The spawn height is derived from the URDF collision envelope: the lowest wheel is nominally at the deck top (`z=0.010` m) and the start-bay floor top is also `z=0.010` m. If the image windows appear outside Gazebo, confirm the `3D View` is present in the Gazebo main window and that no custom `--gui-config` is overriding the SDF GUI layout.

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
- **No annotated Computer Vision output:** check `ros2 topic hz /vision/annotated_image` and confirm the `unit0_vision_detector` node is running (`ros2 node list`). Its waiting placeholder should be published even before raw frames arrive. Incoming RGB-D frames are decoded directly in NumPy and outgoing annotated frames are serialized as tightly packed `rgb8` ROS `Image` messages, avoiding both Jazzy `cv_bridge` failures and Gazebo Harmonic's `ImageDisplay` ignoring `BGR_INT8` frames. If ROS messages are present but Gazebo's panel is blank, use the combined launch or the supported split workflow: both bridge `/vision/annotated_image` to Gazebo and use the world ImageDisplay panel configured for that topic.
- **SLAM pose drifts ahead of Gazebo or rover stalls on a ramp:** `worlds/rmrc_2026_arena.sdf` now seats the Lane A crest K-Rail wedges and both ramp ends flush (0 mm lip), and `urdf/unit_0_gazebo.urdf` keeps passive flipper skids low-friction so wheels keep traction. `lidar_slam_mapper.py` aligns vertical-wall 3D scans to the map to reject wheel-slip drift and publishes `slip_detected` in `/slam/status`; `autonomous_nav_node.py` waits for sensors on startup and triggers reverse+pivot `STALL_RECOVERY` if the LiDAR view stays frozen during forward drive (even when wheel odometry advances).
- **Rover not visible in the 3D view:** the expected spawn is `(0, -0.40, 0.0105)` m, yaw `0`, on the start-bay deck. Entity Tree presence confirms the model was accepted by the simulator, but not that it was inserted into the render scene. The world therefore declares `GzSceneManager` after `MinimalScene`, as required by Gazebo Harmonic's documented scene setup. If the viewport is still blank on a rebuilt workspace, check for `--gui-config` overrides or GUI/render-plugin load errors, then select `3D View` and reset its camera if it was manually reoriented. Both image panels stay docked so they do not float over the arena.
- **No SLAM view or a static map:** the combined and split launchers set the mapper's `show_window` parameter true; the OpenCV window needs a desktop GUI. Check `ros2 topic hz /odom`, the active launch's LiDAR name (`/lidar` combined, `/lidar/scan` split), `ros2 topic hz /map`, and `ros2 topic echo /slam/status --once`. For the split RViz view, keep terminals 1, 2, and 4 running; the configured RViz map display subscribes to `/map`.
