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

## Recommended: single-command, single-terminal launch (includes manual control)

With both setup files sourced, run **one line in one terminal**:

```bash
ros2 launch unit0_description gazebo_only_cv_slam.launch.py
```

This single command starts:
- Gazebo Harmonic RMRC 2026C arena + `unit_0` rover (low-CoM physics, smooth damped contacts, anisotropic wheel friction, raised Lane A divider guardrail, and flush K-Rail wedges)
- `ros_gz_bridge` sensor & actuator bridge
- 40% PWM limiter (`max_v = 0.289 m/s`, `max_w = 1.20 rad/s` to prevent snap-turn sideways tipping)
- RGB-D computer vision detector (`unit_0 Computer Vision` docked panel)
- 3D LiDAR terrain analyzer & live occupancy-grid SLAM (`unit_0 LiDAR SLAM Map` window)
- Autonomous full-round navigation (`LANE_A_OUTBOUND` -> `TURNAROUND_TO_LANE_B` -> `LANE_B_RETURN` -> `RETURN_TO_START` -> `ROUND_COMPLETE`) with gravity-leveled 3D LiDAR lookahead (ascent, descent, step, overhead bar), fused CV obstacle/bar/target guidance (`RED_OBSTACLE`, `RED_OVERHEAD_BAR`, `GREEN_TARGET`, `BLUE_TARGET`), exact opposite climb-up/climb-down flipper posture, and debounced stall/tip recovery
- Built-in **`unit_0 Control Panel`** GUI window (zero extra apt dependencies; clickable buttons + keyboard bindings, live roll/pitch/flipper/mode status, gracefully skipped if no `DISPLAY` is available)

Launch arguments:
- `pwm_duty` (default `0.40`): motor PWM duty ratio (40%).
- `auto_start` (default `true`): start autonomous exploration immediately; set `auto_start:=false` to begin in manual mode.
- `enable_manual_control` (default `true`): open the built-in GUI control panel automatically; set `enable_manual_control:=false` for headless runs.

To begin in manual mode in a single terminal:

```bash
ros2 launch unit0_description gazebo_only_cv_slam.launch.py auto_start:=false
```

Because `ros2 launch` multiplexes child terminal output, manual control inside the single launch uses the **`unit_0 Control Panel`** GUI window rather than raw TTY stdin. Click any button directly, or click the control panel window to focus it and use the keyboard:

| Key / Button | Action |
|---|---|
| `W` / `S` | Forward / backward; immediately overrides Auto OFF |
| `A` / `D` | Pivot left / right; immediately overrides Auto OFF |
| `I` / `K` | Front flipper up / down (`+UP` / `-DOWN`) |
| `U` / `J` | Rear flipper up / down (`+UP` / `-DOWN`) |
| `N` | Toggle autonomous navigation ON / OFF |
| `Space` (`STOP`) | Stop tracks and switch to manual |
| `R` (`RESET FLIPPERS`) | Reset both flippers to neutral (`0.0 rad`); in Auto mode after `ROUND_COMPLETE`, arms a fresh round |
| `Q` / Esc / Close | Close the control panel safely without stopping Gazebo |

Drive commands are passed through the launch's 40% PWM limiter (`0.289 m/s`, `1.20 rad/s`). The control panel subscribes to `/auto/status`, `/unit0/auto_enable`, `/odom`, `/gz/joint_states`, and `/motor/pwm_status`, so its Auto/Manual toggle, roll/pitch bars, and flipper schematic always stay in sync with the running simulation.

If you prefer a standalone terminal-only keyboard teleop (for example over SSH or without the GUI panel), open a second sourced terminal and run:

```bash
ros2 run unit0_description teleop_panel.py
```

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
- **SLAM pose drifts ahead of Gazebo, false slip oscillation, or rover stalls on a ramp:** `worlds/rmrc_2026_arena.sdf` seats the Lane A crest K-Rail wedges and both ramp ends flush (0 mm lip), and `urdf/unit_0_gazebo.urdf` keeps all non-rotating track/arm housings inset 7.0–8.0 mm inside the driven wheels. `lidar_slam_mapper.py`, `lidar_terrain_node.py`, and `autonomous_nav_node.py` gravity-align 3D LiDAR clouds using `/odom` roll/pitch so descending ramps never look like vertical walls; `lidar_slam_mapper.py` debounces `slip_detected` across consecutive frames and raises the single-frame slip step threshold above normal 10 Hz motion (`0.045 m` vs `0.029 m` per frame). `autonomous_nav_node.py` runs a deterministic four-phase round (`LANE_A_OUTBOUND` -> `TURNAROUND_TO_LANE_B` -> `LANE_B_RETURN` -> `RETURN_TO_START` -> `ROUND_COMPLETE`) with smooth, escalating stall recovery cooldowns (`STALL_RECOVERY_BACK` -> `STALL_RECOVERY_TURN`, escalating to `STALL_RECOVERY_FLIPPER_PUSH` on repeated stalls).
- **Rover stuck spinning against the north fence in `ALIGN_TO_LANE_B`:** Previously `TURNAROUND_TO_LANE_B` disabled stall detection, never checked rear/side LiDAR clearances, and commanded only `0.50 rad/s` post-PWM (`RAW_TURN_ALIGN=1.25`). Now `autonomous_nav_node.py` fuses full 360° `front_min`, `back_min`, `left_min`, and `right_min` clearances (preferring gravity-leveled 3D cloud sectors when tilted). Every pivot state (`TURN_TO_NORTH`, `ALIGN_TO_LANE_B`, `RETURN_TO_START`, `AVOID_WALL`, `STALL_RECOVERY_TURN`) backs away when front clearance is `< 0.36 m` and the rear is clear, picks pivot direction away from blocked sides when tight, lifts both flippers to `+0.28 rad` on flat ground to cut lateral scrub drag, and pivots at `0.66–0.94 rad/s` post-PWM (`1.18 rad/s` escape burst). If `|delta_yaw| < 0.12 rad` over ~2 s during any pure pivot, automatic yaw-stall recovery (`YAW_STALL_ESCAPE_BACK` -> `YAW_STALL_ESCAPE_TURN`) escapes and alternates turn direction.
- **Steep 27° flipper-challenge section in Lane B & opposite climb/descent posture:** `scripts/generate_rmrc_arena.py` adds a high-contrast amber/yellow **27° steep flipper ridge** across `x = 1.38..2.40 m` in Lane B (peak `z = 0.175 m`, `16.5 cm` rise, `0.14 m` flat crest) with 3-step `9°` transition shoulders (`0 -> 9 -> 18 -> 27 -> 18 -> 9 -> 0`), keeping all seams flush to `< 1 mm`, under-track belly clearance strictly positive (`+2.0 mm`), and `center_lane_divider` raised to `0.42 m` (`0.43 m` top). On ascent (`CLIMB_15DEG_RAMP`, `CLIMB_STEEP_RAMP`, `CROSS_KRAIL_10CM`), the flippers smoothly command **Front UP** (`+0.26..+0.60 rad`, `+34.4°` at `27°`) and **Rear DOWN** (`-0.26..-0.65 rad`, `-37.2°` at `27°`), keeping rear lighter on flat pre-approach (`-0.10..-0.22 rad`) so the main drive wheels stay planted before hitting the slope. On descent (`DESCEND_RAMP`), they mirror **exact opposite**: **Front DOWN** (`-0.26..-0.65 rad`) and **Rear UP** (`+0.26..+0.60 rad`). `analyze_terrain_points()` emits signed `slope_deg`, `far_slope_deg`, `ascent_ahead`, `descent_ahead`, `step_ahead`, `overhead_ahead`, `recommended_front_up`, and `recommended_rear_up` on `/terrain/status` for anticipatory pre-positioning. `vision_detector_node.py` (and `hardware/perception/cv/hardware_cv_detector.py`) distinguish horizontal `RED_OVERHEAD_BAR` strips from floor `RED_OBSTACLE` V-pinch blocks, emitting `cx_norm`/`cy_norm` so `autonomous_nav_node.py` caps front flipper height at `+0.34 rad` under close overhead bars (`< 0.60 m`, bottom `z = 0.2575 m`, `> +130 mm` clearance even flat at `+0.60 rad`), weaves around pinch blocks, and gently aligns to `GREEN_TARGET`/`BLUE_TARGET` without overriding hard LiDAR collision safety. Live `flipper_mode`, `cv_action`, `overhead_cv`, and `terrain_slope_deg` appear in `/auto/status` and the `unit_0 Control Panel`. Amber/gold colors (`H = 18..26`) stay outside `RED_OBSTACLE` HSV thresholds, and the 3D wall filter rejects the 27° ramp cleanly.
- **Flipper wheels & tracks fighting or not helping the main tracks:** Previously `Flipper_Track_*_1` collision boxes (`0.049 m` tall) engulfed `Flipper_Wheel_2..9` (`r=0.020 m`) by 4.5 mm and all 8 flipper wheels were unpowered. `scripts/generate_unit0_gazebo_urdf.py` now sets all 8 driven flipper wheel collision cylinders to `r=0.0245 m` (matching outer flipper tread), insets the non-rotating `Flipper_Track_*_1` boxes/cylinders by 7.5 mm (`0.034 m` tall / `r=0.017 m`, `mu=0.06`), gives the flipper wheels anisotropic climbing traction (`mu1=1.15`, `mu2=0.40`), and drives them via two velocity-mode `gz-sim-joint-controller-system` plugins (`/flipper_wheels_left/cmd_vel` and `/flipper_wheels_right/cmd_vel`, bridged in all Gazebo launch files). `pwm_limiter_node.py` publishes exact linear-velocity-matched speeds (`v / 0.0245 rad/s` at `y=±0.1275 m`) so the smaller flipper wheels roll in sync with the larger main wheels (`r=0.035 m`). `gazebo_mimic_bridge.py` also uses the exact `0.035 / 0.0245` ratio and mirrors live `/gz/joint_states` wheel angles when present.
- **Rover pitching up / tipping sideways:** `scripts/generate_unit0_gazebo_urdf.py` lowers the Gazebo rover's mass/CoM from the 19.6 kg Fusion default (1.22 kg LiDAR at `z=0.166 m`) to a realistic 6.9 kg low-CoM distribution (`0.048 m` above ground), sets anisotropic wheel friction (`mu1=1.6`, `mu2=0.85`, damped contact `kp=1e5, kd=25`), adds cross-shaft damping (`0.35`) with clamped PID (`p=40, i=0.5, d=2.5, ±18 N·m`), and caps `DiffDrive` acceleration/yaw (`0.65 m/s²`, `1.20 rad/s`, `2.80 rad/s²`). `compute_attitude_stabilization()` preserves the opposite climb-up/climb-down pitch posture across ramps (`PITCH_UP_BRACE` / `PITCH_DOWN_BRACE`, with `PITCH_UP_CLIMB_CAP` under close overhead bars) while overriding with wide outrigger flippers on lateral roll (`ROLL_CAUTION >= 10°`, `ANTI_TIP_BRACE >= 16°`, `TIP_RECOVERY_FLIPPERS >= 28° roll / 32° pitch`). `scripts/generate_rmrc_arena.py` raises `center_lane_divider` to `0.42 m` (`0.43 m` top) above the deck (guardrail above the `0.296 m` Lane A crest K-Rail and `0.175 m` Lane B steep flipper ridge) and keeps the goal pinch throat at `0.326 m`.
- **Rover not visible in the 3D view:** the expected spawn is `(0, -0.40, 0.0105)` m, yaw `0`, on the start-bay deck. Entity Tree presence confirms the model was accepted by the simulator, but not that it was inserted into the render scene. The world therefore declares `GzSceneManager` after `MinimalScene`, as required by Gazebo Harmonic's documented scene setup. If the viewport is still blank on a rebuilt workspace, check for `--gui-config` overrides or GUI/render-plugin load errors, then select `3D View` and reset its camera if it was manually reoriented. Both image panels stay docked so they do not float over the arena.
- **No SLAM view or a static map:** the combined and split launchers set the mapper's `show_window` parameter true; the OpenCV window needs a desktop GUI. Check `ros2 topic hz /odom`, the active launch's LiDAR name (`/lidar` combined, `/lidar/scan` split), `ros2 topic hz /map`, and `ros2 topic echo /slam/status --once`. For the split RViz view, keep terminals 1, 2, and 4 running; the configured RViz map display subscribes to `/map`.
