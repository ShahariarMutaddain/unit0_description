# unit_0 Tracked Flipper Rover (ROS 2 Jazzy / Gazebo Harmonic / SLAM / CV)

Single-command ROS 2 Jazzy + Gazebo Harmonic simulation workflow (plus an optional 5-terminal split RViz2 workflow) for **`unit_0`**, a low-CoM tracked flipper rover navigating the **RoboCup Rescue (RMRC) 2026C Arena** with full-round autonomy, gravity-leveled 3D LiDAR SLAM, NumPy RGB-D computer vision, 40% PWM motor limiting, and a built-in GUI control panel.

See [RUN_GUIDE.md](RUN_GUIDE.md) for prerequisites, workspace setup, topic checks, and troubleshooting.

---

## Visual Gallery

### Generated from Current `main` (`0474a3a` — code/arena identical to `2d2a2be`)

![RMRC 2026C arena top-down plan, Lane A and Lane B side elevation profiles, and 4-phase autonomous route](docs/images/rmrc_2026_arena_layout.png)

*Generated directly from `worlds/rmrc_2026_arena.sdf` on current `main`. Shows the 4.00 × 1.60 m arena, Blue Start/End bay, Lane A 15° gable with flush crest K-Rail (`z = 0.296 m`), Green turnaround bay (`0.753 m` corridor), Lane B 27° steep amber flipper ridge (`x = 1.38..2.40 m`, crest `z = 0.175 m`, 9° transition shoulders), `center_lane_divider` (`0.42 m` wall, `0.43 m` top), overhead red negotiate bars (`z = 0.275 m`), and the 4-phase autonomous route.*

![unit_0 Control Panel preview rendered directly from control_panel_node.render_panel showing CLIMB_STEEP_RAMP](docs/images/control_panel_preview.png)

*Rendered directly from `unit0_description.control_panel_node.render_panel(...)` with representative synthetic `CLIMB_STEEP_RAMP` telemetry (`LANE_B_RETURN`, `+24.5°` pitch, `steep_climb` flipper posture, `PWM=40%`).*

### Live Gazebo Harmonic Screenshots (Prior Test Runs)

> **Note:** These two live screenshots were captured on prior test runs **before** commit `2d2a2be` added the Lane B 27° steep amber flipper ridge and LiDAR-aware turnaround/yaw-stall pivot recovery. The arena geometry and navigation visuals shown in them therefore show the earlier flat-east Lane B deck.

![Live Gazebo Harmonic simulation with unit_0 LiDAR SLAM map and unit_0 Control Panel](docs/images/gazebo_slam_dashboard.png)

*Live Gazebo Harmonic run (pre-`2d2a2be`) showing the `unit_0 LiDAR SLAM Map` OpenCV window, 3D arena viewport, docked RGB-D & annotated Computer Vision feeds, and the `unit_0 Control Panel` during `ALIGN_TO_LANE_B` (cropped cleanly to the simulation windows).*

![Live Gazebo Harmonic turnaround view with docked RGB-D and Computer Vision panels and Control Panel](docs/images/gazebo_turnaround_cv.png)

*Live Gazebo Harmonic run (pre-`2d2a2be`) showing `unit_0` inside the Green turnaround bay during `GOAL_GREEN_SCAN`, with overhead bar / target bounding-box overlay in the docked `unit_0 Computer Vision` panel.*

---

## Highlights (`unit_0` on Current `main`)

- **Low-CoM 6.9 kg Gazebo Rover (`urdf/unit_0_gazebo.urdf`):** Rebalanced from the Fusion export default to a realistic `6.9 kg` (`6.925 kg`) low-CoM distribution (`0.048 m` above ground) with damped contacts, anisotropic wheel friction (`mu1=1.6, mu2=0.85`), and non-rotating track/arm housings inset inside the wheels.
- **Synchronized 12-Wheel Drivetrain:** Drives 4 main wheels (`r = 0.035 m`) via `DiffDrive` (`0.65 m/s²`, `1.20 rad/s`, `2.80 rad/s²`) and all 8 driven flipper wheels (`r = 0.0245 m`) via velocity-mode `JointController` plugins (`/flipper_wheels_left/cmd_vel`, `/flipper_wheels_right/cmd_vel`). `pwm_limiter_node.py` matches flipper linear surface speed to the main tracks under a 40% PWM cap (`0.289 m/s` max linear, `1.20 rad/s` max angular).
- **27° Steep Flipper-Challenge Ridge (`worlds/rmrc_2026_arena.sdf`):** Amber/yellow Lane B ridge (`x = 1.38..2.40 m`, crest `z = 0.175 m`, `0.14 m` flat crest, 3-step `9°` transition shoulders) with flush `< 1 mm` seams and positive belly clearance, paired with a raised `0.42 m` (`0.43 m` top) `center_lane_divider` guardrail and `0.753 m` turnaround corridor.
- **360° LiDAR-Aware Pivoting & Yaw-Stall Recovery:** Pure-pivot states fuse full 360° clearances, back away when front clearance drops below `0.36 m`, lift flippers (`+0.28 rad`) on flat ground to cut lateral scrub drag, pivot at `0.66–0.94 rad/s` post-PWM (`1.18 rad/s` escape burst), and trigger automatic `YAW_STALL_ESCAPE_BACK` → `YAW_STALL_ESCAPE_TURN` recovery if yaw stalls.
- **4-Phase Full-Round Autonomy (`autonomous_nav_node.py`):** Deterministic outbound → turnaround → steep-ridge return → start-bay finish loop using opposite climb-up/climb-down flipper posture (climb: Front UP `+0.26..+0.60 rad` / Rear DOWN `-0.26..-0.65 rad`; descent: exact opposite, capped under close overhead bars) driven by fused LiDAR lookahead (`slope_deg`, `ascent_ahead`, `descent_ahead`, `step_ahead`, `overhead_ahead`) and CV detections (`RED_OVERHEAD_BAR` vs `RED_OBSTACLE` pinch bias, `GREEN_TARGET`/`BLUE_TARGET` alignment), with `ANTI_TIP_BRACE` / `TIP_RECOVERY_FLIPPERS` roll safety.
- **Gravity-Leveled 3D LiDAR SLAM (`lidar_slam_mapper.py`, `lidar_terrain_node.py`):** Levels 3D point clouds with `/odom` roll/pitch so ramps and the 27° ridge are not misclassified as vertical walls, then runs correlative 2D scan-to-map alignment with debounced slip detection.
- **NumPy RGB-D Computer Vision (`vision_detector_node.py`):** Decodes/encodes tightly packed `rgb8` `Image` messages directly in NumPy (no `cv_bridge` dependency) for compatibility with Gazebo Harmonic's `gz-gui8` `ImageDisplay` panel.
- **Zero-Extra-Dependency Dashboard (`control_panel_node.py`):** Built-in OpenCV GUI launched alongside Gazebo with clickable buttons, keyboard bindings, live roll/pitch bars, flipper schematic, and Auto/Manual sync.

---

## Update & Build

```bash
source /opt/ros/jazzy/setup.bash
cd ~/unit0_ws/src/unit0_description && git pull --ff-only
cd ~/unit0_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --base-paths src --packages-select unit0_description
source install/setup.bash
```

`--base-paths src` keeps `colcon` discovery scoped to the workspace source tree. If a duplicate-package error remains, run `colcon list --base-paths src` and keep only one copy of `unit0_description` under `src`.

---

## Quick Start (Single Terminal, Single Command)

Everything — Gazebo Harmonic, `ros_gz_bridge`, 40% PWM limiter, RGB-D vision detector, 3D LiDAR terrain & SLAM mapper, 4-phase autonomous navigation, **and the GUI `unit_0 Control Panel`** — launches with one command:

```bash
source /opt/ros/jazzy/setup.bash
source ~/unit0_ws/install/setup.bash
ros2 launch unit0_description gazebo_only_cv_slam.launch.py
```

### Launch Arguments

| Argument | Default | Description |
|---|---|---|
| `auto_start` | `true` | Start 4-phase autonomy immediately (`false` starts in manual mode) |
| `pwm_duty` | `0.40` | Motor PWM duty ratio (`0.40` = 40% PWM, `0.289 m/s` max linear, `1.20 rad/s` max angular) |
| `enable_manual_control` | `true` | Open the built-in `unit_0 Control Panel` GUI (`false` for headless runs) |

### Controls (`unit_0 Control Panel`)

Click any button directly, or focus the **`unit_0 Control Panel`** window for keyboard shortcuts (drive commands override Auto OFF):

| Key / Button | Action |
|---|---|
| `W` / `S` | Forward / backward (`0.289 m/s` capped at 40% PWM); switches Auto OFF |
| `A` / `D` | Pivot left / right (`1.20 rad/s` capped at 40% PWM); switches Auto OFF |
| `I` / `K` | Front flippers UP / DOWN (`+UP` / `-DOWN`) |
| `U` / `J` | Rear flippers UP / DOWN (`+UP` / `-DOWN`) |
| `N` | Toggle autonomous navigation ON / OFF |
| `Space` (`STOP`) | Stop tracks and switch to manual mode |
| `R` (`RESET FLIPPERS`) | Reset flippers to neutral (`0.0 rad`); in Auto after `ROUND_COMPLETE`, arms a new round |
| `Q` / `Esc` / Close | Close the control panel safely without stopping Gazebo |

---

## 4-Phase Autonomy Summary

| Phase | Arena Segment | Key Behavior |
|---|---|---|
| 1. `LANE_A_OUTBOUND` | Blue start bay → Lane A (+X) → Green bay | Crosses +15°/−15° ramp gable and flush crest K-Rail (`z = 0.296 m`) under red negotiate bars (`z = 0.275 m`) with ski/kiss flipper posture |
| 2. `TURNAROUND_TO_LANE_B` | Green turnaround bay (`0.753 m` corridor) | 360° LiDAR-aware pivoting with flat-ground flipper lift (`+0.28 rad`) and automatic yaw-stall escape (`YAW_STALL_ESCAPE_BACK/TURN`) |
| 3. `LANE_B_RETURN` | Green bay → Lane B (−X) → Blue bay | Climbs the 27° steep amber ridge (`CLIMB_STEEP_RAMP`), weaves the Red V-Pinch, and crosses the 10 cm exit K-Rail |
| 4. `RETURN_TO_START` | Lane B exit → Blue bay `(0, 0)` | Centers on the start/end bay yellow marker and transitions to `ROUND_COMPLETE` |

---

## Key ROS 2 & Gazebo Topics (Combined Launch)

| Topic | Type | Role |
|---|---|---|
| `/cmd_vel_raw` → `/cmd_vel` | `geometry_msgs/Twist` | Raw command (nav/panel) → 40% PWM-capped `DiffDrive` command |
| `/flipper_front/cmd_pos`, `/flipper_rear/cmd_pos` | `std_msgs/Float64` | Front/rear flipper joint position targets |
| `/flipper_wheels_left/cmd_vel`, `/flipper_wheels_right/cmd_vel` | `std_msgs/Float64` | Velocity-matched flipper wheel speeds (8 driven wheels) |
| `/odom` | `nav_msgs/Odometry` | Gazebo rover odometry & attitude used for 3D cloud leveling |
| `/gz/joint_states` | `sensor_msgs/JointState` | Live wheel & flipper joint states |
| `/lidar`, `/lidar/points` | `LaserScan`, `PointCloud2` | 2D scan & 3D cloud (split launch remaps `/lidar` → `/lidar/scan`) |
| `/depth_camera/image`, `/depth_camera/depth_image` | `sensor_msgs/Image` | Raw RGB-D feeds (split launch remaps RGB → `/depth_camera/image_raw`) |
| `/vision/annotated_image` | `sensor_msgs/Image` | Tightly packed `rgb8` detector overlay bridged back to Gazebo `ImageDisplay` |
| `/vision/detections`, `/terrain/status` | `std_msgs/String` | Detected objects & gravity-leveled slope/obstacle diagnostics |
| `/map`, `/slam/status` | `OccupancyGrid`, `std_msgs/String` | Live SLAM occupancy grid & debounced slip status |
| `/auto/status`, `/motor/pwm_status` | `std_msgs/String` | Autonomous phase/state JSON & signed PWM/RPM telemetry |
| `/unit0/auto_enable`, `/unit0/reset` | `Bool`, `Empty` | Auto mode toggle & flipper/round reset |

---

## Alternative: 5-Terminal Split Workflow

Source `/opt/ros/jazzy/setup.bash` and `~/unit0_ws/install/setup.bash` in **each** terminal:

1. **Terminal 1 — RViz2 (Robot Model + Gears + Live SLAM Map + CV Feed + LiDAR):**
   ```bash
   ros2 launch unit0_description t1_rviz.launch.py
   ```
2. **Terminal 2 — Gazebo Harmonic (Arena + `unit_0` + Bridge + 40% PWM):**
   ```bash
   ros2 launch unit0_description t2_gazebo.launch.py
   ```
3. **Terminal 3 — CLI Keyboard Teleop:**
   ```bash
   ros2 run unit0_description teleop_panel.py
   ```
4. **Terminal 4 — CV + LiDAR Terrain + SLAM + Autonomy** *(add `auto_start:=false` to inspect first)*:
   ```bash
   ros2 launch unit0_description t4_perception_slam_auto.launch.py
   ```
5. **Terminal 5 — Serial Monitor (Live Gazebo Telemetry & Motor PWM %):**
   ```bash
   ros2 run unit0_description serial_monitor_node.py
   ```

*(Do not run the combined launch at the same time as the split workflow.)*

---

## Hardware Transition (Real Rover)

Ready to move **`unit_0`** off Gazebo onto real hardware (**Raspberry Pi 5 8GB + ESP32 or Raspberry Pi Pico + 25GA370 motors + IBT-2/BTS7960 drivers + USB camera + LiDAR**)? Three standalone sections live under `hardware/` without modifying any simulation files:

| Section | Contents |
|---|---|
| [`hardware/control/`](hardware/control/README.md) | Shared ASCII serial [`PROTOCOL.md`](hardware/control/PROTOCOL.md) (`115200` baud, `±40%` PWM cap, `500 ms` watchdog, optional `*XX` XOR checksum), **ESP32** firmware (`platformio.ini`, `config.h`, `esp32_rover_controller.ino`), and **Raspberry Pi Pico** MicroPython firmware (`config.py`, `protocol_logic.py`, `main.py`) |
| [`hardware/perception/`](hardware/perception/README.md) | Pure-NumPy **USB/UVC camera** publisher & bench test (`camera/`), exact-HSV **Computer Vision** detector (`cv/`), and **LiDAR** terrain/sector wrapper (`lidar/`) reusing `image_message_utils.py` and `nav_utils.py` |
| [`hardware/ros2_pi5_esp32/`](hardware/ros2_pi5_esp32/README.md) | Complete **Raspberry Pi 5 (8GB) + ESP32 + ROS 2 Jazzy** build & run guide, Mermaid wiring architecture, udev rules template, `unit0_serial_bridge.py` (supports `--dry-run` and Pico drop-in), and `hardware_bringup.launch.py` |

*(Reminder: existing URDF/CAD models 2 IBT-2 single-channel boards for tracks — add 2 more boards for independent front/rear flipper actuation, and keep flipper angles clearly treated as open-loop until shaft encoders/pots are mounted.)*

---

## License

Released under the [MIT License](LICENSE).
