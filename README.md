# unit_0 Tracked Flipper Rover (ROS 2 Jazzy / Gazebo Harmonic / RViz2)

Complete CAD-to-ROS 2 package for **`unit_0`**, including the RoboCup Rescue (RMRC) 2026C Arena in Gazebo Harmonic, simultaneous Gazebo + RViz2 visualization, OpenCV RGB-D object detection, 3D LiDAR terrain slope/obstacle analysis, and **40% PWM motor output limiting**.

## Hardware & 40% PWM Drive Specs
- **Motors**: 4× transverse RoboticsBD RBD-1917 **25GA370 12V 500RPM** gear motors on a single lower motor floor (`Z = 42.0 mm`), driving meshed spur gears directly (no belts).
- **40% PWM Output Cap (`pwm_duty = 0.40`)**:
  - Effective voltage: `4.8 V` (`~200 RPM` motor speed, `20.94 rad/s`)
  - Max track linear speed: **`0.289 m/s`** (`40%` of `0.722 m/s`)
  - Flipper slew/gain scaled to **`40%`** (`1.20 rad/s`, `p_gain = 6.0`)
- **RMRC 2026C Arena Suitability**:
  - Compact `200 × 288 mm` footprint (`189 mm` max height) cleanly clears the `2.4 m` arena lanes, red `27 cm` Negotiate bars, and red Pinch-Point gaps; `98.7 mm` coaxial flippers handle `10 cm` K-Rail approaches.
  - *Engineering check*: At the Fusion solid-material CAD mass (`19.59 kg`), climbing a `15°` slope requires `~0.86 N·m` per track (`49.7 N` total incline force), which exceeds `25GA370 500RPM` torque at 40% PWM unless the physical chassis mass is built light (`~4–6 kg`) or higher gear reduction (`~100 RPM` 25GA370) is used.

## Build & Run (ROS 2 Jazzy)
```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-cv-bridge python3-opencv
mkdir -p ~/unit0_ws/src && cd ~/unit0_ws/src
git clone https://github.com/ShahariarMutaddain/unit0_description.git unit0_description
cd ~/unit0_ws && colcon build --packages-select unit0_description
source install/setup.bash
```

### 1. Simultaneous Gazebo Harmonic + RViz2 + CV + LiDAR Terrain + 40% PWM
```bash
ros2 launch unit0_description gazebo_rviz_sim.launch.py
```
This opens **Gazebo Harmonic** (RMRC 2026C arena with Blue START bay, dual `15°` ramps, `10 cm` K-Rails, Red Negotiate bars, Red Pinch Points, Green/Blue targets, and Green goal bay) **and RViz2 simultaneously**, showing:
- Live synchronized `RobotModel` with spinning gears/motor shafts/wheels and moving `/track_treads`
- **Computer Vision feed (`/vision/annotated_image`)**: detects `RED_OBSTACLE`, `GREEN_TARGET`, `BLUE_TARGET`, and `WOOD_KRAIL` with depth distance `[m]`
- **3D LiDAR Terrain Analysis (`/terrain/analysis_markers` & `/terrain/status`)**: live terrain slope angle (`deg`), `10 cm` K-Rail step detection, overhead Negotiate bar clearance, and flipper recommendation

Drive the rover in a second terminal (`40% PWM` output):
```bash
source ~/unit0_ws/install/setup.bash
ros2 run unit0_description teleop_panel.py
```

### 2. Pure RViz2 Mode (No Gazebo)
```bash
ros2 launch unit0_description rviz_sim.launch.py
```
