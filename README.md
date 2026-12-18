# unit_0 Tracked Flipper Rover (ROS 2 Jazzy / RViz2)

RViz2-ready URDF and interactive kinematics package for **`unit_0`**, exported from Autodesk Fusion 360.

## Hardware Architecture
- **Single-floor beltless drivetrain (`Z = 42.0 mm`)**: Four transverse RoboticsBD RBD-1917 **25GA370 12V 500RPM** gear motors on a single lower motor floor (`Z = 29.5 mm`) driving meshed spur gears (zero belts):
  - `Motor_25GA_Track_R` (`X = +39.0 mm`) -> `20T:20T` (`1:1`) -> `Drive_Sleeve_FR` (Right main track + FR/RR flipper sprockets)
  - `Motor_25GA_Track_L` (`X = -39.0 mm`) -> `20T:20T` (`1:1`) -> `Drive_Sleeve_RL` (Left main track + FL/RL flipper sprockets)
  - `Motor_25GA_Flipper_Front` (`X = +87.5 mm`) -> `14T:22T` (`1.57:1`) -> `Flipper_CrossShaft_Front`
  - `Motor_25GA_Flipper_Rear` (`X = -87.5 mm`) -> `14T:22T` (`1.57:1`) -> `Flipper_CrossShaft_Rear`
- **Concentric dual-shaft flipper system**: Inner `Ø8.0 mm` steel cross-shafts articulate the four flipper arms independently while outer hollow `OD 14.0 mm` coaxial sleeves drive the flipper sprockets continuously with the main tracks.
- **200 mm matched tracks**: `90` main treads (`45` per side) across a `130 mm` wheelbase (`199.45 mm` total main track length) + `144` flipper treads (`36` per corner).
- **20×20 mm T-slot aluminum structure**: Wide electronics bay (`200 × 216 mm`) mounted above the main tracks (`Z = 78.5..143.0 mm`), front lowered `Depth_Camera` (`Z = 83.0..108.0 mm`), forward `LiDAR_System`, and rear-top 6-DOF arm mount (`arm_mount_frame` at `[-0.046, 0.0, 0.151]` m).

## Moving Parts Visible in RViz2
- **4 Motor Rotors & Toothed Pinion Gears** (`Motor_25GA_*_Rotor_Joint`) spinning in exact opposite ratio (`-1.0x` tracks, `-1.5714x` flippers).
- **4 Main Wheels + Coaxial Drive Sleeves + 20T Driven Gears** (`1.0x` with visible sprocket lugs).
- **8 Flipper Sprockets** (`1.5x` mimic ratio with visible sprocket lugs).
- **Front & Rear Flipper Cross-Shafts + 22T Driven Gears + 4 Flipper Arms** (`Rev_CrossShaft_Front`, `Rev_CrossShaft_Rear`).
- **Animated Track Cleats (`/track_treads`)** marching along all 6 stadium belts in exact sync with forward, backward, pivot-left, and pivot-right motion.

## Build & Run in RViz2 (ROS 2 Jazzy)
```bash
mkdir -p ~/unit0_ws/src
cd ~/unit0_ws/src
git clone https://github.com/ShahariarMutaddain/unit0_description.git unit0_description
cd ~/unit0_ws
colcon build --packages-select unit0_description
source install/setup.bash
```

### 1. Interactive RViz2 Motion Demo & Control (Forward/Backward/Pivot/Flippers/Gears/Tracks)
```bash
ros2 launch unit0_description rviz_sim.launch.py
```
In a second terminal, take manual keyboard control (`W/S` forward/back, `A/D` pivot left/right, `I/K` front flippers up/down, `U/J` rear flippers up/down, `M` toggle auto-demo):
```bash
source ~/unit0_ws/install/setup.bash
ros2 run unit0_description teleop_panel.py
```

### 2. Joint Slider GUI Mode
```bash
ros2 launch unit0_description display_sliders.launch.py
```
