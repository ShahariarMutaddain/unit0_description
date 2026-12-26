# `unit_0` Real-Hardware Camera, Computer Vision & LiDAR Code

Independent perception modules usable on a **Raspberry Pi 5 (8GB)** running **Ubuntu 24.04 + ROS 2 Jazzy**. All image nodes use `unit_0`'s existing pure-NumPy serializer (`unit0_description/image_message_utils.py`) with **zero `cv_bridge` dependency**, and the LiDAR processor reuses `unit_0`'s existing gravity-leveled filtering math from `unit0_description/nav_utils.py`.

## Module Overview

| Directory | File | Purpose |
|---|---|---|
| `camera/` | `camera_bench_test.py` | Standalone OpenCV test (no ROS 2) for device index, resolution, FPS, exposure |
| `camera/` | `camera_node.py` | ROS 2 Jazzy USB/UVC V4L2 publisher (`rgb8` `Image` + pinhole `CameraInfo`, auto-reconnect) |
| `cv/` | `hardware_cv_detector.py` | Exact `unit_0` HSV arena detector (`RED_OBSTACLE`, `GREEN_TARGET`, `BLUE_TARGET`, `WOOD_KRAIL`); `--source camera` or `--source ros2` |
| `lidar/` | `lidar_processor.py` | ROS 2 Jazzy wrapper publishing `/terrain/status` & `/lidar/sector_clearances` from `/scan` (2D) or `/lidar/points` (3D) |
| `lidar/` | `lidar_params.yaml` | Documented `/dev/unit0_lidar` & URDF height configuration for 2D USB LiDARs (RPLIDAR / LD19) |
| `lidar/` | `lidar_launch_example.launch.py` | Example static TF (`base_link -> lidar_link -> lidar_scan_frame`) + `lidar_processor.py` launch |

---

## Exact Sensor Mount Geometry (`urdf/unit_0.urdf`)

| Parent → Child | Translation `xyz` (m) | Rotation `rpy` (rad) | Notes |
|---|---|---|---|
| `base_footprint` → `base_link` | `(0.000, 0.000, -0.0075)` | `(0, 0, 0)` | Exact URDF base offset |
| `base_link` → `depth_camera_link` | `(0.114, 0.000, 0.0955)` | `(0, 0, 0)` | Front camera bracket |
| `depth_camera_link` → `depth_camera_optical_frame` | `(0.0135, 0.031, 0.000)` | `(-1.570796, 0, -1.570796)` | Standard ROS optical frame |
| `base_link` → `lidar_link` | `(0.058, 0.000, 0.146)` | `(0, 0, 0)` | Top LiDAR mounting plate |
| `lidar_link` → `lidar_scan_frame` | `(0.000, 0.000, 0.0325)` | `(0, 0, 0)` | `LIDAR_HEIGHT_ABOVE_GROUND_M = 0.1715` |

---

## Independent Bench Tests on Raspberry Pi 5

### 1. Camera Bench Test (No ROS 2 Required)
List connected video devices:
```bash
ls -l /dev/video*
v4l2-ctl --list-devices
```
Capture 60 frames headless over SSH and save a test image:
```bash
python3 hardware/perception/camera/camera_bench_test.py \
  --device /dev/video0 --width 640 --height 480 --fps 15 \
  --fourcc MJPG --frames 60 --no-gui --save /tmp/cam_test.jpg
```
Run the ROS 2 Jazzy camera publisher:
```bash
source /opt/ros/jazzy/setup.bash
python3 hardware/perception/camera/camera_node.py \
  --device /dev/video0 --topic /camera/image_raw \
  --frame-id depth_camera_optical_frame --width 640 --height 480 --fps 15
```

### 2. Computer Vision Detector Test
Standalone mode (no ROS 2 needed — prints JSON detections every 15 frames):
```bash
python3 hardware/perception/cv/hardware_cv_detector.py \
  --source camera --device /dev/video0 --frames 60 --no-gui --save /tmp/cv_test.jpg
```
ROS 2 mode (subscribes to `/camera/image_raw` or `/depth_camera/image`, publishes `/vision/annotated_image` in `rgb8` and `/vision/detections`):
```bash
source /opt/ros/jazzy/setup.bash
python3 hardware/perception/cv/hardware_cv_detector.py \
  --source ros2 --image-topic /camera/image_raw
```

> **HSV Thresholds:** Inherited directly from `unit0_description/vision_detector_node.py`:
> - `RED_OBSTACLE`: H `0..10` and `165..180`, S `110..255`, V `70..255` (`min_area = 700`)
> - `GREEN_TARGET`: H `42..88`, S `70..255`, V `60..255` (`min_area = 700`)
> - `BLUE_TARGET`: H `95..130`, S `90..255`, V `60..255` (`min_area = 900`)
> - `WOOD_KRAIL`: H `10..26`, S `55..190`, V `90..235` (`min_area = 1800`)
>
> Real-world arena lighting differs from Gazebo — lock exposure & white balance before tuning HSV!

### 3. LiDAR Setup & Test
Install the ROS 2 Jazzy driver for your actual physical LiDAR first:
- **Slamtec RPLIDAR (A1/A2/A3/C1/S1/S2):** build `sllidar_ros2` from source in your workspace (`~/unit0_ws/src`), verify baud rate in its README, and publish `/scan` with `frame_id: lidar_scan_frame`.
- **LDROBOT LD19 / STL-27L:** build `ldlidar_stl_ros2` from source in your workspace, verify baud rate (`230400`), and publish `/scan` with `frame_id: lidar_scan_frame`.

Once your driver publishes `/scan`, launch the static TFs + processor:
```bash
source /opt/ros/jazzy/setup.bash
ros2 launch hardware/perception/lidar/lidar_launch_example.launch.py
```
Verify output:
```bash
ros2 topic echo /lidar/sector_clearances
ros2 topic echo /terrain/status
```

---

## Tuning Tips for Pi 5 Hardware

1. **Exposure & White Balance (HSV stability):** Use `v4l2-ctl` to lock auto-exposure and white balance under arena lighting:
   ```bash
   v4l2-ctl -d /dev/video0 --list-ctrls
   v4l2-ctl -d /dev/video0 -c auto_exposure=1 -c exposure_time_absolute=150
   v4l2-ctl -d /dev/video0 -c white_balance_automatic=0 -c white_balance_temperature=4500
   ```
2. **USB Bandwidth:** Keep `--fourcc MJPG` for UVC cameras on Pi 5 so high-res uncompressed `YUYV` streams do not saturate the USB controller shared with the LiDAR and ESP32/Pico serial adapters.
3. **2D vs 3D LiDAR:** A 2D scanner (RPLIDAR/LD19) gives reliable planar sector clearances (`front_min`, `back_min`, `left_min`, `right_min`), while terrain slope / K-Rail step / overhead-bar detection requires a 3D point cloud on `/lidar/points` (matching `lidar_terrain_node.py`).
4. **Mounting TF:** If your real camera or LiDAR sits at a different offset than the URDF CAD, update the static TF arguments in `lidar_launch_example.launch.py` and `--lidar-height-m` in `lidar_processor.py`.
