# `unit_0` on Real Hardware: Raspberry Pi 5 (8GB) + ESP32 + ROS 2 Jazzy

Complete step-by-step guide to build, wire, flash, smoke-test, and run **`unit_0`** using a **Raspberry Pi 5 (8GB)** running **Ubuntu 24.04 + ROS 2 Jazzy** together with an **ESP32 (`esp32dev`)** microcontroller (or drop-in **Raspberry Pi Pico**).

> **Zero Gazebo changes required:** Existing simulation code, URDF/SDF files, `launch/` files, and unit tests remain untouched. All real-hardware code lives under `hardware/`.

---

## System Architecture

```mermaid
flowchart LR
    subgraph PWR["Power Distribution (3S LiPo/Li-ion, 11.1V nom / 12.6V max)"]
        BAT["3S Battery Pack\n(battery_3s_link)"] --> FUSE["Inline Fuse +\nPhysical E-Stop Switch"]
        FUSE --> BUCK5["5V / 5A Buck\n(Raspberry Pi 5)"]
        FUSE --> MOTRAIL["Fused Motor Rail\n(11.1V - 12.6V)"]
    end

    subgraph PI5["Raspberry Pi 5 (8GB) — Ubuntu 24.04 + ROS 2 Jazzy"]
        PANEL["control_panel_node.py\n(/cmd_vel_raw, auto_start=false)"] --> LIM["pwm_limiter_node.py\n(40% PWM Cap)"]
        LIM --> BR["unit0_serial_bridge.py\n(PROTOCOL.md, 20 Hz, *XX)"]
        CAMNODE["camera_node.py\n(rgb8, no cv_bridge)"] --> CV["hardware_cv_detector.py\n(/vision/detections)"]
        LIDARNODE["Vendor LiDAR Driver\n(RPLIDAR / LD19 -> /scan)"] --> LPROC["lidar_processor.py\n(/terrain/status, clearances)"]
    end

    CAM["USB / UVC Camera\n(/dev/video0)"] --> CAMNODE
    LIDAR["2D/3D USB LiDAR\n(/dev/unit0_lidar)"] --> LIDARNODE

    BUCK5 --> PI5
    BR <-->|"USB Serial\n115200 8N1\n(/dev/unit0_esp32)"| ESP["ESP32 (esp32dev)\n500 ms Watchdog\n(or Pico RP2040)"]

    MOTRAIL --> IBT1["IBT-2 #1\nLeft Track"]
    MOTRAIL --> IBT2["IBT-2 #2\nRight Track"]
    MOTRAIL --> IBT3["IBT-2 #3*\nFront Flipper"]
    MOTRAIL --> IBT4["IBT-2 #4*\nRear Flipper"]

    ESP -->|"3.3V PWM/EN"| IBT1
    ESP -->|"3.3V PWM/EN"| IBT2
    ESP -->|"3.3V PWM/EN"| IBT3
    ESP -->|"3.3V PWM/EN"| IBT4

    IBT1 --> M1["25GA370 12V\nLeft Track"]
    IBT2 --> M2["25GA370 12V\nRight Track"]
    IBT3 --> M3["25GA370 12V\nFront Flipper"]
    IBT4 --> M4["25GA370 12V\nRear Flipper"]
```

*\*Note: `urdf/unit_0.urdf` models 2 IBT-2 boards (`ibt2_1_link`, `ibt2_2_link`) for Left/Right tracks. Driving Front and Rear flippers independently requires 2 additional IBT-2 (BTS7960) modules (4 total) or a separate dual H-bridge.*

---

## Power & Safety Checklist

- [ ] **Battery voltage matches repo:** 3S pack (`11.1 V` nominal / `12.6 V` full, `battery_3s_link`) feeding `25GA370 12 V 500 RPM` motors (capped at `±40%` PWM ≈ `4.8 V` eff. / `~200 RPM` / `0.289 m/s`).
- [ ] **Raspberry Pi 5 power:** Requires a **stable `5 V / 5 A` supply** (high-current buck converter or USB-C PD regulator rated ≥5 A continuous). Undersized bucks cause brownout resets under Wi-Fi + camera + LiDAR load.
- [ ] **Isolated motor rail:** Put an **inline fuse** AND a **physical latching E-Stop switch** on the 3S positive feed to the IBT-2 `B+` terminals.
- [ ] **Common ground:** Tie battery `−`, buck `GND`, Pi 5 `GND`, ESP32/Pico `GND`, and all IBT-2 logic `GND` pins together to one star ground.
- [ ] **3.3 V logic warning:** ESP32 and Pico GPIOs are **3.3 V ONLY** (not 5 V tolerant). Verify your IBT-2 `74HC244` buffer accepts 3.3 V logic cleanly (power logic `VCC` from `3.3 V` when supported).
- [ ] **Open-loop flipper caution:** No flipper encoders/potentiometers are modeled in the URDF yet — calibrate `FLIPPER_OPEN_LOOP_RAD_S_AT_MAX` on a bench, and do **not** run floor autonomy until closed-loop feedback is installed.
- [ ] **Tracks off the ground** for every first boot, firmware update, polarity check, and watchdog test.

---

## Step 1 — Install Ubuntu 24.04 & ROS 2 Jazzy on Pi 5 (8GB)

1. Flash **Ubuntu Server/Desktop 24.04 LTS (arm64)** for Raspberry Pi 5 using Raspberry Pi Imager.
2. Install **ROS 2 Jazzy** (`ros-jazzy-ros-base` or `ros-jazzy-desktop` if running GUI locally) following the official ROS 2 Jazzy Ubuntu 24.04 apt instructions, then install runtime dependencies:
   ```bash
   sudo apt update
   sudo apt install -y \
     python3-colcon-common-extensions python3-rosdep \
     python3-numpy python3-opencv python3-serial \
     v4l-utils git
   sudo rosdep init || true
   rosdep update
   ```
3. Add your user to `dialout` (serial ports) and `video` (cameras), then **log out and back in**:
   ```bash
   sudo usermod -aG dialout,video "$USER"
   ```

---

## Step 2 — Set Up Persistent udev Symlinks

Plug in your ESP32 and LiDAR one at a time and inspect their USB IDs & serial numbers:
```bash
udevadm info -a -n /dev/ttyUSB0 | grep -E 'idVendor|idProduct|serial' | head -n 10
```
Copy and edit `99-unit0.rules.example` with **your** real values:
```bash
sudo cp hardware/ros2_pi5_esp32/99-unit0.rules.example /etc/udev/rules.d/99-unit0.rules
sudo nano /etc/udev/rules.d/99-unit0.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
ls -l /dev/unit0_*
```

---

## Step 3 — Build the ROS 2 Workspace on Pi 5

```bash
mkdir -p ~/unit0_ws/src
cd ~/unit0_ws/src
git clone https://github.com/ShahariarMutaddain/unit0_description.git
cd ~/unit0_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --base-paths src --packages-select unit0_description
source install/setup.bash
```

*(Note: `--base-paths src` scopes `colcon` strictly to `src/`.)*

---

## Step 4 — Flash ESP32 & Wheels-Off-Ground Serial Smoke Test

Follow [`hardware/control/README.md`](../control/README.md) to flash `hardware/control/esp32/` via PlatformIO or `arduino-cli`.

With `unit_0` **lifted safely off the ground**, run a quick serial test with Python:
```bash
python3 - <<'PY'
import serial, time
with serial.Serial("/dev/unit0_esp32", 115200, timeout=0.2) as s:
    time.sleep(2.0)  # Wait for ESP32 auto-reset on open
    for cmd in ["PING", "CMD,1,15,15,0.0,0.0,0", "STOP"]:
        s.write((cmd + "\n").encode("ascii"))
        time.sleep(0.15)
        print(cmd, "->", s.read(512).decode("ascii", "ignore").strip())
PY
```
Confirm:
- Tracks spin gently **forward** on `CMD,1,15,15,0.0,0.0,0` (swap `M+`/`M-` or flip `INVERT_*` in `config.h` if reversed).
- Tracks **automatically stop** within `500 ms` after the last `CMD` (watchdog fail-safe).
- `STOP` zeroes outputs immediately.

### Using a Raspberry Pi Pico Instead of ESP32

`hardware/control/pico/` implements the **exact same `PROTOCOL.md`**. Flash `config.py`, `protocol_logic.py`, and `main.py` via `mpremote` or Thonny (see [`hardware/control/README.md`](../control/README.md)), and pass `serial_port:=/dev/unit0_pico` (or `/dev/ttyACM0`) to the launch command below — zero changes to the bridge or ROS 2 nodes are needed!

---

## Step 5 — Launch Integrated Pi 5 + ESP32 Bringup

First test the bridge safely with `--dry-run` (no motors spin):
```bash
source /opt/ros/jazzy/setup.bash
source ~/unit0_ws/install/setup.bash
python3 ~/unit0_ws/src/unit0_description/hardware/ros2_pi5_esp32/unit0_serial_bridge.py --dry-run
```

Then run the full hardware bringup (starts in **MANUAL** mode — `auto_start=false`):
```bash
source /opt/ros/jazzy/setup.bash
source ~/unit0_ws/install/setup.bash
ros2 launch ~/unit0_ws/src/unit0_description/hardware/ros2_pi5_esp32/hardware_bringup.launch.py \
  serial_port:=/dev/unit0_esp32 \
  baud:=115200 \
  pwm_duty:=0.40 \
  camera_device:=/dev/video0 \
  enable_gui:=true \
  enable_lidar_processor:=true
```
*(Pass `enable_gui:=false` when running headless over SSH.)*

In a second terminal, verify live telemetry:
```bash
ros2 topic echo /unit0/hw_telemetry
ros2 topic echo /motor/pwm_status
ros2 topic echo /vision/detections
ros2 topic echo /lidar/sector_clearances
```

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `Permission denied: '/dev/ttyUSB0'` | User not in `dialout` group | Run `sudo usermod -aG dialout $USER` and re-login |
| Pi 5 randomly reboots / throttles | Buck converter sags under load | Upgrade to a true `5 V / 5 A` supply with thick short leads; verify with `vcgencmd get_throttled` |
| Track spins backward on positive `CMD` | Motor leads reversed | Swap `M+`/`M-` on IBT-2 or set `INVERT_LEFT_TRACK`/`INVERT_RIGHT_TRACK = true` |
| Motors stop after 0.5 s | Expected `500 ms` watchdog fail-safe | Verify `unit0_serial_bridge.py` is publishing at `20 Hz` (`--rate-hz 20`) |
| `Could not open camera /dev/video0` | Wrong device index or busy | Run `v4l2-ctl --list-devices`; stop any other camera process; switch to `MJPG` |
| LiDAR TF mismatch in RViz2 | Driver `frame_id` != `lidar_scan_frame` | Set driver `frame_id` to `lidar_scan_frame` and launch `lidar_launch_example.launch.py` |
| Flipper doesn't move or stops early | Only 2 IBT-2 boards wired / open-loop gain low | Confirm 4 H-bridge channels exist; calibrate `FLIPPER_MIN_ACTIVE_PCT` on bench |
