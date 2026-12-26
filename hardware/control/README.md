# `unit_0` Track & Flipper Control Firmware (ESP32 + Raspberry Pi Pico)

This directory contains interchangeable low-level motor-control firmware for both **ESP32 (`esp32dev`)** and **Raspberry Pi Pico (RP2040)**. Both speak the exact same ASCII protocol defined in [`PROTOCOL.md`](PROTOCOL.md) so the Raspberry Pi 5 ROS 2 Jazzy bridge (`hardware/ros2_pi5_esp32/unit0_serial_bridge.py`) works with either controller without code changes.

## Repository Hardware Baseline

From `urdf/unit_0.urdf`, `urdf/unit_0_gazebo.urdf`, `scripts/generate_unit0_urdf.py`, and `unit0_description/pwm_limiter_node.py`:

| Subsystem | Value in Repository | Notes |
|---|---|---|
| Motors | 4× `25GA370` 12 V 500 RPM brushed DC gearmotors | Renamed from legacy Fusion CAD labels `Motor_775_*` |
| Track gearing | `20T:20T` spur mesh (`1:1`), `r = 0.035 m`, `sep = 0.160 m` | Max linear speed `0.289 m/s` at `40%` PWM |
| Flipper gearing | `14T:22T` spur reduction (`1.5714:1`) | Front & rear cross-shafts |
| Battery | 3S pack (`battery_3s_link`) | `11.1 V` nominal / `12.6 V` full (`12 V` class) |
| Motor drivers in CAD | 2× IBT-2 (`BTS7960`) (`ibt2_1_link`, `ibt2_2_link`) | **See note below!** |
| Default PWM cap | `MAX_PWM_DUTY = 0.40` (`±40%`) | `~4.8 V` eff., `~200 RPM` motor speed |
| Watchdog fail-safe | `500 ms` | Zeroes tracks & flippers if Pi 5 stops sending valid `CMD` |
| Flipper limits (`+UP/-DOWN`) | `[-1.047, +1.570]` rad (`-60°` DOWN to `+90°` UP) | Matches `Rev_CrossShaft_Front/Rear` URDF limits |

> **Important IBT-2 (BTS7960) Driver Count Warning:** Each IBT-2 / BTS7960 board is a **single-channel** H-bridge (one brushed DC motor). The current Fusion/URDF CAD only models **two** boards (`ibt2_1_link`, `ibt2_2_link`), which covers the Left and Right main tracks. To drive the **Front and Rear flipper cross-shafts independently**, you need **four IBT-2 modules total** (or keep 2× IBT-2 for tracks and add a separate dual H-bridge rated for the 25GA370 stall current).

> **Open-Loop Flipper Warning:** Neither `unit_0.urdf` nor the current real-hardware baseline has flipper encoders/potentiometers wired yet. Both firmwares therefore use a **time-integrated open-loop flipper angle estimate** calibrated by `FLIPPER_OPEN_LOOP_RAD_S_AT_MAX` and `FLIPPER_MIN_ACTIVE_PCT`. **Do not rely on open-loop angles for steep ramp autonomy** until you mount shaft encoders or potentiometers and bench-calibrate them.

---

## Safety Warnings (Read Before Powering)

1. **3.3 V Logic Only:** Both ESP32 and Raspberry Pi Pico GPIOs are **3.3 V ONLY** (not 5 V tolerant).
   - Never feed 5 V encoder/sensor outputs directly into ESP32 or Pico pins (use a resistor divider or level shifter).
   - Check your specific IBT-2 module's `74HC244` buffer IC: power the IBT-2 **logic `VCC`** from `3.3 V` when possible, or confirm its logic HIGH threshold reliably accepts `3.3 V` PWM signals when powered from `5 V`.
2. **Common Ground:** Tie MCU `GND`, Raspberry Pi 5 `GND`, every IBT-2 logic `GND`, buck converter `GND`, and the 3S battery negative bus to a **single common ground**.
3. **Motor Rail Protection:** Place an inline fuse and a **physical latching emergency-stop (E-Stop) switch** on the positive 3S battery feed to the IBT-2 `B+` terminals so hardware power can be cut independently of software.
4. **Wheels Off the Ground First:** Always elevate `unit_0` so all tracks and flippers spin freely in air during firmware, polarity, and watchdog bench tests.

---

## IBT-2 (BTS7960) Wiring Table (Repeat ×4 for Tracks + Flippers)

| IBT-2 Pin | Connect To | Notes |
|---|---|---|
| `B+` | Fused 3S battery `+` (via physical E-Stop) | `11.1 V` nom / `12.6 V` max |
| `B-` | Battery `−` / star ground | Use thick gauge wire (14–16 AWG) |
| `M+` / `M-` | Corresponding `25GA370` motor leads | Swap `M+`/`M-` or toggle `INVERT_*` if reversed |
| `VCC` | `3.3 V` regulated rail (preferred for 3.3 V MCUs) | Test board buffer threshold before floor runs |
| `GND` | MCU `GND` (common ground) | Required for PWM reference |
| `R_EN` + `L_EN` | Tied together to MCU `*_EN` GPIO | Kept `LOW` at boot & during watchdog/e-stop |
| `RPWM` | MCU `*_RPWM` GPIO | 20 kHz PWM (`+` forward / flipper UP) |
| `LPWM` | MCU `*_LPWM` GPIO | 20 kHz PWM (`−` reverse / flipper DOWN) |
| `R_IS` / `L_IS` | Leave unconnected (or wire through divider to ADC) | Current-sense pins (unused in starter FW) |

---

## ESP32 (`esp32dev`) Pinout (`esp32/config.h`)

Boot-strapping safe (avoids flash GPIOs `6–11`, input-only `34–39` for outputs, and strapping pins `0/2/12/15` for motors):

| Channel | `RPWM` | `LPWM` | `EN` (`R_EN`+`L_EN`) | Optional Encoder A (Input-Only) |
|---|---|---|---|---|
| Left Track (`IBT-2 #1`) | `GPIO 25` | `GPIO 26` | `GPIO 27` | `GPIO 34` (needs ext. pull-up) |
| Right Track (`IBT-2 #2`) | `GPIO 32` | `GPIO 33` | `GPIO 14` | `GPIO 35` (needs ext. pull-up) |
| Front Flipper (`IBT-2 #3`) | `GPIO 18` | `GPIO 19` | `GPIO 21` | `GPIO 36` (needs ext. pull-up) |
| Rear Flipper (`IBT-2 #4`) | `GPIO 22` | `GPIO 23` | `GPIO 13` | `GPIO 39` (needs ext. pull-up) |

- Optional physical NC E-stop switch input: disabled by default (`PIN_HW_ESTOP = -1`).
- Onboard status LED: `GPIO 2` (ON when watchdog OK & e-stop clear).

---

## Raspberry Pi Pico (RP2040) Pinout (`pico/config.py`)

Uses USB-CDC serial for `PROTOCOL.md` and leaves `GP0`/`GP1` free for optional UART0 debug:

| Channel | `RPWM` | `LPWM` | `EN` (`R_EN`+`L_EN`) | Optional Encoder A |
|---|---|---|---|---|
| Left Track (`IBT-2 #1`) | `GP2` | `GP3` | `GP4` | `GP18` |
| Right Track (`IBT-2 #2`) | `GP6` | `GP7` | `GP8` | `GP19` |
| Front Flipper (`IBT-2 #3`) | `GP10` | `GP11` | `GP12` | `GP20` |
| Rear Flipper (`IBT-2 #4`) | `GP14` | `GP15` | `GP16` | `GP21` |

- Optional physical NC E-stop switch input: disabled by default (`PIN_HW_ESTOP = None`, e.g., set `22` for `GP22` with internal pull-up).
- Onboard status LED: `"LED"` (use `25` if an older non-W MicroPython build rejects `"LED"`).

---

## Flashing Instructions

### Option A — ESP32 (`hardware/control/esp32/`)

**Using PlatformIO (recommended):**
```bash
cd hardware/control/esp32
pio run
pio run -t upload --upload-port /dev/ttyUSB0   # or /dev/unit0_esp32
pio device monitor -b 115200 -p /dev/ttyUSB0
```

**Using `arduino-cli`:**
```bash
arduino-cli core update-index
arduino-cli core install esp32:esp32
arduino-cli compile --fqbn esp32:esp32:esp32 hardware/control/esp32/esp32_rover_controller.ino
arduino-cli upload  --fqbn esp32:esp32:esp32 -p /dev/ttyUSB0 hardware/control/esp32/esp32_rover_controller.ino
```
*(The firmware handles both Arduino-ESP32 v2.x and v3.x LEDC PWM APIs automatically.)*

### Option B — Raspberry Pi Pico (`hardware/control/pico/`)

1. Flash official **MicroPython** UF2 onto the Pico (hold `BOOTSEL`, plug into USB, copy `.uf2` to `RPI-RP2` drive).
2. Upload all three files using **`mpremote`** (or save them to the Pico root in **Thonny**):
   ```bash
   cd hardware/control/pico
   mpremote connect /dev/ttyACM0 cp config.py protocol_logic.py main.py :
   mpremote connect /dev/ttyACM0 reset
   ```

---

## Wheels-Off-Ground Bench Test (Serial Monitor)

Connect at **115200 baud, LF (`\n`) line ending** with the rover lifted safely off the floor:

```text
PING
# Expect: TEL,0,0.0,0.0,0.000,0.000,0,0

CMD,1,15,15,0.0,0.0,0
# Expect both tracks spinning gently FORWARD at 15% PWM (~1.8 V eff.) for 500 ms,
# then automatically stopping to 0.0% when the 500 ms watchdog trips!

CMD,2,80,-80,0.0,0.0,0
# Safety cap check: firmware clamps ±80% down to ±40.0% (check TEL output).

CMD,3,0,0,0.22,-0.10,0
# Front flipper tips UP (+0.22 rad), rear flipper tips DOWN (-0.10 rad).

CMD,4,15,15,0.0,0.0,1
# Software E-stop latch: motors cut immediately; TEL ends with ",1".

CMD,5,15,15,0.0,0.0,0
# Expect: ERR,ESTOP_LATCHED (stays stopped until zero-track CMD clears latch).

CMD,6,0,0,0.0,0.0,0
# Clears software E-stop latch cleanly.

STOP
# Immediate zero PWM on all 4 channels.
```
