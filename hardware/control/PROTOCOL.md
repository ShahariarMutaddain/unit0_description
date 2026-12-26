# unit_0 Track & Flipper Serial Control Protocol (v1)

Single ASCII serial protocol shared across:
- **ESP32 firmware:** `hardware/control/esp32/esp32_rover_controller.ino`
- **Raspberry Pi Pico firmware:** `hardware/control/pico/main.py` (`protocol_logic.py`)
- **Raspberry Pi 5 (8GB) ROS 2 Jazzy bridge:** `hardware/ros2_pi5_esp32/unit0_serial_bridge.py`

## Transport

| Parameter | Value |
|---|---|
| Interface | USB-CDC or UART serial |
| Baud rate | `115200` |
| Framing | `8N1` |
| Line ending | `\n` (receivers accept `\r\n` and ignore blank lines) |
| Max line length | `128` bytes (longer lines are discarded with `ERR,LINE_TOO_LONG`) |

## Optional XOR Checksum Suffix

Any command or telemetry frame **may** end with `*<XX>`, where `<XX>` is a 2-digit uppercase hexadecimal XOR of all ASCII bytes strictly before the `*`.

- When `*<XX>` is **present**, the receiver **strictly verifies** it and rejects mismatches with `ERR,BAD_CHECKSUM` without modifying actuator outputs.
- When `*<XX>` is **omitted**, receivers still strictly validate every field count, type, finiteness, and range, keeping manual serial-monitor bench testing simple.
- The ROS 2 Jazzy serial bridge (`unit0_serial_bridge.py`) appends `*<XX>` by default.

Example:
```text
CMD,42,25.0,-25.0,0.220,-0.100,0*<XX>
```

## Sign Conventions & Limits (Verified Against `urdf/unit_0_gazebo.urdf` and `unit0_description/nav_utils.py`)

| Quantity | Convention | Default Limit | Repository Basis |
|---|---|---|---|
| `left_pwm`, `right_pwm` | `%` of 12 V-class 3S supply (`+` = forward, `-` = reverse) | Clamped to `±40.0%` (`MAX_PWM_DUTY = 0.40`) on both bridge and firmware | `pwm_limiter_node.py` (`25GA370 12V 500RPM`, `4.8 V` eff. ≈ `200 RPM`, `0.289 m/s` max) |
| `front_flipper_rad` | Radians, **`+` = tips UP**, **`-` = tips DOWN** | Input clamped to `[-1.047, +1.570]` rad (`-60°` DOWN to `+90°` UP) | `Rev_CrossShaft_Front = -front_up_rad` within URDF `[-1.570796, +1.047198]` |
| `rear_flipper_rad` | Radians, **`+` = tips UP**, **`-` = tips DOWN** | Input clamped to `[-1.047, +1.570]` rad (`-60°` DOWN to `+90°` UP) | `Rev_CrossShaft_Rear = +rear_up_rad` within URDF `[-1.047198, +1.570796]` |

> **Important:** Field values sent in `CMD` and reported in `TEL` always use the **`unit_0` user convention (`+UP / -DOWN`)**. Only the internal mapping to `Rev_CrossShaft_Front` negates the angle inside ROS/URDF simulation (`nav_utils.clamp_front_flipper_joint`).

### Differential-Drive Mixing Reference (Bridge Side)

From `unit0_description/serial_monitor_node.py` and `unit0_description/nav_utils.py`:
- `MAIN_TRACK_SEPARATION_M = 0.160` m
- `MAIN_WHEEL_RADIUS_M = 0.035` m
- `RAW_DRIVE_SPEED = 0.722` m/s (no-load full-PWM reference; `0.289` m/s at `40%` PWM)
- `RAW_MAX_ANGULAR = 3.00` rad/s (`1.20` rad/s at `40%` PWM)

```text
v_l = linear_x - 0.5 * angular_z * 0.160
v_r = linear_x + 0.5 * angular_z * 0.160
pwm_l = clamp(100.0 * v_l / 0.722, -cap_pct, +cap_pct)
pwm_r = clamp(100.0 * v_r / 0.722, -cap_pct, +cap_pct)
```

## Host → MCU Commands

### 1. `CMD` — Drive & Flipper Command
```text
CMD,<seq>,<left_pwm>,<right_pwm>,<front_flipper_rad>,<rear_flipper_rad>,<estop>[*<XX>]
```

| Field | Type | Valid Range | Notes |
|---|---|---|---|
| `seq` | integer | `0..4294967295` | Monotonic command counter (echoed in `TEL`) |
| `left_pwm` | float | `-100.0..+100.0` | Firmware clamps to `±MAX_PWM_DUTY * 100` (default `±40.0%`) |
| `right_pwm` | float | `-100.0..+100.0` | Firmware clamps to `±MAX_PWM_DUTY * 100` (default `±40.0%`) |
| `front_flipper_rad` | float | finite radians | Firmware clamps to `[-1.047, +1.570]` (`+` = UP) |
| `rear_flipper_rad` | float | finite radians | Firmware clamps to `[-1.047, +1.570]` (`+` = UP) |
| `estop` | integer | `0` or `1` | `1` latches software e-stop and zeroes all motors immediately |

**Behavior:**
- If `estop == 1`, firmware latches `estop = 1`, zeroes all track and flipper PWMs, and emits `TEL,...`.
- If `estop` is already latched (`1`):
  - Any `CMD` with `estop == 1` or nonzero track PWM keeps motors at `0` and replies `ERR,ESTOP_LATCHED` followed by `TEL,...`.
  - To clear a **software** e-stop latch (when no hardware e-stop pin is asserted), send `CMD,<seq>,0,0,<front>,<rear>,0` (zero track PWM and `estop == 0`).
- Valid `CMD` with `estop == 0` feeds the **500 ms watchdog** timer (`watchdog_ok = 1`).
- Note: flipper motion in the starter firmware is **open-loop** time-integrated position estimation (`deg/s` or `rad/s` constant calibrated on a bench). Install encoders or potentiometers before relying on closed-loop flipper angles on the floor.

### 2. `STOP` — Immediate Zero Output
```text
STOP[*<XX>]
```
- Immediately zeroes left track, right track, front flipper, and rear flipper PWMs.
- Sets flipper target angles to the current estimated positions so they hold stationary when control resumes.
- Does **not** clear a latched e-stop.
- Does **not** feed the motion watchdog.
- Replies immediately with `TEL,...`.

### 3. `PING` — Liveness Check
```text
PING[*<XX>]
```
- Replies immediately with the current `TEL,...` frame.
- Does **not** feed the track-motion watchdog (so a stuck bridge sending only `PING` cannot keep motors spinning).

## MCU → Host Responses

### 1. `TEL` — Telemetry Frame (~20 Hz + immediate on `PING`/`STOP`/fault)
```text
TEL,<seq>,<left_pwm>,<right_pwm>,<front_rad>,<rear_rad>,<watchdog_ok>,<estop>
```

| Field | Type | Description |
|---|---|---|
| `seq` | integer | Last accepted `CMD` sequence number (`0` at boot) |
| `left_pwm` | float (1 dp) | **Applied** left track PWM `%` after cap, watchdog, and e-stop |
| `right_pwm` | float (1 dp) | **Applied** right track PWM `%` after cap, watchdog, and e-stop |
| `front_rad` | float (3 dp) | Estimated/measured front flipper angle (rad, `+UP / -DOWN`) |
| `rear_rad` | float (3 dp) | Estimated/measured rear flipper angle (rad, `+UP / -DOWN`) |
| `watchdog_ok` | `0` or `1` | `1` if valid `CMD` received within last `500 ms`, else `0` |
| `estop` | `0` or `1` | `1` if software or hardware e-stop is latched, else `0` |

### 2. `ERR` — Validation / Fault Response
```text
ERR,<reason>
```
Standard reasons:
- `BAD_CHECKSUM` — `*<XX>` present and XOR mismatch
- `BAD_FORMAT` — unknown command, wrong field count, non-numeric or non-finite value
- `OUT_OF_RANGE` — PWM outside `[-100, +100]`, negative/oversized `seq`, or `estop` not in `{0, 1}`
- `LINE_TOO_LONG` — received line exceeded `128` bytes
- `ESTOP_LATCHED` — nonzero drive command attempted while e-stop is latched

## 500 ms Watchdog Fail-Safe

1. At boot, `watchdog_ok = 0` and all PWM outputs are held at `0` with driver enable pins LOW until the first valid `CMD` with `estop == 0` arrives.
2. Whenever `now_ms - last_valid_cmd_ms > 500`:
   - Left track PWM, right track PWM, front flipper PWM, and rear flipper PWM are forced to `0` immediately.
   - Driver enable pins are driven LOW (coasting safe state; note IBT-2/BTS7960 has no active brake when EN is LOW).
   - `watchdog_ok` transitions to `0` and an immediate `TEL,...` frame is emitted.
3. Receipt of a valid `CMD,<seq>,<l>,<r>,<f>,<r>,0` (when e-stop is not latched) restores `watchdog_ok = 1`.
