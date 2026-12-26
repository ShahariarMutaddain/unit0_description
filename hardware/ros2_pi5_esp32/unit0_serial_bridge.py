#!/usr/bin/env python3
"""ROS 2 Jazzy serial bridge between Raspberry Pi 5 and ESP32/Pico motor controller.

Speaks the shared ASCII protocol defined in `hardware/control/PROTOCOL.md`
(115200 baud, newline-terminated, XOR-checksummed commands):
  CMD,<seq>,<left_pwm>,<right_pwm>,<front_flipper_rad>,<rear_flipper_rad>,<estop>*<XX>
  STOP*<XX>
  PING*<XX>
  TEL,<seq>,<left_pwm>,<right_pwm>,<front_rad>,<rear_rad>,<watchdog_ok>,<estop>

Subscribes:
  /cmd_vel               (geometry_msgs/Twist)
  /flipper_front/cmd_pos (std_msgs/Float64)  URDF joint angle (-front_up)
  /flipper_rear/cmd_pos  (std_msgs/Float64)  URDF joint angle (+rear_up)
  /unit0/estop           (std_msgs/Bool)

Publishes:
  /unit0/hw_telemetry    (std_msgs/String)   JSON parsed from TEL,... frames
  /motor/pwm_status      (std_msgs/String)   human-readable PWM/voltage/RPM status

Supports `--dry-run` (no physical serial port needed) and exposes the pure-Python
`SerialBridgeCore` class for direct unit testing.
"""

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PICO_DIR = _REPO_ROOT / "hardware" / "control" / "pico"
if str(_PICO_DIR) not in sys.path:
    sys.path.insert(0, str(_PICO_DIR))

from protocol_logic import (  # noqa: E402
    DEFAULT_MAX_PWM_DUTY,
    MAIN_TRACK_SEPARATION_M,
    RAW_DRIVE_SPEED_M_S,
    RoverControlState,
    append_checksum,
    clamp_flipper_up_rad,
    diff_drive_to_pwm,
)


def parse_telemetry_line(line):
    """Parse `TEL,<seq>,<l>,<r>,<front_rad>,<rear_rad>,<wd_ok>,<estop>` into a dict."""
    text = line.strip()
    if not text.startswith("TEL,"):
        return None
    parts = text.split(",")
    if len(parts) != 8:
        return None
    try:
        return {
            "seq": int(parts[1]),
            "left_pwm_pct": float(parts[2]),
            "right_pwm_pct": float(parts[3]),
            "front_flipper_rad": float(parts[4]),
            "rear_flipper_rad": float(parts[5]),
            "watchdog_ok": bool(int(parts[6])),
            "estop": bool(int(parts[7])),
        }
    except ValueError:
        return None


class SerialBridgeCore:
    """Pure-Python command encoder, sign mapper, and telemetry parser."""

    def __init__(
        self,
        pwm_duty=DEFAULT_MAX_PWM_DUTY,
        track_sep=MAIN_TRACK_SEPARATION_M,
        max_no_load_v=RAW_DRIVE_SPEED_M_S,
        use_checksum=True,
        cmd_timeout_s=0.50,
    ):
        self.pwm_duty = max(0.10, min(1.00, float(pwm_duty)))
        self.track_sep = float(track_sep)
        self.max_no_load_v = float(max_no_load_v)
        self.use_checksum = bool(use_checksum)
        self.cmd_timeout_s = float(cmd_timeout_s)

        self.seq = 0
        self.linear_x = 0.0
        self.angular_z = 0.0
        self.front_up_rad = 0.0
        self.rear_up_rad = 0.0
        self.estop = False
        self.last_twist_t = None

    def set_cmd_vel(self, linear_x, angular_z, now_s=None):
        self.linear_x = float(linear_x)
        self.angular_z = float(angular_z)
        self.last_twist_t = time.monotonic() if now_s is None else float(now_s)

    def set_front_joint_pos(self, joint_rad):
        """Convert URDF Rev_CrossShaft_Front (-front_up) -> user convention (+UP)."""
        self.front_up_rad = clamp_flipper_up_rad(-float(joint_rad))

    def set_rear_joint_pos(self, joint_rad):
        """Convert URDF Rev_CrossShaft_Rear (+rear_up) -> user convention (+UP)."""
        self.rear_up_rad = clamp_flipper_up_rad(float(joint_rad))

    def set_estop(self, active):
        self.estop = bool(active)
        if self.estop:
            self.linear_x = 0.0
            self.angular_z = 0.0

    def _wrap(self, payload):
        return append_checksum(payload) if self.use_checksum else payload

    def build_cmd_line(self, now_s=None):
        """Return next framed CMD line (without trailing newline)."""
        t = time.monotonic() if now_s is None else float(now_s)
        vx, wz = self.linear_x, self.angular_z
        if self.estop or self.last_twist_t is None or (t - self.last_twist_t) > self.cmd_timeout_s:
            vx, wz = 0.0, 0.0

        pwm_l, pwm_r = diff_drive_to_pwm(
            vx, wz, pwm_duty=self.pwm_duty, track_sep=self.track_sep, max_no_load_v=self.max_no_load_v
        )
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        payload = "CMD,%d,%.1f,%.1f,%.3f,%.3f,%d" % (
            self.seq,
            pwm_l,
            pwm_r,
            self.front_up_rad,
            self.rear_up_rad,
            1 if self.estop else 0,
        )
        return self._wrap(payload)

    def build_stop_line(self):
        return self._wrap("STOP")

    def build_ping_line(self):
        return self._wrap("PING")

    def format_pwm_status(self, tel=None):
        cap_pct = self.pwm_duty * 100.0
        v_eff = 12.0 * self.pwm_duty
        rpm = 500.0 * self.pwm_duty
        max_v = self.max_no_load_v * self.pwm_duty
        if tel is None:
            return f"PWM={cap_pct:.0f}% | V_eff={v_eff:.1f}V | Motor={rpm:.0f}RPM | MaxTrack={max_v:.3f}m/s"
        return (
            f"PWM={cap_pct:.0f}% | L:{tel['left_pwm_pct']:+.1f}% R:{tel['right_pwm_pct']:+.1f}% | "
            f"WD:{int(tel['watchdog_ok'])} ESTOP:{int(tel['estop'])} | V_eff={v_eff:.1f}V"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="unit_0 ROS 2 Jazzy serial bridge (ESP32 / Pico)")
    parser.add_argument("--port", default="/dev/unit0_esp32", help="Serial device (default: /dev/unit0_esp32)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate (default: 115200)")
    parser.add_argument("--pwm-duty", type=float, default=DEFAULT_MAX_PWM_DUTY, help="PWM duty cap 0.10..1.00")
    parser.add_argument("--rate-hz", type=float, default=20.0, help="CMD transmit rate Hz (default: 20 Hz)")
    parser.add_argument("--dry-run", action="store_true", help="Loop back commands into simulated controller state")
    parser.add_argument("--no-checksum", action="store_true", help="Omit optional *XX XOR checksum")
    parser.add_argument("--no-pwm-status", action="store_true", help="Do not publish /motor/pwm_status")
    args, ros_args = parser.parse_known_args(argv)

    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool, Float64, String

    serial_mod = None
    if not args.dry_run:
        try:
            import serial as serial_mod  # type: ignore
        except ImportError as exc:
            raise SystemExit(
                f"ERROR: pyserial is required for hardware mode ({exc}). "
                "Install with `sudo apt install python3-serial` or pass `--dry-run`."
            )

    class Unit0SerialBridgeNode(Node):
        def __init__(self):
            super().__init__("unit0_serial_bridge")
            self.port_name = str(args.port)
            self.baud = int(args.baud)
            self.dry_run = bool(args.dry_run)
            self.publish_pwm_status = not bool(args.no_pwm_status)

            self.core = SerialBridgeCore(
                pwm_duty=args.pwm_duty,
                use_checksum=not args.no_checksum,
            )
            self.sim_state = RoverControlState(max_pwm_duty=args.pwm_duty) if self.dry_run else None
            self.ser = None
            self.rx_buf = bytearray()
            self.next_reconnect_t = 0.0
            self.last_tel = None

            self.tel_pub = self.create_publisher(String, "/unit0/hw_telemetry", 10)
            self.pwm_pub = self.create_publisher(String, "/motor/pwm_status", 10)

            self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)
            self.create_subscription(Float64, "/flipper_front/cmd_pos", self.on_front_pos, 10)
            self.create_subscription(Float64, "/flipper_rear/cmd_pos", self.on_rear_pos, 10)
            self.create_subscription(Bool, "/unit0/estop", self.on_estop, 10)

            if not self.dry_run:
                self._connect_serial()

            period_s = 1.0 / max(5.0, float(args.rate_hz))
            self.create_timer(period_s, self.on_tick)
            mode = "DRY-RUN" if self.dry_run else f"{self.port_name}@{self.baud}"
            self.get_logger().info(
                f"unit0_serial_bridge active ({mode}, pwm_duty={self.core.pwm_duty*100:.0f}%, "
                f"rate={1.0/period_s:.1f}Hz)"
            )

        def _connect_serial(self):
            if self.ser is not None:
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
            try:
                self.ser = serial_mod.Serial(
                    port=self.port_name,
                    baudrate=self.baud,
                    timeout=0.0,
                    write_timeout=0.05,
                )
                self.rx_buf.clear()
                self.get_logger().info(f"Connected to {self.port_name} at {self.baud} baud")
            except Exception as exc:
                self.next_reconnect_t = time.monotonic() + 2.0
                self.get_logger().warn(f"Serial open failed on {self.port_name} ({exc}); retrying in 2.0s")

        def _send_line(self, line):
            if self.dry_run:
                now_ms = int(time.monotonic() * 1000.0)
                replies = self.sim_state.process_line(line, now_ms)
                self.sim_state.update(now_ms)
                for rep in replies:
                    self._handle_rx_line(rep)
                self._handle_rx_line(self.sim_state.format_telemetry())
                return
            if self.ser is None:
                return
            try:
                self.ser.write((line + "\n").encode("ascii"))
            except Exception as exc:
                self.get_logger().warn(f"Serial write failed ({exc}); reconnecting...")
                self._connect_serial()

        def _poll_rx(self):
            if self.dry_run or self.ser is None:
                return
            try:
                waiting = self.ser.in_waiting
                if waiting > 0:
                    self.rx_buf.extend(self.ser.read(waiting))
            except Exception as exc:
                self.get_logger().warn(f"Serial read failed ({exc}); reconnecting...")
                self._connect_serial()
                return
            while b"\n" in self.rx_buf:
                raw, _, rest = self.rx_buf.partition(b"\n")
                self.rx_buf = bytearray(rest)
                text = raw.decode("ascii", errors="ignore").strip("\r ")
                if text:
                    self._handle_rx_line(text)

        def _handle_rx_line(self, line):
            if line.startswith("ERR,"):
                self.get_logger().warn(f"MCU error: {line}")
                return
            tel = parse_telemetry_line(line)
            if tel is None:
                return
            self.last_tel = tel
            tel_out = dict(tel)
            tel_out["dry_run"] = self.dry_run
            self.tel_pub.publish(String(data=json.dumps(tel_out)))
            if self.publish_pwm_status:
                self.pwm_pub.publish(String(data=self.core.format_pwm_status(tel)))

        def on_cmd_vel(self, msg):
            self.core.set_cmd_vel(msg.linear.x, msg.angular.z)

        def on_front_pos(self, msg):
            self.core.set_front_joint_pos(msg.data)

        def on_rear_pos(self, msg):
            self.core.set_rear_joint_pos(msg.data)

        def on_estop(self, msg):
            self.core.set_estop(bool(msg.data))
            if msg.data:
                self._send_line(self.core.build_stop_line())

        def on_tick(self):
            if not self.dry_run and self.ser is None and time.monotonic() >= self.next_reconnect_t:
                self._connect_serial()
            self._send_line(self.core.build_cmd_line())
            self._poll_rx()

        def send_safe_stop(self):
            try:
                self.core.set_cmd_vel(0.0, 0.0)
                self._send_line(self.core.build_stop_line())
            except Exception:
                pass

        def destroy_node(self):
            self.send_safe_stop()
            if self.ser is not None:
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
            super().destroy_node()

    rclpy.init(args=ros_args)
    node = Unit0SerialBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
