#!/usr/bin/env python3
"""
Terminal 3: Control Panel for unit_0 (40% PWM capped + Autonomous SLAM Toggle).

  W / S : Forward / Backward (manual overrides auto mode OFF)
  A / D : Pivot Left / Pivot Right
  I / K : Front Flippers UP / DOWN
  U / J : Rear Flippers UP / DOWN
  N     : Toggle AUTONOMOUS SLAM Navigation ON / OFF
  Space : Stop tracks
  R     : Reset flippers
  Q     : Quit
"""

import sys
import termios
import tty
import select
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64, Bool, Empty


HELP = """
unit_0 Terminal 3 Control (40% PWM Cap: max 0.289 m/s, ~200 RPM)
----------------------------------------------------------------
  W / S : Forward / Backward (40% PWM, overrides Auto)
  A / D : Pivot Left / Pivot Right
  I / K : Front Flippers UP / DOWN
  U / J : Rear Flippers UP / DOWN
  N     : Toggle AUTONOMOUS SLAM Navigation ON / OFF
  Space : Stop tracks
  R     : Reset flippers
  Q     : Quit
"""


def get_key(timeout=0.06):
    dr, _, _ = select.select([sys.stdin], [], [], timeout)
    if not dr:
        return None
    return sys.stdin.read(1)


class Unit0Teleop(Node):
    def __init__(self):
        super().__init__("unit0_teleop")
        # Publish to *_raw so pwm_limiter_node.py cleanly enforces 40% PWM
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel_raw", 10)
        self.front_pub = self.create_publisher(Float64, "/flipper_front/cmd_raw", 10)
        self.rear_pub = self.create_publisher(Float64, "/flipper_rear/cmd_raw", 10)
        self.auto_pub = self.create_publisher(Bool, "/unit0/auto_enable", 10)
        self.reset_pub = self.create_publisher(Empty, "/unit0/reset", 10)

        self.v = 0.0
        self.w = 0.0
        self.front_up = 0.0
        self.rear_up = 0.0
        self.auto = True
        self.manual_active = False

    def set_auto(self, enabled: bool):
        self.auto = enabled
        self.auto_pub.publish(Bool(data=self.auto))
        sys.stdout.write(f"\r[MODE] Autonomous SLAM Navigation: {'ON ' if self.auto else 'OFF'}\r\n")
        sys.stdout.flush()

    def run(self):
        print(HELP)
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while rclpy.ok():
                key = get_key(0.08)
                if key is not None:
                    k = key.lower()
                    if k == "q":
                        break
                    elif k == "n":
                        self.manual_active = False
                        self.set_auto(not self.auto)
                    elif k == "w":
                        self.manual_active = True
                        if self.auto:
                            self.set_auto(False)
                        self.v, self.w = 0.722, 0.0  # -> 0.289 m/s after 40% PWM scaler
                    elif k == "s":
                        self.manual_active = True
                        if self.auto:
                            self.set_auto(False)
                        self.v, self.w = -0.722, 0.0
                    elif k == "a":
                        self.manual_active = True
                        if self.auto:
                            self.set_auto(False)
                        self.v, self.w = 0.0, 4.00   # -> 1.60 rad/s after 40% PWM scaler
                    elif k == "d":
                        self.manual_active = True
                        if self.auto:
                            self.set_auto(False)
                        self.v, self.w = 0.0, -4.00
                    elif k == " ":
                        self.manual_active = True
                        if self.auto:
                            self.set_auto(False)
                        self.v, self.w = 0.0, 0.0
                    elif k == "i":
                        self.front_up = min(1.50, self.front_up + 0.15)
                        self.front_pub.publish(Float64(data=self.front_up))
                    elif k == "k":
                        self.front_up = max(-0.95, self.front_up - 0.15)
                        self.front_pub.publish(Float64(data=self.front_up))
                    elif k == "u":
                        self.rear_up = min(1.50, self.rear_up + 0.15)
                        self.rear_pub.publish(Float64(data=self.rear_up))
                    elif k == "j":
                        self.rear_up = max(-0.95, self.rear_up - 0.15)
                        self.rear_pub.publish(Float64(data=self.rear_up))
                    elif k == "r":
                        self.front_up, self.rear_up = 0.0, 0.0
                        self.front_pub.publish(Float64(data=0.0))
                        self.rear_pub.publish(Float64(data=0.0))
                        self.reset_pub.publish(Empty())

                if self.manual_active and not self.auto:
                    tw = Twist()
                    tw.linear.x = self.v
                    tw.angular.z = self.w
                    self.cmd_pub.publish(tw)
                rclpy.spin_once(self, timeout_sec=0.0)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def main():
    rclpy.init()
    node = Unit0Teleop()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
