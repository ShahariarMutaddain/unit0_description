#!/usr/bin/env python3
"""
Keyboard teleop for unit_0 in RViz2:
  W / S : Forward / Backward
  A / D : Pivot Left / Pivot Right
  I / K : Front Flippers UP / DOWN
  U / J : Rear Flippers UP / DOWN
  Space : Stop tracks
  R     : Reset pose & flippers
  M     : Toggle built-in demo loop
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
unit_0 Keyboard Control (40% PWM Output Cap: max 0.289 m/s, ~200 RPM)
-----------------------------------------------------------------------
  W / S : Forward / Backward (40% PWM)
  A / D : Pivot Left / Pivot Right (40% PWM)
  I / K : Front Flippers UP / DOWN
  U / J : Rear Flippers UP / DOWN
  Space : Stop tracks
  R     : Reset odometry & flippers
  M     : Toggle auto-demo sequence
  Q     : Quit
"""


def get_key(timeout=0.05):
    dr, _, _ = select.select([sys.stdin], [], [], timeout)
    if not dr:
        return None
    return sys.stdin.read(1)


class Unit0Teleop(Node):
    def __init__(self):
        super().__init__("unit0_teleop")
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.front_pub = self.create_publisher(Float64, "/flipper_front/cmd_pos", 10)
        self.rear_pub = self.create_publisher(Float64, "/flipper_rear/cmd_pos", 10)
        self.demo_pub = self.create_publisher(Bool, "/unit0/demo_enable", 10)
        self.reset_pub = self.create_publisher(Empty, "/unit0/reset", 10)

        self.declare_parameter("pwm_duty", 0.40)
        self.pwm_duty = max(0.10, min(1.00, float(self.get_parameter("pwm_duty").value)))
        self.v_step = 0.722 * self.pwm_duty   # 0.289 m/s at 40% PWM
        self.w_step = 4.00 * self.pwm_duty    # 1.60 rad/s at 40% PWM
        self.v = 0.0
        self.w = 0.0
        self.front_up = 0.0
        self.rear_up = 0.0
        self.demo = False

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
                    elif k == "w":
                        self.v, self.w = self.v_step, 0.0
                    elif k == "s":
                        self.v, self.w = -self.v_step, 0.0
                    elif k == "a":
                        self.v, self.w = 0.0, self.w_step
                    elif k == "d":
                        self.v, self.w = 0.0, -self.w_step
                    elif k == " ":
                        self.v, self.w = 0.0, 0.0
                    elif k == "i":
                        self.front_up = min(1.50, self.front_up + 0.15)
                        self.front_pub.publish(Float64(data=-self.front_up))
                    elif k == "k":
                        self.front_up = max(-0.95, self.front_up - 0.15)
                        self.front_pub.publish(Float64(data=-self.front_up))
                    elif k == "u":
                        self.rear_up = min(1.50, self.rear_up + 0.15)
                        self.rear_pub.publish(Float64(data=self.rear_up))
                    elif k == "j":
                        self.rear_up = max(-0.95, self.rear_up - 0.15)
                        self.rear_pub.publish(Float64(data=self.rear_up))
                    elif k == "r":
                        self.v, self.w = 0.0, 0.0
                        self.front_up, self.rear_up = 0.0, 0.0
                        self.reset_pub.publish(Empty())
                    elif k == "m":
                        self.demo = not self.demo
                        self.demo_pub.publish(Bool(data=self.demo))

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
