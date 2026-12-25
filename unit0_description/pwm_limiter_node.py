#!/usr/bin/env python3
"""
40% PWM Output Limiter & Telemetry Node for unit_0 (25GA370 12V 500RPM motors).

At 40% PWM (4.8 V effective on 12 V supply):
  - Motor speed ~ 0.40 * 500 RPM = 200 RPM (20.94 rad/s)
  - Max track linear velocity capped at 40% of 0.722 m/s = 0.289 m/s
  - Max yaw rate capped at 40% of 3.00 rad/s = 1.20 rad/s
  - Flipper slew rate capped at 40% of 3.0 rad/s = 1.20 rad/s

Subscribes:
  /cmd_vel_raw            (geometry_msgs/Twist)
  /flipper_front/cmd_raw  (std_msgs/Float64)
  /flipper_rear/cmd_raw   (std_msgs/Float64)

Publishes:
  /cmd_vel                      (geometry_msgs/Twist)
  /flipper_wheels_left/cmd_vel  (std_msgs/Float64)   linear-speed-matched left flipper wheel rad/s
  /flipper_wheels_right/cmd_vel (std_msgs/Float64)   linear-speed-matched right flipper wheel rad/s
  /flipper_front/cmd_pos        (std_msgs/Float64)
  /flipper_rear/cmd_pos         (std_msgs/Float64)
  /motor/pwm_status             (std_msgs/String)
"""

import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64, String

try:
    from .nav_utils import (
        clamp_drive_command,
        clamp_front_flipper_joint,
        clamp_rear_flipper_joint,
        compute_flipper_wheel_velocities,
    )
except ImportError:
    from nav_utils import (
        clamp_drive_command,
        clamp_front_flipper_joint,
        clamp_rear_flipper_joint,
        compute_flipper_wheel_velocities,
    )


class PwmLimiterNode(Node):
    def __init__(self):
        super().__init__("unit0_pwm_limiter")
        self.declare_parameter("pwm_duty", 0.40)
        self.pwm_duty = max(0.10, min(1.00, float(self.get_parameter("pwm_duty").value)))

        self.max_v = 0.722 * self.pwm_duty
        self.max_w = 3.00 * self.pwm_duty
        self.max_flipper_rate = 3.00 * self.pwm_duty

        self.cur_front = 0.0
        self.cur_rear = 0.0
        self.tgt_front = 0.0
        self.tgt_rear = 0.0
        self.front_dirty = False
        self.rear_dirty = False
        self.last_t = time.monotonic()

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.flip_wl_pub = self.create_publisher(Float64, "/flipper_wheels_left/cmd_vel", 10)
        self.flip_wr_pub = self.create_publisher(Float64, "/flipper_wheels_right/cmd_vel", 10)
        self.front_pub = self.create_publisher(Float64, "/flipper_front/cmd_pos", 10)
        self.rear_pub = self.create_publisher(Float64, "/flipper_rear/cmd_pos", 10)
        self.status_pub = self.create_publisher(String, "/motor/pwm_status", 10)

        self.create_subscription(Twist, "/cmd_vel_raw", self.on_cmd_raw, 10)
        self.create_subscription(Float64, "/flipper_front/cmd_raw", self.on_front_raw, 10)
        self.create_subscription(Float64, "/flipper_rear/cmd_raw", self.on_rear_raw, 10)

        self.create_timer(0.05, self.step)
        self.create_timer(1.0, self.pub_status)
        self.get_logger().info(
            f"40% PWM limiter active: pwm_duty={self.pwm_duty*100:.0f}%, "
            f"V_eff={12.0*self.pwm_duty:.1f}V, max_v={self.max_v:.3f} m/s"
        )

    def on_cmd_raw(self, msg: Twist):
        out = Twist()
        vx, wz = clamp_drive_command(msg.linear.x, msg.angular.z, self.pwm_duty)
        out.linear.x, out.angular.z = vx, wz
        self.cmd_pub.publish(out)
        w_l, w_r = compute_flipper_wheel_velocities(vx, wz)
        self.flip_wl_pub.publish(Float64(data=w_l))
        self.flip_wr_pub.publish(Float64(data=w_r))

    def on_front_raw(self, msg: Float64):
        # User convention: + = tips UP -> Rev_CrossShaft_Front = -cmd within [-1.570, +1.047]
        self.tgt_front = clamp_front_flipper_joint(msg.data)
        self.front_dirty = True

    def on_rear_raw(self, msg: Float64):
        # User convention: + = tips UP -> Rev_CrossShaft_Rear = +cmd within [-1.047, +1.570]
        self.tgt_rear = clamp_rear_flipper_joint(msg.data)
        self.rear_dirty = True

    def step(self):
        now = time.monotonic()
        dt = max(0.005, min(0.1, now - self.last_t))
        self.last_t = now
        slew = self.max_flipper_rate * dt

        if self.front_dirty or abs(self.tgt_front - self.cur_front) > 1e-4:
            self.cur_front += max(-slew, min(slew, self.tgt_front - self.cur_front))
            self.front_pub.publish(Float64(data=self.cur_front))
            self.front_dirty = False
        if self.rear_dirty or abs(self.tgt_rear - self.cur_rear) > 1e-4:
            self.cur_rear += max(-slew, min(slew, self.tgt_rear - self.cur_rear))
            self.rear_pub.publish(Float64(data=self.cur_rear))
            self.rear_dirty = False

    def pub_status(self):
        s = String()
        s.data = (
            f"PWM={self.pwm_duty*100:.0f}% | V_eff={12.0*self.pwm_duty:.1f}V | "
            f"Motor={500.0*self.pwm_duty:.0f}RPM | MaxTrack={self.max_v:.3f}m/s | "
            f"FlipperRate={self.max_flipper_rate:.2f}rad/s"
        )
        self.status_pub.publish(s)


def main():
    rclpy.init()
    node = PwmLimiterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
