#!/usr/bin/env python3
"""
RViz2 kinematic & visual motion simulator for unit_0 tracked flipper rover.

Subscribes:
  /cmd_vel               (geometry_msgs/Twist)   : forward/backward (linear.x), pivot left/right (angular.z)
  /flipper_front/cmd_pos (std_msgs/Float64)      : front flippers angle [rad] (+ = UP, - = DOWN)
  /flipper_rear/cmd_pos  (std_msgs/Float64)      : rear flippers angle [rad]  (+ = UP, - = DOWN)
  /unit0/demo_enable     (std_msgs/Bool)         : enable/disable built-in demo motion sequence
  /unit0/reset           (std_msgs/Empty)        : reset odometry and flippers to neutral

Publishes (50 Hz):
  /tf                    (odom -> base_footprint) : differential-drive rover motion on the RViz2 grid
  /joint_states          (sensor_msgs/JointState) : all 20 moving joints (track drives, 4 motor rotors & pinions,
                                                    20T/22T spur gears, 4 main wheels, 8 flipper sprockets, 2 flippers)
  /track_treads          (visualization_msgs/MarkerArray) : animated tread cleats marching along all 6 track loops
"""

import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TransformStamped, Point
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Bool, Empty, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster


# Physical robot geometry (SI meters)
TRACK_SEPARATION = 0.160      # Y distance between left (+0.08) and right (-0.08) tracks
MAIN_WHEEL_EFF_R = 0.0345     # Effective track outer radius for linear->angular speed
FLIPPER_RATIO = 1.5           # 30 mm / 20 mm wheel pitch ratio
TRACK_GEAR_RATIO = -1.0       # 20T:20T spur mesh -> opposite rotation
FLIPPER_GEAR_RATIO = -22.0 / 14.0  # 14T motor pinion : 22T cross-shaft gear

FRONT_LIMIT = (-1.570796, 1.047198)  # Rev_CrossShaft_Front (+Y: neg = UP, pos = DOWN)
REAR_LIMIT = (-1.047198, 1.570796)   # Rev_CrossShaft_Rear  (+Y: pos = UP, neg = DOWN)


def stadium_point_and_quat(s: float, x_lo: float, x_hi: float, z_ax: float, r_outer: float, y_center: float):
    """Return (px, py, pz, qx, qy, qz, qw) on the outer tread belt at arc coordinate s."""
    l_run = x_hi - x_lo
    l_arc = math.pi * r_outer
    perim = 2.0 * l_run + 2.0 * l_arc
    s = s % perim

    if s < l_run:
        px, pz = x_lo + s, z_ax - r_outer
        pitch = 0.0
    elif s < l_run + l_arc:
        theta = -0.5 * math.pi + (s - l_run) / r_outer
        px = x_hi + r_outer * math.cos(theta)
        pz = z_ax + r_outer * math.sin(theta)
        pitch = -(theta + 0.5 * math.pi)
    elif s < 2.0 * l_run + l_arc:
        px, pz = x_hi - (s - (l_run + l_arc)), z_ax + r_outer
        pitch = math.pi
    else:
        theta = 0.5 * math.pi + (s - (2.0 * l_run + l_arc)) / r_outer
        px = x_lo + r_outer * math.cos(theta)
        pz = z_ax + r_outer * math.sin(theta)
        pitch = -(theta + 0.5 * math.pi)

    qy = math.sin(0.5 * pitch)
    qw = math.cos(0.5 * pitch)
    return px, y_center, pz, 0.0, qy, 0.0, qw


class Unit0RvizSim(Node):
    def __init__(self):
        super().__init__("unit0_rviz_sim")
        self.declare_parameter("demo_mode", True)
        self.declare_parameter("pwm_duty", 0.40)
        self.demo_mode = bool(self.get_parameter("demo_mode").value)
        self.pwm_duty = max(0.10, min(1.0, float(self.get_parameter("pwm_duty").value)))
        self.max_v = 0.722 * self.pwm_duty
        self.max_w = 4.00 * self.pwm_duty

        # Rover pose on odom plane
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        # Commanded velocities & flipper targets
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.last_cmd_time = 0.0
        self.target_front_up = 0.0  # rad (+ = front tips UP)
        self.target_rear_up = 0.0   # rad (+ = rear tips UP)

        # Joint & belt states
        self.q_track_r = 0.0
        self.q_track_l = 0.0
        self.q_front = 0.0
        self.q_rear = 0.0
        self.s_main_r = 0.0
        self.s_main_l = 0.0
        self.s_flip_r = 0.0
        self.s_flip_l = 0.0

        self.start_time = time.monotonic()
        self.prev_time = self.start_time

        self.tf_br = TransformBroadcaster(self)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/track_treads", 10)

        self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(Float64, "/flipper_front/cmd_pos", self.on_front_cmd, 10)
        self.create_subscription(Float64, "/flipper_rear/cmd_pos", self.on_rear_cmd, 10)
        self.create_subscription(Bool, "/unit0/demo_enable", self.on_demo_toggle, 10)
        self.create_subscription(Empty, "/unit0/reset", self.on_reset, 10)

        self.timer = self.create_timer(0.02, self.step)
        self.get_logger().info(f"unit0_rviz_sim started (demo_mode={self.demo_mode})")

    def on_cmd_vel(self, msg: Twist):
        self.demo_mode = False
        self.cmd_v = max(-self.max_v, min(self.max_v, float(msg.linear.x)))
        self.cmd_w = max(-self.max_w, min(self.max_w, float(msg.angular.z)))
        self.last_cmd_time = time.monotonic()

    def on_front_cmd(self, msg: Float64):
        self.demo_mode = False
        self.target_front_up = max(-1.04, min(1.57, float(msg.data)))

    def on_rear_cmd(self, msg: Float64):
        self.demo_mode = False
        self.target_rear_up = max(-1.04, min(1.57, float(msg.data)))

    def on_demo_toggle(self, msg: Bool):
        self.demo_mode = bool(msg.data)
        self.start_time = time.monotonic()

    def on_reset(self, _msg: Empty):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.target_front_up = 0.0
        self.target_rear_up = 0.0

    def compute_demo_commands(self, elapsed: float):
        """18s loop at 40% PWM: Forward -> Backward -> Pivot Left -> Pivot Right -> Flippers Up -> Down."""
        t = elapsed % 18.0
        v_demo = min(0.22, self.max_v)
        w_demo = min(1.40, self.max_w)
        if t < 3.0:
            return v_demo, 0.0, 0.15, 0.15
        if t < 6.0:
            return -v_demo, 0.0, 0.15, 0.15
        if t < 9.0:
            return 0.0, w_demo, 0.25, 0.25
        if t < 12.0:
            return 0.0, -w_demo, 0.25, 0.25
        if t < 15.0:
            return 0.12, 0.0, 0.85, 0.85
        return -0.12, 0.0, -0.45, -0.45

    def step(self):
        now = time.monotonic()
        dt = max(0.001, min(0.1, now - self.prev_time))
        self.prev_time = now

        if self.demo_mode:
            v, w, f_up, r_up = self.compute_demo_commands(now - self.start_time)
        else:
            # Hold zero velocity if cmd_vel stale > 0.6s
            if now - self.last_cmd_time > 0.6:
                v, w = 0.0, 0.0
            else:
                v, w = self.cmd_v, self.cmd_w
            f_up, r_up = self.target_front_up, self.target_rear_up

        # Differential-drive kinematics (+X forward, +Y left, +Z up)
        v_r = v + 0.5 * w * TRACK_SEPARATION
        v_l = v - 0.5 * w * TRACK_SEPARATION

        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt
        self.yaw = math.atan2(math.sin(self.yaw + w * dt), math.cos(self.yaw + w * dt))

        # Spin track drive joints (+Y axis: positive rotation moves top forward/+X)
        w_r = v_r / MAIN_WHEEL_EFF_R
        w_l = v_l / MAIN_WHEEL_EFF_R
        self.q_track_r += w_r * dt
        self.q_track_l += w_l * dt

        # Track tread cleats march along stadium loop (top moves +X when v > 0 -> s decreases)
        self.s_main_r -= v_r * dt
        self.s_main_l -= v_l * dt
        self.s_flip_r -= v_r * dt
        self.s_flip_l -= v_l * dt

        # Smooth flipper joint slew
        target_q_front = max(FRONT_LIMIT[0], min(FRONT_LIMIT[1], -f_up))
        target_q_rear = max(REAR_LIMIT[0], min(REAR_LIMIT[1], r_up))
        max_step = 2.2 * dt
        df = max(-max_step, min(max_step, target_q_front - self.q_front))
        dr = max(-max_step, min(max_step, target_q_rear - self.q_rear))
        self.q_front += df
        self.q_rear += dr

        stamp = self.get_clock().now().to_msg()
        self.publish_tf(stamp)
        self.publish_joints(stamp, w_r, w_l)
        self.publish_track_markers(stamp)

    def publish_tf(self, stamp):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "odom"
        t.child_frame_id = "base_footprint"
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.translation.z = 0.0
        t.transform.rotation.z = math.sin(0.5 * self.yaw)
        t.transform.rotation.w = math.cos(0.5 * self.yaw)
        self.tf_br.sendTransform(t)

    def publish_joints(self, stamp, w_r: float, w_l: float):
        js = JointState()
        js.header.stamp = stamp
        js.name = [
            "Track_R_Drive_Joint",
            "Track_L_Drive_Joint",
            "Rev_CrossShaft_Front",
            "Rev_CrossShaft_Rear",
            "Motor_25GA_Track_R_Rotor_Joint",
            "Motor_25GA_Track_L_Rotor_Joint",
            "Motor_25GA_Flipper_Front_Rotor_Joint",
            "Motor_25GA_Flipper_Rear_Rotor_Joint",
            "Rev_Wheel_Front_R",
            "Rev_Wheel_Rear_R",
            "Rev_Wheel_Front_L",
            "Rev_Wheel_Rear_L",
            "Rev_Flipper_Wheel_FR_Inner",
            "Rev_Flipper_Wheel_FR_Outer",
            "Rev_Flipper_Wheel_FL_Inner",
            "Rev_Flipper_Wheel_FL_Outer",
            "Rev_Flipper_Wheel_RR_Inner",
            "Rev_Flipper_Wheel_RR_Outer",
            "Rev_Flipper_Wheel_RL_Inner",
            "Rev_Flipper_Wheel_RL_Outer",
        ]
        js.position = [
            self.q_track_r,
            self.q_track_l,
            self.q_front,
            self.q_rear,
            self.q_track_r * TRACK_GEAR_RATIO,
            self.q_track_l * TRACK_GEAR_RATIO,
            self.q_front * FLIPPER_GEAR_RATIO,
            self.q_rear * FLIPPER_GEAR_RATIO,
            self.q_track_r,
            self.q_track_r,
            self.q_track_l,
            self.q_track_l,
            self.q_track_r * FLIPPER_RATIO,
            self.q_track_r * FLIPPER_RATIO,
            self.q_track_l * FLIPPER_RATIO,
            self.q_track_l * FLIPPER_RATIO,
            self.q_track_r * FLIPPER_RATIO,
            self.q_track_r * FLIPPER_RATIO,
            self.q_track_l * FLIPPER_RATIO,
            self.q_track_l * FLIPPER_RATIO,
        ]
        js.velocity = [
            w_r, w_l, 0.0, 0.0,
            w_r * TRACK_GEAR_RATIO, w_l * TRACK_GEAR_RATIO, 0.0, 0.0,
            w_r, w_r, w_l, w_l,
            w_r * FLIPPER_RATIO, w_r * FLIPPER_RATIO,
            w_l * FLIPPER_RATIO, w_l * FLIPPER_RATIO,
            w_r * FLIPPER_RATIO, w_r * FLIPPER_RATIO,
            w_l * FLIPPER_RATIO, w_l * FLIPPER_RATIO,
        ]
        self.joint_pub.publish(js)

    def publish_track_markers(self, stamp):
        ma = MarkerArray()

        # Main tracks (in base_link frame: X=[-0.065..+0.065], Z=0.042, R_outer=0.0365, Y=+-0.08)
        for mid, frame_id, y_c, s_off, n_cleats, x_lo, x_hi, z_ax, r_out, w_y in [
            (0, "base_link", -0.080, self.s_main_r, 15, -0.065, 0.065, 0.042, 0.0365, 0.059),
            (1, "base_link",  0.080, self.s_main_l, 15, -0.065, 0.065, 0.042, 0.0365, 0.059),
            (2, "Flipper_Front_R_1", 0.0, self.s_flip_r, 12,  0.000, 0.098736, 0.0, 0.0255, 0.034),
            (3, "Flipper_Front_L_1", 0.0, self.s_flip_l, 12,  0.000, 0.098736, 0.0, 0.0255, 0.034),
            (4, "Flipper_Rear_R_1",  0.0, self.s_flip_r, 12, -0.098736, 0.000, 0.0, 0.0255, 0.034),
            (5, "Flipper_Rear_L_1",  0.0, self.s_flip_l, 12, -0.098736, 0.000, 0.0, 0.0255, 0.034),
        ]:
            perim = 2.0 * (x_hi - x_lo) + 2.0 * math.pi * r_out
            step = perim / n_cleats
            for k in range(n_cleats):
                px, py, pz, qx, qy, qz, qw = stadium_point_and_quat(
                    s_off + k * step, x_lo, x_hi, z_ax, r_out, y_c
                )
                m = Marker()
                m.header.stamp = stamp
                m.header.frame_id = frame_id
                m.ns = "track_cleats"
                m.id = mid * 20 + k
                m.type = Marker.CUBE
                m.action = Marker.ADD
                m.pose.position.x = px
                m.pose.position.y = py
                m.pose.position.z = pz
                m.pose.orientation.x = qx
                m.pose.orientation.y = qy
                m.pose.orientation.z = qz
                m.pose.orientation.w = qw
                m.scale.x = 0.0065
                m.scale.y = w_y
                m.scale.z = 0.0035
                # Highlight 1 reference cleat in bright yellow-orange so belt travel is unmistakable
                if k % 5 == 0:
                    m.color = ColorRGBA(r=0.98, g=0.68, b=0.10, a=0.95)
                else:
                    m.color = ColorRGBA(r=0.82, g=0.84, b=0.88, a=0.90)
                ma.markers.append(m)

        self.marker_pub.publish(ma)


def main():
    rclpy.init()
    node = Unit0RvizSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
