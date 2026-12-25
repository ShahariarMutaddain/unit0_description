#!/usr/bin/env python3
"""
Gazebo-to-RViz2 Mimic & Track Cleat Bridge for unit_0.

Bridges Gazebo's `/gz/joint_states` (which moves Rev_CrossShaft_Front/Rear) and `/odom`
linear/angular twist into full `/joint_states` for ALL 20 URDF moving joints (including the 4
motor shafts/pinions, 20T/22T spur gears, 4 main wheels, and 8 flipper sprockets) plus
animated `/track_treads` MarkerArray cleats so RViz2 & Gazebo stay 100% visually synchronized.
"""

import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster


TRACK_SEPARATION = 0.160
MAIN_WHEEL_EFF_R = 0.035
FLIPPER_WHEEL_R = 0.0245
FLIPPER_RATIO = MAIN_WHEEL_EFF_R / FLIPPER_WHEEL_R   # exact v/r match (1.4286)
TRACK_GEAR_RATIO = -1.0
FLIPPER_GEAR_RATIO = -22.0 / 14.0


def stadium_point_and_quat(s: float, x_lo: float, x_hi: float, z_ax: float, r_outer: float, y_center: float):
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


class GazeboMimicBridge(Node):
    def __init__(self):
        super().__init__("unit0_gazebo_mimic_bridge")
        self.v = 0.0
        self.w = 0.0
        self.q_front = 0.0
        self.q_rear = 0.0
        self.q_track_r = 0.0
        self.q_track_l = 0.0
        self.gz_wheel_pos = {}
        self.s_r = 0.0
        self.s_l = 0.0
        self.last_t = time.monotonic()

        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_z = 0.0
        self.odom_q = (0.0, 0.0, 0.0, 1.0)

        self.tf_br = TransformBroadcaster(self)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/track_treads", 10)

        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(JointState, "/gz/joint_states", self.on_gz_joints, 10)
        self.create_timer(0.02, self.step)

    def on_odom(self, msg: Odometry):
        self.v = float(msg.twist.twist.linear.x)
        self.w = float(msg.twist.twist.angular.z)
        self.odom_x = float(msg.pose.pose.position.x)
        self.odom_y = float(msg.pose.pose.position.y)
        self.odom_z = float(msg.pose.pose.position.z)
        q = msg.pose.pose.orientation
        self.odom_q = (float(q.x), float(q.y), float(q.z), float(q.w))

    def on_gz_joints(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            if name == "Rev_CrossShaft_Front":
                self.q_front = float(pos)
            elif name == "Rev_CrossShaft_Rear":
                self.q_rear = float(pos)
            else:
                self.gz_wheel_pos[name] = float(pos)

    def step(self):
        now = time.monotonic()
        dt = max(0.001, min(0.1, now - self.last_t))
        self.last_t = now

        v_r = self.v + 0.5 * self.w * TRACK_SEPARATION
        v_l = self.v - 0.5 * self.w * TRACK_SEPARATION
        w_r = v_r / MAIN_WHEEL_EFF_R
        w_l = v_l / MAIN_WHEEL_EFF_R

        self.q_track_r += w_r * dt
        self.q_track_l += w_l * dt
        self.s_r -= v_r * dt
        self.s_l -= v_l * dt

        stamp = self.get_clock().now().to_msg()
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "odom"
        t.child_frame_id = "base_footprint"
        t.transform.translation.x = self.odom_x
        t.transform.translation.y = self.odom_y
        t.transform.translation.z = self.odom_z
        t.transform.rotation.x = self.odom_q[0]
        t.transform.rotation.y = self.odom_q[1]
        t.transform.rotation.z = self.odom_q[2]
        t.transform.rotation.w = self.odom_q[3]
        self.tf_br.sendTransform(t)

        js = JointState()
        js.header.stamp = stamp
        js.name = [
            "Track_R_Drive_Joint", "Track_L_Drive_Joint",
            "Rev_CrossShaft_Front", "Rev_CrossShaft_Rear",
            "Motor_25GA_Track_R_Rotor_Joint", "Motor_25GA_Track_L_Rotor_Joint",
            "Motor_25GA_Flipper_Front_Rotor_Joint", "Motor_25GA_Flipper_Rear_Rotor_Joint",
            "Rev_Wheel_Front_R", "Rev_Wheel_Rear_R",
            "Rev_Wheel_Front_L", "Rev_Wheel_Rear_L",
            "Rev_Flipper_Wheel_FR_Inner", "Rev_Flipper_Wheel_FR_Outer",
            "Rev_Flipper_Wheel_FL_Inner", "Rev_Flipper_Wheel_FL_Outer",
            "Rev_Flipper_Wheel_RR_Inner", "Rev_Flipper_Wheel_RR_Outer",
            "Rev_Flipper_Wheel_RL_Inner", "Rev_Flipper_Wheel_RL_Outer",
        ]
        gw = self.gz_wheel_pos
        q_wr_f = gw.get("Rev_Wheel_Front_R", self.q_track_r)
        q_wr_r = gw.get("Rev_Wheel_Rear_R", self.q_track_r)
        q_wl_f = gw.get("Rev_Wheel_Front_L", self.q_track_l)
        q_wl_r = gw.get("Rev_Wheel_Rear_L", self.q_track_l)
        q_f_r_in = gw.get("Rev_Flipper_Wheel_FR_Inner", self.q_track_r * FLIPPER_RATIO)
        q_f_r_out = gw.get("Rev_Flipper_Wheel_FR_Outer", self.q_track_r * FLIPPER_RATIO)
        q_f_l_in = gw.get("Rev_Flipper_Wheel_FL_Inner", self.q_track_l * FLIPPER_RATIO)
        q_f_l_out = gw.get("Rev_Flipper_Wheel_FL_Outer", self.q_track_l * FLIPPER_RATIO)
        q_r_r_in = gw.get("Rev_Flipper_Wheel_RR_Inner", self.q_track_r * FLIPPER_RATIO)
        q_r_r_out = gw.get("Rev_Flipper_Wheel_RR_Outer", self.q_track_r * FLIPPER_RATIO)
        q_r_l_in = gw.get("Rev_Flipper_Wheel_RL_Inner", self.q_track_l * FLIPPER_RATIO)
        q_r_l_out = gw.get("Rev_Flipper_Wheel_RL_Outer", self.q_track_l * FLIPPER_RATIO)
        js.position = [
            q_wr_f, q_wl_f,
            self.q_front, self.q_rear,
            q_wr_f * TRACK_GEAR_RATIO, q_wl_f * TRACK_GEAR_RATIO,
            self.q_front * FLIPPER_GEAR_RATIO, self.q_rear * FLIPPER_GEAR_RATIO,
            q_wr_f, q_wr_r,
            q_wl_f, q_wl_r,
            q_f_r_in, q_f_r_out,
            q_f_l_in, q_f_l_out,
            q_r_r_in, q_r_r_out,
            q_r_l_in, q_r_l_out,
        ]
        self.joint_pub.publish(js)

        ma = MarkerArray()
        for mid, frame_id, y_c, s_off, n_cleats, x_lo, x_hi, z_ax, r_out, w_y in [
            (0, "base_link", -0.080, self.s_r, 15, -0.065, 0.065, 0.042, 0.0365, 0.059),
            (1, "base_link",  0.080, self.s_l, 15, -0.065, 0.065, 0.042, 0.0365, 0.059),
            (2, "Flipper_Front_R_1", 0.0, self.s_r, 12,  0.000, 0.098736, 0.0, 0.0255, 0.034),
            (3, "Flipper_Front_L_1", 0.0, self.s_l, 12,  0.000, 0.098736, 0.0, 0.0255, 0.034),
            (4, "Flipper_Rear_R_1",  0.0, self.s_r, 12, -0.098736, 0.000, 0.0, 0.0255, 0.034),
            (5, "Flipper_Rear_L_1",  0.0, self.s_l, 12, -0.098736, 0.000, 0.0, 0.0255, 0.034),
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
                m.color = (
                    ColorRGBA(r=0.98, g=0.68, b=0.10, a=0.95) if k % 5 == 0
                    else ColorRGBA(r=0.82, g=0.84, b=0.88, a=0.90)
                )
                ma.markers.append(m)
        self.marker_pub.publish(ma)


def main():
    rclpy.init()
    node = GazeboMimicBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
