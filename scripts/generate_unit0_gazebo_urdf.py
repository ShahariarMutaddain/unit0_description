#!/usr/bin/env python3
"""
Generate Gazebo Harmonic-ready URDF (`urdf/unit_0_gazebo.urdf`) from `urdf/unit_0.urdf`.

Fixes & Features for Gazebo Harmonic (libsdformat14 / gz-sim8):
- Adds valid tiny <inertial> to Track_R_Drive_Frame & Track_L_Drive_Frame (fixes Error Code 19)
- Removes <mimic> tags in Gazebo SDF copy (gazebo_mimic_bridge.py drives all 16 mimic joints in RViz2)
  eliminating Error Code 41 and preventing DART solver over-constraints
- Adds <disableFixedJointLumping>true</disableFixedJointLumping> + <preserveFixedJoint>true</preserveFixedJoint>
  on Fix_Depth_Camera and Fix_LiDAR so sensors stay properly mounted
- Adds RGB-D camera sensor (/depth_camera/image, /depth_camera/depth_image, /depth_camera/camera_info)
- Adds 16-ring 3D GPU LiDAR sensor (/lidar, /lidar/points)
- Adds TrackController (40% PWM max_velocity = 0.289 m/s) + TrackedVehicle (/cmd_vel)
- Adds JointPositionController on Rev_CrossShaft_Front & Rev_CrossShaft_Rear (40% PWM p_gain = 6.0)
- Adds JointStatePublisher (/gz/joint_states)
"""

import xml.etree.ElementTree as ET
from pathlib import Path

IN_URDF = Path("/home/adam/workspace/unit_0_ros2/urdf/unit_0.urdf")
OUT_GZ_URDF = Path("/home/adam/workspace/unit_0_ros2/urdf/unit_0_gazebo.urdf")

PWM_RATIO = 0.40
MAX_TRACK_VEL_40_PWM = round(0.722 * PWM_RATIO, 3)  # 0.289 m/s (~200 RPM @ 40% PWM)


def add_tiny_inertial(link_el, mass=0.005, i_val=1e-6):
    if link_el.find("inertial") is not None:
        return
    iner = ET.SubElement(link_el, "inertial")
    ET.SubElement(iner, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(iner, "mass", {"value": f"{mass:.6f}"})
    ET.SubElement(iner, "inertia", {
        "ixx": f"{i_val:.2e}", "ixy": "0", "ixz": "0",
        "iyy": f"{i_val:.2e}", "iyz": "0", "izz": f"{i_val:.2e}",
    })


def main():
    tree = ET.parse(IN_URDF)
    robot = tree.getroot()

    # 1. Ensure Track_{L,R}_Drive_Frame have valid <inertial> so Gazebo keeps Track_{L,R}_Drive_Joint
    for link in robot.findall("link"):
        if link.attrib.get("name") in ("Track_R_Drive_Frame", "Track_L_Drive_Frame"):
            add_tiny_inertial(link, mass=0.005, i_val=1e-6)

    # 2. Remove <mimic> tags from Gazebo copy (gazebo_mimic_bridge.py mirrors them in RViz2)
    for joint in robot.findall("joint"):
        mim = joint.find("mimic")
        if mim is not None:
            joint.remove(mim)

    track_configs = [
        ("Fix_Track_R", "Track_R_1", "/track_r/cmd_vel", "/track_r/odometry"),
        ("Fix_Track_L", "Track_L_1", "/track_l/cmd_vel", "/track_l/odometry"),
        ("Fix_Flipper_Track_FR", "Flipper_Track_FR_1", "/flipper_track_fr/cmd_vel", "/flipper_track_fr/odometry"),
        ("Fix_Flipper_Track_FL", "Flipper_Track_FL_1", "/flipper_track_fl/cmd_vel", "/flipper_track_fl/odometry"),
        ("Fix_Flipper_Track_RR", "Flipper_Track_RR_1", "/flipper_track_rr/cmd_vel", "/flipper_track_rr/odometry"),
        ("Fix_Flipper_Track_RL", "Flipper_Track_RL_1", "/flipper_track_rl/cmd_vel", "/flipper_track_rl/odometry"),
    ]

    for fj_name, tlink_name, _, _ in track_configs:
        gz_fj = ET.SubElement(robot, "gazebo", {"reference": fj_name})
        ET.SubElement(gz_fj, "preserveFixedJoint").text = "true"
        ET.SubElement(gz_fj, "disableFixedJointLumping").text = "true"

        gz_tl = ET.SubElement(robot, "gazebo", {"reference": tlink_name})
        ET.SubElement(gz_tl, "mu1").text = "1.5"
        ET.SubElement(gz_tl, "mu2").text = "1.5"
        ET.SubElement(gz_tl, "self_collide").text = "false"

    # Depth Camera RGB-D sensor on depth_camera_link
    gz_cam_fj = ET.SubElement(robot, "gazebo", {"reference": "Fix_Depth_Camera"})
    ET.SubElement(gz_cam_fj, "preserveFixedJoint").text = "true"
    ET.SubElement(gz_cam_fj, "disableFixedJointLumping").text = "true"

    gz_cam = ET.SubElement(robot, "gazebo", {"reference": "depth_camera_link"})
    cam_s = ET.SubElement(gz_cam, "sensor", {"name": "depth_camera", "type": "rgbd_camera"})
    ET.SubElement(cam_s, "pose").text = "0.014 0 0 0 0 0"
    ET.SubElement(cam_s, "always_on").text = "true"
    ET.SubElement(cam_s, "update_rate").text = "15"
    ET.SubElement(cam_s, "visualize").text = "true"
    ET.SubElement(cam_s, "topic").text = "depth_camera"
    ET.SubElement(cam_s, "gz_frame_id").text = "depth_camera_link"
    cam_cfg = ET.SubElement(cam_s, "camera")
    ET.SubElement(cam_cfg, "horizontal_fov").text = "1.22"
    img = ET.SubElement(cam_cfg, "image")
    ET.SubElement(img, "width").text = "640"
    ET.SubElement(img, "height").text = "480"
    ET.SubElement(img, "format").text = "R8G8B8"
    clip = ET.SubElement(cam_cfg, "clip")
    ET.SubElement(clip, "near").text = "0.05"
    ET.SubElement(clip, "far").text = "8.0"
    d_clip = ET.SubElement(cam_cfg, "depth_camera")
    d_clip_sub = ET.SubElement(d_clip, "clip")
    ET.SubElement(d_clip_sub, "near").text = "0.05"
    ET.SubElement(d_clip_sub, "far").text = "6.0"

    # 3D 16-ring GPU LiDAR on lidar_link (keep link un-lumped!)
    gz_lid_fj = ET.SubElement(robot, "gazebo", {"reference": "Fix_LiDAR"})
    ET.SubElement(gz_lid_fj, "preserveFixedJoint").text = "true"
    ET.SubElement(gz_lid_fj, "disableFixedJointLumping").text = "true"

    gz_lid = ET.SubElement(robot, "gazebo", {"reference": "lidar_link"})
    lid_s = ET.SubElement(gz_lid, "sensor", {"name": "lidar_3d", "type": "gpu_lidar"})
    ET.SubElement(lid_s, "pose").text = "0 0 0.0325 0 0 0"
    ET.SubElement(lid_s, "always_on").text = "true"
    ET.SubElement(lid_s, "update_rate").text = "10"
    ET.SubElement(lid_s, "visualize").text = "true"
    ET.SubElement(lid_s, "topic").text = "lidar"
    ET.SubElement(lid_s, "gz_frame_id").text = "lidar_scan_frame"
    lidar_el = ET.SubElement(lid_s, "lidar")
    scan = ET.SubElement(lidar_el, "scan")
    horiz = ET.SubElement(scan, "horizontal")
    ET.SubElement(horiz, "samples").text = "360"
    ET.SubElement(horiz, "resolution").text = "1"
    ET.SubElement(horiz, "min_angle").text = "-3.141593"
    ET.SubElement(horiz, "max_angle").text = "3.141593"
    vert = ET.SubElement(scan, "vertical")
    ET.SubElement(vert, "samples").text = "16"
    ET.SubElement(vert, "resolution").text = "1"
    ET.SubElement(vert, "min_angle").text = "-0.349066"
    ET.SubElement(vert, "max_angle").text = "0.261799"
    rng = ET.SubElement(lidar_el, "range")
    ET.SubElement(rng, "min").text = "0.08"
    ET.SubElement(rng, "max").text = "8.0"
    ET.SubElement(rng, "resolution").text = "0.01"

    # Gazebo Harmonic Vehicle & Joint Plugins (capped to 40% PWM)
    gz = ET.SubElement(robot, "gazebo")

    for _, tlink_name, vel_topic, odom_topic in track_configs:
        tc = ET.SubElement(gz, "plugin", {
            "filename": "gz-sim-track-controller-system",
            "name": "gz::sim::systems::TrackController",
        })
        ET.SubElement(tc, "link").text = tlink_name
        ET.SubElement(tc, "track_orientation").text = "0 0 0"
        ET.SubElement(tc, "velocity_topic").text = vel_topic
        ET.SubElement(tc, "odometry_topic").text = odom_topic
        ET.SubElement(tc, "odometry_publish_frequency").text = "30"
        ET.SubElement(tc, "min_velocity").text = f"{-MAX_TRACK_VEL_40_PWM}"
        ET.SubElement(tc, "max_velocity").text = f"{MAX_TRACK_VEL_40_PWM}"

    tv = ET.SubElement(gz, "plugin", {
        "filename": "gz-sim-tracked-vehicle-system",
        "name": "gz::sim::systems::TrackedVehicle",
    })
    for lt in ["Track_L_1", "Flipper_Track_FL_1", "Flipper_Track_RL_1"]:
        el = ET.SubElement(tv, "left_track")
        ET.SubElement(el, "link").text = lt
    for rt in ["Track_R_1", "Flipper_Track_FR_1", "Flipper_Track_RR_1"]:
        el = ET.SubElement(tv, "right_track")
        ET.SubElement(el, "link").text = rt
    for tag, text in [
        ("tracks_separation", "0.16"),
        ("track_height", "0.069"),
        ("steering_efficiency", "0.5"),
        ("odom_publish_frequency", "30"),
        ("topic", "/cmd_vel"),
        ("odom_topic", "/odom"),
        ("tf_topic", "/gz_tf"),
        ("frame_id", "odom"),
        ("child_frame_id", "base_footprint"),
    ]:
        ET.SubElement(tv, tag).text = text

    jsp = ET.SubElement(gz, "plugin", {
        "filename": "gz-sim-joint-state-publisher-system",
        "name": "gz::sim::systems::JointStatePublisher",
    })
    ET.SubElement(jsp, "topic").text = "/gz/joint_states"

    for jn, topic in [
        ("Rev_CrossShaft_Front", "/flipper_front/cmd_pos"),
        ("Rev_CrossShaft_Rear", "/flipper_rear/cmd_pos"),
    ]:
        jpc = ET.SubElement(gz, "plugin", {
            "filename": "gz-sim-joint-position-controller-system",
            "name": "gz::sim::systems::JointPositionController",
        })
        ET.SubElement(jpc, "joint_name").text = jn
        ET.SubElement(jpc, "topic").text = topic
        ET.SubElement(jpc, "p_gain").text = "6.0"
        ET.SubElement(jpc, "i_gain").text = "0.04"
        ET.SubElement(jpc, "d_gain").text = "0.25"

    ET.indent(robot, space="  ")
    tree.write(OUT_GZ_URDF, encoding="unicode", xml_declaration=True)
    print(f"Wrote {OUT_GZ_URDF} (zero mimic conflicts, all drive frames inertial, 40% PWM max={MAX_TRACK_VEL_40_PWM} m/s)")


if __name__ == "__main__":
    main()
