#!/usr/bin/env python3
"""
Generate Gazebo Harmonic-ready URDF (`urdf/unit_0_gazebo.urdf`) from `urdf/unit_0.urdf`.

Key Gazebo Harmonic (gz-sim8 / DART) engineering fixes:
- Uses `gz-sim-diff-drive-system` on the 4 real spinning wheel joints
  (`Rev_Wheel_Front_L`, `Rev_Wheel_Rear_L`, `Rev_Wheel_Front_R`, `Rev_Wheel_Rear_R`),
  which works 100% reliably on DART/ODE/Bullet (unlike TrackController fdir1 hacks on DART).
- Sets the 4 powered wheel collision cylinders to radius 0.0350 m (mu=1.8) matching the
  outer track envelope, while reducing fixed Track_{L,R}_1 collision boxes slightly (height 0.058 m,
  mu=0.04) so the rover never drags or gets stuck on the floor.
- Adds valid <inertial> to Track_{L,R}_Drive_Frame and strips <mimic> tags from the Gazebo copy.
- Adds <preserveFixedJoint> + <disableFixedJointLumping> on Fix_Depth_Camera and Fix_LiDAR.
- Caps DiffDrive velocity to 40% PWM (max_linear_velocity = 0.289 m/s, max_angular_velocity = 1.60 rad/s).
- Configures 3D 16-ring GPU LiDAR (min range 0.18 m, -25 deg to +15 deg) to detect 10 cm K-Rails,
  15 deg ramps, Pinch Points, and overhead Negotiate bars without chassis self-hits.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
IN_URDF = REPO_ROOT / "urdf" / "unit_0.urdf"
OUT_GZ_URDF = REPO_ROOT / "urdf" / "unit_0_gazebo.urdf"

PWM_RATIO = 0.40
MAX_LINEAR_VEL = round(0.722 * PWM_RATIO, 3)   # 0.289 m/s (~200 RPM @ 40% PWM)
MAX_ANGULAR_VEL = round(4.00 * PWM_RATIO, 3)   # 1.600 rad/s (@ 40% PWM)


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

    wheel_links = {"Wheel_Front_R_1", "Wheel_Rear_R_1", "Wheel_Front_L_1", "Wheel_Rear_L_1"}
    main_track_links = {"Track_R_1", "Track_L_1"}
    flipper_track_links = {"Flipper_Track_FR_1", "Flipper_Track_FL_1", "Flipper_Track_RR_1", "Flipper_Track_RL_1"}
    flipper_arm_links = {"Flipper_Front_R_1", "Flipper_Front_L_1", "Flipper_Rear_R_1", "Flipper_Rear_L_1"}

    for link in robot.findall("link"):
        lname = link.attrib.get("name", "")
        if lname in ("Track_R_Drive_Frame", "Track_L_Drive_Frame"):
            add_tiny_inertial(link, mass=0.005, i_val=1e-6)

        # Make the 4 driven wheels touch the floor cleanly (R = 0.0350 m matching outer tread bottom)
        if lname in wheel_links:
            for col in link.findall("collision"):
                cyl = col.find("geometry/cylinder")
                if cyl is not None:
                    cyl.attrib["radius"] = "0.035000"

        # Slightly inset fixed main track box collision so wheels bear traction cleanly with zero drag
        if lname in main_track_links:
            for col in link.findall("collision"):
                box = col.find("geometry/box")
                if box is not None:
                    sx, sy, sz = map(float, box.attrib["size"].split())
                    box.attrib["size"] = f"{sx:.6f} {sy:.6f} {min(sz, 0.056):.6f}"
                cyl = col.find("geometry/cylinder")
                if cyl is not None:
                    cyl.attrib["radius"] = f"{min(float(cyl.attrib['radius']), 0.028):.6f}"

        # Keep flipper tracks moderate grip so they aid climbing without binding
        if lname in flipper_track_links:
            for col in link.findall("collision"):
                cyl = col.find("geometry/cylinder")
                if cyl is not None:
                    cyl.attrib["radius"] = f"{min(float(cyl.attrib['radius']), 0.023):.6f}"

    # Remove <mimic> tags from Gazebo copy (gazebo_mimic_bridge.py mirrors them in RViz2)
    for joint in robot.findall("joint"):
        mim = joint.find("mimic")
        if mim is not None:
            joint.remove(mim)

    # Wheel high grip friction vs slick track housing
    for wl in sorted(wheel_links):
        gz_wl = ET.SubElement(robot, "gazebo", {"reference": wl})
        ET.SubElement(gz_wl, "mu1").text = "1.8"
        ET.SubElement(gz_wl, "mu2").text = "1.8"
        ET.SubElement(gz_wl, "kp").text = "1e6"
        ET.SubElement(gz_wl, "kd").text = "100.0"

    for tl in sorted(main_track_links):
        gz_tl = ET.SubElement(robot, "gazebo", {"reference": tl})
        ET.SubElement(gz_tl, "mu1").text = "0.04"
        ET.SubElement(gz_tl, "mu2").text = "0.04"
        ET.SubElement(gz_tl, "self_collide").text = "false"

    for fl in sorted(flipper_track_links):
        gz_fl = ET.SubElement(robot, "gazebo", {"reference": fl})
        # Passive unpowered flipper skids: low friction avoids braking/wheel slip on ramps and K-Rails.
        ET.SubElement(gz_fl, "mu1").text = "0.12"
        ET.SubElement(gz_fl, "mu2").text = "0.12"
        ET.SubElement(gz_fl, "self_collide").text = "false"

    for fa in sorted(flipper_arm_links):
        gz_fa = ET.SubElement(robot, "gazebo", {"reference": fa})
        # Structural flipper arm boxes extend wider than flipper tracks; keep slick so they never snag.
        ET.SubElement(gz_fa, "mu1").text = "0.08"
        ET.SubElement(gz_fa, "mu2").text = "0.08"
        ET.SubElement(gz_fa, "self_collide").text = "false"

    # Keep Depth Camera & LiDAR fixed links un-lumped so sensor poses match CAD frames exactly
    for fj_name in ("Fix_Depth_Camera", "Fix_LiDAR"):
        gz_fj = ET.SubElement(robot, "gazebo", {"reference": fj_name})
        ET.SubElement(gz_fj, "preserveFixedJoint").text = "true"
        ET.SubElement(gz_fj, "disableFixedJointLumping").text = "true"

    # RGB-D Depth Camera sensor on depth_camera_link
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

    # 3D 16-ring GPU LiDAR on lidar_link (min range 0.18 m avoids self-hits, -25..+15 deg catches 10 cm K-Rails!)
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
    ET.SubElement(vert, "min_angle").text = "-0.436332"  # -25 deg down -> hits 10 cm K-Rails & ramps
    ET.SubElement(vert, "max_angle").text = "0.261799"   # +15 deg up -> hits red Negotiate bars
    rng = ET.SubElement(lidar_el, "range")
    ET.SubElement(rng, "min").text = "0.18"
    ET.SubElement(rng, "max").text = "8.0"
    ET.SubElement(rng, "resolution").text = "0.01"

    # Gazebo Harmonic DiffDrive (bulletproof on DART/ODE!) + Flipper Position Controllers
    gz = ET.SubElement(robot, "gazebo")

    dd = ET.SubElement(gz, "plugin", {
        "filename": "gz-sim-diff-drive-system",
        "name": "gz::sim::systems::DiffDrive",
    })
    ET.SubElement(dd, "left_joint").text = "Rev_Wheel_Front_L"
    ET.SubElement(dd, "left_joint").text = "Rev_Wheel_Rear_L"
    ET.SubElement(dd, "right_joint").text = "Rev_Wheel_Front_R"
    ET.SubElement(dd, "right_joint").text = "Rev_Wheel_Rear_R"
    ET.SubElement(dd, "wheel_separation").text = "0.160"
    ET.SubElement(dd, "wheel_radius").text = "0.035"
    ET.SubElement(dd, "max_linear_acceleration").text = "1.5"
    ET.SubElement(dd, "min_angular_acceleration").text = "-6.0"
    ET.SubElement(dd, "max_angular_acceleration").text = "6.0"
    ET.SubElement(dd, "min_linear_velocity").text = f"{-MAX_LINEAR_VEL}"
    ET.SubElement(dd, "max_linear_velocity").text = f"{MAX_LINEAR_VEL}"
    ET.SubElement(dd, "min_angular_velocity").text = f"{-MAX_ANGULAR_VEL}"
    ET.SubElement(dd, "max_angular_velocity").text = f"{MAX_ANGULAR_VEL}"
    ET.SubElement(dd, "odom_publish_frequency").text = "30"
    ET.SubElement(dd, "topic").text = "/cmd_vel"
    ET.SubElement(dd, "odom_topic").text = "/odom"
    ET.SubElement(dd, "tf_topic").text = "/gz_tf"
    ET.SubElement(dd, "frame_id").text = "odom"
    ET.SubElement(dd, "child_frame_id").text = "base_footprint"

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
        ET.SubElement(jpc, "initial_position").text = "0.0"
        ET.SubElement(jpc, "p_gain").text = "25.0"
        ET.SubElement(jpc, "i_gain").text = "0.10"
        ET.SubElement(jpc, "d_gain").text = "0.8"

    ET.indent(robot, space="  ")
    tree.write(OUT_GZ_URDF, encoding="unicode", xml_declaration=True)
    print(f"Wrote {OUT_GZ_URDF} (DiffDrive DART-ready, 40% PWM max v={MAX_LINEAR_VEL} m/s, w={MAX_ANGULAR_VEL} rad/s)")


if __name__ == "__main__":
    main()
