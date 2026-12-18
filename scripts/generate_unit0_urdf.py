#!/usr/bin/env python3
"""
RViz2-first URDF generator for unit_0 tracked flipper rover from live Fusion 360 CAD data.

Key RViz2 Motion & Visual Features:
- Pure standard URDF (Z-up REP-103: +X forward, +Y left, +Z up) for RViz2 / robot_state_publisher / MoveIt2.
- All 4 25GA370 motors split into fixed Stator + rotating Rotor (`continuous` around +Y) with meshed gear teeth:
  * Motor_25GA_Track_R_Rotor_Joint       (mimic Track_R_Drive_Joint, -1.0x, 20T:20T spur mesh)
  * Motor_25GA_Track_L_Rotor_Joint       (mimic Track_L_Drive_Joint, -1.0x, 20T:20T spur mesh)
  * Motor_25GA_Flipper_Front_Rotor_Joint (mimic Rev_CrossShaft_Front, -1.5714x, 14T:22T spur reduction)
  * Motor_25GA_Flipper_Rear_Rotor_Joint  (mimic Rev_CrossShaft_Rear,  -1.5714x, 14T:22T spur reduction)
- All 4 main wheels + drive sleeves (1.0x mimic) and all 8 flipper sprockets (1.5x mimic) carry visible
  radial sprocket lugs/teeth so every rotating shaft, gear, and sprocket clearly animates in RViz2.
- Front & rear flipper cross-shafts (`Rev_CrossShaft_Front`, `Rev_CrossShaft_Rear`) carry 22T meshed spur gears
  and articulate both front and both rear flipper assemblies symmetrically up and down.
- Dedicated 6-DOF manipulator mount frame `arm_mount_frame` on top deck at [-0.046, 0.0, 0.151] m.
"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

MASS_JSON = Path("/home/adam/.agents/tool-calls/fusion_execute/output_call_17885670992354261012.json")
LATEST_FUSION_JSON = Path("/home/adam/.agents/tool-calls/fusion_execute/output_call_14393820294885552582.json")
OUT_URDF = Path("/home/adam/workspace/unit_0.urdf")

HALF_PI = math.pi / 2.0


def fmt(vals):
    return " ".join(f"{v:.6f}" for v in vals)


def fmt_inertia(v):
    return f"{v:.9f}"


def mat3_from_flat4(m):
    return [
        [m[0], m[1], m[2]],
        [m[4], m[5], m[6]],
        [m[8], m[9], m[10]],
    ]


def mat3_mul(A, B):
    return [
        [sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def mat3_vec(A, v):
    return [sum(A[i][j] * v[j] for j in range(3)) for i in range(3)]


def mat3_T(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def rot_to_rpy(R):
    sy = -R[2][0]
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-9:
        roll = math.atan2(R[2][1], R[2][2])
        yaw = math.atan2(R[1][0], R[0][0])
    else:
        roll = 0.0
        yaw = math.atan2(-R[0][1], R[1][1])
    return [roll, pitch, yaw]


def shift_inertia_origin_to_com(mass, com, I_orig_6):
    xx, yy, zz, xy, yz, xz = I_orig_6
    cx, cy, cz = com
    ixx = xx - mass * (cy * cy + cz * cz)
    iyy = yy - mass * (cx * cx + cz * cz)
    izz = zz - mass * (cx * cx + cy * cy)
    ixy = xy + mass * (cx * cy)
    iyz = yz + mass * (cy * cz)
    ixz = xz + mass * (cx * cz)
    return [ixx, ixy, ixz, iyy, iyz, izz]


def inertia_mat_from_6(I6):
    ixx, ixy, ixz, iyy, iyz, izz = I6
    return [
        [ixx, ixy, ixz],
        [ixy, iyy, iyz],
        [ixz, iyz, izz],
    ]


def combine_inertias(items, frame_origin):
    total_m = sum(m for m, _, _, _ in items)
    com_world = [
        sum(m * c[i] for m, c, _, _ in items) / total_m
        for i in range(3)
    ]
    com_link = [com_world[i] - frame_origin[i] for i in range(3)]
    I_tot = [[0.0] * 3 for _ in range(3)]
    for m, c_w, I_loc, R in items:
        I_w = mat3_mul(mat3_mul(R, I_loc), mat3_T(R))
        r = [c_w[i] - com_world[i] for i in range(3)]
        r2 = sum(v * v for v in r)
        for i in range(3):
            for j in range(3):
                I_tot[i][j] += I_w[i][j] + m * ((r2 if i == j else 0.0) - r[i] * r[j])
    return total_m, com_link, [
        I_tot[0][0], I_tot[0][1], I_tot[0][2],
        I_tot[1][1], I_tot[1][2], I_tot[2][2],
    ]


def add_material_defs(robot):
    materials = {
        "aluminum_satin": "0.900 0.905 0.915 1.0",
        "plastic_matte_black": "0.110 0.110 0.115 1.0",
        "chrome": "0.769 0.773 0.769 1.0",
        "steel_satin": "0.580 0.590 0.610 1.0",
        "enamel_blue": "0.188 0.231 0.588 1.0",
        "enamel_green": "0.267 0.588 0.282 1.0",
        "enamel_red": "0.769 0.208 0.153 1.0",
        "enamel_yellow": "0.910 0.678 0.137 1.0",
        "gear_brass": "0.820 0.650 0.240 1.0",
    }
    for name, rgba in materials.items():
        mat = ET.SubElement(robot, "material", {"name": name})
        ET.SubElement(mat, "color", {"rgba": rgba})


APPEARANCE_MAP = {
    "Aluminum - Satin": "aluminum_satin",
    "Plastic - Matte (Black)": "plastic_matte_black",
    "Chrome": "chrome",
    "Steel - Satin": "steel_satin",
    "Paint - Enamel Glossy (Blue)": "enamel_blue",
    "Paint - Enamel Glossy (Green)": "enamel_green",
    "Paint - Enamel Glossy (Red)": "enamel_red",
    "Paint - Enamel Glossy (Yellow)": "enamel_yellow",
}


def add_inertial(link_el, mass, com_xyz, I6):
    iner = ET.SubElement(link_el, "inertial")
    ET.SubElement(iner, "origin", {"xyz": fmt(com_xyz), "rpy": "0 0 0"})
    ET.SubElement(iner, "mass", {"value": f"{mass:.6f}"})
    ixx, ixy, ixz, iyy, iyz, izz = I6
    ET.SubElement(iner, "inertia", {
        "ixx": fmt_inertia(ixx),
        "ixy": fmt_inertia(ixy),
        "ixz": fmt_inertia(ixz),
        "iyy": fmt_inertia(iyy),
        "iyz": fmt_inertia(iyz),
        "izz": fmt_inertia(izz),
    })


def add_visual_box(link_el, xyz, rpy, size, mat_name, name=None):
    attrs = {"name": name} if name else {}
    vis = ET.SubElement(link_el, "visual", attrs)
    ET.SubElement(vis, "origin", {"xyz": fmt(xyz), "rpy": fmt(rpy)})
    geom = ET.SubElement(vis, "geometry")
    ET.SubElement(geom, "box", {"size": fmt(size)})
    ET.SubElement(vis, "material", {"name": mat_name})


def add_visual_cyl(link_el, xyz, rpy, radius, length, mat_name, name=None):
    attrs = {"name": name} if name else {}
    vis = ET.SubElement(link_el, "visual", attrs)
    ET.SubElement(vis, "origin", {"xyz": fmt(xyz), "rpy": fmt(rpy)})
    geom = ET.SubElement(vis, "geometry")
    ET.SubElement(geom, "cylinder", {"radius": f"{radius:.6f}", "length": f"{length:.6f}"})
    ET.SubElement(vis, "material", {"name": mat_name})


def add_collision_box(link_el, xyz, rpy, size):
    col = ET.SubElement(link_el, "collision")
    ET.SubElement(col, "origin", {"xyz": fmt(xyz), "rpy": fmt(rpy)})
    geom = ET.SubElement(col, "geometry")
    ET.SubElement(geom, "box", {"size": fmt(size)})


def add_collision_cyl(link_el, xyz, rpy, radius, length):
    col = ET.SubElement(link_el, "collision")
    ET.SubElement(col, "origin", {"xyz": fmt(xyz), "rpy": fmt(rpy)})
    geom = ET.SubElement(col, "geometry")
    ET.SubElement(geom, "cylinder", {"radius": f"{radius:.6f}", "length": f"{length:.6f}"})


def add_toothed_gear_visual(link_el, center_xyz, num_teeth, r_pitch, addendum, dedendum, width_y, phase_rad, mat_name, name_prefix):
    """Emit root cylinder + radial tooth lugs + index stripe so gear rotation is crisp in RViz2."""
    cx, cy, cz = center_xyz
    r_root = r_pitch - dedendum
    tooth_h = addendum + dedendum
    tooth_w = 0.45 * (2.0 * math.pi * r_pitch / num_teeth)
    r_mid = r_root + 0.5 * tooth_h

    add_visual_cyl(link_el, (cx, cy, cz), (HALF_PI, 0.0, 0.0), r_root, width_y, mat_name, name=f"{name_prefix}_Root")
    for i in range(num_teeth):
        ang = phase_rad + i * (2.0 * math.pi / num_teeth)
        tx = cx + r_mid * math.cos(ang)
        tz = cz + r_mid * math.sin(ang)
        t_mat = "enamel_yellow" if i == 0 else mat_name
        add_visual_box(link_el, (tx, cy, tz), (0.0, -ang, 0.0), (tooth_h, width_y, tooth_w), t_mat, name=f"{name_prefix}_T{i+1}")


def add_sprocket_lugs(link_el, center_xyz, radius, width_y, num_lugs, lug_thick, lug_height, name_prefix):
    """Add radial sprocket teeth/lugs + 1 index bar so wheel rotation is clearly visible in RViz2."""
    cx, cy, cz = center_xyz
    for i in range(num_lugs):
        ang = i * (2.0 * math.pi / num_lugs)
        lx = cx + radius * math.cos(ang)
        lz = cz + radius * math.sin(ang)
        mat = "enamel_yellow" if i == 0 else "steel_satin"
        add_visual_box(link_el, (lx, cy, lz), (0.0, -ang, 0.0), (lug_height, width_y, lug_thick), mat, name=f"{name_prefix}_Lug{i+1}")


def add_joint(robot, name, jtype, parent, child, xyz, rpy=(0.0, 0.0, 0.0),
              axis=None, limit=None, dynamics=None, mimic=None):
    j = ET.SubElement(robot, "joint", {"name": name, "type": jtype})
    ET.SubElement(j, "parent", {"link": parent})
    ET.SubElement(j, "child", {"link": child})
    ET.SubElement(j, "origin", {"xyz": fmt(xyz), "rpy": fmt(rpy)})
    if axis is not None:
        ET.SubElement(j, "axis", {"xyz": f"{axis[0]:.0f} {axis[1]:.0f} {axis[2]:.0f}"})
    if limit is not None:
        ET.SubElement(j, "limit", {
            "lower": f"{limit[0]:.6f}",
            "upper": f"{limit[1]:.6f}",
            "effort": f"{limit[2]:.1f}",
            "velocity": f"{limit[3]:.1f}",
        })
    if dynamics is not None:
        ET.SubElement(j, "dynamics", {
            "damping": f"{dynamics[0]:.3f}",
            "friction": f"{dynamics[1]:.3f}",
        })
    if mimic is not None:
        ET.SubElement(j, "mimic", {
            "joint": mimic[0],
            "multiplier": f"{mimic[1]:.6f}",
            "offset": f"{mimic[2]:.6f}",
        })
    return j


def emit_tslot_2020_visual(link_el, body, mat_name):
    """Emit a slotted 20x20 mm T-slot visual (inner core + 4 corner ribs) for authentic RViz2 rendering."""
    bmin = body["bbox_min_m"]
    bmax = body["bbox_max_m"]
    sz = [bmax[i] - bmin[i] for i in range(3)]
    ctr = [0.5 * (bmax[i] + bmin[i]) for i in range(3)]
    bname = body["name"]

    # Determine extrusion axis (longest dimension)
    if sz[0] > 0.025:
        axis = 0
    elif sz[1] > 0.025:
        axis = 1
    else:
        axis = 2

    if abs(sz[(axis + 1) % 3] - 0.020) > 0.002 or abs(sz[(axis + 2) % 3] - 0.020) > 0.002:
        add_visual_box(link_el, ctr, (0.0, 0.0, 0.0), sz, mat_name, name=bname)
        return

    length = sz[axis]
    core_sz = [0.011, 0.011, 0.011]
    core_sz[axis] = length
    add_visual_box(link_el, ctr, (0.0, 0.0, 0.0), core_sz, mat_name, name=f"{bname}_Core")

    rib_sz = [0.0065, 0.0065, 0.0065]
    rib_sz[axis] = length
    off = 0.00675
    u_ax = (axis + 1) % 3
    v_ax = (axis + 2) % 3
    idx = 0
    for su in (-1.0, 1.0):
        for sv in (-1.0, 1.0):
            idx += 1
            rc = list(ctr)
            rc[u_ax] += su * off
            rc[v_ax] += sv * off
            add_visual_box(link_el, rc, (0.0, 0.0, 0.0), rib_sz, mat_name, name=f"{bname}_R{idx}")


def emit_body_visual(link_el, body, link_origin, cyl_specs, tslot_prefix=False):
    bmin = body["bbox_min_m"]
    bmax = body["bbox_max_m"]
    size = [bmax[i] - bmin[i] for i in range(3)]
    ctr = [0.5 * (bmax[i] + bmin[i]) - link_origin[i] for i in range(3)]
    mat = APPEARANCE_MAP.get(body.get("appearance_name"), "plastic_matte_black")
    bname = body["name"]

    if tslot_prefix and bname.startswith(("Rail_", "Cross_", "Post_")):
        emit_tslot_2020_visual(link_el, body, mat)
        return

    if bname in cyl_specs:
        axis_char, radius, length = cyl_specs[bname]
        if axis_char == "x":
            rpy = (0.0, HALF_PI, 0.0)
            if length is None:
                length = size[0]
        elif axis_char == "y":
            rpy = (HALF_PI, 0.0, 0.0)
            if length is None:
                length = size[1]
        else:
            rpy = (0.0, 0.0, 0.0)
            if length is None:
                length = size[2]
        add_visual_cyl(link_el, ctr, rpy, radius, length, mat, name=bname)
    else:
        add_visual_box(link_el, ctr, (0.0, 0.0, 0.0), size, mat, name=bname)


CYL_SPECS = {
    "LiDAR_MotorBody": ("z", 0.033, 0.016),
    "LiDAR_Ring": ("z", 0.0335, 0.002),
    "LiDAR_Turret": ("z", 0.032, 0.017),
    "LiDAR_Lens_Rx": ("x", 0.005, 0.0012),
    "LiDAR_Lens_Tx": ("x", 0.004, 0.0012),
    "LiDAR_TopCap": ("z", 0.0322, 0.002),
    "DepthCam_IR_Left": ("x", 0.0055, 0.0006),
    "DepthCam_IR_Proj": ("x", 0.0035, 0.0006),
    "DepthCam_IR_Right": ("x", 0.0055, 0.0006),
    "DepthCam_RGB_Lens": ("x", 0.0042, 0.0006),
    "IBT2_1_Cap": ("z", 0.0035, 0.0124),
    "IBT2_2_Cap": ("z", 0.0035, 0.0124),
    "Buck_Standoff_3.45_-2.4": ("z", 0.0014, 0.002),
    "Buck_Standoff_7.55_-2.4": ("z", 0.0014, 0.002),
    "Buck_Standoff_3.45_-0.5": ("z", 0.0014, 0.002),
    "Buck_Standoff_7.55_-0.5": ("z", 0.0014, 0.002),
    "Buck_Cap_In": ("z", 0.0032, 0.0094),
    "Buck_Cap_Out": ("z", 0.0032, 0.0094),
    "Buck_Inductor": ("z", 0.0045, 0.0089),
    "Pico_Standoff_3.25_0.6": ("z", 0.0014, 0.002),
    "Pico_Standoff_7.75_0.6": ("z", 0.0014, 0.002),
    "Pico_Standoff_3.25_2.3": ("z", 0.0014, 0.002),
    "Pico_Standoff_7.75_2.3": ("z", 0.0014, 0.002),
    "Pi5_Standoff_-0.2_-2.45": ("z", 0.002, 0.003),
    "Pi5_Standoff_-0.2_2.45": ("z", 0.002, 0.003),
    "Pi5_Standoff_5.6_-2.45": ("z", 0.002, 0.003),
    "Pi5_Standoff_5.6_2.45": ("z", 0.002, 0.003),
    "AxleBearing_FR": ("y", 0.010, 0.0077),
    "AxleBearing_RR": ("y", 0.010, 0.0077),
    "AxleBearing_FL": ("y", 0.010, 0.0077),
    "AxleBearing_RL": ("y", 0.010, 0.0077),
    "Arm_Turret_Flange": ("z", 0.040, 0.004),
}

for k in range(1, 7):
    CYL_SPECS[f"Arm_Mount_Boss_{k}"] = ("z", 0.0032, 0.002)

for m_prefix in [
    "Motor_25GA_Track_R",
    "Motor_25GA_Track_L",
    "Motor_25GA_Flipper_Front",
    "Motor_25GA_Flipper_Rear",
]:
    CYL_SPECS[f"{m_prefix}_Gearbox"] = ("y", 0.0125, 0.0192)
    CYL_SPECS[f"{m_prefix}_Can"] = ("y", 0.0122, 0.0278)
    CYL_SPECS[f"{m_prefix}_Endcap"] = ("y", 0.0120, 0.0020)
    CYL_SPECS[f"{m_prefix}_Bushing"] = ("y", 0.0035, 0.0025)
    CYL_SPECS[f"{m_prefix}_Shaft"] = ("y", 0.0020, 0.0120)


def main():
    mass_data = json.loads(json.loads(MASS_JSON.read_text())["stdout"])
    latest = json.loads(json.loads(LATEST_FUSION_JSON.read_text())["stdout"])

    occs_by_name = {o["occ_name"]: o for o in mass_data["occs"]}
    hull_frame = latest["hull_frame"]
    hull_subs = latest["hull_subs"]
    ext = latest["ext"]
    main_treads = latest["main_treads"]
    flipper_treads = latest["flipper_treads"]

    robot = ET.Element("robot", {"name": "unit_0"})
    add_material_defs(robot)

    # -----------------------------------------------------------------------
    # 1. base_footprint -> base_link (20x20 T-slot chassis + 6-DOF arm mount)
    # -----------------------------------------------------------------------
    ET.SubElement(robot, "link", {"name": "base_footprint"})
    add_joint(robot, "base_joint", "fixed", "base_footprint", "base_link", (0.0, 0.0, -0.0075))

    base_link = ET.SubElement(robot, "link", {"name": "base_link"})
    h_I6 = shift_inertia_origin_to_com(hull_frame["mass_kg"], hull_frame["com_m"], hull_frame["inertia_origin_kg_m2"])
    add_inertial(base_link, hull_frame["mass_kg"], hull_frame["com_m"], h_I6)

    for b in hull_frame["bodies"]:
        emit_body_visual(base_link, b, (0.0, 0.0, 0.0), CYL_SPECS, tslot_prefix=True)

    add_collision_box(base_link, (0.0, 0.0, 0.05275), (0.0, 0.0, 0.0), (0.200, 0.098, 0.0515))
    add_collision_box(base_link, (0.0, 0.0, 0.11075), (0.0, 0.0, 0.0), (0.200, 0.216, 0.0645))
    add_collision_box(base_link, (0.098, 0.0, 0.0955), (0.0, 0.0, 0.0), (0.008, 0.060, 0.014))
    add_collision_box(base_link, (0.058, 0.0, 0.1445), (0.0, 0.0, 0.0), (0.084, 0.084, 0.003))
    add_collision_box(base_link, (-0.045, 0.0, 0.145), (0.0, 0.0, 0.0), (0.110, 0.140, 0.004))
    add_collision_cyl(base_link, (-0.046, 0.0, 0.149), (0.0, 0.0, 0.0), 0.040, 0.004)

    ET.SubElement(robot, "link", {"name": "arm_mount_frame"})
    add_joint(robot, "arm_mount_joint", "fixed", "base_link", "arm_mount_frame", (-0.046, 0.0, 0.151))

    # -----------------------------------------------------------------------
    # 2. 4x 25GA370 Motors split into Fixed Stators + Rotating Rotors/Shafts/Toothed Pinions
    # -----------------------------------------------------------------------
    MOTOR_SPLIT = [
        # (occ_name, prefix, stator_link, fix_joint, rotor_link, rotor_joint, origin, sy, mimic_joint, mimic_mult, gear_spec)
        ("Motor_775_Track_R:1", "Motor_25GA_Track_R",
         "motor_25ga_track_r_stator_link", "Fix_Motor_25GA_Track_R",
         "motor_25ga_track_r_rotor_link", "Motor_25GA_Track_R_Rotor_Joint",
         (0.0390, 0.0, 0.042), -1.0, "Track_R_Drive_Joint", -1.0,
         (20, 0.0130, 0.0010, 0.00125, -0.0295, 0.0)),
        ("Motor_775_Track_L:1", "Motor_25GA_Track_L",
         "motor_25ga_track_l_stator_link", "Fix_Motor_25GA_Track_L",
         "motor_25ga_track_l_rotor_link", "Motor_25GA_Track_L_Rotor_Joint",
         (-0.0390, 0.0, 0.042), 1.0, "Track_L_Drive_Joint", -1.0,
         (20, 0.0130, 0.0010, 0.00125, 0.0295, 0.0)),
        ("Motor_775_Flipper_Front:1", "Motor_25GA_Flipper_Front",
         "motor_25ga_flipper_front_stator_link", "Fix_Motor_25GA_Flipper_Front",
         "motor_25ga_flipper_front_rotor_link", "Motor_25GA_Flipper_Front_Rotor_Joint",
         (0.0875, 0.0, 0.042), 1.0, "Rev_CrossShaft_Front", -22.0 / 14.0,
         (14, 0.00875, 0.0009, 0.00115, 0.0295, 0.0)),
        ("Motor_775_Flipper_Rear:1", "Motor_25GA_Flipper_Rear",
         "motor_25ga_flipper_rear_stator_link", "Fix_Motor_25GA_Flipper_Rear",
         "motor_25ga_flipper_rear_rotor_link", "Motor_25GA_Flipper_Rear_Rotor_Joint",
         (-0.0875, 0.0, 0.042), -1.0, "Rev_CrossShaft_Rear", -22.0 / 14.0,
         (14, 0.00875, 0.0009, 0.00115, -0.0295, 0.0)),
    ]

    for occ_name, prefix, s_link_n, fix_jn, r_link_n, rot_jn, origin, sy, m_joint, m_mult, gspec in MOTOR_SPLIT:
        sp = hull_subs[occ_name]
        rotor_mass = 0.015
        stator_mass = max(0.05, sp["mass_kg"] - rotor_mass)
        I6_tot = shift_inertia_origin_to_com(sp["mass_kg"], sp["com_m"], sp["inertia_origin_kg_m2"])
        com_rel = [sp["com_m"][i] - origin[i] for i in range(3)]

        # Stator link (fixed)
        s_link = ET.SubElement(robot, "link", {"name": s_link_n})
        add_inertial(s_link, stator_mass, com_rel, I6_tot)
        for b in sp["bodies"]:
            if b["name"].endswith(("_Shaft", "_PinionGear")):
                continue
            emit_body_visual(s_link, b, origin, CYL_SPECS)
        bmins = [min(b["bbox_min_m"][i] for b in sp["bodies"]) for i in range(3)]
        bmaxs = [max(b["bbox_max_m"][i] for b in sp["bodies"]) for i in range(3)]
        col_sz = [bmaxs[i] - bmins[i] for i in range(3)]
        col_ctr = [0.5 * (bmaxs[i] + bmins[i]) - origin[i] for i in range(3)]
        add_collision_box(s_link, col_ctr, (0.0, 0.0, 0.0), col_sz)
        add_joint(robot, fix_jn, "fixed", "base_link", s_link_n, origin)

        # Rotor link (continuous around Y with toothed pinion gear & spinning shaft marker)
        r_link = ET.SubElement(robot, "link", {"name": r_link_n})
        n_t, rp, add_m, ded_m, gy_ctr, g_ph = gspec
        add_inertial(r_link, rotor_mass, (0.0, gy_ctr, 0.0), [1.5e-6, 0.0, 0.0, 2.0e-6, 0.0, 1.5e-6])
        shaft_y = sy * 0.031
        add_visual_cyl(r_link, (0.0, shaft_y, 0.0), (HALF_PI, 0.0, 0.0), 0.0020, 0.0120, "chrome", name=f"{prefix}_Shaft")
        add_visual_box(r_link, (0.0, shaft_y, 0.0022), (0.0, 0.0, 0.0), (0.0012, 0.0120, 0.0010), "enamel_yellow", name=f"{prefix}_Shaft_Key")
        add_toothed_gear_visual(r_link, (0.0, gy_ctr, 0.0), n_t, rp, add_m, ded_m, 0.0070, g_ph, "gear_brass", f"{prefix}_Pinion")
        add_collision_cyl(r_link, (0.0, gy_ctr, 0.0), (HALF_PI, 0.0, 0.0), rp + add_m, 0.0070)
        add_joint(
            robot, rot_jn, "continuous", s_link_n, r_link_n, (0.0, 0.0, 0.0),
            axis=(0, 1, 0), dynamics=(0.01, 0.02), mimic=(m_joint, m_mult, 0.0),
        )

    # -----------------------------------------------------------------------
    # 2b. Electronics & Sensors on Wide Deck
    # -----------------------------------------------------------------------
    ELEC_CONFIGS = [
        ("IBT2_MotorController_1:1", "ibt2_1_link",         "Fix_IBT2_1",         (-0.040, -0.060,  0.094)),
        ("IBT2_MotorController_2:1", "ibt2_2_link",         "Fix_IBT2_2",         (0.040,  -0.060,  0.094)),
        ("Buck_Converter:1",         "buck_converter_link", "Fix_Buck_Converter", (-0.030,  0.0615, 0.0858)),
        ("Raspberry_Pi_Pico:1",      "pico_link",           "Fix_Pico",           (0.040,   0.0625, 0.0856)),
        ("Battery_3S_Pack:1",        "battery_3s_link",     "Fix_Battery_3S",     (-0.0465, 0.004,  0.093)),
        ("Raspberry_Pi_5:1",         "pi5_link",            "Fix_Pi5",            (0.039,   0.004,  0.0868)),
        ("Depth_Camera:1",           "depth_camera_link",   "Fix_Depth_Camera",   (0.114,   0.0,    0.0955)),
        ("LiDAR_System:1",           "lidar_link",          "Fix_LiDAR",          (0.058,   0.0,    0.1460)),
    ]

    for occ_name, link_name, joint_name, origin in ELEC_CONFIGS:
        sp = hull_subs[occ_name]
        link_el = ET.SubElement(robot, "link", {"name": link_name})
        I6 = shift_inertia_origin_to_com(sp["mass_kg"], sp["com_m"], sp["inertia_origin_kg_m2"])
        com_rel = [sp["com_m"][i] - origin[i] for i in range(3)]
        add_inertial(link_el, sp["mass_kg"], com_rel, I6)

        bodies = sp["bodies"]
        for b in bodies:
            emit_body_visual(link_el, b, origin, CYL_SPECS)

        bmins = [min(b["bbox_min_m"][i] for b in bodies) for i in range(3)]
        bmaxs = [max(b["bbox_max_m"][i] for b in bodies) for i in range(3)]
        col_sz = [bmaxs[i] - bmins[i] for i in range(3)]
        col_ctr = [0.5 * (bmaxs[i] + bmins[i]) - origin[i] for i in range(3)]
        add_collision_box(link_el, col_ctr, (0.0, 0.0, 0.0), col_sz)
        add_joint(robot, joint_name, "fixed", "base_link", link_name, origin)

    ET.SubElement(robot, "link", {"name": "depth_camera_optical_frame"})
    add_joint(
        robot, "depth_camera_optical_joint", "fixed",
        "depth_camera_link", "depth_camera_optical_frame",
        (0.0135, 0.031, 0.0), (-HALF_PI, 0.0, -HALF_PI),
    )

    ET.SubElement(robot, "link", {"name": "lidar_scan_frame"})
    add_joint(
        robot, "lidar_scan_joint", "fixed",
        "lidar_link", "lidar_scan_frame",
        (0.0, 0.0, 0.0325), (0.0, 0.0, 0.0),
    )

    # -----------------------------------------------------------------------
    # 2c. Virtual Continuous Track Drive Joints (master RViz2 track drivers)
    # -----------------------------------------------------------------------
    for side_tag, y_center in [("R", -0.08), ("L", 0.08)]:
        ET.SubElement(robot, "link", {"name": f"Track_{side_tag}_Drive_Frame"})
        add_joint(
            robot, f"Track_{side_tag}_Drive_Joint", "continuous",
            "base_link", f"Track_{side_tag}_Drive_Frame",
            (0.0, y_center, 0.042), axis=(0, 1, 0), dynamics=(0.05, 0.1),
        )

    # -----------------------------------------------------------------------
    # 3. Main Track Belts (Track_R_1, Track_L_1) — 200mm length (90 treads)
    # -----------------------------------------------------------------------
    tm_pp = occs_by_name["TreadLink_Main:2"]
    tm_mass = tm_pp["mass_kg"]
    tm_pos2 = (-0.05, -0.08, 0.012)
    tm_com_w = [v * 0.01 for v in tm_pp["com_cm"]]
    tm_com_loc = [tm_com_w[i] - tm_pos2[i] for i in range(3)]
    tm_I_loc = inertia_mat_from_6(
        shift_inertia_origin_to_com(tm_mass, tm_com_w, tm_pp["inertia_origin_kg_m2"])
    )
    tm_body_ctr_loc = (0.0, 0.0, -0.001)
    tm_body_size = (0.008, 0.058, 0.007)

    for side_tag, y_center, joint_name, link_name in [
        ("R", -0.08, "Fix_Track_R", "Track_R_1"),
        ("L", 0.08, "Fix_Track_L", "Track_L_1"),
    ]:
        origin = (0.0, y_center, 0.042)
        side_treads = [o for o in main_treads if abs(o["transform"][7] * 0.01 - y_center) < 0.01]
        assert len(side_treads) == 45
        t_link = ET.SubElement(robot, "link", {"name": link_name})

        inert_items = []
        for idx, tr in enumerate(side_treads):
            t = tr["transform"]
            R = mat3_from_flat4(t)
            p_w = [t[3] * 0.01, t[7] * 0.01, t[11] * 0.01]
            rpy = rot_to_rpy(R)
            ctr_offset = mat3_vec(R, tm_body_ctr_loc)
            vis_xyz = [p_w[i] + ctr_offset[i] - origin[i] for i in range(3)]
            add_visual_box(t_link, vis_xyz, rpy, tm_body_size, "steel_satin", name=f"TreadLink_Main_{side_tag}_{idx+1}")

            com_offset = mat3_vec(R, tm_com_loc)
            com_w = [p_w[i] + com_offset[i] for i in range(3)]
            inert_items.append((tm_mass, com_w, tm_I_loc, R))

        tot_m, com_link, I6 = combine_inertias(inert_items, origin)
        add_inertial(t_link, tot_m, com_link, I6)
        add_collision_box(t_link, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.130, 0.058, 0.069))
        add_collision_cyl(t_link, (0.065, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0345, 0.058)
        add_collision_cyl(t_link, (-0.065, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0345, 0.058)
        add_joint(robot, joint_name, "fixed", "base_link", link_name, origin)

    # -----------------------------------------------------------------------
    # 4. Main Drive Wheels (with visible sprocket teeth) + Coaxial Drive Sleeves + Toothed 20T Gears
    # -----------------------------------------------------------------------
    WHEEL_CONFIGS = [
        ("Wheel_Front_R:1", "Wheel_Front_R_1", "Rev_Wheel_Front_R", "Track_R_Drive_Joint", (0.065, -0.08, 0.042),
         "Drive_Sleeve_FR:1", "Drive_Sleeve_FR_1", "Fix_Drive_Sleeve_FR", (0.065, -0.07425, 0.042), 0.0975, -0.0295),
        ("Wheel_Rear_R:1", "Wheel_Rear_R_1", "Rev_Wheel_Rear_R", "Track_R_Drive_Joint", (-0.065, -0.08, 0.042),
         "Drive_Sleeve_RR:1", "Drive_Sleeve_RR_1", "Fix_Drive_Sleeve_RR", (-0.065, -0.07875, 0.042), 0.0885, None),
        ("Wheel_Front_L:1", "Wheel_Front_L_1", "Rev_Wheel_Front_L", "Track_L_Drive_Joint", (0.065, 0.08, 0.042),
         "Drive_Sleeve_FL:1", "Drive_Sleeve_FL_1", "Fix_Drive_Sleeve_FL", (0.065, 0.07875, 0.042), 0.0885, None),
        ("Wheel_Rear_L:1", "Wheel_Rear_L_1", "Rev_Wheel_Rear_L", "Track_L_Drive_Joint", (-0.065, 0.08, 0.042),
         "Drive_Sleeve_RL:1", "Drive_Sleeve_RL_1", "Fix_Drive_Sleeve_RL", (-0.065, 0.07425, 0.042), 0.0975, 0.0295),
    ]

    for w_occ, w_link_name, w_jname, drive_j, w_orig, ds_occ, ds_link_name, ds_jname, ds_orig, ds_len, gear_y in WHEEL_CONFIGS:
        wp = ext[w_occ]
        w_I6 = shift_inertia_origin_to_com(wp["mass_kg"], wp["com_m"], wp["inertia_origin_kg_m2"])
        w_com_rel = [wp["com_m"][i] - w_orig[i] for i in range(3)]

        w_link = ET.SubElement(robot, "link", {"name": w_link_name})
        add_inertial(w_link, wp["mass_kg"], w_com_rel, w_I6)
        add_visual_cyl(w_link, (0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0275, 0.056, "plastic_matte_black", name=w_link_name)
        add_sprocket_lugs(w_link, (0.0, 0.0, 0.0), 0.0295, 0.054, 12, 0.0040, 0.0040, w_link_name)
        add_collision_cyl(w_link, (0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0295, 0.056)
        add_joint(
            robot, w_jname, "continuous", "base_link", w_link_name, w_orig,
            axis=(0, 1, 0), dynamics=(0.05, 0.1), mimic=(drive_j, 1.0, 0.0),
        )

        dsp = ext[ds_occ]
        ds_I6 = shift_inertia_origin_to_com(dsp["mass_kg"], dsp["com_m"], dsp["inertia_origin_kg_m2"])
        ds_com_rel = [dsp["com_m"][i] - ds_orig[i] for i in range(3)]
        ds_rel_origin = [ds_orig[i] - w_orig[i] for i in range(3)]

        ds_link = ET.SubElement(robot, "link", {"name": ds_link_name})
        add_inertial(ds_link, dsp["mass_kg"], ds_com_rel, ds_I6)

        ds_cyl = {
            f"{ds_link_name[:-2]}_Body": ("y", 0.0070, ds_len),
            f"{ds_link_name[:-2]}_Body_CouplerCollar": ("y", 0.0100, 0.0040),
        }
        for b in dsp["bodies"]:
            if b["name"].startswith("Gear_Track_"):
                gy_rel = gear_y - ds_orig[1]
                add_toothed_gear_visual(ds_link, (0.0, gy_rel, 0.0), 20, 0.0130, 0.0010, 0.00125, 0.0070, math.pi / 20.0, "aluminum_satin", b["name"])
            else:
                emit_body_visual(ds_link, b, ds_orig, ds_cyl)
        add_collision_cyl(ds_link, (0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0070, ds_len)
        add_joint(robot, ds_jname, "fixed", w_link_name, ds_link_name, ds_rel_origin)

    # -----------------------------------------------------------------------
    # 5. Flipper Cross-Shafts (+ 22T Toothed Gears), Flippers, Flipper Tracks, Sprockets
    # -----------------------------------------------------------------------
    tf_pp = occs_by_name["TreadLink_Flipper:2"]
    tf_mass = tf_pp["mass_kg"]
    tf_pos2 = (0.05, -0.1275, 0.022)
    tf_com_w = [v * 0.01 for v in tf_pp["com_cm"]]
    tf_com_loc = [tf_com_w[i] - tf_pos2[i] for i in range(3)]
    tf_I_loc = inertia_mat_from_6(
        shift_inertia_origin_to_com(tf_mass, tf_com_w, tf_pp["inertia_origin_kg_m2"])
    )
    tf_body_ctr_loc = (0.0, 0.0, -0.001)
    tf_body_size = (0.0072, 0.033, 0.007)

    flipper_treads = latest["flipper_treads"]

    fw_pp = occs_by_name["Flipper_Wheel:2"]
    fw_mass = fw_pp["mass_kg"]
    fw_pos2 = (0.14873577, -0.1275, 0.042)
    fw_com_w = [v * 0.01 for v in fw_pp["com_cm"]]
    fw_com_loc = [fw_com_w[i] - fw_pos2[i] for i in range(3)]
    fw_I6_loc = shift_inertia_origin_to_com(fw_mass, fw_com_w, fw_pp["inertia_origin_kg_m2"])

    CROSS_SHAFTS = [
        {
            "occ": "Flipper_CrossShaft_Front:1",
            "link": "Flipper_CrossShaft_Front_1",
            "jname": "Rev_CrossShaft_Front",
            "origin": (0.065, 0.0, 0.042),
            "gear_y": 0.0295,
            "limit": (-1.570796, 1.047198, 100.0, 3.0),
            "flippers": [
                {
                    "tag": "FR", "occ": "Flipper_Front_R:1", "link": "Flipper_Front_R_1",
                    "jname": "Fix_ToShaft_Flipper_Front_R", "drive_joint": "Track_R_Drive_Joint",
                    "y_world": -0.1275, "sign_x": 1.0,
                    "inner_wheel": ("Flipper_Wheel_3", "Rev_Flipper_Wheel_FR_Inner"),
                    "outer_wheel": ("Flipper_Wheel_2", "Rev_Flipper_Wheel_FR_Outer"),
                },
                {
                    "tag": "FL", "occ": "Flipper_Front_L:1", "link": "Flipper_Front_L_1",
                    "jname": "Fix_ToShaft_Flipper_Front_L", "drive_joint": "Track_L_Drive_Joint",
                    "y_world": 0.1275, "sign_x": 1.0,
                    "inner_wheel": ("Flipper_Wheel_7", "Rev_Flipper_Wheel_FL_Inner"),
                    "outer_wheel": ("Flipper_Wheel_6", "Rev_Flipper_Wheel_FL_Outer"),
                },
            ],
        },
        {
            "occ": "Flipper_CrossShaft_Rear:1",
            "link": "Flipper_CrossShaft_Rear_1",
            "jname": "Rev_CrossShaft_Rear",
            "origin": (-0.065, 0.0, 0.042),
            "gear_y": -0.0295,
            "limit": (-1.047198, 1.570796, 100.0, 3.0),
            "flippers": [
                {
                    "tag": "RR", "occ": "Flipper_Rear_R:1", "link": "Flipper_Rear_R_1",
                    "jname": "Fix_ToShaft_Flipper_Rear_R", "drive_joint": "Track_R_Drive_Joint",
                    "y_world": -0.1275, "sign_x": -1.0,
                    "inner_wheel": ("Flipper_Wheel_4", "Rev_Flipper_Wheel_RR_Inner"),
                    "outer_wheel": ("Flipper_Wheel_5", "Rev_Flipper_Wheel_RR_Outer"),
                },
                {
                    "tag": "RL", "occ": "Flipper_Rear_L:1", "link": "Flipper_Rear_L_1",
                    "jname": "Fix_ToShaft_Flipper_Rear_L", "drive_joint": "Track_L_Drive_Joint",
                    "y_world": 0.1275, "sign_x": -1.0,
                    "inner_wheel": ("Flipper_Wheel_8", "Rev_Flipper_Wheel_RL_Inner"),
                    "outer_wheel": ("Flipper_Wheel_9", "Rev_Flipper_Wheel_RL_Outer"),
                },
            ],
        },
    ]

    ARM_LEN = 0.098736

    for cs in CROSS_SHAFTS:
        csp = ext[cs["occ"]]
        cs_orig = cs["origin"]
        cs_I6 = shift_inertia_origin_to_com(csp["mass_kg"], csp["com_m"], csp["inertia_origin_kg_m2"])
        cs_com_rel = [csp["com_m"][i] - cs_orig[i] for i in range(3)]

        cs_link = ET.SubElement(robot, "link", {"name": cs["link"]})
        add_inertial(cs_link, csp["mass_kg"], cs_com_rel, cs_I6)

        cs_cyl = {
            "CrossShaft_Front_Body": ("y", 0.0040, 0.2914),
            "CrossShaft_Rear_Body": ("y", 0.0040, 0.2914),
        }
        for b in csp["bodies"]:
            if b["name"].startswith("Gear_Flipper_"):
                add_toothed_gear_visual(cs_link, (0.0, cs["gear_y"], 0.0), 22, 0.01375, 0.0009, 0.00115, 0.0070, math.pi / 22.0, "aluminum_satin", b["name"])
            else:
                emit_body_visual(cs_link, b, cs_orig, cs_cyl)
        add_collision_cyl(cs_link, (0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0040, 0.2914)
        add_joint(
            robot, cs["jname"], "revolute", "base_link", cs["link"],
            cs_orig, axis=(0, 1, 0), limit=cs["limit"], dynamics=(0.2, 0.1),
        )

        for fl in cs["flippers"]:
            fl_orig = (cs_orig[0], fl["y_world"], cs_orig[2])
            fl_rel_to_cs = (0.0, fl["y_world"] - cs_orig[1], 0.0)
            flp = ext[fl["occ"]]
            fl_I6 = shift_inertia_origin_to_com(flp["mass_kg"], flp["com_m"], flp["inertia_origin_kg_m2"])
            fl_com_rel = [flp["com_m"][i] - fl_orig[i] for i in range(3)]

            sx = fl["sign_x"]
            fl_link = ET.SubElement(robot, "link", {"name": fl["link"]})
            add_inertial(fl_link, flp["mass_kg"], fl_com_rel, fl_I6)
            add_visual_box(fl_link, (sx * 0.5 * ARM_LEN, 0.0, 0.0), (0.0, 0.0, 0.0), (ARM_LEN, 0.006, 0.033), "plastic_matte_black", name=f"FlipperFrame_{fl['tag']}_Bar")
            add_visual_cyl(fl_link, (0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0165, 0.006, "plastic_matte_black", name=f"FlipperFrame_{fl['tag']}_InnerCap")
            add_visual_cyl(fl_link, (sx * ARM_LEN, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0165, 0.006, "plastic_matte_black", name=f"FlipperFrame_{fl['tag']}_OuterCap")
            add_visual_cyl(fl_link, (sx * ARM_LEN, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0078, 0.0364, "chrome", name=f"FlipperShaft_Outer_{fl['tag']}")
            hub_y_rel = (0.1381 - 0.1275) if fl["y_world"] > 0 else (-0.1381 - (-0.1275))
            add_visual_cyl(fl_link, (0.0, hub_y_rel, 0.0), (HALF_PI, 0.0, 0.0), 0.0085, 0.0152, "steel_satin", name=f"FlipperShaft_ClampHub_{fl['tag']}")
            add_collision_box(fl_link, (sx * 0.5 * ARM_LEN, 0.0, 0.0), (0.0, 0.0, 0.0), (ARM_LEN + 0.033, 0.0364, 0.033))

            add_joint(robot, fl["jname"], "fixed", cs["link"], fl["link"], fl_rel_to_cs)

            ft_link_name = f"Flipper_Track_{fl['tag']}_1"
            ft_link = ET.SubElement(robot, "link", {"name": ft_link_name})
            side_ft = [
                o for o in flipper_treads
                if abs(o["transform"][7] * 0.01 - fl["y_world"]) < 0.01
                and (o["transform"][3] * 0.01 * sx) > 0.0
            ]
            assert len(side_ft) == 36

            ft_inert_items = []
            for idx, tr in enumerate(side_ft):
                t = tr["transform"]
                R = mat3_from_flat4(t)
                p_w = [t[3] * 0.01, t[7] * 0.01, t[11] * 0.01]
                rpy = rot_to_rpy(R)
                ctr_offset = mat3_vec(R, tf_body_ctr_loc)
                vis_xyz = [p_w[i] + ctr_offset[i] - fl_orig[i] for i in range(3)]
                add_visual_box(ft_link, vis_xyz, rpy, tf_body_size, "steel_satin", name=f"TreadLink_Flipper_{fl['tag']}_{idx+1}")

                com_offset = mat3_vec(R, tf_com_loc)
                com_w = [p_w[i] + com_offset[i] for i in range(3)]
                ft_inert_items.append((tf_mass, com_w, tf_I_loc, R))

            tot_m, com_link, I6 = combine_inertias(ft_inert_items, fl_orig)
            add_inertial(ft_link, tot_m, com_link, I6)
            add_collision_box(ft_link, (sx * 0.5 * ARM_LEN, 0.0, 0.0), (0.0, 0.0, 0.0), (ARM_LEN, 0.033, 0.049))
            add_collision_cyl(ft_link, (0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0245, 0.033)
            add_collision_cyl(ft_link, (sx * ARM_LEN, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.0245, 0.033)
            add_joint(robot, f"Fix_Flipper_Track_{fl['tag']}", "fixed", fl["link"], ft_link_name, (0.0, 0.0, 0.0))

            for w_pos_local, (fw_link_name, fw_jname) in [
                ((0.0, 0.0, 0.0), fl["inner_wheel"]),
                ((sx * ARM_LEN, 0.0, 0.0), fl["outer_wheel"]),
            ]:
                fw_link = ET.SubElement(robot, "link", {"name": fw_link_name})
                add_inertial(fw_link, fw_mass, fw_com_loc, fw_I6_loc)
                add_visual_cyl(fw_link, (0.0, -0.0095, 0.0), (HALF_PI, 0.0, 0.0), 0.0185, 0.011, "plastic_matte_black", name=f"{fw_link_name}_Inner")
                add_visual_cyl(fw_link, (0.0,  0.0095, 0.0), (HALF_PI, 0.0, 0.0), 0.0185, 0.011, "plastic_matte_black", name=f"{fw_link_name}_Outer")
                add_sprocket_lugs(fw_link, (0.0, -0.0095, 0.0), 0.0200, 0.010, 8, 0.0032, 0.0032, f"{fw_link_name}_In")
                add_sprocket_lugs(fw_link, (0.0,  0.0095, 0.0), 0.0200, 0.010, 8, 0.0032, 0.0032, f"{fw_link_name}_Out")
                add_collision_cyl(fw_link, (0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0), 0.020, 0.030)
                add_joint(
                    robot, fw_jname, "continuous", fl["link"], fw_link_name,
                    w_pos_local, axis=(0, 1, 0), dynamics=(0.05, 0.1),
                    mimic=(fl["drive_joint"], 1.5, 0.0),
                )

    tree = ET.ElementTree(robot)
    ET.indent(tree, space="  ")
    tree.write(OUT_URDF, encoding="unicode", xml_declaration=True)
    print(f"Wrote pure RViz2 URDF {OUT_URDF}")


if __name__ == "__main__":
    main()
