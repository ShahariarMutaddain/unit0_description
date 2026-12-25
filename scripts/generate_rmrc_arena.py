#!/usr/bin/env python3
"""
Generate the RoboCup Rescue (RMRC) 2026C Arena SDF world for Gazebo Harmonic.

Features matching the RMRC 2026C arena spec:
- Modular 2.4 m+ wooden slatted arena (X = -0.60 .. +3.40 m, Y = -0.80 .. +0.80 m)
- Blue START / END bay (X = -0.60 .. +0.60 m) with Blue OMNI target and Red Negotiate bar
- Dual-lane 15-degree incline ramps (X = +0.60 .. +2.40 m) with 10 cm high wooden K-Rails,
  Red V-shaped Pinch Point obstacles, and Green/Blue LINEAR vision targets
- Green turnaround / goal bay (X = +2.40 .. +3.40 m) with Green OMNI target & Red Negotiate bar
- Gazebo Harmonic physics, lighting, and ogre2 sensors system
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_SDF = Path(__file__).resolve().parent.parent / "worlds" / "rmrc_2026_arena.sdf"

COLORS = {
    "wood":        ("0.72 0.53 0.32 1", "0.68 0.49 0.29 1"),
    "plywood":     ("0.82 0.69 0.49 1", "0.78 0.65 0.45 1"),
    "steep_deck":  ("0.90 0.60 0.14 1", "0.86 0.56 0.12 1"),   # Amber (OpenCV H~19, safe from RED_OBSTACLE)
    "steep_apron": ("0.94 0.74 0.20 1", "0.90 0.70 0.18 1"),   # Golden-yellow transition shoulders (H~22)
    "blue_pad":    ("0.10 0.42 0.88 1", "0.10 0.42 0.88 1"),
    "green_pad":   ("0.15 0.62 0.22 1", "0.15 0.62 0.22 1"),
    "red_obs":     ("0.84 0.12 0.12 1", "0.84 0.12 0.12 1"),
    "yellow":      ("0.95 0.84 0.12 1", "0.95 0.84 0.12 1"),
    "target_g":    ("0.12 0.75 0.24 1", "0.12 0.75 0.24 1"),
    "target_b":    ("0.12 0.45 0.92 1", "0.12 0.45 0.92 1"),
    "white":       ("0.94 0.94 0.94 1", "0.94 0.94 0.94 1"),
}


def add_box(link, name, pose, size, color_key, collision=True):
    amb, diff = COLORS[color_key]
    vis = ET.SubElement(link, "visual", {"name": f"{name}_vis"})
    ET.SubElement(vis, "pose", {"relative_to": "arena_link"}).text = " ".join(f"{v:.5f}" for v in pose)
    geom = ET.SubElement(vis, "geometry")
    box = ET.SubElement(geom, "box")
    ET.SubElement(box, "size").text = " ".join(f"{v:.5f}" for v in size)
    mat = ET.SubElement(vis, "material")
    ET.SubElement(mat, "ambient").text = amb
    ET.SubElement(mat, "diffuse").text = diff

    if collision:
        col = ET.SubElement(link, "collision", {"name": f"{name}_col"})
        ET.SubElement(col, "pose", {"relative_to": "arena_link"}).text = " ".join(f"{v:.5f}" for v in pose)
        cg = ET.SubElement(col, "geometry")
        cb = ET.SubElement(cg, "box")
        ET.SubElement(cb, "size").text = " ".join(f"{v:.5f}" for v in size)
        surf = ET.SubElement(col, "surface")
        fric = ET.SubElement(surf, "friction")
        ode = ET.SubElement(fric, "ode")
        ET.SubElement(ode, "mu").text = "1.2"
        ET.SubElement(ode, "mu2").text = "1.2"


def add_cyl(link, name, pose, radius, length, color_key, collision=True):
    amb, diff = COLORS[color_key]
    vis = ET.SubElement(link, "visual", {"name": f"{name}_vis"})
    ET.SubElement(vis, "pose", {"relative_to": "arena_link"}).text = " ".join(f"{v:.5f}" for v in pose)
    geom = ET.SubElement(vis, "geometry")
    cyl = ET.SubElement(geom, "cylinder")
    ET.SubElement(cyl, "radius").text = f"{radius:.5f}"
    ET.SubElement(cyl, "length").text = f"{length:.5f}"
    mat = ET.SubElement(vis, "material")
    ET.SubElement(mat, "ambient").text = amb
    ET.SubElement(mat, "diffuse").text = diff

    if collision:
        col = ET.SubElement(link, "collision", {"name": f"{name}_col"})
        ET.SubElement(col, "pose", {"relative_to": "arena_link"}).text = " ".join(f"{v:.5f}" for v in pose)
        cg = ET.SubElement(col, "geometry")
        cc = ET.SubElement(cg, "cylinder")
        ET.SubElement(cc, "radius").text = f"{radius:.5f}"
        ET.SubElement(cc, "length").text = f"{length:.5f}"


def add_sloped_deck(link, name, x0, z0, x1, z1, y_center, width_y=0.78, thickness=0.020, color_key="plywood", collision=True):
    """Place a box collision/visual whose TOP surface passes exactly through (x0, z0) and (x1, z1)."""
    dx = x1 - x0
    dz = z1 - z0
    length = math.hypot(dx, dz)
    pitch = -math.atan2(dz, dx)
    # In SDF R_y(pitch), local +Z points along (-dz/L, 0, dx/L), so offset center down along -local_Z.
    cx = 0.5 * (x0 + x1) + 0.5 * thickness * (dz / length)
    cz = 0.5 * (z0 + z1) - 0.5 * thickness * (dx / length)
    add_box(link, name, (cx, y_center, cz, 0.0, pitch, 0.0), (length, width_y, thickness), color_key, collision=collision)


def add_steep_flipper_ridge(link, prefix, x_east_foot, z_base, y_center=0.40, width_y=0.78):
    """Add a visually distinct 27-deg steep flipper-challenge ridge with smooth 9-deg step shoulders.

    Profile (going East -> West along Lane B return path):
      0 deg -> +9 -> +18 -> +27 -> +18 -> +9 -> 0 (flat crest, 0.14 m) -> -9 -> -18 -> -27 -> -18 -> -9 -> 0
    Every seam is flush to < 0.01 mm and every adjacent kink is exactly 9.0 deg, keeping unit_0's
    under-track belly clearance strictly positive (+2.0 mm on main wheels alone, zero high-centering).
    """
    segments = [
        ("east_apron_1", 0.055,  +9.0, "steep_apron"),
        ("east_apron_2", 0.055, +18.0, "steep_apron"),
        ("east_steep",   0.220, +27.0, "steep_deck"),
        ("east_top_2",   0.055, +18.0, "steep_apron"),
        ("east_top_1",   0.055,  +9.0, "steep_apron"),
        ("flat_crest",   0.140,   0.0, "steep_deck"),
        ("west_top_1",   0.055,  -9.0, "steep_apron"),
        ("west_top_2",   0.055, -18.0, "steep_apron"),
        ("west_steep",   0.220, -27.0, "steep_deck"),
        ("west_apron_2", 0.055, -18.0, "steep_apron"),
        ("west_apron_1", 0.055,  -9.0, "steep_apron"),
    ]
    x = x_east_foot
    z = z_base
    for seg_name, dx, slope_deg, color_key in segments:
        x_next = x - dx
        z_next = z + dx * math.tan(math.radians(slope_deg))
        # Ensure left->right point ordering (x0 < x1) so local +Z always points upward.
        add_sloped_deck(link, f"{prefix}_{seg_name}", x_next, z_next, x, z, y_center, width_y=width_y, thickness=0.020, color_key=color_key)
        # Visual-only yellow edge warning stripes on both sides of the steep faces & crest
        if color_key == "steep_deck":
            stripe_w = 0.036
            for side, sy in [("s", y_center - 0.5 * width_y + 0.5 * stripe_w), ("n", y_center + 0.5 * width_y - 0.5 * stripe_w)]:
                add_sloped_deck(
                    link, f"{prefix}_{seg_name}_stripe_{side}",
                    x_next, z_next + 0.0015, x, z + 0.0015, sy,
                    width_y=stripe_w, thickness=0.002, color_key="yellow", collision=False,
                )
        x, z = x_next, z_next
    return x


def add_krail_with_ramps(
    link,
    prefix,
    cx,
    cy,
    z_base,
    length_y=0.76,
    height=0.100,
    yaw=0.0,
    top_width=0.12,
    wedge_len=0.25,
):
    """Climbable RMRC K-Rail with flush approach/exit wedges seated cleanly on z_base."""
    add_box(link, f"{prefix}_top", (cx, cy, z_base + 0.5 * height, 0, 0, yaw), (top_width, length_y, height), "wood")
    top_z = z_base + height
    half_top = 0.5 * top_width
    thickness = 0.020
    hyp = math.hypot(wedge_len, height)
    wedge_pitch = math.atan2(height, wedge_len)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    for side, sgn in [("in", -1.0), ("out", 1.0)]:
        # Top plane connects (sgn*(half_top+wedge_len), z_base) -> (sgn*half_top, top_z)
        x_mid_local = sgn * (half_top + 0.5 * wedge_len)
        z_mid_top = z_base + 0.5 * height
        # Offset down by half thickness perpendicular to the sloped top plane
        x_center_local = x_mid_local - sgn * 0.5 * thickness * (height / hyp)
        z_center = z_mid_top - 0.5 * thickness * (wedge_len / hyp)
        wx = cx + x_center_local * cos_y
        wy = cy + x_center_local * sin_y
        pitch = -wedge_pitch if sgn < 0 else wedge_pitch
        add_box(link, f"{prefix}_{side}", (wx, wy, z_center, 0, pitch, yaw), (hyp, length_y, thickness), "plywood")


def add_krail_on_gable_ramp(
    link,
    prefix,
    cx,
    cy,
    x_in_foot,
    z_in_foot,
    x_out_foot,
    z_out_foot,
    peak_z,
    length_y=0.76,
    crest_height=0.045,
    top_width=0.12,
):
    """Climbable crest K-Rail whose approach/exit wedges sit flush on the rising/falling ramp decks."""
    top_z = peak_z + crest_height
    z_bottom = min(z_in_foot, z_out_foot, peak_z - 0.020)
    bar_h = top_z - z_bottom
    add_box(link, f"{prefix}_top", (cx, cy, z_bottom + 0.5 * bar_h, 0, 0, 0), (top_width, length_y, bar_h), "wood")
    half_top = 0.5 * top_width
    add_sloped_deck(link, f"{prefix}_in",  x_in_foot, z_in_foot, cx - half_top, top_z, cy, length_y, 0.020, "plywood")
    add_sloped_deck(link, f"{prefix}_out", cx + half_top, top_z, x_out_foot, z_out_foot, cy, length_y, 0.020, "plywood")


def add_slatted_fence(link, prefix, p0, p1, height=0.32):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # Posts at ends & midpoint
    n_posts = max(2, int(round(length / 0.60)) + 1)
    for i in range(n_posts):
        t = i / (n_posts - 1)
        px = x0 + t * dx
        py = y0 + t * dy
        add_box(link, f"{prefix}_post_{i}", (px, py, 0.5 * height, 0, 0, yaw), (0.04, 0.04, height), "wood")

    # 3 horizontal wooden rails
    for r_idx, rz in enumerate([0.06, 0.17, 0.28]):
        add_box(link, f"{prefix}_rail_{r_idx}", (cx, cy, rz, 0, 0, yaw), (length, 0.025, 0.045), "wood")


def main():
    sdf = ET.Element("sdf", {"version": "1.10"})
    world = ET.SubElement(sdf, "world", {"name": "rmrc_2026_arena"})

    # Physics & Gazebo Harmonic core systems
    phys = ET.SubElement(world, "physics", {"name": "1ms", "type": "ode"})
    ET.SubElement(phys, "max_step_size").text = "0.002"
    ET.SubElement(phys, "real_time_factor").text = "1.0"

    for fname, pname, extra in [
        ("gz-sim-physics-system", "gz::sim::systems::Physics", {}),
        ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands", {}),
        ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster", {}),
        ("gz-sim-sensors-system", "gz::sim::systems::Sensors", {"render_engine": "ogre2"}),
    ]:
        pl = ET.SubElement(world, "plugin", {"filename": fname, "name": pname})
        for k, v in extra.items():
            ET.SubElement(pl, k).text = v

    # Gazebo Harmonic GUI: keep the 3D scene and both diagnostic feeds in the
    # main Gazebo layout. Docked ImageDisplay panels do not float over the arena.
    gui = ET.SubElement(world, "gui", {"fullscreen": "0"})
    scene_view = ET.SubElement(gui, "plugin", {"filename": "MinimalScene", "name": "3D View"})
    scene_ui = ET.SubElement(scene_view, "gz-gui")
    ET.SubElement(scene_ui, "title").text = "3D View"
    ET.SubElement(scene_ui, "property", {"type": "bool", "key": "showTitleBar"}).text = "false"
    ET.SubElement(scene_ui, "property", {"type": "string", "key": "state"}).text = "docked"
    ET.SubElement(scene_view, "engine").text = "ogre2"
    ET.SubElement(scene_view, "scene").text = "scene"
    ET.SubElement(scene_view, "ambient_light").text = "0.65 0.65 0.65"
    ET.SubElement(scene_view, "background_color").text = "0.82 0.87 0.93"
    ET.SubElement(scene_view, "camera_pose").text = "-4 0 3 0 0.5 0"

    # MinimalScene supplies the viewport widget, but Harmonic also needs the
    # scene manager to mirror simulation entities into its render scene. Keep
    # both helper plugins tiny and title-free so they don't cover the viewport.
    for filename, name in [
        ("GzSceneManager", "Scene Manager"),
        ("InteractiveViewControl", "Interactive view control"),
    ]:
        helper = ET.SubElement(gui, "plugin", {"filename": filename, "name": name})
        helper_ui = ET.SubElement(helper, "gz-gui")
        ET.SubElement(helper_ui, "property", {"type": "bool", "key": "resizable"}).text = "false"
        ET.SubElement(helper_ui, "property", {"type": "double", "key": "width"}).text = "5"
        ET.SubElement(helper_ui, "property", {"type": "double", "key": "height"}).text = "5"
        ET.SubElement(helper_ui, "property", {"type": "string", "key": "state"}).text = "floating"
        ET.SubElement(helper_ui, "property", {"type": "bool", "key": "showTitleBar"}).text = "false"

    world_control = ET.SubElement(gui, "plugin", {"filename": "WorldControl", "name": "World control"})
    control_ui = ET.SubElement(world_control, "gz-gui")
    ET.SubElement(control_ui, "title").text = "World control"
    ET.SubElement(control_ui, "property", {"type": "string", "key": "state"}).text = "floating"
    ET.SubElement(world_control, "play_pause").text = "true"
    ET.SubElement(world_control, "step").text = "true"
    ET.SubElement(world_control, "start_paused").text = "false"
    ET.SubElement(gui, "plugin", {"filename": "WorldStats", "name": "World stats"})
    ET.SubElement(gui, "plugin", {"filename": "EntityTree", "name": "Entity tree"})

    def add_image_display(name, title, topic, width, height):
        display = ET.SubElement(gui, "plugin", {"filename": "ImageDisplay", "name": name})
        ui = ET.SubElement(display, "gz-gui")
        ET.SubElement(ui, "title").text = title
        ET.SubElement(ui, "property", {"type": "bool", "key": "showTitleBar"}).text = "true"
        ET.SubElement(ui, "property", {"type": "string", "key": "state"}).text = "docked"
        ET.SubElement(ui, "property", {"type": "double", "key": "width"}).text = str(width)
        ET.SubElement(ui, "property", {"type": "double", "key": "height"}).text = str(height)
        ET.SubElement(display, "topic").text = topic

    # Bound panel sizes so both feeds can sit in the dock area without taking
    # over the scene view on a typical laptop display.
    add_image_display("Unit0RawCamera", "unit_0 RGB-D Camera", "depth_camera/image", 360, 270)
    add_image_display("Unit0Vision", "unit_0 Computer Vision", "/vision/annotated_image", 420, 315)

    # Lighting & Sky
    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = "0.65 0.65 0.65 1"
    ET.SubElement(scene, "background").text = "0.82 0.87 0.93 1"

    sun = ET.SubElement(world, "light", {"type": "directional", "name": "sun"})
    ET.SubElement(sun, "cast_shadows").text = "true"
    ET.SubElement(sun, "pose", {"relative_to": "world"}).text = "1.5 -1.0 4.0 0 0 0"
    ET.SubElement(sun, "diffuse").text = "0.95 0.95 0.92 1"
    ET.SubElement(sun, "specular").text = "0.3 0.3 0.3 1"
    ET.SubElement(sun, "direction").text = "-0.3 0.2 -0.9"

    # Ground plane
    gp = ET.SubElement(world, "model", {"name": "ground_plane"})
    ET.SubElement(gp, "static").text = "true"
    glink = ET.SubElement(gp, "link", {"name": "ground_link"})
    gcol = ET.SubElement(glink, "collision", {"name": "ground_col"})
    ET.SubElement(gcol, "geometry").append(ET.Element("plane"))
    ET.SubElement(gcol.find("geometry/plane"), "normal").text = "0 0 1"
    ET.SubElement(gcol.find("geometry/plane"), "size").text = "20 20"
    gvis = ET.SubElement(glink, "visual", {"name": "ground_vis"})
    ET.SubElement(gvis, "geometry").append(ET.Element("plane"))
    ET.SubElement(gvis.find("geometry/plane"), "normal").text = "0 0 1"
    ET.SubElement(gvis.find("geometry/plane"), "size").text = "20 20"
    gmat = ET.SubElement(gvis, "material")
    ET.SubElement(gmat, "ambient").text = "0.35 0.37 0.40 1"
    ET.SubElement(gmat, "diffuse").text = "0.38 0.40 0.43 1"

    # RMRC 2026C Modular Arena Model
    arena = ET.SubElement(world, "model", {"name": "rmrc_2026_arena_structure"})
    ET.SubElement(arena, "static").text = "true"
    link = ET.SubElement(arena, "link", {"name": "arena_link"})

    # 1. Left Bay: Blue START/END Zone (X = -0.60 .. +0.60, Y = -0.80 .. +0.80)
    add_box(link, "start_blue_floor", (0.0, 0.0, 0.005, 0, 0, 0), (1.20, 1.60, 0.010), "blue_pad")
    add_box(link, "start_yellow_marker", (0.0, 0.0, 0.011, 0, 0, 0), (0.36, 0.28, 0.002), "yellow", collision=False)
    add_box(link, "start_blue_omni_target", (0.0, -0.75, 0.14, 0, 0, 0), (0.14, 0.03, 0.14), "target_b")

    # 2. Middle Dual-Lane 15-degree Slope + K-Rail Bay (X = +0.60 .. +2.40, Y = -0.80 .. +0.80)
    floor_top_z = 0.010
    slope_rad = math.radians(15.0)
    peak_z = floor_top_z + 0.90 * math.tan(slope_rad)

    # Lane A (South, Y = -0.80 .. 0.00): flush +15 deg ramp up (0.60..1.50) and -15 deg ramp down (1.50..2.40)
    add_sloped_deck(link, "laneA_ramp_up",   0.60, floor_top_z, 1.50, peak_z,      -0.40, width_y=0.78, thickness=0.020, color_key="plywood")
    add_sloped_deck(link, "laneA_ramp_down", 1.50, peak_z,      2.40, floor_top_z, -0.40, width_y=0.78, thickness=0.020, color_key="plywood")
    # Crest K-Rail with wedges seated flush onto the actual 15-deg ramp surfaces (zero vertical lip!)
    x_crest_in_foot = 1.12
    x_crest_out_foot = 1.88
    z_crest_foot = floor_top_z + (x_crest_in_foot - 0.60) * math.tan(slope_rad)
    add_krail_on_gable_ramp(
        link, "laneA_krail_crest", 1.50, -0.40,
        x_crest_in_foot, z_crest_foot, x_crest_out_foot, z_crest_foot,
        peak_z, length_y=0.78, crest_height=0.045, top_width=0.12,
    )
    # Red Negotiate overhead bar over Lane A exit (Z = 0.275 m above floor -> 18.2 cm rover clears underneath!)
    add_box(link, "laneA_negotiate_bar", (2.35, -0.40, 0.275, 0, 0, 0), (0.04, 0.78, 0.035), "red_obs")

    # Lane B (North, Y = 0.00 .. +0.80): 27-deg Steep Flipper Ridge (x=1.38..2.40) + Red Pinch Points + 10 cm K-Rail
    add_box(link, "laneB_floor", (1.50, 0.40, 0.005, 0, 0, 0), (1.80, 0.78, 0.010), "plywood")
    add_steep_flipper_ridge(link, "laneB_steep", x_east_foot=2.40, z_base=floor_top_z, y_center=0.40, width_y=0.78)
    # Red Pinch-Point angled V-blocks along Lane B walls (height 0.20 m -> visible to 2D horizontal LiDAR at 0.1815 m)
    add_box(link, "laneB_pinch_1", (1.22, 0.11, 0.11, 0, 0,  0.55), (0.18, 0.05, 0.20), "red_obs")
    add_box(link, "laneB_pinch_2", (1.22, 0.69, 0.11, 0, 0, -0.55), (0.18, 0.05, 0.20), "red_obs")
    # Climbable 10 cm K-Rail at Lane B exit into the Blue bay (x in [0.60, 1.10])
    add_krail_with_ramps(link, "laneB_krail_1", 0.85, 0.40, floor_top_z, length_y=0.78, height=0.100, top_width=0.10, wedge_len=0.20)
    # Center divider wall between Lane A and Lane B (height 0.42 m -> top 0.43 m, rises cleanly above
    # BOTH the 0.296 m Lane A crest K-Rail and the 0.175 m Lane B steep flipper ridge so the rover
    # cannot drive sideways between lanes, while intersecting 2D LiDAR (0.1815 m) and 3D wall band).
    add_box(link, "center_lane_divider", (1.50, 0.0, 0.22, 0, 0, 0), (1.80, 0.03, 0.42), "wood")

    # LINEAR Green & Blue targets mounted on middle bay walls (for CV detection)
    add_box(link, "green_linear_target", (1.05,  0.75, 0.15, 0, 0, 0), (0.16, 0.03, 0.12), "target_g")
    add_box(link, "blue_linear_target",  (1.95, -0.75, 0.22, 0, 0, 0), (0.16, 0.03, 0.12), "target_b")

    # 3. Right Bay: Green Turnaround / Goal Zone (X = +2.40 .. +3.40, Y = -0.80 .. +0.80)
    add_box(link, "goal_green_floor", (2.90, 0.0, 0.005, 0, 0, 0), (1.00, 1.60, 0.010), "green_pad")
    add_box(link, "goal_green_omni_target", (3.35, 0.20, 0.15, 0, 0, 0), (0.03, 0.16, 0.14), "target_g")
    add_box(link, "goal_red_negotiate_bar", (2.50, 0.40, 0.275, 0, 0, 0), (0.04, 0.78, 0.035), "red_obs")
    # Spaced so clear throat width (~0.326 m) exceeds unit_0 outer flipper width (0.291 m), avoiding sideways wedging.
    add_box(link, "goal_red_pinch_1", (3.25, -0.64, 0.11, 0, 0, -0.60), (0.20, 0.05, 0.20), "red_obs")
    add_box(link, "goal_red_pinch_2", (3.25, -0.16, 0.11, 0, 0,  0.60), (0.20, 0.05, 0.20), "red_obs")

    # Red Negotiate bar on Start bay exit
    add_box(link, "start_red_negotiate_bar", (0.55, -0.40, 0.275, 0, 0, 0), (0.04, 0.78, 0.035), "red_obs")

    # 4. Outer Slatted Wooden Perimeter Walls (X = -0.60 .. +3.40, Y = -0.80 .. +0.80)
    add_slatted_fence(link, "fence_south", (-0.60, -0.80), ( 3.40, -0.80))
    add_slatted_fence(link, "fence_north", (-0.60,  0.80), ( 3.40,  0.80))
    add_slatted_fence(link, "fence_west",  (-0.60, -0.80), (-0.60,  0.80))
    add_slatted_fence(link, "fence_east",  ( 3.40, -0.80), ( 3.40,  0.80))

    ET.indent(sdf, space="  ")
    xml_text = ET.tostring(sdf, encoding="unicode")
    OUT_SDF.write_text(f'<?xml version="1.0"?>\n{xml_text}\n', encoding="utf-8")
    print(f"Wrote {OUT_SDF}")


if __name__ == "__main__":
    main()
