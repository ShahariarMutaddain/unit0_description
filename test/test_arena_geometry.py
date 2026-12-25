import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
WORLD_PATH = REPO_ROOT / "worlds" / "rmrc_2026_arena.sdf"
GZ_URDF_PATH = REPO_ROOT / "urdf" / "unit_0_gazebo.urdf"


def _box_top_corners(link, name):
    col = link.find(f"collision[@name='{name}_col']")
    assert col is not None, f"missing collision {name}_col"
    cx, _, cz, _, pitch, _ = [float(v) for v in col.findtext("pose").split()]
    sx, _, sz = [float(v) for v in col.findtext("geometry/box/size").split()]
    c, s = math.cos(pitch), math.sin(pitch)
    lt = (cx - 0.5 * sx * c + 0.5 * sz * s, cz + 0.5 * sx * s + 0.5 * sz * c)
    rt = (cx + 0.5 * sx * c + 0.5 * sz * s, cz - 0.5 * sx * s + 0.5 * sz * c)
    return lt, rt


def _z_on_seg(p0, p1, x):
    return p0[1] + (x - p0[0]) * (p1[1] - p0[1]) / (p1[0] - p0[0])


class ArenaAndRobotGeometryTest(unittest.TestCase):
    def test_lane_a_ramps_and_crest_krail_have_no_vertical_lips(self):
        root = ET.parse(WORLD_PATH).getroot()
        link = root.find("./world/model[@name='rmrc_2026_arena_structure']/link")
        self.assertIsNotNone(link)

        _, sb_rt = _box_top_corners(link, "start_blue_floor")
        ru_lt, ru_rt = _box_top_corners(link, "laneA_ramp_up")
        rd_lt, rd_rt = _box_top_corners(link, "laneA_ramp_down")
        gg_lt, _ = _box_top_corners(link, "goal_green_floor")
        ki_lt, ki_rt = _box_top_corners(link, "laneA_krail_crest_in")
        kt_lt, kt_rt = _box_top_corners(link, "laneA_krail_crest_top")
        ko_lt, ko_rt = _box_top_corners(link, "laneA_krail_crest_out")

        # All seams flush within 1 mm
        self.assertAlmostEqual(ru_lt[0], sb_rt[0], delta=0.001)
        self.assertAlmostEqual(ru_lt[1], sb_rt[1], delta=0.001)
        self.assertAlmostEqual(rd_lt[0], ru_rt[0], delta=0.001)
        self.assertAlmostEqual(rd_lt[1], ru_rt[1], delta=0.001)
        self.assertAlmostEqual(gg_lt[0], rd_rt[0], delta=0.001)
        self.assertAlmostEqual(gg_lt[1], rd_rt[1], delta=0.001)

        # Crest K-Rail wedges land flush on the actual 15-deg ramp planes (previously +57 mm lip!)
        self.assertAlmostEqual(ki_lt[1], _z_on_seg(ru_lt, ru_rt, ki_lt[0]), delta=0.001)
        self.assertAlmostEqual(ko_rt[1], _z_on_seg(rd_lt, rd_rt, ko_rt[0]), delta=0.001)
        self.assertAlmostEqual(ki_rt[1], kt_lt[1], delta=0.001)
        self.assertAlmostEqual(ko_lt[1], kt_rt[1], delta=0.001)

    def test_divider_and_pinch_walls_intersect_2d_lidar_plane(self):
        root = ET.parse(WORLD_PATH).getroot()
        link = root.find("./world/model[@name='rmrc_2026_arena_structure']/link")
        lidar_world_z = 0.010 + 0.1715  # start bay deck top + lidar_scan_frame height above wheel bottom
        for name in ("center_lane_divider", "laneB_pinch_1", "laneB_pinch_2", "goal_red_pinch_1", "goal_red_pinch_2"):
            col = link.find(f"collision[@name='{name}_col']")
            cz = float(col.findtext("pose").split()[2])
            sz = float(col.findtext("geometry/box/size").split()[2])
            top_z = cz + 0.5 * sz
            self.assertGreater(top_z, lidar_world_z + 0.02, f"{name} top ({top_z:.3f}) below 2D LiDAR ({lidar_world_z:.3f})")

    def test_gazebo_urdf_track_insets_flipper_traction_and_limits_match(self):
        root = ET.parse(GZ_URDF_PATH).getroot()
        for wl in ("Wheel_Front_L_1", "Wheel_Front_R_1", "Wheel_Rear_L_1", "Wheel_Rear_R_1"):
            gz = root.find(f"./gazebo[@reference='{wl}']")
            self.assertIsNotNone(gz)
            self.assertGreaterEqual(float(gz.findtext("mu1")), 1.5)
            self.assertLess(float(gz.findtext("mu2")), float(gz.findtext("mu1")))
            cyl = root.find(f"./link[@name='{wl}']/collision/geometry/cylinder")
            self.assertAlmostEqual(float(cyl.attrib["radius"]), 0.035, places=4)

        # Non-rotating main track housing must stay inset inside R=0.035 m main wheels and slick
        for tl in ("Track_L_1", "Track_R_1"):
            gz = root.find(f"./gazebo[@reference='{tl}']")
            self.assertIsNotNone(gz)
            self.assertLessEqual(float(gz.findtext("mu1")), 0.10)
            box = root.find(f"./link[@name='{tl}']/collision/geometry/box")
            sz = float(box.attrib["size"].split()[2])
            self.assertLessEqual(0.5 * sz, 0.029)

        # Non-rotating flipper track housing must stay >= 6 mm inset inside R=0.0245 m driven flipper wheels
        for fl in ("Flipper_Track_FL_1", "Flipper_Track_FR_1", "Flipper_Track_RL_1", "Flipper_Track_RR_1"):
            gz = root.find(f"./gazebo[@reference='{fl}']")
            self.assertIsNotNone(gz)
            self.assertLessEqual(float(gz.findtext("mu1")), 0.10)
            box = root.find(f"./link[@name='{fl}']/collision/geometry/box")
            sz = float(box.attrib["size"].split()[2])
            self.assertLessEqual(0.5 * sz, 0.0185, f"{fl} box half-height {0.5*sz:.4f} engulfs flipper wheels!")
            for cyl in root.findall(f"./link[@name='{fl}']/collision/geometry/cylinder"):
                self.assertLessEqual(float(cyl.attrib["radius"]), 0.0185)

        for fa in ("Flipper_Front_L_1", "Flipper_Front_R_1", "Flipper_Rear_L_1", "Flipper_Rear_R_1"):
            gz = root.find(f"./gazebo[@reference='{fa}']")
            self.assertIsNotNone(gz)
            self.assertLessEqual(float(gz.findtext("mu1")), 0.10)
            box = root.find(f"./link[@name='{fa}']/collision/geometry/box")
            sz = float(box.attrib["size"].split()[2])
            self.assertLessEqual(0.5 * sz, 0.0185)

        # Verify joint limit orientation matches pwm_limiter_node conventions
        jf = root.find("./joint[@name='Rev_CrossShaft_Front']/limit")
        jr = root.find("./joint[@name='Rev_CrossShaft_Rear']/limit")
        self.assertAlmostEqual(float(jf.attrib["lower"]), -1.570796, places=4)
        self.assertAlmostEqual(float(jf.attrib["upper"]), 1.047198, places=4)
        self.assertAlmostEqual(float(jr.attrib["lower"]), -1.047198, places=4)
        self.assertAlmostEqual(float(jr.attrib["upper"]), 1.570796, places=4)

        # ALL 8 driven flipper wheels must match outer flipper tread radius (0.0245 m) with climbing
        # traction forward (mu1) and reduced lateral scrub (mu2) for smooth differential turning.
        for idx in range(2, 10):
            cyl = root.find(f"./link[@name='Flipper_Wheel_{idx}']/collision/geometry/cylinder")
            self.assertIsNotNone(cyl)
            self.assertAlmostEqual(float(cyl.attrib["radius"]), 0.0245, places=4)
            gz = root.find(f"./gazebo[@reference='Flipper_Wheel_{idx}']")
            self.assertIsNotNone(gz, f"missing gazebo friction override for Flipper_Wheel_{idx}")
            self.assertGreaterEqual(float(gz.findtext("mu1")), 1.0)
            self.assertLessEqual(float(gz.findtext("mu1")), 1.35)
            self.assertLessEqual(float(gz.findtext("mu2")), 0.50)

    def test_all_wheel_and_flipper_joints_axes_sides_and_drive_plugins(self):
        root = ET.parse(GZ_URDF_PATH).getroot()
        joints = {j.attrib["name"]: j for j in root.findall("joint")}

        main_left = ["Rev_Wheel_Front_L", "Rev_Wheel_Rear_L"]
        main_right = ["Rev_Wheel_Front_R", "Rev_Wheel_Rear_R"]
        flip_left = [
            "Rev_Flipper_Wheel_FL_Inner", "Rev_Flipper_Wheel_FL_Outer",
            "Rev_Flipper_Wheel_RL_Inner", "Rev_Flipper_Wheel_RL_Outer",
        ]
        flip_right = [
            "Rev_Flipper_Wheel_FR_Inner", "Rev_Flipper_Wheel_FR_Outer",
            "Rev_Flipper_Wheel_RR_Inner", "Rev_Flipper_Wheel_RR_Outer",
        ]
        # Every driven wheel joint must spin about +Y so +omega always drives +X forward
        for jn in main_left + main_right + flip_left + flip_right:
            ax = joints[jn].find("axis").attrib["xyz"].split()
            self.assertEqual([float(v) for v in ax], [0.0, 1.0, 0.0], f"{jn} has wrong axis {ax}")

        # DiffDrive drives only the 4 same-radius main wheels (r=0.035 m) so flipper wheels never fight it
        dd = root.find("./gazebo/plugin[@filename='gz-sim-diff-drive-system']")
        self.assertEqual([e.text for e in dd.findall("left_joint")], main_left)
        self.assertEqual([e.text for e in dd.findall("right_joint")], main_right)
        self.assertAlmostEqual(float(dd.findtext("wheel_radius")), 0.035, places=4)
        self.assertLessEqual(float(dd.findtext("max_linear_acceleration")), 0.70)

        # Two velocity-mode JointControllers drive the 4 left and 4 right flipper wheels separately
        jcs = {
            jc.findtext("topic"): [e.text for e in jc.findall("joint_name")]
            for jc in root.findall("./gazebo/plugin[@filename='gz-sim-joint-controller-system']")
        }
        self.assertEqual(set(jcs["/flipper_wheels_left/cmd_vel"]), set(flip_left))
        self.assertEqual(set(jcs["/flipper_wheels_right/cmd_vel"]), set(flip_right))

        # Every Gazebo launch file must bridge both flipper wheel velocity topics
        for lf in ("gazebo_only_cv_slam.launch.py", "t2_gazebo.launch.py", "gazebo_rviz_sim.launch.py"):
            txt = (REPO_ROOT / "launch" / lf).read_text(encoding="utf-8")
            self.assertIn("/flipper_wheels_left/cmd_vel", txt, f"{lf} missing left flipper wheel bridge")
            self.assertIn("/flipper_wheels_right/cmd_vel", txt, f"{lf} missing right flipper wheel bridge")

    def test_urdf_mass_com_diffdrive_and_flipper_controllers_are_stable(self):
        root = ET.parse(GZ_URDF_PATH).getroot()
        # Composite CoM height in base_link
        links = {l.attrib["name"]: l for l in root.findall("link")}
        children = {}
        for j in root.findall("joint"):
            p = j.find("parent").attrib["link"]
            c = j.find("child").attrib["link"]
            orig = j.find("origin")
            xyz = [float(v) for v in (orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()]
            children.setdefault(p, []).append((c, xyz))
        pos = {"base_footprint": (0.0, 0.0, 0.0)}
        stack = ["base_footprint"]
        while stack:
            p = stack.pop()
            px, py, pz = pos[p]
            for c, (dx, dy, dz) in children.get(p, []):
                pos[c] = (px + dx, py + dy, pz + dz)
                stack.append(c)
        bx, by, bz = pos["base_link"]
        total_m = 0.0
        wy = wz = 0.0
        for name, l in links.items():
            iner = l.find("inertial")
            if iner is None:
                continue
            m = float(iner.find("mass").attrib["value"])
            orig = iner.find("origin")
            lx, ly, lz = [float(v) for v in (orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()]
            _, py, pz = pos[name]
            total_m += m
            wy += m * (py + ly - by)
            wz += m * (pz + lz - bz)
        com_y = wy / total_m
        com_h = (wz / total_m) - (0.042 - 0.035)
        self.assertLess(total_m, 9.0)
        self.assertLess(abs(com_y), 0.005)
        self.assertLess(com_h, 0.055)

        # DiffDrive yaw/accel limits must match anti-tip envelope
        dd = root.find("./gazebo/plugin[@filename='gz-sim-diff-drive-system']")
        self.assertIsNotNone(dd)
        self.assertLessEqual(float(dd.findtext("max_angular_velocity")), 1.25)
        self.assertLessEqual(float(dd.findtext("max_angular_acceleration")), 3.0)
        self.assertEqual(dd.findtext("topic"), "/cmd_vel")

        # Flipper Position Controllers must match bridge topics and enforce clamped damped PID
        jpcs = root.findall("./gazebo/plugin[@filename='gz-sim-joint-position-controller-system']")
        topics = {j.findtext("joint_name"): j for j in jpcs}
        self.assertEqual(topics["Rev_CrossShaft_Front"].findtext("topic"), "/flipper_front/cmd_pos")
        self.assertEqual(topics["Rev_CrossShaft_Rear"].findtext("topic"), "/flipper_rear/cmd_pos")
        for jn, jpc in topics.items():
            self.assertGreaterEqual(float(jpc.findtext("p_gain")), 30.0)
            self.assertGreaterEqual(float(jpc.findtext("d_gain")), 1.5)
            self.assertIsNotNone(jpc.find("cmd_max"), f"{jn} missing cmd_max")
            self.assertIsNotNone(jpc.find("cmd_min"), f"{jn} missing cmd_min")
            self.assertLessEqual(float(jpc.findtext("cmd_max")), 25.0)

        # Cross-shaft joints carry physical damping
        for jn in ("Rev_CrossShaft_Front", "Rev_CrossShaft_Rear"):
            dyn = root.find(f"./joint[@name='{jn}']/dynamics")
            self.assertIsNotNone(dyn)
            self.assertGreater(float(dyn.attrib["damping"]), 0.0)

    def test_center_divider_guards_ramp_crest_and_goal_pinch_clears_rover(self):
        root = ET.parse(WORLD_PATH).getroot()
        link = root.find("./world/model[@name='rmrc_2026_arena_structure']/link")
        div_col = link.find("collision[@name='center_lane_divider_col']")
        div_top = float(div_col.findtext("pose").split()[2]) + 0.5 * float(div_col.findtext("geometry/box/size").split()[2])
        kt_col = link.find("collision[@name='laneA_krail_crest_top_col']")
        crest_top = float(kt_col.findtext("pose").split()[2]) + 0.5 * float(kt_col.findtext("geometry/box/size").split()[2])
        self.assertGreater(div_top, crest_top + 0.04)

        def y_bounds(name):
            col = link.find(f"collision[@name='{name}_col']")
            cy = float(col.findtext("pose").split()[1])
            yaw = float(col.findtext("pose").split()[5])
            sx, sy, _ = [float(v) for v in col.findtext("geometry/box/size").split()]
            hy = 0.5 * (abs(sx * math.sin(yaw)) + abs(sy * math.cos(yaw)))
            return cy - hy, cy + hy

        gap = y_bounds("goal_red_pinch_2")[0] - y_bounds("goal_red_pinch_1")[1]
        rover_outer_width = 2.0 * (0.1275 + 0.0182)
        self.assertGreater(gap, rover_outer_width + 0.02)

    def test_lane_b_steep_27deg_ridge_is_flush_climbable_and_distinct(self):
        root = ET.parse(WORLD_PATH).getroot()
        link = root.find("./world/model[@name='rmrc_2026_arena_structure']/link")

        seq = [
            "laneB_steep_west_apron_1",
            "laneB_steep_west_apron_2",
            "laneB_steep_west_steep",
            "laneB_steep_west_top_2",
            "laneB_steep_west_top_1",
            "laneB_steep_flat_crest",
            "laneB_steep_east_top_1",
            "laneB_steep_east_top_2",
            "laneB_steep_east_steep",
            "laneB_steep_east_apron_2",
            "laneB_steep_east_apron_1",
        ]
        segs = [_box_top_corners(link, name) for name in seq]

        # Ends sit flush on laneB_floor and goal_green_floor
        self.assertAlmostEqual(segs[0][0][1], 0.010, delta=0.001)
        self.assertAlmostEqual(segs[-1][1][1], 0.010, delta=0.001)
        self.assertAlmostEqual(segs[-1][1][0], 2.400, delta=0.001)

        # Every internal seam is flush within 1 mm and adjacent kink <= 9.5 deg (strictly positive belly clearance)
        angles = []
        for i, (lt, rt) in enumerate(segs):
            ang = math.degrees(math.atan2(rt[1] - lt[1], rt[0] - lt[0]))
            angles.append(ang)
            if i > 0:
                prev_rt = segs[i - 1][1]
                self.assertAlmostEqual(lt[0], prev_rt[0], delta=0.001)
                self.assertAlmostEqual(lt[1], prev_rt[1], delta=0.001)
                kink = abs(ang - angles[i - 1])
                self.assertLessEqual(kink, 9.5, f"Kink too sharp between {seq[i-1]} and {seq[i]}: {kink:.1f} deg")
                # Exact under-track belly clearance for wheelbase=0.130, r=0.035, track_half_h=0.028
                th = math.radians(kink)
                s = (0.065 - 0.035 * math.sin(th / 2)) / math.cos(th / 2)
                z_axle = -s * math.sin(th / 2) + 0.035 * math.cos(th / 2)
                self.assertGreater(z_axle - 0.028, 0.0, f"Belly snag at {seq[i-1]}/{seq[i]}")

        # Steep faces reach 26..28 deg; peak rises >= 0.15 m; flat crest >= wheelbase (0.130 m)
        max_slope = max(abs(a) for a in angles)
        self.assertGreaterEqual(max_slope, 26.0)
        self.assertLessEqual(max_slope, 28.0)
        crest_lt, crest_rt = segs[seq.index("laneB_steep_flat_crest")]
        self.assertGreaterEqual(crest_rt[0] - crest_lt[0], 0.130)
        self.assertGreaterEqual(crest_lt[1] - 0.010, 0.15)

        # Center divider guardrail stays well above the steep crest
        div_col = link.find("collision[@name='center_lane_divider_col']")
        div_top = float(div_col.findtext("pose").split()[2]) + 0.5 * float(div_col.findtext("geometry/box/size").split()[2])
        self.assertGreater(div_top, crest_lt[1] + 0.20)

        # Steep ridge west foot clears Lane B red pinch blocks, which clear K-Rail 1
        ridge_west = segs[0][0][0]
        p_col = link.find("collision[@name='laneB_pinch_1_col']")
        p_cx = float(p_col.findtext("pose").split()[0])
        p_yaw = float(p_col.findtext("pose").split()[5])
        psx, psy, _ = [float(v) for v in p_col.findtext("geometry/box/size").split()]
        p_hx = 0.5 * (abs(psx * math.cos(p_yaw)) + abs(psy * math.sin(p_yaw)))
        self.assertGreater(ridge_west, p_cx + p_hx + 0.04)
        _, kr_out_rt = _box_top_corners(link, "laneB_krail_1_out")
        self.assertGreater(p_cx - p_hx, kr_out_rt[0] + 0.02)

        # Amber steep deck differs visually from normal plywood deck and avoids RED_OBSTACLE hue
        steep_vis = link.find("visual[@name='laneB_steep_east_steep_vis']/material/diffuse").text
        ply_vis = link.find("visual[@name='laneB_floor_vis']/material/diffuse").text
        self.assertNotEqual(steep_vis, ply_vis)


if __name__ == "__main__":
    unittest.main()
