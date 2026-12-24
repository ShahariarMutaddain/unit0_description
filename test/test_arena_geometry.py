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

    def test_gazebo_urdf_passive_flippers_are_low_friction_and_limits_match(self):
        root = ET.parse(GZ_URDF_PATH).getroot()
        for wl in ("Wheel_Front_L_1", "Wheel_Front_R_1", "Wheel_Rear_L_1", "Wheel_Rear_R_1"):
            gz = root.find(f"./gazebo[@reference='{wl}']")
            self.assertIsNotNone(gz)
            self.assertGreaterEqual(float(gz.findtext("mu1")), 1.5)

        for fl in ("Flipper_Track_FL_1", "Flipper_Track_FR_1", "Flipper_Track_RL_1", "Flipper_Track_RR_1"):
            gz = root.find(f"./gazebo[@reference='{fl}']")
            self.assertIsNotNone(gz)
            self.assertLessEqual(float(gz.findtext("mu1")), 0.20)

        for fa in ("Flipper_Front_L_1", "Flipper_Front_R_1", "Flipper_Rear_L_1", "Flipper_Rear_R_1"):
            gz = root.find(f"./gazebo[@reference='{fa}']")
            self.assertIsNotNone(gz)
            self.assertLessEqual(float(gz.findtext("mu1")), 0.15)

        # Verify joint limit orientation matches pwm_limiter_node conventions
        jf = root.find("./joint[@name='Rev_CrossShaft_Front']/limit")
        jr = root.find("./joint[@name='Rev_CrossShaft_Rear']/limit")
        self.assertAlmostEqual(float(jf.attrib["lower"]), -1.570796, places=4)
        self.assertAlmostEqual(float(jf.attrib["upper"]), 1.047198, places=4)
        self.assertAlmostEqual(float(jr.attrib["lower"]), -1.047198, places=4)
        self.assertAlmostEqual(float(jr.attrib["upper"]), 1.570796, places=4)

        # ALL passive flipper wheels must also be explicitly low-friction (previously defaulted to 1.0)
        for idx in range(2, 10):
            gz = root.find(f"./gazebo[@reference='Flipper_Wheel_{idx}']")
            self.assertIsNotNone(gz, f"missing gazebo friction override for Flipper_Wheel_{idx}")
            self.assertLessEqual(float(gz.findtext("mu1")), 0.20)
            self.assertLessEqual(float(gz.findtext("mu2")), 0.20)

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


if __name__ == "__main__":
    unittest.main()
