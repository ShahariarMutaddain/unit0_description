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


if __name__ == "__main__":
    unittest.main()
