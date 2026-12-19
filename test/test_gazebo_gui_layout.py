import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
WORLD_PATH = REPO_ROOT / "worlds" / "rmrc_2026_arena.sdf"


class GazeboGuiLayoutTest(unittest.TestCase):
    def test_scene_manager_follows_minimal_scene_and_image_panes_are_docked(self):
        root = ET.parse(WORLD_PATH).getroot()
        gui = root.find("./world/gui")
        self.assertIsNotNone(gui)
        plugins = gui.findall("plugin")
        filenames = [plugin.get("filename") for plugin in plugins]
        names = [plugin.get("name") for plugin in plugins]

        self.assertEqual(filenames.count("MinimalScene"), 1)
        self.assertIn("GzSceneManager", filenames)
        self.assertIn("InteractiveViewControl", filenames)
        self.assertLess(filenames.index("MinimalScene"), filenames.index("GzSceneManager"))
        self.assertLess(filenames.index("GzSceneManager"), filenames.index("InteractiveViewControl"))

        scene = plugins[filenames.index("MinimalScene")]
        self.assertEqual(scene.findtext("engine"), "ogre2")
        self.assertEqual(scene.findtext("scene"), "scene")

        for name in ("Unit0RawCamera", "Unit0Vision"):
            plugin = plugins[names.index(name)]
            state = plugin.find("./gz-gui/property[@key='state']")
            self.assertIsNotNone(state)
            self.assertEqual(state.text, "docked")


if __name__ == "__main__":
    unittest.main()
