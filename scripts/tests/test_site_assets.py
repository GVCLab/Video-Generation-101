from pathlib import Path
import unittest

from scripts.build_site import publish_asset


class PublishedAssets(unittest.TestCase):
    def test_illustrations_follow_chapter_links(self):
        path = Path("assets/zh/diagrams/example.png")
        self.assertTrue(publish_asset(path, f"![图](../../{path})"))
        self.assertFalse(publish_asset(path, ""))
        self.assertFalse(publish_asset(Path("assets/zh-pure/raw/temp.png"), ""))
        self.assertFalse(publish_asset(Path("assets/imagegen-diagrams/manifest.json"), ""))

    def test_interactive_dependencies_stay_available(self):
        self.assertTrue(publish_asset(Path("assets/forcing-atlas/app.js"), ""))
        self.assertTrue(publish_asset(Path("assets/repro/logs/colors.json"), ""))
