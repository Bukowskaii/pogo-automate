"""Screen identification against live captures (no device needed).

Run: .venv/Scripts/python tests/test_screen_anchors.py
"""

import sys
import unittest
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.navigator import Navigator  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# fixture -> screen identify() must return
CASES = {
    # Buddy with a photo background (S25, 2026-11-22): the ME tab label
    # and underline turn white, which the dark-ink anchors can't see.
    "player_profile_me_1080x2340_buddy_bg": "player_profile_me",
    "friends_list_1080x2340_normal": "friends_list",
    "friend_detail_v2_1080x2340_buddy_bg_lucky": "friend_detail",
    "friend_detail_v2_1080x2340_buddy_bg_forever": "friend_detail",
}


class ScreenAnchorTests(unittest.TestCase):
    def test_identify(self):
        nav = Navigator(adb=None)
        for name, expected in CASES.items():
            with self.subTest(name):
                img = cv2.imread(str(FIXTURES / f"{name}.png"))
                self.assertIsNotNone(img, name)
                self.assertEqual(nav.identify(screenshot=img), expected)


if __name__ == "__main__":
    unittest.main()
