"""Locating the first friend row on the friends list (no device needed).

Run: .venv/Scripts/python tests/test_first_friend_tap.py
"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import friends_list_parser as p  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load(name):
    img = cv2.imread(str(FIXTURES / f"{name}.png"))
    assert img is not None, name
    return img


BANNER_HEIGHT = 216


def without_banner(img):
    """The same list with the Friend Requests banner cut out."""
    return np.vstack([img[:250], img[250 + BANNER_HEIGHT:], np.full_like(img[:BANNER_HEIGHT], 255)])


class FirstFriendTapTests(unittest.TestCase):
    def test_friend_requests_banner_pushes_strip_down(self):
        # S25 Marigoldii, 2026-12-08: "17 people sent you Friend Requests"
        # banner above the strip. The calibrated y=819 sits inside the
        # ADD FRIEND strip here; the first friend (otterly) is 835-1180.
        img = load("friends_list_1080x2340_friend_requests_banner")
        y1, y2 = p.action_strip_bounds(img)
        self.assertLessEqual(y1, 819)
        self.assertGreater(y2, 819)
        y = p.first_friend_tap_y(img)
        self.assertTrue(835 < y < 1180, y)

    def test_strip_is_found_without_the_banner(self):
        # Nothing draws a divider above the strip then, which kept the early
        # stop from working on both phones for a day (2026-12-28).
        img = without_banner(load("friends_list_1080x2340_friend_requests_banner"))
        self.assertEqual(p.action_strip_bounds(img)[1], 835 - BANNER_HEIGHT)
        y = p.first_friend_tap_y(img)
        self.assertTrue(835 - BANNER_HEIGHT < y < 1180 - BANNER_HEIGHT, y)

    def test_scrolled_lists_have_no_strip(self):
        # Mid-list captures (no strip on screen) must report None so the
        # caller falls back, not tap a friend row picked at random.
        for name in ("friends_list_1080x2340_normal",
                     "friends_list_1080x2340_raid_invite_row"):
            with self.subTest(name):
                self.assertIsNone(p.action_strip_bounds(load(name)))


if __name__ == "__main__":
    unittest.main()
