"""Readers for the friend_detail card as laid out after the 2026-11-06
game update (icon row moved up, hearts moved into a FRIENDSHIP LEVEL
block beside the trainer level, smaller name text). Fixtures are live
captures from both test phones.

Run: .venv/Scripts/python tests/test_friend_detail_layout.py
"""

import sys
import unittest
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import color_probe, friend_detail_icons, name_ocr  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# fixture -> (profile, send_gift_state, lucky, hearts (lo, hi), name)
CASES = {
    # Mystic tint, 3-icon layout, greyed-out SEND GIFT.
    "friend_detail_v2_1080x2340_disabled": ("1080x2340", "disabled", False, (3.0, 3.4), "Pebble"),
    # Valor tint, 4-icon layout, Lucky badge on line 3, 4.5 hearts.
    "friend_detail_v2_1080x2340_lucky_4icon": ("1080x2340", "active", True, (4.3, 4.7), "Copper77"),
    # Instinct tint (orange name, same hue family as the Lucky badge),
    # nickname line pushes the badge to line 4, Forever-Friend bar.
    "friend_detail_v2_1080x2340_forever_nickname": ("1080x2340", "active", True, (5.0, 5.0), "WillowBranch"),
    # S20 FE, Valor emblem swoosh right behind the name (old grayscale
    # Otsu read it as "Thistle Va N"), ~2 hearts.
    "friend_detail_v2_1080x2400_valor_3icon": ("1080x2400", "active", False, (1.9, 2.3), "Thistle"),
    # S20 FE renders the Lucky text ~5% smaller -- needs its own anchor.
    "friend_detail_v2_1080x2400_lucky_4icon": ("1080x2400", "active", True, (4.5, 4.9), "Birch22"),
    # Buddy photo background (S25, 2026-11-22): white name on a dark
    # banner and the Lucky line over the photo -- both read '' / False
    # before name_ocr / friend_detail_icons handled that header.
    "friend_detail_v2_1080x2340_buddy_bg_lucky": ("1080x2340", "active", True, (5.0, 5.0), "MapleLeafy"),
    "friend_detail_v2_1080x2340_buddy_bg_forever": ("1080x2340", "active", False, (5.0, 5.0), "TheTinkerer"),
}


def _load(name):
    img = cv2.imread(str(FIXTURES / f"{name}.png"))
    assert img is not None, name
    return img


class FriendDetailV2Tests(unittest.TestCase):
    def test_send_gift_state(self):
        for name, (profile, state, *_rest) in CASES.items():
            with self.subTest(name):
                self.assertEqual(color_probe.send_gift_state(_load(name), profile), state)

    def test_tap_point_lands_on_the_icon(self):
        # 3-icon icon bounds x 149-267 / y 1546-1690; 4-icon x 117-211 / y 1536-1651.
        for name, (profile, state, *_rest) in CASES.items():
            if state != "active":
                continue
            with self.subTest(name):
                x, y = color_probe.send_gift_tap_point(_load(name), profile)
                if "4icon" in name:
                    self.assertTrue(117 <= x <= 211 and 1536 <= y <= 1651, (x, y))
                else:
                    self.assertTrue(149 <= x <= 267 and 1546 <= y <= 1690, (x, y))

    def test_lucky_and_hearts(self):
        for name, (profile, _state, lucky, (lo, hi), _n) in CASES.items():
            with self.subTest(name):
                status = friend_detail_icons.read_status(_load(name), profile)
                self.assertEqual(status["lucky_friend"], lucky)
                self.assertGreaterEqual(status["hearts_relative_fill"], lo)
                self.assertLessEqual(status["hearts_relative_fill"], hi)

    def test_name(self):
        for name, (profile, *_rest, expected) in CASES.items():
            with self.subTest(name):
                self.assertEqual(name_ocr.read_friend_name(_load(name), profile), expected)


class LoweredCardTests(unittest.TestCase):
    def test_everything_reads_the_same_lower_down(self):
        for name, (profile, state, lucky, _hearts, expected) in CASES.items():
            with self.subTest(name):
                img = _load(name)
                low = cv2.copyMakeBorder(img, 62, 0, 0, 0, cv2.BORDER_REPLICATE)[:img.shape[0]]
                self.assertEqual(color_probe.card_shift(img), 0)
                for shift in (30, 62, 120):  # each phone leaves its own amount of room
                    lower = cv2.copyMakeBorder(img, shift, 0, 0, 0, cv2.BORDER_REPLICATE)[:img.shape[0]]
                    self.assertAlmostEqual(color_probe.card_shift(lower), shift, delta=2)
                self.assertEqual(color_probe.send_gift_state(low, profile), state)
                if state == "active":
                    x, y = color_probe.send_gift_tap_point(img, profile)
                    self.assertEqual(color_probe.send_gift_tap_point(low, profile), (x, y + 62))
                aligned = color_probe.align_card(low)
                self.assertEqual(name_ocr.read_friend_name(aligned, profile), expected)
                self.assertEqual(friend_detail_icons.read_status(aligned, profile),
                                 friend_detail_icons.read_status(img, profile))


if __name__ == "__main__":
    unittest.main()
