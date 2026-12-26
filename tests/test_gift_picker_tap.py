"""Locating the first gift in the gift picker (no device needed).

Run: .venv/Scripts/python tests/test_gift_picker_tap.py
"""

import sys
import unittest
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import color_probe  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class GiftPickerTapTests(unittest.TestCase):
    def test_first_gift_matches_known_good_tap(self):
        # S25, 2026-12-08: the calibrated (235, 800) has always worked here.
        img = cv2.imread(str(FIXTURES / "gift_picker_1080x2340.png"))
        x, y = color_probe.first_gift_tap_point(img)
        self.assertLessEqual(abs(x - 235), 3)
        self.assertLessEqual(abs(y - 800), 3)

    def test_follows_grid_when_shifted(self):
        img = cv2.imread(str(FIXTURES / "gift_picker_1080x2340.png"))
        shifted = cv2.copyMakeBorder(img, 120, 0, 0, 0, cv2.BORDER_REPLICATE)[:img.shape[0]]
        x, y = color_probe.first_gift_tap_point(shifted)
        self.assertLessEqual(abs(y - 920), 3)

    def test_other_screens_give_none(self):
        for name in ("friends_list_1080x2340_normal", "friend_detail_v2_1080x2400_valor_3icon"):
            with self.subTest(name):
                img = cv2.imread(str(FIXTURES / f"{name}.png"))
                self.assertIsNone(color_probe.first_gift_tap_point(img))


if __name__ == "__main__":
    unittest.main()
