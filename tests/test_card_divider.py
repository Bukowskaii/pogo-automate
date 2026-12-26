"""Locating the next-friend swipe line on a friend card (no device needed).

Run: .venv/Scripts/python tests/test_card_divider.py
"""

import sys
import unittest
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import color_probe  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# fixture -> expected divider y (+/- 2). Buddy photo backgrounds move the
# line ~30px up; everything else sits at ~1456 on both phones.
CASES = {
    "friend_detail_v2_1080x2340_buddy_bg_forever": 1424,
    "friend_detail_v2_1080x2340_buddy_bg_lucky": 1424,
    "friend_detail_v2_1080x2340_disabled": 1456,
    "friend_detail_v2_1080x2340_forever_nickname": 1456,
    "friend_detail_v2_1080x2340_lucky_4icon": 1456,
    "friend_detail_v2_1080x2400_lucky_4icon": 1456,
    "friend_detail_v2_1080x2400_valor_3icon": 1456,
}


class CardDividerTests(unittest.TestCase):
    def test_divider_found(self):
        for name, expected in CASES.items():
            with self.subTest(name):
                img = cv2.imread(str(FIXTURES / f"{name}.png"))
                self.assertIsNotNone(img, name)
                y = color_probe.card_divider_y(img)
                self.assertIsNotNone(y, name)
                self.assertLessEqual(abs(y - expected), 2, y)

    def test_overlay_gives_none(self):
        # Trade-request modal over the card: no line to aim at, so the
        # caller must fall back rather than swipe somewhere random.
        img = cv2.imread(str(FIXTURES / "friend_detail_1080x2340_trade_overlay.png"))
        self.assertIsNone(color_probe.card_divider_y(img))


if __name__ == "__main__":
    unittest.main()
