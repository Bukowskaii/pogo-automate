"""GiftStateMachine.read_friends_sort / ensure_gift_sort.

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v

Reading is tested against real crops of the sort button captured live
on both phones (tests/fixtures/sort_button_*.png -- the bottom-right
SORT_REGION of a friends-list screenshot). Fixing is tested against a
simulated sort menu that behaves the way the real one was confirmed to:
picking CAN RECEIVE A GIFT from another sort selects it descending, and
picking it while already active flips the direction.
"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gift_state_machine import GiftStateMachine, TransitionError  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def frame_with_sort_button(fixture, height):
    """Pastes a captured SORT_REGION crop back into a blank full-size
    frame at the position it was cut from."""
    crop = cv2.imread(str(FIXTURES / f"{fixture}.png"))
    frame = np.full((height, 1080, 3), 255, np.uint8)
    x1, y1 = int(0.6 * 1080), int(0.85 * height)
    frame[y1:y1 + crop.shape[0], x1:x1 + crop.shape[1]] = crop
    return frame


def bare_sm():
    sm = GiftStateMachine.__new__(GiftStateMachine)
    sm.log = lambda m: None
    sm.verify_timeout = 1.0
    sm.SORT_SETTLE_S = 0
    return sm


class ReadSortTests(unittest.TestCase):
    CASES = [
        ("sort_button_1080x2340_canrecv_down", 2340, ("can_receive", "down")),
        ("sort_button_1080x2340_canrecv_up", 2340, ("can_receive", "up")),
        ("sort_button_1080x2340_gift_down", 2340, ("gift", "down")),
        ("sort_button_1080x2400_canrecv_down", 2400, ("can_receive", "down")),
    ]

    def test_reads_captured_states(self):
        sm = bare_sm()
        for fixture, height, expected in self.CASES:
            kind, direction, scores = sm.read_friends_sort(frame_with_sort_button(fixture, height))
            self.assertEqual((kind, direction), expected, f"{fixture}: {scores}")

    def test_blank_screen_reads_as_unknown(self):
        sm = bare_sm()
        kind, direction, _ = sm.read_friends_sort(np.full((2340, 1080, 3), 255, np.uint8))
        self.assertEqual((kind, direction), (None, None))


class FakeSortGame:
    """The friends list + sort menu, as far as ensure_gift_sort can see."""

    def __init__(self, kind, direction, swallow_option_taps=0, broken=False):
        self.screen = "friends_list"
        self.kind, self.direction = kind, direction
        self.swallow_option_taps = swallow_option_taps
        self.broken = broken  # picking never changes anything
        self.picks = 0

    # Navigator surface used by _poll_for / _require_state / _settled_state
    def identify_among(self, candidates, screenshot=None, scales=None):
        return self.screen if self.screen in candidates else None

    def identify(self, *a, **kw):
        return self.screen

    def capture(self):
        return None

    def tap_sort_button(self):
        if self.screen == "friends_list":
            self.screen = "friends_sort_menu"
        elif self.screen == "friends_sort_menu":
            self.screen = "friends_list"  # the menu's X sits on the same spot

    def tap_option(self):
        if self.screen != "friends_sort_menu":
            return False
        if self.swallow_option_taps:
            self.swallow_option_taps -= 1
            return True
        self.picks += 1
        if not self.broken:
            if self.kind == "can_receive":
                self.direction = "up" if self.direction == "down" else "down"
            else:
                self.kind, self.direction = "can_receive", "down"
        self.screen = "friends_list"
        return True


def sm_for(game):
    sm = bare_sm()
    sm.nav = game
    sm._tap_point = lambda name: game.tap_sort_button() if name == "friends_sort_button" else None
    sm._tap_template = lambda name, **kw: game.tap_option() if name == "sort_option_can_receive" else False
    sm.read_friends_sort = lambda img=None: (
        (game.kind, game.direction, {}) if game.screen == "friends_list" else (None, None, {}))
    return sm


class EnsureSortTests(unittest.TestCase):
    def test_already_correct_is_a_no_op(self):
        game = FakeSortGame("can_receive", "down")
        sm_for(game).ensure_gift_sort()
        self.assertEqual(game.picks, 0)
        self.assertEqual(game.screen, "friends_list")

    def test_wrong_direction_is_flipped_once(self):
        game = FakeSortGame("can_receive", "up")
        sm_for(game).ensure_gift_sort()
        self.assertEqual((game.kind, game.direction, game.picks), ("can_receive", "down", 1))

    def test_other_sort_is_switched(self):
        for kind in ("gift", None):
            game = FakeSortGame(kind, "down")
            sm_for(game).ensure_gift_sort()
            self.assertEqual((game.kind, game.direction, game.picks), ("can_receive", "down", 1))

    def test_swallowed_option_tap_is_reissued_without_double_flipping(self):
        """A re-tap is only safe because the menu is still open -- if it
        were re-tapped after a real pick, the direction would flip back."""
        game = FakeSortGame("can_receive", "up", swallow_option_taps=1)
        sm_for(game).ensure_gift_sort()
        self.assertEqual((game.direction, game.picks), ("down", 1))

    def test_gives_up_if_picks_never_take(self):
        game = FakeSortGame("gift", "down", broken=True)
        with self.assertRaisesRegex(TransitionError, "ensure_gift_sort"):
            sm_for(game).ensure_gift_sort(max_picks=2)
        self.assertEqual(game.picks, 2)


if __name__ == "__main__":
    unittest.main()
