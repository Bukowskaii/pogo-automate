import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from flows import items as flow
from src import discard_window, item_limits
from src.adb_client import AdbConnectionError, PhoneTouchedError
from src.discard_window import Window
from src.item_bag import Item, key

FIXTURES = Path(__file__).parent / "fixtures"


class ReadingTheWindow(unittest.TestCase):
    """Real windows, cut out of captures from both phones."""

    def load(self, name):
        cut = cv2.imread(str(FIXTURES / f"discard_{name}.png"))
        img = np.full((int(name[-4:]), 1080, 3), 120, np.uint8)
        img[600:1700] = cut
        return img

    def test_item_and_amount(self):
        for name, item, amount in (("296_1080x2400", "Great Ball", 296), ("168_1080x2400", "Great Ball", 168),
                                   ("two_line_105_1080x2400", "Golden Razz Berry", 105),
                                   ("7123_1080x2340", "Poké Ball", 7123), ("42_1080x2340", "Poké Ball", 42)):
            window = discard_window.read(self.load(name))
            self.assertEqual((window.item, window.amount), (item, amount))
            middle = int(name[-4:]) // 2
            for button, x, y in ((window.minus, 290, -100), (window.plus, 790, -100), (window.yes, 540, 130),
                                 (window.no, 540, 295)):
                self.assertAlmostEqual(button[0], x, delta=5)
                self.assertAlmostEqual(button[1], middle + y, delta=5)

    def test_no_window(self):
        for name in ("item_bag_top_1080x2400", "item_bag_top_1080x2340", "main_menu_1080x2400", "overworld_1080x2340"):
            self.assertIsNone(discard_window.read(cv2.imread(str(FIXTURES / f"{name}.png"))), name)

    def test_a_covered_digit_is_not_a_smaller_number(self):
        img = self.load("7123_1080x2340")
        for colour in (90, 250):  # something over it, or not drawn at all
            for x1, x2 in ((385, 465), (465, 535), (530, 610), (608, 690), (385, 535), (530, 690)):
                covered = img.copy()
                covered[1000:1150, x1:x2] = colour
                self.assertIsNone(discard_window.read(covered).amount, (colour, x1))

    def test_a_title_with_a_word_missing(self):
        img = self.load("two_line_105_1080x2400")
        img[870:950, 200:530] = 250  # "Discard Golden" gone
        self.assertIsNone(discard_window.read(img).item)


class Game:
    """The bag and its discard window. Throwing away something that isn't
    over its limit fails the test at once."""

    MINUS, PLUS, YES, NO = (290, 1100), (790, 1100), (540, 1330), (540, 1495)
    PER_PAGE = 4

    def __init__(self, test, bag, keep):
        self.test, self.bag, self.keep = test, dict(bag), keep
        self.top = 0
        self.window = None  # [item, amount]
        self.said_yes, self.taps = [], 0
        self.touch_mark = 1
        self.resend = True
        self.on_tap = lambda: None
        self.title = lambda name: name
        self.amount = lambda n: n

    # The phone.
    def tap(self, x, y):
        self.taps += 1
        self.on_tap()
        if self.window is None:
            names = [i.name for i in self.items() if i.bin == (x, y)]
            if names:
                self.window = [names[0], 1]
        elif (x, y) == self.YES:
            self.test.assertFalse(self.resend)  # never sent again after a lost link
            name, amount = self.window
            self.test.assertIn(key(name), self.keep)
            self.test.assertGreaterEqual(self.bag[name] - amount, self.keep[key(name)])
            self.said_yes.append((name, amount))
            self.bag[name] -= amount
            if not self.bag[name]:
                del self.bag[name]
            self.window = None
        elif (x, y) == self.NO:
            self.window = None
        elif (x, y) in (self.MINUS, self.PLUS):
            self.step(1 if (x, y) == self.PLUS else -1, 1)

    def swipe(self, x1, y1, x2, y2, ms):
        if self.window:
            self.test.assertEqual((x1, y1), (x2, y2))
            self.step(1 if (x1, y1) == self.PLUS else -1, ms // 50 + 1)
        else:
            self.top = min(self.top + 2, max(0, len(self.bag) - self.PER_PAGE))

    def step(self, direction, times):
        name, amount = self.window
        self.window[1] = (amount - 1 + direction * times) % self.bag[name] + 1

    def watch_touches(self):
        pass

    def check_untouched(self):
        pass

    def seconds_since_touch(self):
        return 1.0

    # What the scripts read off it.
    def items(self):
        shown = list(self.bag.items())[self.top:self.top + self.PER_PAGE]
        return [Item(name, count, (300, 500 + 100 * i)) for i, (name, count) in enumerate(shown)]

    def read_window(self, _img, title=True):
        if self.window is None:
            return None
        shown = self.title(self.window[0]) if title else None
        return Window(shown, self.amount(self.window[1]), self.MINUS, self.PLUS, self.YES, self.NO)


BAG = {"Potion": 22, "Max Potion": 121, "Poké Ball": 5341, "Great Ball": 295, "Ultra Ball": 140, "Master Ball": 4,
       "Razz Berry": 156, "Golden Razz Berry": 299, "Silver Pinap Berry": 293,
       "Incense": 59, "Star Piece": 138, "Lucky Egg": 17, "Rare Candy": 374, "Rare Candy XL": 483, "Fast TM": 69}
KEEP = {"potion": 0, "maxpotion": 100, "pokeball": 2000, "greatball": 0, "ultraball": 200, "razzberry": 0,
        "goldenrazzberry": 200}


@mock.patch.object(flow.time, "sleep", lambda s: None)
class CleaningUp(unittest.TestCase):
    still_on = staticmethod(lambda *a, **k: None)

    def test_another_account_on_the_phone(self):
        game = Game(self, BAG, KEEP)
        self.still_on = mock.Mock(side_effect=flow.accounts.AccountNotConfirmed("B"))
        with self.assertRaises(flow.accounts.AccountNotConfirmed):
            self.clean(game)
        self.assertEqual(game.taps, 0)

    def test_new_items_move_the_rows(self):
        game = Game(self, BAG, KEEP)
        scrolls = []

        def moved(a, b):
            scrolls.append(1)
            return None if len(scrolls) in (2, 5) else 900 if self.now != self.before else 0
        self.moved = moved
        run = self.clean(game)
        self.assertEqual(len(game.said_yes), 6)  # each item once
        self.assertEqual(run.close_bag.call_count, 3)
        self.moved = lambda a, b: None
        with self.assertRaises(flow.BagMoved):
            self.clean(Game(self, BAG, KEEP))

    def clean(self, game, **options):
        with mock.patch.object(flow, "GiftStateMachine"):
            run = flow.ItemCleanup(game, account="A", log=lambda m: None, **options)
        self.run_ = run
        run.open_bag = lambda: bool(setattr(game, "top", 0))
        run.close_bag = mock.Mock()
        run._still_page = lambda: (setattr(self, "before", getattr(self, "now", 0)), setattr(self, "now", game.top),
                                   np.zeros((2400, 1, 3), np.uint8))[-1]
        run._items_on = lambda page: game.items()
        clock = iter(range(10 ** 6))
        with mock.patch.object(flow.discard_window, "read", game.read_window), \
                mock.patch.object(flow, "moved", getattr(self, "moved", lambda a, b: 900 if self.now != self.before else 0)), \
                mock.patch.object(flow.time, "monotonic", lambda: next(clock)), \
                mock.patch.object(flow.accounts, "load", return_value={"A": {}}), \
                mock.patch.object(flow.accounts, "check_still_on", self.still_on), \
                mock.patch.object(flow.item_limits, "for_account", return_value=game.keep):
            run.run()
        return run

    def test_everything_over_a_limit(self):
        game = Game(self, BAG, KEEP)
        self.clean(game)
        self.assertEqual(game.bag, {
            "Max Potion": 100, "Poké Ball": 2000, "Ultra Ball": 140, "Master Ball": 4, "Golden Razz Berry": 200,
            "Silver Pinap Berry": 293, "Incense": 59, "Star Piece": 138, "Lucky Egg": 17, "Rare Candy": 374,
            "Rare Candy XL": 483, "Fast TM": 69})
        self.assertEqual(dict(game.said_yes), {"Potion": 22, "Max Potion": 21, "Poké Ball": 3341, "Great Ball": 295,
                                               "Razz Berry": 156, "Golden Razz Berry": 99})

    def test_only_one_item(self):
        game = Game(self, BAG, KEEP)
        self.clean(game, only=["Great Ball"])
        self.assertEqual(game.said_yes, [("Great Ball", 295)])

    def test_every_amount_from_either_end(self):
        for count, keep in ((2, 1), (3, 1), (50, 49), (50, 1), (300, 150), (301, 150), (9999, 9000), (9999, 1), (7, 0), (1, 0)):
            game = Game(self, {"Great Ball": count}, {"greatball": keep})
            self.clean(game)
            self.assertEqual(game.said_yes, [("Great Ball", count - keep)], (count, keep))

    def test_a_count_that_reads_on_the_second_look(self):
        game = Game(self, BAG, {"greatball": 0, "fasttm": 10})
        items, looks = game.items, []

        def once_unread():
            looks.append(1)
            return [i._replace(count=None) if i.name == "Great Ball" and len(looks) < 3 else i for i in items()]
        game.items = once_unread
        run = self.clean(game)
        self.assertEqual(game.said_yes, [("Great Ball", 295), ("Fast TM", 59)])
        self.assertEqual((run.skipped, run.unread), ({}, {}))

    def test_one_percent_over_is_close_enough(self):
        for count, keep, thrown in ((2020, 2000, []), (2021, 2000, [("Great Ball", 21)]), (1, 0, [("Great Ball", 1)]),
                                    (101, 100, []), (21, 20, [("Great Ball", 1)])):
            game = Game(self, {"Great Ball": count}, {"greatball": keep})
            self.clean(game)
            self.assertEqual(game.said_yes, thrown, (count, keep))

    def test_items_without_a_limit_are_never_opened(self):
        game = Game(self, BAG, {})
        self.clean(game)
        self.assertEqual((game.said_yes, game.taps), ([], 0))

    def test_an_item_the_scripts_do_not_know(self):
        game = Game(self, {"Potion": 5, "Master Ball": 4}, {"potion": 5, "masterball": 0})
        with mock.patch.object(item_limits, "section", lambda name: 0):
            self.clean(game)
        self.assertEqual((game.said_yes, game.taps), ([], 0))

    def test_further_down_the_bag(self):
        """TMs are last here: it has to get there, past everything else."""
        game = Game(self, BAG, {"fasttm": 10})
        self.clean(game)
        self.assertEqual(game.said_yes, [("Fast TM", 59)])

    def test_stops_after_the_last_section_with_a_limit(self):
        game = Game(self, BAG, {"potion": 0})
        self.clean(game)
        self.assertLess(game.top, len(BAG) - game.PER_PAGE - 1)

    def test_nothing_thrown_away_unless_the_window_agrees(self):
        for change in (dict(amount=lambda n: None), dict(amount=lambda n: n * 10)):
            game = Game(self, {"Great Ball": 295}, {"greatball": 100})
            vars(game).update(change)
            run = self.clean(game)
            self.assertEqual(game.said_yes, [])
            self.assertIsNone(game.window)  # answered NO
            self.assertIn("Great Ball", run.skipped)

    def test_an_item_spelled_two_ways(self):
        """"Poké Ball" sometimes reads as "Poke Ball"."""
        game = Game(self, {"Poké Ball": 300}, {"pokeball": 100})
        game.amount = lambda n: None  # so it gets skipped, and must stay skipped
        items, looks = game.items, []

        def spelled():
            looks.append(1)
            return [i._replace(name="Poke Ball" if len(looks) % 2 else "Poké Ball") for i in items()]
        game.items = spelled
        self.clean(game)
        self.assertEqual(game.taps, 2)  # the bin and NO, once
        self.assertEqual(game.said_yes, [])

    def test_the_window_of_another_item_stops_everything(self):
        for title in ("Rare Candy", None):
            game = Game(self, BAG, KEEP)
            game.title = lambda n: title
            with self.assertRaises(flow.BagError):
                self.clean(game)
            self.assertEqual(game.said_yes, [])
            self.assertIsNone(game.window)  # answered NO
            self.assertEqual(game.taps, 2)  # its bin and NO, nothing after

    def test_a_wrong_count_in_the_bag(self):
        game = Game(self, {"Great Ball": 29}, {"greatball": 10})
        items = game.items
        game.items = lambda: [i._replace(count=295) for i in items()]
        self.assertIn("Great Ball", self.clean(game).skipped)
        self.assertEqual(game.said_yes, [])

    def test_the_amount_changes_at_the_last_moment(self):
        game = Game(self, {"Great Ball": 295}, {"greatball": 100})
        looks = []

        def title(name):
            looks.append(name)
            if game.window[1] == 195:  # set; this is the look before YES
                game.window[1] = 250
            return name
        game.title = title
        with self.assertRaises(flow.BagError):
            self.clean(game)
        self.assertEqual(game.said_yes, [])
        self.assertIsNone(game.window)

    def test_somebody_touches_the_phone(self):
        for tap in range(1, 6):
            game = Game(self, {"Great Ball": 295}, {"greatball": 290})

            def touched():
                if game.taps >= tap:
                    game.taps -= 1
                    raise PhoneTouchedError("touched")
            game.on_tap = touched
            with self.assertRaises(PhoneTouchedError):
                self.clean(game)
            self.assertEqual(game.said_yes, [])
            self.assertEqual(game.taps, tap - 1)
            self.assertIsNone(self.run_.unchecked)

    def test_the_link_drops_right_after_yes(self):
        game = Game(self, {"Great Ball": 295}, {"greatball": 290})
        items = game.items

        def gone():
            if game.said_yes:
                raise AdbConnectionError("gone")
            return items()
        game.items = gone
        with self.assertRaises(AdbConnectionError):
            self.clean(game)
        self.assertEqual(self.run_.unchecked, "Great Ball")
        game.items = lambda: [i._replace(count=None) for i in items()] if game.said_yes else items()
        game.bag, game.said_yes = {"Great Ball": 295}, []
        self.clean(game)
        self.assertEqual(self.run_.unchecked, "Great Ball")
        self.clean(Game(self, BAG, KEEP))
        self.assertIsNone(self.run_.unchecked)

    def test_unattended_takes_the_exact_name(self):
        self.still_on = mock.Mock(side_effect=AssertionError("not strict enough"))
        with mock.patch.object(flow.accounts, "check_exactly", side_effect=flow.accounts.AccountNotConfirmed("B")):
            game = Game(self, BAG, KEEP)
            with self.assertRaises(flow.accounts.AccountNotConfirmed):
                self.clean(game, unattended=True)
        self.assertEqual(game.taps, 0)
        with mock.patch.object(flow.accounts, "check_exactly"):
            self.clean(game, unattended=True)
        self.assertEqual(len(game.said_yes), 6)

    def test_holds_never_overshoot(self):
        for steps in range(flow.TAP_STEPS + 1, 9000, 7):
            self.assertGreaterEqual(flow.hold_ms(steps), 50)
            self.assertLessEqual(flow.hold_ms(steps) // 50 + 2, steps)


if __name__ == "__main__":
    unittest.main()
