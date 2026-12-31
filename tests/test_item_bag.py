import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from flows import items as flow
from src import item_bag, item_limits
from tools import items as tool

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return cv2.imread(str(FIXTURES / f"{name}.png"))


def read(name):
    img = load(name)
    found = [item_bag.read_item(img, c) for c in item_bag.find_bins(img)]
    return {i.name: i.count for i in found if i}


class Reading(unittest.TestCase):
    """Real captures from both phones."""

    def test_top_of_the_bag(self):
        self.assertEqual(read("item_bag_top_1080x2400"), {
            "Potion": 22, "Super Potion": 7, "Hyper Potion": 5, "Max Potion": 121, "Revive": 13, "Max Revive": 135,
            "Poké Ball": 5341, "Great Ball": 295, "Ultra Ball": 140})  # Master Balls have no bin

    def test_other_phone(self):
        self.assertEqual(read("item_bag_top_1080x2340"), {
            "Max Potion": 69, "Max Revive": 81, "Poké Ball": 7123, "Great Ball": 3, "Ultra Ball": 174})

    def test_two_line_names_and_an_item_cut_off_at_the_bottom(self):
        self.assertEqual(read("item_bag_next_1080x2400"), {
            "Razz Berry": 156, "Nanab Berry": 188, "Pinap Berry": 114, "Golden Razz Berry": 299,
            "Silver Pinap Berry": 293})  # Incense's name is off screen

    def test_end_of_the_bag(self):
        self.assertEqual(read("item_bag_end_1080x2400"), {
            "Elite Charged TM": 18, "Sun Stone": 58, "King's Rock": 69, "Metal Coat": 61, "Dragon Scale": 37,
            "Upgrade": 30, "Sinnoh Stone": 9, "Unova Stone": 14})

    def test_the_x_touching_a_digit(self):
        found = read("item_bag_lures_1080x2340")
        self.assertEqual(found["Golden Lure Module"], 4)
        self.assertEqual(found["Elite Fast TM"], 20)
        self.assertNotIn(None, found.values())

    def test_digits_that_touch(self):
        """The 6 and 4 of 164 ran together, which once read as 1."""
        found = read("item_bag_berries_1080x2340")
        self.assertEqual(found["Golden Razz Berry"], 164)
        self.assertEqual(found["Silver Pinap Berry"], 598)

    def test_a_list_at_rest_between_two_pixels(self):
        for name in ("item_bag_top_1080x2400", "item_bag_end_1080x2400", "item_bag_lures_1080x2340",
                     "item_bag_berries_1080x2340"):
            img = load(name)
            for centre in item_bag.find_bins(img):
                crop = item_bag._crop(img, centre, item_bag.COUNT_BOX)
                if crop is None:
                    continue
                for part in (0.25, 0.5, 0.75):
                    shifted = cv2.warpAffine(crop, np.float32([[1, 0, 0], [0, 1, part]]), crop.shape[1::-1],
                                             borderMode=cv2.BORDER_REPLICATE)
                    self.assertEqual(item_bag.read_count(shifted), item_bag.read_count(crop))
                    self.assertIsNotNone(item_bag.read_count(shifted), (name, centre))

    def test_a_name_behind_the_x_is_not_read(self):
        img = load("item_bag_end_1080x2400")
        self.assertIsNone(item_bag._crop(img, (635, 2003), item_bag.NAME_BOX))
        self.assertIsNotNone(item_bag._crop(img, (305, 2003), item_bag.NAME_BOX))

    def test_no_bins_elsewhere(self):
        for name in ("main_menu_1080x2400", "main_menu_1080x2340", "overworld_1080x2340"):
            self.assertEqual(item_bag.find_bins(load(name)), [], name)


class DoubtfulCounts(unittest.TestCase):
    """A count that isn't certain must be None, never a wrong number."""

    def setUp(self):
        img = load("item_bag_top_1080x2400")
        self.crop = item_bag._crop(img, (305, 1566), item_bag.COUNT_BOX).copy()
        self.assertEqual(item_bag.read_count(self.crop), 5341)

    def test_nothing_there(self):
        self.assertIsNone(item_bag.read_count(np.full_like(self.crop, 240)))

    def test_first_digit_hidden(self):
        self.crop[:, 40:68] = self.crop[2, 60]
        self.assertIsNone(item_bag.read_count(self.crop))

    def test_a_digit_missing_in_between(self):
        self.crop[:, 93:121] = self.crop[2, 60]
        self.assertIsNone(item_bag.read_count(self.crop))

    def test_a_digit_that_runs_into_the_picture(self):
        for x in (69, 94, 123):
            crop = self.crop.copy()
            crop[0:44, x + 14:x + 60] = 60
            self.assertIsNone(item_bag.read_count(crop), x)

    def test_every_smudged_digit(self):
        for x in (44, 69, 94, 123):
            crop = self.crop.copy()
            crop[24:32, x:x + 24] = 150
            self.assertIn(item_bag.read_count(crop), (None, 5341), x)


class DoubtfulNames(unittest.TestCase):
    def test_a_name_that_lost_a_word(self):
        for name, centre, lost in (("Max Potion", (305, 1044), slice(0, 145)), ("Super Potion", (635, 655), slice(0, 165)),
                                   ("Max Potion", (305, 1044), slice(140, 328))):
            crop = item_bag._crop(load("item_bag_top_1080x2400"), centre, item_bag.NAME_BOX).copy()
            self.assertEqual(item_bag.read_name(crop), name)
            crop[:, lost] = 250
            self.assertIsNone(item_bag.read_name(crop), name)


class Scrolling(unittest.TestCase):
    def test_measures_the_distance(self):
        page = load("item_bag_top_1080x2400")
        self.assertEqual(flow.moved(page, page), 0)
        after = np.vstack([page[900:], page[:900]])
        self.assertEqual(flow.moved(page, after), 900)

    def test_too_far_is_not_a_distance(self):
        # Really one swipe apart, about 1770px: Incense was never shown whole.
        self.assertIsNone(flow.moved(load("item_bag_top_1080x2400"), load("item_bag_next_1080x2400")))


class FakePhone:
    """A bag as one long picture; the header and the X don't scroll."""

    HEAD, STEP = 470, 980

    def __init__(self, pages=3):
        top = load("item_bag_top_1080x2400")
        self.top = top
        rng = np.random.default_rng(1)
        filler = [cv2.resize(rng.integers(0, 255, (40, 27, 3), np.uint8), (1080, 1600)) for _ in range(pages)]
        self.long = np.vstack([top[self.HEAD:2180], *filler])
        self.y = 0
        self.taps, self.swipes = [], []
        self.ignored = set()  # swipes, counted from 1, the game doesn't notice
        self.popups = 0  # captures from now with something over the switch

    def capture(self):
        img = self.top.copy()
        window = self.long[self.y:self.y + 2180 - self.HEAD]
        img[self.HEAD:self.HEAD + len(window)] = window
        if self.popups:
            self.popups -= 1
            img[180:290, 800:1040] = 90
        return img

    def swipe(self, *args):
        self.swipes.append(args)
        if len(self.swipes) in self.ignored:
            return
        self.y = min(self.y + self.STEP, len(self.long) - (2180 - self.HEAD))


def preview_on(phone):
    with mock.patch.object(flow, "GiftStateMachine"):
        run = flow.ItemPreview(phone, account="A", log=lambda m: None)
    run.sm.nav.capture = phone.capture
    return run


@mock.patch.object(flow.time, "sleep", lambda s: None)
class ReadingTheWholeBag(unittest.TestCase):
    def test_reads_to_the_end_without_tapping(self):
        phone = FakePhone()
        items = preview_on(phone).read_bag()
        self.assertEqual(items["Poké Ball"], 5341)
        self.assertEqual(len(items), 9)
        self.assertEqual(phone.taps, [])
        # Always up the list: pulling down at the top closes the bag.
        self.assertTrue(all(y1 > y2 for _, y1, _, y2, _ in phone.swipes))

    def test_a_scroll_that_could_have_skipped_a_row_stops_it(self):
        phone = FakePhone()
        phone.STEP = 1400
        with self.assertRaises(flow.BagMoved):
            preview_on(phone).read_bag()

    def test_an_ignored_swipe_is_not_the_end(self):
        phone = FakePhone()
        run = preview_on(phone)
        run.read_bag()
        needed = len(phone.swipes)
        phone = FakePhone()
        phone.ignored = {2}
        preview_on(phone).read_bag()
        self.assertEqual(len(phone.swipes), needed + 1)

    def test_waits_for_popups_to_clear(self):
        phone = FakePhone()
        phone.popups = 5
        self.assertEqual(preview_on(phone).read_bag()["Poké Ball"], 5341)

    def test_bag_gone(self):
        phone = FakePhone()
        run = preview_on(phone)
        menu = load("main_menu_1080x2400")
        run.sm.nav.capture = lambda: menu
        with mock.patch.object(flow, "POPUP_WAIT_S", 0.3), self.assertRaises(flow.BagError):
            run.read_bag()

    def test_one_name_in_two_places(self):
        run = preview_on(FakePhone())
        potion = item_bag.Item("Potion", 22, (305, 655))
        with self.assertRaises(flow.BagError):
            run._by_name([[305, 655, potion], [305, 1044, potion._replace(count=121)]])
        self.assertEqual(run._by_name([[305, 655, potion], [305, 1044, None]]), {"Potion": 22})


class Starting(unittest.TestCase):
    def test_refuses_before_touching_the_phone(self):
        run = preview_on(mock.Mock(touch_mark=5))
        run.account = "b"
        with mock.patch.object(flow.accounts, "load", return_value={"B": {}}):
            with self.assertRaises(flow.accounts.AccountNotConfirmed):
                run.run()
            run.account, run.adb.touch_mark = "B", None
            with self.assertRaises(flow.BagError):
                run.run()
        run.adb.tap.assert_not_called()
        run.sm.ensure_overworld.assert_not_called()


class Views(unittest.TestCase):
    def test_grid_and_list(self):
        for name, view in (("item_bag_top_1080x2400", flow.GRID), ("item_bag_top_1080x2340", flow.GRID),
                           ("item_bag_list_1080x2400", flow.LIST)):
            self.assertEqual(flow.ItemPreview._view(load(name))[0], view, name)
        self.assertIsNone(flow.ItemPreview._view(load("main_menu_1080x2400")))
        # What the GO Plus just collected, over the switch.
        self.assertIsNone(flow.ItemPreview._view(load("item_bag_popups_1080x2340")))

    def test_items_button_and_the_x(self):
        for name in ("main_menu_1080x2400", "main_menu_1080x2340"):
            x, y = flow.find(load(name), "menu_items", region=(0.5, 0.6, 1.0, 1.0)).center
            self.assertAlmostEqual(x, 840, delta=5)
            self.assertAlmostEqual(y, load(name).shape[0] - 388, delta=5)
        for name in ("item_bag_top_1080x2400", "item_bag_top_1080x2340"):
            x, y = flow.find_close_button(load(name)).center
            self.assertAlmostEqual(x, 540, delta=10)
            self.assertAlmostEqual(y, load(name).shape[0] - 165, delta=15)


class Limits(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(item_limits, "LIMITS_FILE", Path(folder.name) / "item_limits.json")
        patch.start()
        self.addCleanup(patch.stop)

    def plan(self, items, account="A"):
        return {line.name: line.discard for line in flow.plan(items, item_limits.for_account(account))}

    def test_only_what_is_over_a_limit(self):
        item_limits.change("Poké Ball", 2000)
        item_limits.change("Great Ball", 0)
        item_limits.change("Ultra Ball", 200)
        self.assertEqual(self.plan({"Poké Ball": 5341, "Great Ball": 295, "Ultra Ball": 140, "Rare Candy": 374}),
                         {"Poké Ball": 3341, "Great Ball": 295, "Ultra Ball": 0, "Rare Candy": None})

    def test_no_limits_means_nothing(self):
        self.assertEqual(self.plan({"Poké Ball": 5341}), {"Poké Ball": None})

    def test_a_limit_is_for_that_item_only(self):
        item_limits.change("Potion", 0)
        item_limits.change("Razz Berry", 0)
        self.assertEqual(self.plan({"Max Potion": 9, "Golden Razz Berry": 9}),
                         {"Max Potion": None, "Golden Razz Berry": None})

    def test_unread_count_is_skipped(self):
        item_limits.change("Great Ball", 0)
        self.assertEqual(self.plan({"Great Ball": None}), {"Great Ball": None})

    def test_an_accounts_own_number_wins(self):
        item_limits.change("Great Ball", 0)
        item_limits.change("Ultra Ball", 200)
        item_limits.change("Great Ball", 50, account="B")
        item_limits.change("Ultra Ball", None, account="B")
        bag = {"Great Ball": 60, "Ultra Ball": 300}
        self.assertEqual(self.plan(bag), {"Great Ball": 60, "Ultra Ball": 100})
        self.assertEqual(self.plan(bag, "B"), {"Great Ball": 10, "Ultra Ball": None})

    def test_names_as_typed(self):
        for typed, item in (("pokeballs", "Poké Ball"), ("ULTRA BALL", "Ultra Ball"), ("max revives", "Max Revive"),
                            ("razz berry", "Razz Berry")):
            self.assertEqual(item_limits.known_name(typed), (item, None))
        self.assertEqual(item_limits.known_name("Grate Ball"), (None, "Great Ball"))
        self.assertEqual(item_limits.known_name("zzzz"), (None, None))

    def test_anything_with_a_bin_can_have_a_limit(self):
        for name in ("Fast TM", "Sun Stone", "Incense", "Rare Candy"):
            self.assertEqual(item_limits.known_name(name), (name, None))
        for name in ("Master Ball", "Camera", "Egg Incubator"):  # the game has no bin for these
            self.assertFalse(item_limits.known(name), name)
            item_limits.change(name, 0)  # as if somebody edited the file
        self.assertEqual(item_limits.for_account("A"), {})

    def test_never_beats_a_limit_for_everyone(self):
        item_limits.change("Fast TM", 5)
        item_limits.change("Fast TM", None, account="A")
        self.assertEqual(self.plan({"Fast TM": 69}), {"Fast TM": None})
        self.assertEqual(self.plan({"Fast TM": 69}, "B"), {"Fast TM": 64})

    def run_tool(self, *args):
        with redirect_stdout(StringIO()) as out, mock.patch.object(tool.accounts, "load", return_value={"A": {}}):
            tool.main(list(args))
        return out.getvalue()

    def test_command(self):
        self.assertIn("no limits yet", self.run_tool())
        self.assertIn("keep 0", self.run_tool("keep", "great balls", "0"))
        self.assertEqual(item_limits.for_account("A"), {"greatball": 0})
        self.run_tool("never", "Great Ball")
        self.assertEqual(item_limits.for_account("A"), {})
        for bad in (("keep", "Grate Ball", "0"), ("keep", "Great Ball", "0", "--account", "Nobody"),
                    ("keep", "Great Ball", "0", "--account", ""), ("keep", "Master Ball", "0")):
            with self.assertRaises(SystemExit):
                self.run_tool(*bad)
        self.assertEqual(item_limits.for_account("A"), {})


if __name__ == "__main__":
    unittest.main()
