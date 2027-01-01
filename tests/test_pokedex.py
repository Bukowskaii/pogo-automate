import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from flows import pokedex as flow
from src import pokedex, pokedex_page
from src.pokedex import NOT_LISTED, REGIONS, TYPES
from src.pokedex_page import CAUGHT, MISSING, SEEN, Cell

FIXTURES = Path(__file__).parent / "fixtures"
LETTERS = {CAUGHT: "c", SEEN: "s", MISSING: "m"}


def load(name):
    return cv2.imread(str(FIXTURES / f"{name}.png"))


def read(name, silhouettes=True):
    return [" ".join(f"{c.number}{LETTERS[c.state]}" if c else "?" for c in row)
            for _, row in pokedex_page.read_page(load(name), silhouettes)]


class Pages(unittest.TestCase):
    """Real captures."""

    def test_shiny_with_silhouettes(self):
        self.assertEqual(read("pokedex_shiny_1080x2400"), [
            "164s 165c 166m 167c", "168m 169s 170c 171m", "172c 173c 174c 175c", "176c 177c 178m 179c",
            "180c 181c 182m 183c"])

    def test_top_of_the_list(self):
        self.assertEqual(read("pokedex_shiny_top_1080x2400"), [
            "1c 2c 3c 4c", "5m 6m 7c 8c", "9c 10c 11m 12c", "13c 14c 15c 16c"])

    def test_lucky(self):
        self.assertEqual(read("pokedex_lucky_1080x2400"), [
            "164m 165c 166m 167c", "168c 169m 170c 171m", "172m 173m 174m 175m", "176m 177c 178m 179c",
            "180c 181c 182m 183c"])

    def test_small_ones_on_the_lucky_pattern(self):  # seen live: read as silhouettes
        self.assertIn("602c", read("pokedex_lucky_small_1080x2400", silhouettes=False)[1])

    def test_normal(self):
        self.assertEqual(read("pokedex_normal_1080x2400"), [
            " ".join(f"{n}c" for n in range(first, first + 4)) for first in range(164, 184, 4)])

    def test_plain_blue_ones_are_no_silhouettes(self):  # Quagsire, seen live
        self.assertEqual(read("pokedex_normal_blue_1080x2400")[0], "192c 193c 194c 195c")
        page = load("pokedex_normal_blue_1080x2400")
        self.assertLess(pokedex_page.flatness(page, pokedex_page.find_rows(page)[0], 3), 0.3)

    def test_picture_as_wide_as_its_cell_is_no_row(self):  # Entei, seen live
        self.assertEqual(read("pokedex_normal_wide_1080x2400"), [
            " ".join(f"{n}c" for n in range(first, first + 4)) for first in (244, 248, 252, 256)])

    def test_regions_are_no_rows(self):
        self.assertEqual(read("pokedex_shiny_regions_1080x2400"), [])

    def test_other_colours(self):
        for name, kind, count, first in (("perfect", "100%", 93, "1c 2c 3c 4c"), ("purified", "PURIFIED", 55, "1c 2c 3m 4c"),
                                         ("shadow", "SHADOW", 66, "1c 2c 3m 4c")):
            page = load(f"pokedex_{name}_top_1080x2400")
            self.assertEqual(pokedex_page.chosen_type(page, pokedex.ALL_TYPES).name, kind)
            self.assertEqual(pokedex_page.read_region(page, REGIONS), ("KANTO", count))
            self.assertEqual(read(f"pokedex_{name}_top_1080x2400")[0], first)
        page = load("pokedex_perfect_regions_1080x2400")
        self.assertEqual(pokedex_page.chosen_type(page, pokedex.ALL_TYPES).name, "100%")
        self.assertEqual(pokedex_page.read_total(page), 514)

    def test_small_ones_next_to_the_shadow_mark(self):  # Magnemite, seen live
        self.assertEqual(read("pokedex_shadow_1080x2400"), ['67m 68s 69c 70c', '71m 72c 73m 74c', '75m 76m 77m 78m', '79c 80m 81c 82m', '83m 86m 87m 88c'])

    def test_last_row_with_one_cell(self):
        self.assertEqual(read("pokedex_shiny_end_1080x2400"), ["808c"])

    def test_end_of_the_list(self):
        for name, end in (("shiny_end", True), ("shiny", False), ("normal_wide", False), ("lucky_end", True)):
            page = load(f"pokedex_{name}_1080x2400")
            self.assertEqual(pokedex_page.ends_here(page, pokedex_page.read_page(page)), end, name)

    def test_only_empty_places_are_left_off(self):
        self.assertEqual(read("pokedex_lucky_end_1080x2400"), ["1018m 1019m 1020m 1021m", "1022m 1023m 1024m"])
        page = load("pokedex_lucky_1080x2400")
        page[650:690, 780:1060] = (200, 120, 80)  # over the top of 171
        self.assertEqual([len(row) for _, row in pokedex_page.read_page(page)], [4] * 5)

    def test_covered_cell_is_not_guessed(self):
        page = load("pokedex_lucky_1080x2400")
        page[600:645, 300:400] = (200, 120, 80)  # over the number of 165
        self.assertEqual(pokedex_page.read_page(page)[0][1][1], None)

    def test_chosen_type(self):
        for name, kind in (("shiny", "SHINY"), ("lucky", "LUCKY"), ("normal", "POKÉMON"), ("shiny_regions", "SHINY")):
            self.assertEqual(pokedex_page.chosen_type(load(f"pokedex_{name}_1080x2400"), TYPES).name, kind)
        for other in ("overworld_1080x2340", "main_menu_1080x2400", "item_bag_top_1080x2400"):
            self.assertIsNone(pokedex_page.chosen_type(load(other), TYPES))

    def test_count_tesseract_misread(self):  # a clear 55, read as 35 every time
        self.assertEqual(pokedex_page.read_region(load("pokedex_xxl_1080x2340"), REGIONS), ("HOENN", 55))

    def test_unclear_count_is_not_guessed(self):
        page = load("pokedex_xxl_1080x2340")
        page[150:200, 520:534] = page[150, 500]  # the left half of the first 5
        self.assertIsNone(pokedex_page.read_region(page, REGIONS))

    def test_damaged_digit_is_no_slash(self):
        page = load("pokedex_normal_1080x2400")
        x1, y1, x2, y2 = pokedex_page._find_label(page, *pokedex_page.HEADER_Y, (110, 420), (55, 90), middle=True)
        label = page[y1 + 6:y2 - 6, x1 + 20:x2 - 20]  # 100/100
        self.assertEqual(pokedex_page.read_count(label), 100)
        white = np.flatnonzero((label.min(axis=2) > 200).any(axis=0))
        parts = np.split(white, np.flatnonzero(np.diff(white) > 1) + 1)
        for part in parts[1], parts[2], parts[-1]:
            for keep in 2, 12, 20:
                damaged = label.copy()
                damaged[:, part[0] + keep:part[-1] + 1] = label[2, 2]
                self.assertIsNone(pokedex_page.read_count(damaged), (part[0], keep))

    def test_count_with_nothing_to_read(self):
        for shape in (0, 100, 3), (40, 0, 3), (40, 100, 3):
            self.assertIsNone(pokedex_page.read_count(np.full(shape, 90, np.uint8)))

    def test_counts(self):
        for name, region in (("shiny_top", ("KANTO", 96)), ("shiny", ("JOHTO", 64)), ("lucky", ("JOHTO", 48)),
                             ("normal", ("JOHTO", 100)), ("shiny_end", ("UNIDENTIFIED", 1)), ("shiny_regions", None)):
            page = load(f"pokedex_{name}_1080x2400")
            self.assertEqual(pokedex_page.read_region(page, REGIONS), region)
            self.assertEqual(pokedex_page.read_total(page), 469 if region is None else None)


class Book(unittest.TestCase):
    def test_every_number_once(self):
        self.assertEqual(sorted(pokedex.LIST_ORDER), list(range(1, 1026)))
        self.assertEqual((pokedex.names()[1], pokedex.names()[808], pokedex.names()[1025]),
                         ("Bulbasaur", "Meltan", "Pecharunt"))

    def test_types_as_typed(self):
        self.assertEqual([pokedex.type_called(t) for t in ("pokemon", "Pokémon", "100", "100%", "xxl")],
                         ["POKÉMON", "POKÉMON", "100%", "100%", "XXL"])
        for text in ("mega", "main", "", "%", "shiny%"):
            with self.assertRaises(ValueError):
                pokedex.type_called(text)
        self.assertEqual(len({pokedex.path("A", kind) for kind in TYPES}), len(TYPES))

    def test_left_out(self):
        self.assertEqual(pokedex.left_out(807, 810), ())
        self.assertEqual(pokedex.left_out(1024, 808), (1025,))
        self.assertEqual(pokedex.left_out(5, 8), (6, 7))
        self.assertIsNone(pokedex.left_out(8, 5))
        self.assertIsNone(pokedex.left_out(5, 5000))

    def test_check(self):
        states = dict.fromkeys(pokedex.LIST_ORDER, MISSING) | {1: CAUGHT, 2: SEEN, 152: CAUGHT}
        counts = dict.fromkeys(REGIONS, {0}) | {"KANTO": {1}, "JOHTO": {1}}
        self.assertIsNone(pokedex.check(states, 2, counts))
        self.assertIn("KANTO", pokedex.check(states, 2, counts | {"KANTO": {2}}))
        self.assertIn("read as 1 and 2", pokedex.check(states, 2, counts | {"KANTO": {1, 2}}))
        self.assertIn("says 3 caught", pokedex.check(states, 3, counts))

        # A region without a count: the total makes up for one, not for two.
        del counts["KANTO"]
        self.assertIsNone(pokedex.check(states, 2, counts))
        self.assertIn("says 3 caught", pokedex.check(states, 3, counts))
        del counts["HISUI"]
        self.assertIn("KANTO and HISUI couldn't be read", pokedex.check(states, 2, counts))
        unlisted = states | dict.fromkeys(REGIONS["HISUI"], NOT_LISTED)
        self.assertIsNone(pokedex.check(unlisted, 2, counts))
        del states[7]
        self.assertIn("couldn't be read: 7", pokedex.check(states, 2, counts))

    def test_save_and_load(self):
        states = dict.fromkeys(pokedex.LIST_ORDER, MISSING)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(pokedex, "FOLDER", Path(folder)):
            self.assertEqual(pokedex.load("Someone", "POKÉMON"), {})
            pokedex.save("Someone", "POKÉMON", states, log=lambda m: None)
            self.assertEqual([f.name for f in Path(folder).iterdir()], ["Someone_pokemon.csv"])
            said = []
            pokedex.save("Someone", "POKÉMON", states | {29: CAUGHT}, log=said.append)
            self.assertEqual(pokedex.load("Someone", "POKÉMON"), states | {29: CAUGHT})
            self.assertEqual(said[1:], ["    29 Nidoran♀: missing -> caught"])


class FakeList:
    """A phone showing the grid: rows of cells, scrolled by the swipes."""

    def __init__(self, caught=(), absent=(), jumps=()):
        self.rows = []
        for numbers in REGIONS.values():
            here = [n for n in numbers if n not in absent]
            self.rows += [here[i:i + 4] for i in range(0, len(here), 4)]
        self.caught, self.jumps, self.at = set(caught), list(jumps), 0
        self.covered = {}  # {number: looks it stays covered}
        self.grid = False

    def tap(self, x, y):
        self.grid = True

    def swipe(self, x1, y1, x2, y2, ms):
        step = (self.jumps.pop(0) if self.jumps else 3) if y1 > y2 else -2
        self.at = min(max(0, self.at + step), len(self.rows) - 1)

    def read_page(self, img, silhouettes=True):
        return [(300 + 335 * i, [self._cell(n) for n in row])
                for i, row in enumerate(self.rows[self.at:self.at + 4])] if self.grid else []

    def _cell(self, number):
        if self.covered.get(number):
            self.covered[number] -= 1
            return None
        return Cell(number, CAUGHT if number in self.caught else MISSING)

    def ends_here(self, img, rows):
        return self.at + 4 >= len(self.rows)

    def read_region(self, img, names):
        region = pokedex.region_of(self.rows[self.at][0])
        return region, sum(n in REGIONS[region] for n in self.caught)


class Scanning(unittest.TestCase):
    def scan(self, phone, total=None):
        reader = flow.PokedexReader.__new__(flow.PokedexReader)
        reader.adb, reader.log = phone, lambda m: None
        phone.screen_size = lambda: mock.Mock(height=2400)
        reader.sm = mock.Mock()
        with mock.patch.object(flow.pokedex_page, "read_page", phone.read_page), \
                mock.patch.object(flow.pokedex_page, "read_region", phone.read_region), \
                mock.patch.object(flow.pokedex_page, "read_total", lambda img: len(phone.caught)), \
                mock.patch.object(flow.pokedex_page, "ends_here", phone.ends_here), \
                mock.patch.object(flow.time, "sleep"):
            states, problem = reader._read_type("SHINY")
        return states, problem

    def test_whole_list(self):
        caught = {1, 151, 152, 500, 808, 1024}
        states, problem = self.scan(FakeList(caught, absent={809, 1025}))
        self.assertIsNone(problem)
        self.assertEqual({n for n, s in states.items() if s == CAUGHT}, caught)
        self.assertEqual({n for n, s in states.items() if s == NOT_LISTED}, {809, 1025})

    def test_goes_back_when_it_scrolled_too_far(self):
        states, problem = self.scan(FakeList({20, 40}, jumps=[3, 9, 3, 7]))
        self.assertIsNone(problem)

    def test_waits_for_what_covers_a_cell(self):
        phone = FakeList({20})
        phone.covered = {20: 2}
        self.assertIsNone(self.scan(phone)[1])

    def test_cell_that_stays_covered_is_reported(self):
        phone = FakeList({20})
        phone.covered = {20: 999}
        self.assertIn("couldn't be read: 20", self.scan(phone)[1])

    def test_two_looks_at_one_page_that_differ_are_reported(self):
        phone = FakeList()
        states = iter([MISSING, CAUGHT] + [MISSING] * 999)  # the first look only waits for the list
        phone.covered = {3: 2}
        cell = phone._cell
        phone._cell = lambda n: Cell(n, next(states)) if n == 2 else cell(n)
        self.assertIn("2 read as both caught and missing", self.scan(phone)[1])

    def test_reading_from_before_going_back_counts_too(self):
        phone = FakeList({1}, jumps=[3, 9])
        states = iter([SEEN] + [MISSING] * 99)
        phone._cell = lambda n: Cell(n, next(states) if n == 53 else CAUGHT if n == 1 else MISSING)
        self.assertIn("53 read as both seen and missing", self.scan(phone)[1])

    def test_list_that_stops_moving_is_not_its_end(self):
        phone = FakeList()
        phone.jumps = [3] * 5 + [0] * 999
        with self.assertRaisesRegex(flow.PokedexError, "before its end"):
            self.scan(phone)

    def test_two_different_readings_are_reported(self):
        phone = FakeList()
        phone.covered = {}
        cells = iter([CAUGHT] * 2 + [MISSING] * 99)  # one look is just to see that the list is open
        phone._cell = lambda n: Cell(n, next(cells) if n == 13 else MISSING)
        self.assertIn("13 read as both caught and missing", self.scan(phone)[1])


if __name__ == "__main__":
    unittest.main()
