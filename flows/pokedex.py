"""Reads the Pokedex, one type at a time (Pokemon, shiny, lucky, ...), and
saves which Pokemon are caught. It only looks: the taps are the map's Poke
Ball, POKEDEX, the types, the first region and the X.

The game shows how many are caught in each region, so every type is added
up and compared with that. A type that doesn't match isn't saved.
"""

import random
import time
from datetime import datetime

import cv2

from src import account_ocr, accounts, config, pokedex, pokedex_page, questions
from src.gift_state_machine import GiftStateMachine, TransitionError
from src.popup_guard import find_close_button
from src.template_matcher import find

POKEDEX_X, POKEDEX_FROM_BOTTOM = 240, 916  # in the main menu, both phones
FIRST_REGION = (400, 450)

# From, to (parts of the screen height) and how long: about three rows, so
# at least one is on both pages.
SCROLL, SCROLL_MS = (0.75, 0.46), 1500
BACK_UP, BACK_UP_MS = (0.4, 0.6), 1200
MAX_PAGES = 200
MAX_BACK_UPS = 6  # in a row
# Scrolls in a row that show nothing new before it's the end.
END_SCROLLS = 3
# The next row is 335px down, or about 450 with the name of a region in between.
NEXT_ROW_PX = 620
MAX_LOOKS = 4  # at one page, while something is lying over it


class PokedexError(TransitionError):
    pass


class PokedexReader:
    """types: which of pokedex.TYPES to read. results: {type: {number: state}}
    of those that added up. problems: {type: why not}."""

    def __init__(self, adb, types, account=None, log=print):
        self.adb = adb
        self.types = [t for t in pokedex.TYPES if t in types]
        self.account = account
        self.log = log
        self.sm = GiftStateMachine(adb, log=log)
        self.results = {}
        self.problems = {}
        self.conflicts = []  # readings of this type that contradict each other

    def _delay(self):
        time.sleep(random.uniform(*config.ACTION_DELAY_RANGE))

    def _wait_for(self, what, look, timeout=10):
        deadline = time.monotonic() + timeout
        while True:
            found = look(self.sm.nav.capture())
            if found is not None and found is not False:  # 0 caught is an answer
                return found
            if time.monotonic() >= deadline:
                raise PokedexError(f"waited {timeout}s for {what}, but it didn't show")
            time.sleep(0.3)

    def run(self):
        self._start()
        self._open()
        for kind in self.types:
            self._choose_type(kind)
            states, problem = self._read_type(kind)
            self._tap_x()  # back to the regions, from the top
            self._wait_for("the regions", pokedex_page.read_total)
            # Somebody's tap since the last one of ours could have moved it.
            self.adb.check_in_front()
            self.adb.check_untouched()
            if problem:
                self.problems[kind] = problem
                self.log(f"  {kind}: NOT SAVED, {problem}")
                continue
            self.results[kind] = states
            self.log(f"  {kind}: {pokedex.summary(states)}")
            pokedex.save(self.account, kind, states, log=self.log)
        self._tap_x()
        self.sm.ensure_overworld()

    def _start(self):
        if self.account is not None and self.account not in accounts.load():
            raise accounts.AccountNotConfirmed(f"'{self.account}' isn't one of your accounts")
        self.adb.watch_touches()  # somebody else's tap ends the run
        if self.adb.touch_mark is None:
            raise PokedexError("the phone doesn't say when it was last touched, so this can't step aside for you")
        img = self.sm.nav.capture()
        if self._type_on(img):  # left open by a scan that was cut off
            if pokedex_page.read_total(img) is None:  # in the list, not at its regions
                self._tap_x()
                self._wait_for("the regions", pokedex_page.read_total)
            self._tap_x()
        self.sm.ensure_overworld()
        if self.account is None:
            self.account = accounts.account_for_run(
                self.sm.nav.capture, log=self.log,
                ask=lambda text, img: questions.ask_now(self.adb.serial, text, account_ocr.name_picture(img)))
        else:
            accounts.check_still_on(self.account, self.sm.nav.capture, log=self.log)
        self.log(f"  account: {self.account}")

    def _open(self):
        ball = self._wait_for("the map", lambda img: find(img, "screen_overworld", region=(0.3, 0.85, 0.7, 1.0)))
        self.adb.tap(*ball.center)
        self._delay()
        self._wait_for("the main menu", lambda img: find(img, "menu_items", region=(0.5, 0.6, 1.0, 1.0)))
        self.adb.tap(POKEDEX_X, self.adb.screen_size().height - POKEDEX_FROM_BOTTOM)
        self._wait_for("the Pokedex", self._type_on, timeout=20)
        self._delay()

    def _choose_type(self, kind):
        """The types are side by side and the chosen one moves to the
        middle, so go one over until it's the right one."""
        names = list(pokedex.ALL_TYPES)
        for _ in range(2 * len(names)):
            chosen = self._wait_for("the Pokedex's types", self._steady_type)
            if chosen.name == kind:
                return
            step = 1 if names.index(kind) > names.index(chosen.name) else -1
            self.adb.tap(chosen.right + 100 if step > 0 else chosen.left - 100, chosen.y)
            self._delay()
        raise PokedexError(f"couldn't get to {kind}")

    @staticmethod
    def _type_on(img):
        return pokedex_page.chosen_type(img, pokedex.ALL_TYPES)

    def _steady_type(self, img):
        first = self._type_on(img)
        time.sleep(0.5)
        second = self._type_on(self.sm.nav.capture())
        return first if first == second else None

    def _read_type(self, kind):
        """({number: state}, what's wrong with them or None)"""
        self.conflicts = []
        total = self._wait_for("how many are caught", pokedex_page.read_total)
        self.log(f"Reading {kind}, {total} caught")
        self.adb.tap(*FIRST_REGION)
        self._wait_for("the first region", lambda img: any(
            cell and cell.number == 1 for _, row in pokedex_page.read_page(img) for cell in row), timeout=15)
        states, by_region = {}, {}
        last, still = set(), 0
        for count in range(1, MAX_PAGES + 1):
            page = self._page(states, by_region, last, kind not in pokedex.NO_SILHOUETTES)
            still = still + 1 if page == last else 0
            if still == END_SCROLLS:
                break
            last = page
            if count % 10 == 0:
                self.log(f"  page {count}: up to number {max(page)}")
            self._swipe(SCROLL, SCROLL_MS)
        else:
            raise PokedexError(f"the list didn't end after {MAX_PAGES} scrolls")
        img = self.sm.nav.capture()
        rows = pokedex_page.read_page(img)
        if {cell.number for _, row in rows for cell in row if cell} != last or not pokedex_page.ends_here(img, rows):
            raise PokedexError("the list stopped scrolling before its end")
        for number in pokedex.after_last(max(last, key=pokedex.LIST_ORDER.index)):
            self._set(states, number, pokedex.NOT_LISTED)
        return states, "; ".join(self.conflicts) or pokedex.check(states, total, by_region)

    def _swipe(self, part, duration):
        height = self.adb.screen_size().height
        self.adb.swipe(540, round(height * part[0]), 540, round(height * part[1]), duration)
        time.sleep(0.7)

    def _page(self, states, by_region, last, silhouettes):
        """Adds what's on screen now; returns the numbers on it. Scrolls
        back up if it has nothing in common with the page before."""
        looks = []
        for _ in range(MAX_BACK_UPS + 1):
            seen = set()
            for _ in range(MAX_LOOKS):
                img = self.sm.nav.capture()
                rows = pokedex_page.read_page(img, silhouettes)
                looks.append(rows)
                seen |= {cell.number for _, row in rows for cell in row if cell}
                if region := pokedex_page.read_region(img, pokedex.REGIONS):
                    by_region.setdefault(region[0], set()).add(region[1])
                if rows and all(None not in row for _, row in rows):
                    break
                time.sleep(0.5)  # something is lying over it
            if not last or last & seen:
                break
            self.log("  scrolled too far, going back a bit")
            self._swipe(BACK_UP, BACK_UP_MS)
        else:
            raise PokedexError("lost the place in the list")
        for rows in looks:
            self._add(states, rows)
        return seen

    def _add(self, states, rows):
        before = None  # (y of its row, number) of the cell before this one
        for top, row in rows:
            for cell in row:
                if cell is None:
                    before = None
                    continue
                self._set(states, cell.number, cell.state)
                if before and top - before[0] < NEXT_ROW_PX:
                    left_out = pokedex.left_out(before[1], cell.number)
                    if left_out is None:
                        self._conflict(f"{cell.number} read right after {before[1]}")
                    for number in left_out or ():
                        self._set(states, number, pokedex.NOT_LISTED)
                before = top, cell.number

    def _set(self, states, number, state):
        if states.setdefault(number, state) != state:
            self._conflict(f"{number} read as both {states[number]} and {state}")

    def _conflict(self, what):
        if what not in self.conflicts:
            self.conflicts.append(what)
            self.log(f"  {what}")
            self.save_failure_shot()

    def _tap_x(self):
        button = self._wait_for("the Pokedex's X", lambda img: self._type_on(img) and find_close_button(img, "pokedex"))
        self.adb.tap(*button.center)
        self._delay()

    def save_failure_shot(self):
        try:
            path = config.SCREENSHOTS_DIR / f"pokedex_failure_{self.adb.serial}_{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imwrite(str(path), self.sm.nav.capture())
            self.log(f"  failure screenshot: {path}")
        except Exception as exc:  # noqa: BLE001 -- must never hide the failure itself
            self.log(f"  couldn't take a failure screenshot ({type(exc).__name__}: {exc})")
