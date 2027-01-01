"""Compares the item bag with the limits set in tools/items.py.

ItemPreview only says what is over. The only things it taps are the map's
Poke Ball, ITEMS, the grid/list switch and the bag's X.

ItemCleanup throws away what is over, which can't be undone. It presses
YES only once the discard window itself, read afresh, names the item and
shows an amount that leaves at least the limit. Anything else ends in NO.
Only items with a limit can be thrown away, and only ones in
item_limits.KNOWN_ITEMS.

The "Upgrade Item Bag?" banner under the switch spends coins; nothing is
ever tapped there.
"""

import random
import time
from collections import namedtuple
from datetime import datetime

import cv2

from src import account_ocr, accounts, config, discard_window, item_bag, item_limits, questions
from src.adb_client import AppNotInFrontError
from src.gift_state_machine import GiftStateMachine, TransitionError
from src.popup_guard import find_close_button
from src.template_matcher import find

TOP = (0.7, 0.04, 1.0, 0.14)  # where the grid/list switch is
GRID, LIST = "bag_view_grid", "bag_view_list"

# A slow drag, so the list doesn't coast on: 1200px in 1.5s went 1770px.
SCROLL = (0.72, 0.42)  # from, to, as parts of the screen height
SCROLL_MS = 1800
MAX_SCROLLS = 25
MAX_RESTARTS = 5  # per run, after BagMoved
# The piece of the page looked for on the next one to see how far it moved.
MARK = (1500, 1800)
MARK_MATCH = 0.9
END_OF_LIST_PX = 20
# A row fits whole between the banner and the X only if a scroll moves less
# than this.
MAX_SCROLL_PX = 1300
# Scrolls in a row that change nothing before it's the end of the bag, and
# not a swipe the game ignored.
END_SCROLLS = 2
# The same item on two pages is this close to where it was.
SAME_PLACE_PX = 40
# What the GO Plus collects pops up over the right of the bag, starting on
# top of the grid/list switch.
POPUP_WAIT_S = 30

# The amount in the discard window goes up or down by one per tap, and by
# one every 50ms while a button is held (measured on both phones).
STEP_MS = 50
MAX_HOLD_MS = 10_000
TAP_STEPS = 6  # this close, tap instead
MAX_ADJUSTMENTS = 60
# The GO Plus throws and collects while this runs, so a total may have
# moved this much since it was read in the bag.
DRIFT = 20
# Over the limit by no more than this part of it is close enough.
CLOSE_ENOUGH = 0.01

# discard: how many are over the limit; keep: the limit, or None.
Line = namedtuple("Line", "name count keep discard")


class BagError(TransitionError):
    pass


class BagMoved(BagError):
    """The rows aren't where they were. Normal when the GO Plus collects an
    item there were none of, which adds an entry in the middle."""


def how_many_over(count, keep):
    return count - keep if count - keep > keep * CLOSE_ENOUGH else 0


def plan(items, limits):
    """One Line per item. `limits` is item_limits.for_account()."""
    lines = []
    for name, count in items.items():
        keep = limits.get(item_bag.key(name))
        over = None if keep is None or count is None else how_many_over(count, keep)
        lines.append(Line(name, count, keep, over))
    return lines


def moved(before, after):
    """How many pixels the list went up between two frames, or None if
    what was on screen before can't be found again."""
    mark = before[MARK[0]:MARK[1], 60:950]
    _, score, _, (_, y) = cv2.minMaxLoc(cv2.matchTemplate(after[:, 60:950], mark, cv2.TM_CCOEFF_NORMED))
    return MARK[0] - y if score >= MARK_MATCH else None


class ItemPreview:
    def __init__(self, adb, account=None, log=print):
        self.adb = adb
        self.account = account
        self.log = log
        self.sm = GiftStateMachine(adb, log=log)

    def _delay(self):
        time.sleep(random.uniform(*config.ACTION_DELAY_RANGE))

    def _wait_for(self, what, look, timeout=10):
        deadline = time.monotonic() + timeout
        while True:
            img = self.sm.nav.capture()
            found = look(img)
            if found:
                return img, found
            if time.monotonic() >= deadline:
                raise BagError(f"waited {timeout}s for {what}, but it didn't show")
            time.sleep(0.3)

    def open_bag(self):
        """From the map to the bag in grid view. True if it was in list
        view before."""
        _, ball = self._wait_for("the map", lambda img: find(img, "screen_overworld", region=(0.3, 0.85, 0.7, 1.0)))
        self.adb.tap(*ball.center)
        _, button = self._wait_for("the main menu", lambda img: find(img, "menu_items", region=(0.5, 0.6, 1.0, 1.0)))
        self._delay()
        self.adb.tap(*button.center)
        _, (view, switch) = self._wait_for("the item bag", self._view, timeout=POPUP_WAIT_S)
        self._delay()
        if view == GRID:
            return False
        self._switch_view(switch, GRID)
        return True

    @staticmethod
    def _view(img):
        for view in (GRID, LIST):
            if match := find(img, view, region=TOP):
                return view, match
        return None

    def _switch_view(self, switch, view):
        x = switch.x + switch.width * (1 if view == GRID else 3) // 4
        self.adb.tap(x, switch.center[1])
        self._wait_for(f"the bag's {view}", lambda img: find(img, view, region=TOP))
        self._delay()

    def read_bag(self):
        """{name: count} for every item with a bin icon, top to bottom.
        A count that couldn't be read is None; an item whose name couldn't
        is left out, and logged."""
        cells = []  # [x, y from the top of the bag, Item or None]
        scrolled = still = 0
        page = self._still_page()
        for _ in range(MAX_SCROLLS):
            self._read_page(page, scrolled, cells)
            height = page.shape[0]
            self.adb.swipe(540, round(height * SCROLL[0]), 540, round(height * SCROLL[1]), SCROLL_MS)
            before, page = page, self._still_page()
            distance = moved(before, page)
            if distance is None or not -END_OF_LIST_PX <= distance <= MAX_SCROLL_PX:
                raise BagMoved(f"can't tell how far the bag scrolled, so an item could be missed ({distance})")
            scrolled += distance
            still = still + 1 if distance <= END_OF_LIST_PX else 0
            self.log(f"  scrolled {distance}px, {len(cells)} items so far")
            if still == END_SCROLLS:
                return self._by_name(cells)
        raise BagError(f"the bag didn't end after {MAX_SCROLLS} scrolls")

    @staticmethod
    def _read_page(page, scrolled, cells):
        for x, y in item_bag.find_bins(page):
            cell = next((c for c in cells if abs(c[0] - x) <= SAME_PLACE_PX
                         and abs(c[1] - y - scrolled) <= SAME_PLACE_PX), None)
            if cell is None:
                cell = [x, y + scrolled, None]
                cells.append(cell)
            if cell[2] is None or cell[2].name is None or cell[2].count is None:
                cell[2] = item_bag.read_item(page, (x, y)) or cell[2]

    def _by_name(self, cells):
        items, unread = {}, 0
        for _x, _y, item in cells:
            if item is None or item.name is None:
                unread += 1
            elif any(item_bag.key(item.name) == item_bag.key(name) for name in items):
                # A misread name, or the bag was rearranged meanwhile.
                raise BagMoved(f"found '{item.name}' in two places")
            else:
                items[item.name] = item.count
        if unread:
            self.log(f"  {unread} item(s) left out: the name couldn't be read")
        return items

    def _from_the_top(self, work):
        """work(), started over with the bag reopened if its rows moved."""
        for left in range(MAX_RESTARTS, -1, -1):
            try:
                return work()
            except BagMoved as exc:
                self.adb.check_untouched()
                if not left:
                    raise
                self.log(f"  {exc} -- reopening the bag")
                self.close_bag(False)
                self.open_bag()

    def _still_page(self):
        """A frame of the bag at rest with no popups over it."""
        deadline = time.monotonic() + POPUP_WAIT_S
        before = None
        while time.monotonic() < deadline:
            page = self.sm.nav.capture()
            clear = self._view(page) is not None
            if clear and before is not None and moved(before, page) == 0:
                return page
            before = page if clear else None
            time.sleep(0.4)
        raise BagError("the item bag isn't on screen any more, or something keeps covering it")

    def close_bag(self, was_list):
        if was_list:
            _, (_, switch) = self._wait_for("the bag's switch", self._view, timeout=POPUP_WAIT_S)
            self._switch_view(switch, LIST)
        _, button = self._wait_for("the bag's X", find_close_button)
        self.adb.tap(*button.center)
        self._delay()
        self.sm.ensure_overworld()

    def save_failure_shot(self):
        try:
            path = config.SCREENSHOTS_DIR / f"items_failure_{self.adb.serial}_{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imwrite(str(path), self.sm.nav.capture())
            self.log(f"  failure screenshot: {path}")
        except Exception as exc:  # noqa: BLE001 -- must never hide the failure itself
            self.log(f"  couldn't take a failure screenshot ({type(exc).__name__}: {exc})")

    def _start(self):
        """Up to the open bag. True if it was in list view before."""
        if self.account is not None and self.account not in accounts.load():
            raise accounts.AccountNotConfirmed(f"'{self.account}' isn't one of your accounts")
        self.adb.watch_touches()  # somebody else's tap ends the run
        if self.adb.touch_mark is None:
            raise BagError("the phone doesn't say when it was last touched, so this can't step aside for you")
        self.sm.ensure_overworld()
        if self.account is None:
            self.account = accounts.account_for_run(
                self.sm.nav.capture, log=self.log,
                ask=lambda text, img: questions.ask_now(self.adb.serial, text, account_ocr.name_picture(img)))
        else:
            self._check_account()
        self.log(f"  account: {self.account}")
        return self.open_bag()

    def _check_account(self):
        accounts.check_still_on(self.account, self.sm.nav.capture, log=self.log)

    def run(self):
        was_list = self._start()
        items = self._from_the_top(self.read_bag)
        self.adb.check_untouched()
        self.close_bag(was_list)
        lines = plan(items, item_limits.for_account(self.account))
        self.report(lines)
        return lines

    def report(self, lines):
        self.log(f"Item bag of {self.account} (preview, nothing is thrown away):")
        for line in lines:
            note = ("never touched" if line.keep is None else
                    "COUNT NOT READ, would be skipped" if line.count is None else
                    f"keep {line.keep}" + (f", would throw away {line.discard}" if line.discard else ""))
            self.log(f"  {line.name:<24}{'?' if line.count is None else line.count:>6}  {note}")
        self.log(f"Would throw away {sum(line.discard or 0 for line in lines)} items in total.")


def hold_ms(steps):
    """How long to hold a button for almost `steps`, never more."""
    return min(MAX_HOLD_MS, round((steps * 0.95 - 3) * STEP_MS))


class ItemCleanup(ItemPreview):
    """only: names of items to clean up, or None for all with a limit.
    unattended: nobody is watching, so be stricter about the account."""

    def __init__(self, adb, account=None, log=print, only=None, unattended=False):
        super().__init__(adb, account=account, log=log)
        self.unattended = unattended
        self.unchecked = None  # thrown away, but what's left hasn't been looked at
        self.only = only and {item_bag.key(name) for name in only}
        self.thrown_away = {}  # {name: how many}
        self.skipped = {}  # {name: why}
        self.unread = {}  # {key: name} of items whose count hasn't been read yet

    def _check_account(self):
        if self.unattended:
            accounts.check_exactly(self.account, self.sm.nav.capture)
        else:
            super()._check_account()

    def run(self):
        was_list = self._start()
        limits = {name: keep for name, keep in item_limits.for_account(self.account).items()
                  if self.only is None or name in self.only}
        self.log(f"Throwing away what is over the limits of {self.account}")
        try:
            self._from_the_top(lambda: self._work_through_bag(limits))
            self.adb.check_untouched()
            self.close_bag(was_list)
        finally:
            self.report_cleanup()

    def _work_through_bag(self, limits):
        page = self._still_page()
        still = 0
        for _ in range(MAX_SCROLLS):
            # Items that are gone make room for the next ones, so the page
            # is read again after each.
            while target := self._over_limit(page, limits):
                self._throw_away(target, limits[item_bag.key(target.name)])
                page = self._still_page()
            if self._past_the_last(page, limits):
                return
            height = page.shape[0]
            self.adb.swipe(540, round(height * SCROLL[0]), 540, round(height * SCROLL[1]), SCROLL_MS)
            before, page = page, self._still_page()
            distance = moved(before, page)
            if distance is None or not -END_OF_LIST_PX <= distance <= MAX_SCROLL_PX:
                raise BagMoved(f"can't tell how far the bag scrolled ({distance})")
            still = still + 1 if distance <= END_OF_LIST_PX else 0
            if still == END_SCROLLS:
                return
        raise BagError(f"the bag didn't end after {MAX_SCROLLS} scrolls")

    @staticmethod
    def _items_on(page):
        return [i for i in (item_bag.read_item(page, c) for c in item_bag.find_bins(page)) if i and i.name]

    def _over_limit(self, page, limits):
        """The first item on the page to throw some of away, or None."""
        done = {item_bag.key(name) for name in (*self.thrown_away, *self.skipped)}
        for item in self._items_on(page):
            name = item_bag.key(item.name)
            keep = limits.get(name)
            if keep is None or not item_limits.known(item.name) or name in done:
                continue
            if item.count is None:
                self.unread[name] = item.name  # it may read on the next page
                continue
            self.unread.pop(name, None)
            if how_many_over(item.count, keep):
                return item
        return None

    def _past_the_last(self, page, limits):
        """Whether the page is all below the sections that have limits."""
        last = max((item_limits.section(name) for name in limits), default=-1)
        sections = [item_limits.section(i.name) for i in self._items_on(page)]
        return bool(sections) and all(s is not None and s > last for s in sections)

    def _skip(self, name, why):
        self.skipped[name] = why
        self.log(f"  {name}: skipped, {why}")

    def _throw_away(self, item, keep):
        self.adb.tap(*item.bin)
        try:
            window = self._open_window()
            if window is None:
                self._skip(item.name, "its discard window didn't open")
                return
            if window.item is None or item_bag.key(window.item) != item_bag.key(item.name):
                # Something is off, so no other item is tried either. The
                # window is answered with NO below.
                raise BagError(f"tapped {item.name}, but the discard window says {window.item!r}")
            amount = self._set_amount(window, item, keep)
            if amount is None:
                self._say_no(window)
                return
            self._say_yes(window, item, amount)
        except BagError:
            self._leave_window()
            raise
        self.thrown_away[item.name] = amount
        self.log(f"  {item.name}: threw away {amount}")
        self._check_what_is_left(item, amount, keep)

    def _window(self, title=False):
        return discard_window.read(self.sm.nav.capture(), title=title)

    def _open_window(self, timeout=6):
        """The window once it has stopped moving, or None."""
        deadline = time.monotonic() + timeout
        before = None
        while time.monotonic() < deadline:
            window = self._window(title=True)
            if window and window == before:
                return window
            before = window
            time.sleep(0.3)
        return None

    def _amount(self, tries=4):
        """The amount shown, the same in two looks, or None."""
        before = None
        for _ in range(tries):
            time.sleep(0.4)  # the last tap may still be counting
            window = self._window()
            if window is None:
                raise BagError("the discard window closed by itself")
            if window.amount is not None and window.amount == before:
                return window.amount
            before = window.amount
        return None

    def _set_amount(self, window, item, keep):
        """Sets the amount to what leaves `keep`. Returns it, or None (and
        why, in self.skipped) if that's not certain."""
        if self._amount() != 1:
            return self._skip(item.name, "the discard window didn't start at 1")
        self.adb.tap(*window.minus)  # below 1 is everything there is
        total = self._amount()
        if total is None or (total == 1 and item.count != 1):
            return self._skip(item.name, "the total couldn't be read in the discard window")
        if abs(total - item.count) > DRIFT:
            return self._skip(item.name, f"the bag says {item.count} but the discard window says {total}")
        want = total - keep
        if want < 1:
            return self._skip(item.name, "it's no longer over the limit")
        self.log(f"  {item.name}: {total} there, keeping {keep}, so throwing away {want}")
        now = total
        if want - 1 < total - want:  # shorter from the other end
            self.adb.tap(*window.plus)
            now = self._amount()
            if now != 1:
                return self._skip(item.name, "the amount didn't go back to 1")
        for _ in range(MAX_ADJUSTMENTS):
            if now == want:
                return want
            button = window.plus if now < want else window.minus
            steps = abs(want - now)
            if steps <= TAP_STEPS:
                self.adb.tap(*button)
            else:
                self.adb.swipe(*button, *button, hold_ms(steps))
            now = self._amount()
            if now is None:
                return self._skip(item.name, "the amount couldn't be read")
        return self._skip(item.name, f"the amount wouldn't go to {want}")

    def _say_yes(self, window, item, amount):
        """The last look before something that can't be undone."""
        last = self._window(title=True)
        if (last is None or last.item is None or last.amount != amount or last.minus != window.minus
                or item_bag.key(last.item) != item_bag.key(item.name) or not item_limits.known(last.item)):
            raise BagError(f"the discard window changed at the last moment: {last}")
        if self.adb.seconds_since_touch() is None:
            raise BagError("the phone stopped saying when it was last touched")
        self.adb.resend = False
        self.unchecked = item.name
        try:
            self.adb.tap(*last.yes)
        except AppNotInFrontError:
            self.unchecked = None  # raised instead of tapping
            raise
        finally:
            self.adb.resend = True
        self._wait_closed()

    def _say_no(self, window):
        self.adb.tap(*window.no)
        self._wait_closed()

    def _wait_closed(self, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(0.5)
            if self._window() is None:
                return
        raise BagError("the discard window didn't close")

    def _leave_window(self):
        """NO, if the window is still there. Best effort: the run is
        already ending because of something else."""
        window = self._window()
        if window:
            self.adb.tap(*window.no)

    def _check_what_is_left(self, item, amount, keep):
        page = self._still_page()
        left = next((i.count for i in self._items_on(page) if item_bag.key(i.name) == item_bag.key(item.name)), 0)
        self.log(f"  {item.name}: {'?' if left is None else left} left")
        if left is not None and abs(left - keep) > DRIFT:
            raise BagError(f"{item.name}: expected about {keep} left after throwing away {amount}, but the bag says {left}")
        if left is not None:
            self.unchecked = None

    def report_cleanup(self):
        self.log(f"Threw away {sum(self.thrown_away.values())} items: "
                 + (", ".join(f"{n} {name}" for name, n in self.thrown_away.items()) or "nothing"))
        unread = {name: "its count couldn't be read" for name in self.unread.values()}
        for name, why in {**unread, **self.skipped}.items():
            self.log(f"  not touched: {name} ({why})")
