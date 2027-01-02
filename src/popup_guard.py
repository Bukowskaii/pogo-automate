"""Gets a stalled phone back to the overworld by closing whatever is
sitting on top of it (event cards, news, a screen a dead run left open).

Used by tools/goplus_watchdog.py. The hard part is not closing things,
it's NOT closing things something else is using, so a tap needs all of:

  1. No other tool holds the phone (src.phone_lock -- the caller holds
     the lock around tick()).
  2. The phone has been off the overworld on every check for STALL_S,
     over at least MIN_SIGHTINGS checks. One overworld or ambiguous read
     starts the count again.
  3. NOBODY has touched the screen for STALL_S, by Android's own clock.
     adb-injected taps reset that clock just like fingers do (confirmed
     live 2026-12-22: never above ~8s during a gift run, climbing
     steadily on the idle phone), so this independently covers automation
     that doesn't take the lock and the user playing by hand. The longest
     quiet stretch in December's run logs was 50s.
  4. Pokemon GO is the focused window -- not another app, the
     notification shade or the lock screen.
  5. A close X (or a card with none, see below) is found in the same
     place on two frames in a row, and still nobody has touched the phone.

After a gift run the watchdog itself started has failed, the stall is
known to be its own, so expect_stall() shortens both waits to
QUICK_STALL_S for a while. Every other rule still applies.

Anything unknown (a dumpsys that won't parse, say) counts as "don't".

Only the X is ever tapped -- never OK, CLAIM, or anything else, since on
an unknown card those can accept or spend something. The one exception is
MAYBE LATER, which always declines: the Weekly Challenge invitation has no
X and ignores Back (seen live 2026-12-29). Some other cards have no
X, just a button (the Weekly Challenge one: LET'S GO!). If the dimmed map
is visible behind such a card, Android's Back key closes it without
accepting anything (confirmed live 2026-12-22). Back is also tried, once,
when a card's X has ignored IGNORED_TAPS taps. Anything else is
screenshotted for a human instead, as is a screen that ignores Back too.

Two known screens are exceptions, having nothing to close and nothing to
choose: "Eggs ready to hatch!" gets a single tap (see hatch_eggs), and the
"Stay Aware of Your Surroundings" startup warning gets its OK."""

import time

import cv2

from src.app_focus import POGO_PACKAGE
from src.evidence import save_shot, save_shot_and_state
from src.navigator import NavigatorError
from src.template_matcher import SCALE_SEARCH, find

STALL_S = 180
MIN_SIGHTINGS = 3
QUICK_STALL_S = 30
# Untouched this long off the overworld, the screen gets photographed (once
# per stall), so there's a record even if someone clears it before we act.
SHOT_AFTER_S = 60
# How long expect_stall() lasts. Past this the phone has most likely been
# picked up and put to some other use, so the normal wait applies again.
QUICK_WINDOW_S = 900

# Where the game puts its close X on every full-screen card and menu:
# bottom centre. Over 160 saved captures, searching only this box scored
# <=0.36 on every frame without an X (all overworld captures included)
# and >=0.756 on every frame with one -- the lowest being the smaller /
# translucent variants on the postcard and main menu, which is why this
# is looser than DEFAULT_MATCH_THRESHOLD.
CLOSE_REGION = (0.38, 0.86, 0.62, 0.97)
CLOSE_THRESHOLD = 0.70
# The sort menu is the one known screen whose X is bottom-RIGHT.
CLOSE_REGION_BY_SCREEN = {"friends_sort_menu": (0.75, 0.86, 1.0, 0.97)}
CLOSE_TEMPLATES = ("close_x_icon_solid", "close_x_icon_outline")
# The weekly Adventure Sync summary's X: bigger, in a filled teal circle, and
# high enough that CLOSE_REGION cuts it in half.
TEAL_X = "close_x_icon_teal"
TEAL_X_REGION = (0.38, 0.80, 0.62, 0.97)
# Looked for only on a card with no X.
MAYBE_LATER = "maybe_later"
MAYBE_LATER_REGION = (0.2, 0.6, 0.8, 0.9)
# Warnings with one button and no X: screen -> (button, where). Each button
# is looked for on its own screen and never on an unknown card.
WARNING_BUTTONS = {
    "safety_warning": ("safety_warning_ok", (0.2, 0.6, 0.8, 0.9)),
    "weather_warning": ("weather_warning_ok", (0.2, 0.55, 0.8, 0.8)),
}

MAX_TAPS = 6  # deepest known stack is confirm > picker > friend > list > map
MAX_ATTEMPTS = 3  # per stall; after that leave it for a human
# A tap that leaves the picture as it was did nothing. On 2026-12-24 and
# -25 a card's X was tapped 18 times that way, so after this many, try Back.
IGNORED_TAPS = 2
# Mean grey-level difference below which two frames are the same picture.
# Saved repeats of one screen score <=0.2, different screens >=9.9.
SAME_PICTURE = 3.0
# Slack when asking "was the last touch ours?" -- adb round-trips.
TOUCH_SLACK_S = 3

# Hatching plays by itself after one tap and ends on the Pokemon list (which
# has an X) or the map. It's over once either has held still this long.
HATCH_TIMEOUT_S = 120
HATCH_POLL_S = 2.0
HATCH_STEADY_LOOKS = 3
# If the "ready to hatch" screen is still up after this, the tap missed.
HATCH_TAP_MISSED_S = 15

# What the caller passes tick() when a frame matched several screens.
AMBIGUOUS = "ambiguous"
# What _locate() returns for a card over the map that has no close X.
CARD_WITHOUT_X = "card without X"
# Likewise for the screen that wants a tap to start hatching.
EGGS_READY = "eggs_ready"


def find_close_button(img, screen=None):
    if screen in WARNING_BUTTONS:
        name, region = WARNING_BUTTONS[screen]
        return find(img, name, region=region, scales=SCALE_SEARCH)
    region = CLOSE_REGION_BY_SCREEN.get(screen, CLOSE_REGION)
    hits = [m for m in (find(img, t, threshold=CLOSE_THRESHOLD, region=region) for t in CLOSE_TEMPLATES) if m]
    if hits:
        return max(hits, key=lambda m: m.score)
    if screen is not None:
        return None
    return (find(img, TEAL_X, region=TEAL_X_REGION)
            or find(img, MAYBE_LATER, region=MAYBE_LATER_REGION, scales=SCALE_SEARCH))


def read_screen(nav, img=None):
    try:
        return nav.identify(screenshot=img)
    except NavigatorError:
        return AMBIGUOUS


def same_spot(first, second):
    """Whether two looks (Match, one of the names above, or None) agree."""
    if first is None or second is None:
        return False
    if isinstance(first, str) or isinstance(second, str):
        return first == second
    return max(abs(a - b) for a, b in zip(first.center, second.center)) <= 5


def same_picture(first, second):
    """Whether two frames show the same thing, status bar aside."""
    small = [cv2.resize(img[img.shape[0] // 20:], (108, 216), interpolation=cv2.INTER_AREA)
             for img in (first, second)]
    return cv2.absdiff(*small).mean() < SAME_PICTURE


def hatch_eggs(adb, nav, log, clock=time.monotonic, sleep=time.sleep):
    """On the "Eggs ready to hatch!" screen: taps it once, then keeps its
    hands off until the animations are over. Doesn't close what they end
    on. False if the tap missed or they never ended."""
    height, width = nav.capture().shape[:2]
    log("  eggs ready to hatch -- tapping once, then waiting for the animations")
    adb.tap(width // 2, height // 2)
    start = clock()
    last, steady = None, 0
    while clock() - start < HATCH_TIMEOUT_S:
        sleep(HATCH_POLL_S)
        img = nav.capture()
        seen = nav.identify_among(("overworld", "weather_warning", EGGS_READY), screenshot=img)
        if seen == EGGS_READY:
            if clock() - start > HATCH_TAP_MISSED_S:
                log("  still on the eggs screen -- the tap didn't register")
                return False
            last, steady = None, 0
            continue
        seen = seen or find_close_button(img)
        steady = steady + 1 if same_spot(last, seen) else int(seen is not None)
        last = seen
        if steady >= HATCH_STEADY_LOOKS:
            log(f"  hatching finished after {clock() - start:.0f}s")
            return True
    log(f"  hatching still not finished after {HATCH_TIMEOUT_S}s")
    return False


class PopupGuard:
    def __init__(self, adb, nav, log, stall_s=STALL_S, clock=time.monotonic, sleep=time.sleep):
        self.adb = adb
        self.nav = nav
        self.log = log
        self.stall_s = stall_s
        self.clock = clock
        self.sleep = sleep
        self.quick_until = None
        self.reset()

    @property
    def quick(self):
        """Whether expect_stall() is in effect; the caller should check
        more often than usual while it is."""
        return self.quick_until is not None and self.clock() < self.quick_until

    def expect_stall(self):
        """A gift run we started just failed: whatever is on screen is its
        leftovers. Ends at the next overworld sighting, or QUICK_WINDOW_S."""
        self.reset()
        self.quick_until = self.clock() + QUICK_WINDOW_S

    def stand_down(self):
        """Something else is driving the phone."""
        self.reset()
        self.quick_until = None

    def reset(self):
        """Start counting the stall again from scratch."""
        self.since = None
        self.sightings = 0
        self.attempts = 0
        self.photographed = False
        self.reported = set()

    def tick(self, screen):
        """One check. `screen` is what the caller just identified: a
        screen name, None (unrecognized) or AMBIGUOUS. Returns True if it
        brought the phone back to the overworld."""
        if screen in ("overworld", AMBIGUOUS):
            if screen == "overworld" and self.photographed:
                self.log(f"  popup guard: back on the overworld after {self.clock() - self.since:.0f}s, "
                         f"not by the guard (attempts made: {self.attempts})")
            self.reset()
            if screen == "overworld":
                self.quick_until = None
            return False
        now = self.clock()
        stall_s = min(QUICK_STALL_S, self.stall_s) if self.quick else self.stall_s
        if self.since is None:
            self.since = now
        self.sightings += 1
        if not self.photographed and screen != "locked" and self._blocker(SHOT_AFTER_S) is None:
            self._photograph(screen)
        if self.sightings < MIN_SIGHTINGS or now - self.since < stall_s:
            return False
        if self.attempts >= MAX_ATTEMPTS:
            return False
        blocker = "the touch lock is on" if screen == "locked" else self._blocker(stall_s)
        if blocker:
            self._report(f"  popup guard: off home for {now - self.since:.0f}s, leaving it alone: {blocker}")
            return False
        self.attempts += 1
        self.log(f"  popup guard: stalled on '{screen}' for {now - self.since:.0f}s with no touches "
                 f"-- closing it (attempt {self.attempts}/{MAX_ATTEMPTS})")
        if self._close_all(stall_s):
            self.stand_down()
            return True
        if self.attempts >= MAX_ATTEMPTS:
            self.log("  popup guard: giving up until the overworld is seen again")
        return False

    def _photograph(self, screen):
        img = self.nav.capture()
        if img.mean() >= 10:  # not a screen that's off
            self.photographed = True
            self.log(f"  popup guard: off home on '{screen}' -- saved {save_shot(self.adb, img, 'stall')}")

    def _report(self, message):
        """Logs each distinct reason once per stall, not once a minute all night."""
        key = message.split("alone: ")[-1]
        if key not in self.reported:
            self.reported.add(key)
            self.log(message)

    def _blocker(self, min_idle):
        """Why the phone must not be tapped right now, or None if it's fine."""
        if self.adb.keyguard_showing() is not False:
            return "locked (or lock state unknown)"
        if POGO_PACKAGE not in (self.adb.focused_window() or ""):
            return "Pokemon GO isn't the focused window"
        idle = self.adb.seconds_since_touch()
        if idle is None:
            return "can't tell when the screen was last touched"
        if idle < min_idle:
            return "the screen was touched recently"
        return None

    def _close_all(self, stall_s):
        last_tap = None
        before, ignored = None, 0  # the frame we last acted on; actions in a row that changed nothing
        for _ in range(MAX_TAPS):
            first, img = self._locate()
            if first == "overworld":
                self.log("  popup guard: back on the overworld")
                return True
            if first is None:
                if img.mean() < 10:
                    self.log("  popup guard: the screen is off -- not tapping")
                    return False
                self.log(f"  popup guard: no close X on this screen, not tapping -- saved {save_shot(self.adb, img)}")
                return False
            self.sleep(1.0)
            second, img = self._locate()
            if second == "overworld":
                continue  # let the top of the loop confirm it
            if not same_spot(first, second):
                self.log("  popup guard: the screen is still changing -- not tapping")
                return False
            ignored = ignored + 1 if before is not None and same_picture(before, img) else 0
            if ignored > IGNORED_TAPS:
                self.log("  popup guard: the screen isn't responding to taps or Back "
                         f"-- saved {save_shot_and_state(self.adb, img)} and .txt")
                return False
            # Last look before the tap: any touch since our own previous
            # one (or within the stall window, before the first) is
            # somebody else using the phone.
            min_idle = stall_s if last_tap is None else self.clock() - last_tap - TOUCH_SLACK_S
            blocker = self._blocker(min_idle)
            if blocker:
                self.log(f"  popup guard: stopping, {blocker}")
                return False
            if second == CARD_WITHOUT_X:
                self.log("  popup guard: card over the map without a close X -- pressing Back")
                self.adb.back()
            elif second == EGGS_READY:
                hatch_started = self.clock()
                hatch_eggs(self.adb, self.nav, self.log, self.clock, self.sleep)
                # Measured from the tap, so a touch during the animations
                # counts as somebody else using the phone.
                last_tap = hatch_started
                before = None
                continue
            elif ignored == IGNORED_TAPS and read_screen(self.nav, img) not in WARNING_BUTTONS:
                self.log(f"  popup guard: the X ignored {ignored} taps -- pressing Back")
                self.adb.back()
            else:
                self.log(f"  popup guard: tap close button @ {second.center} (score={second.score:.3f})")
                self.adb.tap(*second.center)
            before = img
            last_tap = self.clock()
            self.sleep(2.5)
        img = self.nav.capture()
        if read_screen(self.nav, img) == "overworld":
            self.log("  popup guard: back on the overworld")
            return True
        self.log(f"  popup guard: still not on the overworld after {MAX_TAPS} taps -- saved {save_shot_and_state(self.adb, img)} and .txt")
        return False

    def _locate(self):
        """(what's there, frame): "overworld", the close button's Match,
        CARD_WITHOUT_X, EGGS_READY, or None for anything else without an X."""
        img = self.nav.capture()
        screen = read_screen(self.nav, img)
        if screen == "overworld":
            return "overworld", img
        if screen == EGGS_READY:
            return EGGS_READY, img
        if screen in (AMBIGUOUS, "locked"):
            return None, img
        button = find_close_button(img, screen)
        if button is None and screen is None and self.nav.map_is_dimmed(img):
            return CARD_WITHOUT_X, img
        return button, img
