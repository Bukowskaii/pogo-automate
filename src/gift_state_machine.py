"""Explicit state machine for the send-gift flow.

States are screen names from src.screens.SCREENS, determined via
Navigator.identify() (never assumed). Each transition method:
  1. Refuses to run unless the CURRENT screen is one it's valid from.
  2. Performs its tap/swipe.
  3. Polls until the screen becomes one of its valid destinations, and
     raises TransitionError if that never happens.

This means a transition can never silently leave you on an
unrecognized screen and have the caller keep going anyway -- which is
exactly how the earlier bug (an errant tap landing on an unrelated
postcard/photo viewer) went undetected. Every step here either lands
somewhere expected or stops loudly.
"""

import time

import cv2
import numpy as np

from src.app_focus import POGO_PACKAGE
from src.navigator import Navigator, NavigatorError
from src.popup_guard import EGGS_READY, find_close_button, hatch_eggs
from src.template_matcher import find, SCALE_SEARCH
from src import color_probe, config, coordinates

# profile ("WIDTHxHEIGHT") -> (x1,y1,x2,y2,duration_ms). Header area, not the
# character model -- but "header area" is itself device-specific (a status
# bar shifts it down), so this is keyed by profile like color_probe's
# SEND_GIFT_SAMPLE_BOX. Confirmed live: the 1080x2340 y=300 swipe silently
# did nothing on a 1080x2400 device with a status bar -- it landed low enough
# to just nudge the character model's idle pose instead of triggering the
# card-swipe gesture, and _verify_landed couldn't tell the difference because
# it only checks screen TYPE (still "friend_detail"), not WHICH friend.
# 2026-10-19: the 1080x2400 header swipe (y=200) stopped working -- confirmed
# live it now just rotates the trainer model (a "SCOPELY EXPLORE" badge also
# appeared right on its old start point). Moved to the flat divider line
# under the LEVEL bar (y=1620), which advanced the card on both the
# Forever-Friend and regular card layouts; deliberately not lower, where
# the remote-trade row may be a horizontally scrolling Pokemon carousel.
# 2026-11-06: game update moved the icon row up, so y=1620 now starts the
# swipe on the BATTLE icon. Moved to the new divider between the
# Level/FRIENDSHIP LEVEL block and the icon row (y=1455, measured live on
# both phones).
#
# These are now only the FALLBACK: next_friend aims each swipe at the
# divider it finds on the live card (color_probe.card_divider_y), since
# a buddy photo background moves that line ~30px. The S25 entry used to
# be y=300 -- across the friend's name and the character model, where a
# swipe can rotate the model instead of paging to the next friend.
SWIPE_NEXT_FRIEND = (1000, 1455, 50, 1455, 200)

# How much the character-model region has to change (mean pixel diff) between
# before/after a next_friend swipe to count as "actually a different friend"
# rather than the same friend re-rendered with a slightly different idle
# pose. Confirmed live: a failed swipe (same friend) diffed ~1-3; a genuine
# friend change (totally different avatar + buddy Pokemon) diffs much higher.
NEXT_FRIEND_CHANGE_THRESHOLD = 15
CHARACTER_MODEL_REGION_FRAC = (0.0, 0.2, 1.0, 0.55)  # x1,y1,x2,y2 as screen fractions


class TransitionError(RuntimeError):
    pass


class GiftStateMachine:
    def __init__(self, adb, log=print, verify_timeout=20):
        # Confirmed live on a 595-friend account (S25 Ultra): open_profile's
        # friends_list can take ~10s of real settle time to render, and a
        # single identify() poll taken mid-transition (native-scale scores
        # all under threshold) falls into the multi-scale fallback and can
        # itself cost ~7s. A 6s deadline was routinely blown by one slow,
        # unlucky poll before a second attempt -- landing after settle --
        # ever ran. 20s comfortably survives one slow miss plus the settle.
        self.adb = adb
        adb.required_app = POGO_PACKAGE
        self.nav = Navigator(adb, log=log)
        self.log = log
        self.verify_timeout = verify_timeout
        self.profile = coordinates.profile_key_for(adb)
        self.had_gift_preview = None  # set by skip_preview(); see its docstring
        # First-gift tap point, measured off the live picker once per run
        # and reused -- see _tap_first_gift.
        self._first_gift_point = None

    @property
    def state(self):
        return self.nav.identify()

    # -- internals --------------------------------------------------------

    def _tap_point(self, name):
        x, y = coordinates.get(self.profile, name)
        self.log(f"  tap point '{name}' @ ({x},{y})")
        self.adb.tap(x, y)

    def _tap_template(self, name, threshold=config.DEFAULT_MATCH_THRESHOLD):
        match = find(self.nav.capture(), name, threshold=threshold)
        if not match:
            self.log(f"  tap template '{name}' -- no match, not tapped")
            return False
        self.log(f"  tap template '{name}' @ {match.center} (score={match.score:.3f})")
        self.adb.tap(*match.center)
        return True

    def _swipe(self, coords):
        x1, y1, x2, y2, duration_ms = coords
        self.log(f"  swipe ({x1},{y1}) -> ({x2},{y2})")
        self.adb.swipe(x1, y1, x2, y2, duration_ms)

    # See the comment in _poll_for. Small enough that a USB run (many
    # polls per budget) is unaffected.
    MIN_POLLS_BEFORE_HALF_TIME = 3
    MIN_POLLS_BEFORE_GIVING_UP = 6

    def _poll_for(self, candidates, timeout, poll=0.15, on_half_time=None):
        """Polls until the screen is one of `candidates`, or `timeout`
        elapses. Returns the screen name, or None.

        Asks Navigator.identify_among rather than the full-registry
        `state` property: while a transition is still animating, "none of
        the screens this action can land on" is the expected answer, and
        a full identify() pays to rule out every unrelated screen (plus a
        scale sweep) to produce it. See Navigator.identify_among.

        on_half_time, if given, is called once when the timeout is
        roughly half gone and nothing has landed yet -- used to re-issue
        a tap the game appears to have swallowed.

        Twice per call -- at the halfway mark and once more before giving
        up -- the check is repeated as a scale sweep. That covers the
        case where the screen IS the one we're waiting for but this
        device renders it at a size the native-scale check can't see, and
        it's needed because the plain polls can never discover that on
        their own. Confirmed live on the S25 Ultra: which_gift_header
        scores 0.482 at native scale and 0.876 at 1.05x, so every
        send_gift ran its whole 20s budget and then failed with the
        self-contradicting "landed on 'gift_picker' (expected one of
        ['gift_picker'])" -- the full identify() on the error path swept,
        matched, and reported the very screen the poll loop had just
        spent 20s failing to see. The sweep also teaches
        src.template_matcher the scale, so it's paid once and the plain
        polls handle every later transition to that screen."""
        started = time.time()
        deadline = started + timeout
        half_time = started + timeout * 0.5
        swept_at_half_time = False
        polls = 0
        while True:
            found = self.nav.identify_among(candidates)
            if found is not None:
                return found
            polls += 1
            now = time.time()
            # The budget is wall-clock, but what it's really buying is
            # LOOKS at the screen. Over USB a poll is ~0.5-1s, so 20s is
            # ~20 looks; over a busy Wi-Fi link a single frame took 4-9s
            # (measured live, S20 FE), leaving 2-4 looks -- not enough to
            # see a transition that merely took a while. So neither the
            # half-time reissue nor the give-up may fire before a minimum
            # number of polls, whatever the clock says. On USB this never
            # binds; on a slow link it stretches the budget to match.
            if polls < self.MIN_POLLS_BEFORE_HALF_TIME:
                time.sleep(poll)
                continue
            if not swept_at_half_time and now >= half_time:
                swept_at_half_time = True
                found = self.nav.identify_among(candidates, scales=SCALE_SEARCH)
                if found is not None:
                    return found
                if on_half_time is not None:
                    on_half_time()
            if now >= deadline and polls >= self.MIN_POLLS_BEFORE_GIVING_UP:
                # Last chance, and the likeliest moment for the screen to
                # actually be up: sweep once more before calling it a miss.
                return self.nav.identify_among(candidates, scales=SCALE_SEARCH)
            time.sleep(poll)

    def _require_state(self, action, allowed_from, settle_timeout=4):
        """Polls briefly rather than checking once -- the previous
        transition's _verify_landed can return the instant an anchor
        matches, but the screen (e.g. a list still populating) can take
        another moment to fully settle. A single immediate read here
        caught that half-rendered moment and raised on a screen that
        was actually about to become valid a beat later."""
        current = self._poll_for(allowed_from, settle_timeout)
        if current is not None:
            self.log(f"{action}: start='{current}'")
            return current
        # Only now, on the failure path, is it worth a full identify() --
        # the caller needs to know where we actually ARE to report it.
        actual = self._settled_state()
        raise TransitionError(f"Cannot '{action}' from state '{actual}' (expected one of {sorted(allowed_from)})")

    def _verify_landed(self, action, allowed_to, reissue=None, reissue_from=None):
        """Waits for the action to land on one of `allowed_to`.

        reissue, if given, is the action to perform again should nothing
        have happened by halfway through the budget AND the app still
        reads as one of reissue_from. A tap that arrives while the game
        is mid-animation is simply dropped by it -- Unity UIs commonly
        ignore input during transitions -- and that silently-swallowed
        tap is the single most common way a run in logs/ dies: the flow
        waits out the full budget for a screen change that was never
        going to come, then raises. Re-issuing costs one extra tap on a
        screen we've just re-confirmed we're still sitting on, which is
        the same no-op the first tap turned out to be.

        Callers pass reissue only where a duplicate tap is provably
        harmless. confirm_send deliberately does NOT -- it's the one
        irreversible action in the flow, and this module's whole premise
        is that those don't get retried on a guess."""
        def on_half_time():
            if reissue_from and self.nav.identify_among(reissue_from) is None:
                return  # something IS happening, just not finished -- leave it alone
            self.log(f"  {action}: nothing landed yet and we're still on the start screen "
                     "-- re-issuing the action (tap looks to have been swallowed)")
            reissue()

        landed = self._poll_for(
            allowed_to, self.verify_timeout,
            on_half_time=on_half_time if reissue is not None else None,
        )
        if landed is not None:
            self.log(f"{action} -> {landed}")
            return landed
        actual = self._settled_state()
        raise TransitionError(f"After '{action}', landed on '{actual}' (expected one of {sorted(allowed_to)})")

    # -- recovery --------------------------------------------------------

    # How long to keep waiting, after waking a sleeping device, for the
    # app to draw something identify() can actually name. Confirmed live:
    # a wake returns a lit screen almost immediately, but the game needs
    # several more seconds to redraw -- a run started against a phone
    # that had gone to sleep died on 'ensure_overworld: don't know how to
    # back out of None', and a plain identify() moments later read
    # 'overworld' perfectly well. Nothing was wrong except how soon it
    # was asked.
    POST_WAKE_SETTLE_TIMEOUT = 15

    def _is_locked(self, img):
        """Prefers Android's own answer (AdbClient.keyguard_showing) and
        falls back to the screen_locked template only where the OS won't
        say -- see keyguard_showing for why the template alone isn't
        trustworthy for this particular screen."""
        locked = self.adb.keyguard_showing()
        if locked is not None:
            return locked
        return bool(find(img, "screen_locked", threshold=config.DEFAULT_MATCH_THRESHOLD))

    def ensure_awake_and_unlocked(self, max_attempts=3):
        """_wake_and_unlock with the in-front check off: a locked or
        sleeping phone shows the lock screen, not the game. The touch
        check is off too, since waking up counts as a touch."""
        required = getattr(self.adb, "required_app", None)
        mark = getattr(self.adb, "touch_mark", None)
        self.adb.required_app = self.adb.touch_mark = None
        self._woke_phone = False
        try:
            return self._wake_and_unlock(max_attempts)
        finally:
            self.adb.required_app = required
            self.adb.touch_mark = mark
            if self._woke_phone and mark is not None:
                self.adb.watch_touches()

    def _wake_and_unlock(self, max_attempts):
        """Wakes the screen if it's off (near-black capture) and
        swipes past the lock screen if present. Cheap insurance against
        the idle-timeout locks seen repeatedly during testing tonight --
        screen timeout has since been raised to 10 minutes, but this
        costs nothing when the screen is already on and unlocked.

        "Awake" here means showing something identify() can name, not
        merely lit -- see POST_WAKE_SETTLE_TIMEOUT.

        One loop rather than "wake, then separately wait to settle",
        because a device can go dark again partway through the wait --
        observed live: a wake lit the screen, the settle wait then spent
        its whole budget polling a panel that had already switched off
        again underneath it, and reported "still unrecognized" about a
        black screen. Re-checking for dark/locked on every pass means
        that just re-wakes instead."""
        deadline = time.time() + self.POST_WAKE_SETTLE_TIMEOUT
        wakes = 0
        announced = False
        while True:
            img = self.nav.capture()
            if img.mean() < 10:
                if wakes >= max_attempts:
                    raise TransitionError(
                        f"ensure_awake_and_unlocked: screen still off after {wakes} wake attempts"
                    )
                wakes += 1
                self._woke_phone = True
                self.adb.shell("input keyevent KEYCODE_WAKEUP")
                time.sleep(0.5)
                continue
            if self._is_locked(img):
                if wakes >= max_attempts:
                    raise TransitionError(
                        f"ensure_awake_and_unlocked: still on the lock screen after {wakes} unlock attempts"
                    )
                wakes += 1
                self._woke_phone = True
                self.adb.swipe(539, 1800, 539, 800, 300)
                time.sleep(1.0)
                continue
            if wakes == 0:
                return True  # was already awake and showing something; nothing to wait for
            if not announced:
                self.log("ensure_awake_and_unlocked: woke the device, waiting for the app to redraw")
                announced = True
            if self._settled_state(attempts=1) is not None:
                return True
            if time.time() >= deadline:
                self.log("ensure_awake_and_unlocked: screen is on but still unrecognized after "
                         f"{self.POST_WAKE_SETTLE_TIMEOUT}s -- continuing anyway")
                return True
            time.sleep(0.5)

    # (template_or_point_name, "template"|"point") -> tap that backs out
    # one level from that screen. NOT the Android back button: tested
    # live and it did nothing on friend_detail (Unity apps commonly
    # ignore or don't map it), so recovery has to use the app's own
    # close buttons, same as every other transition here.
    #
    # friend_detail/friends_list/player_profile_me all use the SAME
    # bottom-center close button -- confirmed live, close_x_icon_solid
    # (already captured for another purpose) matches both at 0.988-1.000.
    # Using the template instead of a per-screen calibrated point means
    # this recovery works on a new device with zero calibration.
    #
    # gift_picker and gift_send_confirm are here so a run can START after
    # a previous one died mid-send. Without them ensure_overworld raised
    # "don't know how to back out of 'gift_picker'" -- and gift_picker is
    # exactly where runs were most often dying, so one failed run left
    # the app in a state the next run refused to touch until someone
    # closed it by hand. Backing out of gift_send_confirm CANCELS a send
    # rather than completing one, which is the safe direction.
    _RECOVERY_TAP = {
        "friend_detail": ("close_x_icon_solid", "template"),
        "gift_preview": ("close_x_icon_outline", "template"),
        "friends_list": ("close_x_icon_solid", "template"),
        "player_profile_me": ("close_x_icon_solid", "template"),
        "gift_picker": ("close_x_icon_solid", "template"),  # confirmed live: scores 0.998 there
        "gift_send_confirm": ("close_x_icon_solid", "template"),
        # The sort menu's own X (bottom-right) is the solid style --
        # confirmed live: 0.914 there. Closing it changes nothing.
        "friends_sort_menu": ("close_x_icon_solid", "template"),
        # Startup and weather warnings; each has only this one button.
        "safety_warning": ("safety_warning_ok", "template"),
        "weather_warning": ("weather_warning_ok", "template"),
    }

    def _settled_state(self, attempts=5, interval=0.4):
        """Like `state`, but retries on a None (unrecognized) read
        before trusting it -- confirmed live: a scan crashed on
        ensure_overworld's very first read, immediately after the game
        had just been backgrounded/foregrounded, on a single transient
        unsettled frame; the exact same screen read back cleanly
        moments later. A screen that's genuinely never going to
        resolve (not just mid-render) still ends up raising once these
        attempts are exhausted -- this only buys settle time, it
        doesn't mask a real problem."""
        state = None
        for i in range(attempts):
            try:
                state = self.state
            except NavigatorError:
                # Two screens' anchors satisfied at once. identify() has
                # already retried that on its own, so reaching here means
                # a cross-fade that outlasted its retries -- which is the
                # same "not settled yet" condition as a None read, and
                # gets the same treatment rather than killing the run on
                # a frame that resolves a moment later.
                state = None
            if state is not None or i == attempts - 1:
                return state
            time.sleep(interval)
        return state

    def ensure_overworld(self, max_steps=6):
        """Backs out however many levels it takes to reach overworld,
        using each screen's own known close button. Lets a run start
        cleanly regardless of whatever screen a prior session (or
        manual debugging) left the app on."""
        self.ensure_awake_and_unlocked()
        for step in range(max_steps):
            # One state read per step. The old loop also read the state a
            # second time purely to log where a recovery tap had landed,
            # which cost a full identify() -- the next iteration's read
            # reports the same thing.
            current = self._settled_state()
            if current == "overworld":
                if step:
                    self.log("ensure_overworld -> 'overworld'")
                return "overworld"
            if current == EGGS_READY:
                hatch_eggs(self.adb, self.nav, self.log)
                continue
            if current is None and self._close_unknown_card():
                time.sleep(1.5)
                continue
            if current is None:
                # Distinct from "a screen I know but can't exit": nothing
                # matched at all. Say so, rather than reporting it as
                # not knowing how to back out of a screen called 'None'.
                raise TransitionError(
                    "ensure_overworld: the current screen isn't recognized as any known screen. "
                    "If the game is on screen and looks normal, capture an anchor for it "
                    "(tools/capture_template.py) and register it in src/screens.py; run "
                    "`python -m tools.debug_gift score <template>` to see how close the "
                    "existing anchors got."
                )
            if current not in self._RECOVERY_TAP:
                raise TransitionError(f"ensure_overworld: don't know how to back out of '{current}'")
            self.log(f"ensure_overworld: start='{current}'")
            self._tap_recovery(current)
            time.sleep(1.0)
        current = self._settled_state()
        if current != "overworld":
            raise TransitionError(f"ensure_overworld: still on '{current}' after {max_steps} recovery taps")
        return "overworld"

    def _close_unknown_card(self):
        """Closes a pop-up card no anchor knows (friendship level-ups,
        the Weekly Challenge, ...), by the popup guard's rules: its X or
        MAYBE LATER, or Back if it has neither and the dimmed map is
        behind it. Never any other button. False if it's neither."""
        img = self.nav.capture()
        button = find_close_button(img)
        if button is not None:
            self.log(f"  closing an unknown card: tap @ {button.center} (score={button.score:.3f})")
            self.adb.tap(*button.center)
            return True
        if self.nav.map_is_dimmed(img):
            self.log("  closing an unknown card over the map: Back")
            self.adb.back()
            return True
        return False

    def _tap_recovery(self, screen):
        name, kind = self._RECOVERY_TAP[screen]
        if kind == "point":
            self._tap_point(name)
            return True
        if self._tap_template(name):
            return True
        # The table names the close button each screen is known to use,
        # but there are only two styles in this UI and mixing them up is
        # an easy mistake to make from a screenshot (it was made once
        # already -- see _CLOSE_TEMPLATES). If the expected one isn't
        # there, try the other rather than giving up on a screen we can
        # probably still close.
        return any(self._tap_template(t) for t in self._CLOSE_TEMPLATES if t != name)

    # Which close button backs each screen out toward friend_detail, and
    # what that tap can legitimately land on. Distinct from _RECOVERY_TAP
    # (which backs all the way out to overworld and would lose our place
    # in the friend card stack): the point of this table is to undo a
    # half-finished send WITHOUT leaving the current friend, so a run can
    # pick straight back up instead of re-walking the list from friend 1.
    #
    # Both X templates are offered per screen and whichever actually
    # matches is the one tapped, rather than each screen naming one.
    # There are only two close-button styles in this UI and they're
    # visually distinct enough not to match each other, so trying both is
    # both simpler and more robust than a per-screen guess -- confirmed
    # live: gift_picker uses close_x_icon_SOLID (scores 0.998 there,
    # while close_x_icon_outline scores 0.321), which an initial guess of
    # "the modal screens all use the outline X" got exactly backwards.
    # That guess cost a live run its recovery: back_to_friend_detail
    # tapped nothing four times over and gave up on a screen it could in
    # fact have closed.
    _CLOSE_TEMPLATES = ("close_x_icon_solid", "close_x_icon_outline")
    _BACK_TO_FRIEND_DETAIL = {
        "gift_picker": {"friend_detail"},
        "gift_send_confirm": {"gift_picker", "friend_detail"},
        "gift_preview": {"friend_detail"},
    }

    def back_to_friend_detail(self, max_steps=4):
        """Best-effort unwind from a partway-through send back to the
        current friend's detail screen, returning True on success.

        Used by the flow layer to turn a transient mid-send failure into
        a retry of one friend rather than the end of the run. Only ever
        taps close buttons -- never OPEN, never the send confirmation --
        so the worst case is the same no-op as closing a dialog by hand.
        Returns False rather than raising if it ends up somewhere this
        doesn't know how to unwind; the caller decides what that's worth."""
        for _ in range(max_steps):
            current = self._settled_state()
            if current == "friend_detail":
                return True
            lands_on = self._BACK_TO_FRIEND_DETAIL.get(current)
            if lands_on is None:
                self.log(f"  back_to_friend_detail: no known way back from '{current}'")
                return False
            self.log(f"  back_to_friend_detail: closing '{current}'")
            if not any(self._tap_template(t) for t in self._CLOSE_TEMPLATES):
                self.log(f"  back_to_friend_detail: no close button found on '{current}' -- "
                         "capture one with tools/capture_template.py and add it to _CLOSE_TEMPLATES")
                return False
            if self._poll_for(lands_on | {"friend_detail"}, timeout=6) is None:
                self.log("  back_to_friend_detail: close tap didn't land anywhere expected")
        return self._settled_state() == "friend_detail"

    # -- transitions --------------------------------------------------------

    def open_profile(self):
        """The game remembers whichever of ME/FRIENDS/SOCIAL was last
        open, so this can land on either the profile or straight on
        the friends list depending on prior session state."""
        try:
            self._require_state("open_profile", {"overworld"})
        except TransitionError:
            # Cards queue up: closing one can bring up the next a moment
            # after ensure_overworld saw the map (seen live 2026-12-22).
            self.ensure_overworld()
            self._require_state("open_profile", {"overworld"})
        self._tap_point("player_profile")
        return self._verify_landed(
            "open_profile", {"player_profile_me", "friends_list"},
            reissue=lambda: self._tap_point("player_profile"), reissue_from={"overworld"},
        )

    def open_friends(self):
        """No-op if open_profile already landed on friends_list."""
        current = self._require_state("open_friends", {"player_profile_me", "friends_list"})
        if current == "friends_list":
            self.log("open_friends: already on friends_list")
            return current
        self._tap_point("friends_tab")
        return self._verify_landed(
            "open_friends", {"friends_list"},
            reissue=lambda: self._tap_point("friends_tab"), reissue_from={"player_profile_me"},
        )

    # -- friends-list sort ---------------------------------------------------
    #
    # The run walks friends from the TOP of the list, so the list must be
    # sorted by CAN RECEIVE A GIFT, descending (down arrow) -- friends who
    # can take a gift first. Any other order front-loads friends whose
    # SEND GIFT is disabled, and CONSECUTIVE_SKIP_STOP_THRESHOLD of those in
    # a row reads exactly like "out of gifts" and ends the run early.
    #
    # The sort button (bottom-right of the list) shows the ACTIVE sort's
    # icon plus a small direction badge. Each is read by comparing a
    # template against its look-alike rather than against a lone
    # threshold, because the look-alikes are close: measured live on the
    # S25 Ultra, the GIFT sort's icon (the same gift, minus the arrow)
    # scores 0.83 against the can-receive icon, and the full direction
    # badge (ring + arrow) scored 0.915 against its opposite -- hence the
    # arrow-only crops, which score 1.0 vs ~0.60. The same templates work
    # natively on the S20 FE (0.98 / 0.99).
    #
    # Menu behaviour, confirmed live: choosing CAN RECEIVE A GIFT while
    # another sort is active selects it DESCENDING; choosing it while it
    # is already active FLIPS the direction. Either way, one pick from a
    # wrong state lands on the right one -- and the state is re-read
    # after every pick rather than assumed.
    SORT_REGION = (0.6, 0.85, 1.0, 1.0)
    SORT_MATCH_FLOOR = 0.9
    # The list re-sorts (spinner, then rows) after a pick; give it a moment
    # before reading the button again or tapping the first row.
    SORT_SETTLE_S = 2.0

    def read_friends_sort(self, img=None):
        """Returns (kind, direction, scores): kind is 'can_receive',
        'gift' or None (some other sort / unreadable); direction is
        'down', 'up' or None."""
        img = self.nav.capture() if img is None else img

        def score(name):
            m = find(img, name, threshold=-1.0, region=self.SORT_REGION)
            return m.score if m else 0.0

        recv, gift = score("sort_icon_can_receive"), score("sort_icon_gift")
        down, up = score("sort_dir_down"), score("sort_dir_up")
        floor = self.SORT_MATCH_FLOOR
        kind = ("can_receive" if recv >= floor and recv > gift
                else "gift" if gift >= floor and gift > recv else None)
        direction = ("down" if down >= floor and down > up
                     else "up" if up >= floor and up > down else None)
        return kind, direction, {"can_receive": round(recv, 3), "gift": round(gift, 3),
                                 "down": round(down, 3), "up": round(up, 3)}

    def ensure_gift_sort(self, max_picks=3):
        """Makes sure the friends list is sorted CAN RECEIVE A GIFT,
        descending. No-op (one capture) when it already is."""
        self._require_state("ensure_gift_sort", {"friends_list"})
        for pick in range(max_picks + 1):
            kind, direction, scores = self.read_friends_sort()
            if (kind, direction) == ("can_receive", "down"):
                self.log("ensure_gift_sort: sorted by CAN RECEIVE A GIFT (down)"
                         + (" -- fixed" if pick else " already"))
                return "friends_list"
            if pick == max_picks:
                break
            self.log(f"ensure_gift_sort: sort is {kind or 'some other order'}/{direction or '?'} "
                     f"({scores}) -- switching to CAN RECEIVE A GIFT (down)")
            self._tap_point("friends_sort_button")
            self._verify_landed(
                "open_sort_menu", {"friends_sort_menu"},
                reissue=lambda: self._tap_point("friends_sort_button"), reissue_from={"friends_list"},
            )
            # Re-tapping the option is only safe while the menu is still
            # open -- picking one closes it, so "still on the menu" means
            # the tap was swallowed and nothing was selected.
            self._tap_template("sort_option_can_receive")
            self._verify_landed(
                "pick_sort_can_receive", {"friends_list"},
                reissue=lambda: self._tap_template("sort_option_can_receive"),
                reissue_from={"friends_sort_menu"},
            )
            time.sleep(self.SORT_SETTLE_S)
        raise TransitionError(
            f"ensure_gift_sort: still {kind or 'some other order'}/{direction or '?'} ({scores}) "
            f"after {max_picks} picks of CAN RECEIVE A GIFT"
        )

    # Fewer visible friends than this isn't enough to judge the list by.
    MIN_ROWS_TO_JUDGE = 2

    def everyone_has_a_gift(self):
        """True if the sorted friends list shows nobody left to send to.

        A friend still holding a gift from us has a grey arrow on their
        picture and can't be sent another. The list is sorted by who can
        receive one, so if every friend on the first screen has the arrow,
        so does everyone below. Anything unclear is False: the caller then
        opens friends one by one, as if this check didn't exist."""
        from src import friends_list_parser as flp, roster_icons  # local import: pulls in pytesseract

        self._require_state("everyone_has_a_gift", {"friends_list"})
        img = self.nav.capture()
        strip = flp.action_strip_bounds(img)
        if strip is None:
            return False  # not at the top of the list
        if any(flp.classify_tinted_band(img, band) != "friend_requests" for band in flp.tinted_bands(img)):
            return False  # a trade or raid row is pinned above the sorted ones
        rows = flp.plausible_rows([b for b in flp.row_bounds(img) if b[0] >= strip[1]])
        return len(rows) >= self.MIN_ROWS_TO_JUDGE and all(
            roster_icons.has_pending_arrow(img[y1:y2]) for y1, y2 in rows)

    def enter_first_friend(self):
        self._require_state("enter_first_friend", {"friends_list"})
        self._tap_first_friend()
        return self._verify_landed(
            "enter_first_friend", {"gift_preview", "friend_detail"},
            reissue=self._tap_first_friend, reissue_from={"friends_list"},
        )

    def _tap_first_friend(self):
        """Taps the first friend row, found below the ADD FRIEND strip.

        A pending friend-request banner pushes that strip down onto the
        calibrated first_friend_gift point -- see
        friends_list_parser.action_strip_bounds. The calibrated x is
        kept (it's per-device and unaffected); only y is located live.
        Falls back to the calibrated point if the strip isn't found."""
        from src import friends_list_parser  # local import: pulls in pytesseract

        x, cal_y = coordinates.get(self.profile, "first_friend_gift")
        y = friends_list_parser.first_friend_tap_y(self.nav.capture())
        if y is None:
            self.log(f"  first friend: ADD FRIEND strip not found, using calibrated point @ ({x},{cal_y})")
            y = cal_y
        else:
            self.log(f"  tap first friend row @ ({x},{y}) (calibrated y={cal_y})")
        self.adb.tap(x, y)

    def skip_preview(self):
        """No-op (not an error) if there's no preview to skip.

        Sets self.had_gift_preview to whether THIS call actually found
        one -- a gift_preview screen only appears when the friend has
        sent a gift still waiting to be opened, so this doubles as the
        "gift from them" signal callers want recorded alongside the
        friend, without any extra image analysis."""
        current = self._require_state("skip_preview", {"gift_preview", "friend_detail"})
        self.had_gift_preview = current == "gift_preview"
        if current == "friend_detail":
            self.log("skip_preview: no pending preview, already on friend_detail")
            # Every friend passes through here on the way to being read,
            # which makes it the one place worth clearing card overlays
            # from -- see dismiss_blocking_overlay.
            self.dismiss_blocking_overlay()
            return current
        # Only the modal-style close counts as "skip a preview" -- the
        # friend_detail screen has its OWN close button that looks
        # different but must never be tapped here, or a friend with no
        # pending gift gets their whole profile closed instead of a no-op.
        self._tap_template("close_x_icon_outline")
        landed = self._verify_landed(
            "skip_preview", {"friend_detail"},
            reissue=lambda: self._tap_template("close_x_icon_outline"), reissue_from={"gift_preview"},
        )
        self.dismiss_blocking_overlay()
        return landed

    # Modals that sit ON TOP of a friend's card rather than replacing it.
    # A pending Remote Trade Request is the one confirmed case: the card
    # stays on screen but dimmed, and identify() still answers
    # 'friend_detail' because screen_friend_detail_4icon shows through at
    # 0.988 -- so this cannot be modelled as its own screen without making
    # every friend_detail read ambiguous. It's an overlay, and the only
    # correct response is to clear it before reading anything.
    #
    # Confirmed live on RiverOtterFan (S25 Ultra), measured on the same
    # friend either side of the dismiss tap:
    #
    #                        overlay up      overlay dismissed
    #   lucky_friend           False               True
    #   hearts_relative_fill    0.0                 5.0
    #   SEND GIFT state       "active"           "disabled"
    #   send-gift tap point   (155, 1650)        (155, 1760)
    #
    # Every one of those is wrong while it's up. The tap point is the
    # giveaway: 1650 is the exact top edge of this profile's sample box,
    # i.e. send_gift_tap_point never found the icon and returned row 0 of
    # the box. The run then tapped the overlay, landed somewhere
    # unmapped, and burned a recovery -- twice, on the same friend, being
    # first in that account's list.
    BLOCKING_OVERLAYS = ("overlay_remote_trade_request",)

    # The same trade-request modal also lands on the FRIENDS LIST, where
    # it looks different enough to need its own detector: there's no
    # title text, the list behind it is greyed out and often still
    # showing its loading spinner, and identify() again reports the
    # ordinary screen. Measured over 368 saved captures: every genuine
    # friends list reads a median blue of exactly 255 in the content
    # area, while the overlaid one reads 203. (Three further captures
    # below the threshold turned out to be Discord in the foreground
    # during an old debug run -- also not something to parse as a
    # friends list, so rejecting them is correct too.)
    #
    # This is NOT applied to friend_detail: that screen is tinted by the
    # friend's team colour, and the same measurement there is 231 with
    # the overlay against 252 without -- far too close to separate
    # safely, which is why friend_detail uses the title template instead.
    LIST_DIM_REGION = (400, 2100, 300, 1050)  # y1,y2,x1,x2 -- content area, below the sticky header
    LIST_DIM_THRESHOLD = 250

    def _detect_card_overlay(self, img):
        return next((name for name in self.BLOCKING_OVERLAYS
                     if find(img, name, threshold=config.DEFAULT_MATCH_THRESHOLD)), None)

    def _detect_dimmed_list(self, img):
        y1, y2, x1, x2 = self.LIST_DIM_REGION
        band = img[y1:y2, x1:x2]
        if band.size == 0:
            return None
        median_blue = float(np.median(band[:, :, 0]))
        if median_blue < self.LIST_DIM_THRESHOLD:
            return f"a modal dimming the list (median blue {median_blue:.0f})"
        return None

    _OVERLAY_DETECTORS = {
        "friend_detail": _detect_card_overlay,
        "friends_list": _detect_dimmed_list,
    }

    def dismiss_blocking_overlay(self, screen="friend_detail", max_attempts=2):
        """Clears a modal sitting on top of `screen`. Returns True if one
        was actually found and dismissed.

        Only ever taps when an overlay is positively identified, because
        the overlay's dismiss button and the underlying screen's own
        close button are the same control in the same place
        (close_x_icon_solid at the bottom centre, both scoring ~0.999) --
        so a false positive here would close the screen instead, and the
        caller would silently start working on the wrong one. That's also
        why each pass re-checks before tapping again rather than simply
        tapping max_attempts times."""
        detect = self._OVERLAY_DETECTORS[screen]
        dismissed = False
        for _ in range(max_attempts):
            overlay = detect(self, self.nav.capture())
            if overlay is None:
                return dismissed
            self.log(f"  '{overlay}' is covering {screen} -- dismissing it")
            if not self._tap_template("close_x_icon_solid"):
                raise TransitionError(
                    f"dismiss_blocking_overlay: an overlay is up on {screen} but its close "
                    "button isn't matchable, so there's no safe way to clear it"
                )
            dismissed = True
            if self._poll_for({screen}, timeout=8) is None:
                raise TransitionError(
                    f"dismiss_blocking_overlay: dismissing the overlay left us somewhere "
                    f"other than {screen}"
                )
        if detect(self, self.nav.capture()) is not None:
            raise TransitionError(
                f"dismiss_blocking_overlay: overlay still up on {screen} after "
                f"{max_attempts} attempts"
            )
        return dismissed

    def _settle_send_gift_state(self, attempts=5, interval=0.3):
        """The icon can still be fading/loading in right after landing
        on a friend (post-swipe or post-skip_preview), which briefly
        reads as low-saturation/disabled even when the friend is
        genuinely available -- confirmed live: friends reported as
        disabled were visibly not disabled, i.e. the color read was
        sampled too soon. Sample repeatedly and trust the first
        'active' reading; a genuinely disabled icon never reads active
        no matter how many times it's sampled.

        Returns (state, screenshot) -- the screenshot the state was
        read from, so callers needing to act on "active" (i.e. tap the
        icon) use the exact frame that was actually classified rather
        than capturing a fresh one and risking a changed frame."""
        for i in range(attempts):
            img = self.nav.capture()
            state = color_probe.send_gift_state(img, self.profile)
            if state == "active":
                return "active", img
            if i < attempts - 1:
                time.sleep(interval)
        return "disabled", img

    def send_gift(self):
        """Returns 'gift_picker' if SEND GIFT was available and tapped,
        or 'friend_detail' (unchanged) if it's disabled for this friend.

        Classifies active-vs-disabled by color (src.color_probe) rather
        than template correlation: the icon has a subtle render effect
        that makes same-state crops from different friends correlate no
        better (~0.65-0.74) than different-state crops (~0.60-0.70), too
        close to threshold reliably. Saturation is unambiguous (~30-46
        for the colorful active icon vs ~0 for the greyed-out disabled
        one).

        The icon's on-screen position is NOT stable across friends (a
        "Lucky Friend" badge or other layout differences shift it
        vertically by up to ~40px -- confirmed live: a fixed tap
        coordinate missed the icon entirely for a shifted friend and
        never opened the picker even though the friend was genuinely
        active). So the tap point is located dynamically each time via
        color_probe.send_gift_tap_point on the same settled frame the
        state was read from, not a fixed coordinate."""
        self._require_state("send_gift", {"friend_detail"})
        state, settled_img = self._settle_send_gift_state()
        if state == "disabled":
            self.log("send_gift: disabled for this friend")
            return "friend_detail"
        point = color_probe.send_gift_tap_point(settled_img, self.profile)
        self.log(f"  tap dynamic point 'send_gift_icon' @ {point}")
        self.adb.tap(*point)

        def retap_send_gift():
            # Re-locate rather than reusing `point`: if the first tap
            # missed because the icon had shifted (a Lucky Friend badge
            # moves it by up to ~40px -- see this method's docstring),
            # tapping the identical coordinate again would miss again.
            state, img = self._settle_send_gift_state(attempts=1)
            if state != "active":
                return
            retry_point = color_probe.send_gift_tap_point(img, self.profile)
            self.log(f"  tap dynamic point 'send_gift_icon' @ {retry_point}")
            self.adb.tap(*retry_point)

        return self._verify_landed(
            "send_gift", {"gift_picker"},
            reissue=retap_send_gift, reissue_from={"friend_detail"},
        )

    def pick_first_gift(self):
        self._require_state("pick_first_gift", {"gift_picker"})
        self._tap_first_gift()
        return self._verify_landed(
            "pick_first_gift", {"gift_send_confirm"},
            reissue=lambda: self._tap_first_gift(remeasure=True), reissue_from={"gift_picker"},
        )

    def _tap_first_gift(self, remeasure=False):
        """Taps the first gift, located from its bow on the live picker
        (color_probe.first_gift_tap_point).

        Measured on the first pick of a run and reused after that: the
        grid sat at identical pixels across every live capture, and a
        fresh measurement costs a screenshot per friend. A tap that
        didn't land (the reissue path) re-measures, in case the grid has
        moved. Falls back to the calibrated gift_picker_first_option
        point if no bow is found -- and doesn't cache that, so the next
        pick tries to measure again."""
        if remeasure or self._first_gift_point is None:
            self._first_gift_point = color_probe.first_gift_tap_point(self.nav.capture())
            if self._first_gift_point is not None:
                self.log(f"  first gift: measured tap point {self._first_gift_point} from the picker")
        if self._first_gift_point is None:
            x, y = coordinates.get(self.profile, "gift_picker_first_option")
            self.log(f"  first gift: no gift bow found, using calibrated point @ ({x},{y})")
        else:
            x, y = self._first_gift_point
            self.log(f"  tap first gift @ ({x},{y})")
        self.adb.tap(x, y)

    def confirm_send(self):
        """Note the absence of a reissue= here, unlike every other
        transition: this is the one irreversible action in the flow, so
        it never gets tapped a second time on the guess that the first
        didn't take. A confirm that doesn't land is left to raise, and
        the flow layer re-checks the icon before deciding what actually
        happened (see flows.gifts)."""
        self._require_state("confirm_send", {"gift_send_confirm"})
        self._tap_template("send_confirm_pill")
        return self._verify_landed("confirm_send", {"friend_detail"})

    VERIFY_LOOKS = 7
    GREY_LOOKS = 3

    def verify_send_succeeded(self):
        """Read-only recheck after confirm_send: landing back on
        friend_detail is NOT proof the gift actually sent (a live run
        logged a successful send that the user could not actually see
        happen) -- the only real proof is the icon now reading
        disabled. Taps nothing, so it's safe to call repeatedly and
        must never be counted as processing a new friend.

        An icon that is still fading in also reads disabled (see
        _settle_send_gift_state), so one such reading proves nothing: it
        has to hold for GREY_LOOKS in a row."""
        self._require_state("verify_send_succeeded", {"friend_detail"})
        grey = 0
        for _ in range(self.VERIFY_LOOKS):
            state = color_probe.send_gift_state(self.nav.capture(), self.profile)
            grey = grey + 1 if state == "disabled" else 0
            if grey >= self.GREY_LOOKS:
                return True
            time.sleep(0.3)
        return False

    def _swipe_next_friend_coords(self, screenshot=None):
        """The calibrated swipe, moved onto the card's divider line when
        it can be found on `screenshot` -- see color_probe.card_divider_y."""
        coords = SWIPE_NEXT_FRIEND
        if screenshot is None:
            return coords
        y = color_probe.card_divider_y(screenshot)
        x1, cal_y, x2, _, duration_ms = coords
        if y is None:
            self.log(f"  next_friend: card divider not found, swiping at calibrated y={cal_y}")
            return coords
        return x1, y, x2, y, duration_ms

    def _character_model_diff(self, before, after):
        h, w = before.shape[:2]
        x1f, y1f, x2f, y2f = CHARACTER_MODEL_REGION_FRAC
        x1, y1, x2, y2 = int(x1f * w), int(y1f * h), int(x2f * w), int(y2f * h)
        a = cv2.cvtColor(before[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.int16)
        b = cv2.cvtColor(after[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.int16)
        return float(np.abs(a - b).mean())

    def _advanced_past(self, before, attempts=3, interval=0.4):
        """Whether the character-model area has changed enough since
        `before` to mean a genuinely different friend is on screen.

        Samples more than once, because a frame captured too early is
        indistinguishable from a swipe that did nothing: the card is
        still mid-slide (or hasn't started), so the region still shows
        the previous friend. That was survivable when a single poll cost
        seconds; now that verification lands within a couple of hundred
        milliseconds, `after` can genuinely arrive before the new friend
        has rendered. Only a region that stays unchanged across all the
        samples counts as 'the swipe didn't take'."""
        diff = 0.0
        for i in range(attempts):
            diff = self._character_model_diff(before, self.nav.capture())
            if diff >= NEXT_FRIEND_CHANGE_THRESHOLD:
                return True, diff
            if i < attempts - 1:
                time.sleep(interval)
        return False, diff

    def next_friend(self, max_swipes=3):
        self._require_state("next_friend", {"friend_detail"})
        for attempt in range(1, max_swipes + 1):
            before = self.nav.capture()
            self._swipe(self._swipe_next_friend_coords(before))
            landed = self._verify_landed("next_friend", {"gift_preview", "friend_detail"})
            if landed != "friend_detail":
                return landed
            # Landing back on 'friend_detail' is not proof the swipe
            # actually advanced -- confirmed live that a mis-aimed swipe
            # can land on the exact same friend and still pass the
            # screen-type check above. Compare the character-model area
            # before/after; a real friend change (different avatar +
            # buddy Pokemon) diffs far more than an idle-animation
            # pose shift on the same friend.
            advanced, diff = self._advanced_past(before)
            if advanced:
                return landed
            # A swipe the game dropped is a transient, not a dead end:
            # re-swiping is the same gesture on the same screen we've
            # just confirmed we're still on, and taps nothing. Runs used
            # to die outright here on what one more swipe would have
            # fixed.
            self.log(f"  next_friend: swipe {attempt}/{max_swipes} didn't advance "
                     f"(character-model diff={diff:.1f} < {NEXT_FRIEND_CHANGE_THRESHOLD})"
                     + ("; re-swiping" if attempt < max_swipes else ""))
        raise TransitionError(
            f"next_friend: still on the same friend after {max_swipes} swipes "
            f"(character-model diff stayed under {NEXT_FRIEND_CHANGE_THRESHOLD}) -- "
            "the swipe gesture isn't advancing the friend card."
        )
