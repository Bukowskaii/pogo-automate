"""Checks that the automation works on a phone's screen size by walking
the screens it uses: map -> friends list -> a friend's card -> the next
card -> map. Every step is verified and nothing is ever sent or opened.
The one thing it can change is the friends list's sort order, as a gift
run would.

There's little to measure: the game scales with the screen's width, so
captures are presented 1080 wide (src.adb_client), and what's left moves
with the height in known ways (src.coordinates, src.color_probe). This
is the proof that it all holds on this phone before anything relies on it."""

import time
from datetime import datetime

import cv2

from src import (color_probe, config, coordinates, devices, friend_detail_icons, friends_list_parser,
                 name_ocr)
from src.adb_client import AdbError
from src.app_focus import AppNotInFrontError
from src.gift_state_machine import GiftStateMachine, TransitionError


class CalibrationError(RuntimeError):
    """The walk found something the automation couldn't work with."""


def _check_list(img):
    if friends_list_parser.action_strip_bounds(img) is None:
        raise CalibrationError("couldn't find the ADD FRIEND row on the friends list")
    rows = friends_list_parser.plausible_rows(friends_list_parser.row_bounds(img))
    if len(rows) < 2:
        raise CalibrationError(f"found {len(rows)} friend(s) on the friends list, and it needs at least 2")


def _read_card(sm):
    img = sm.nav.capture()
    if color_probe.card_divider_y(img) is None:
        raise CalibrationError("couldn't find the line above the SEND GIFT button on a friend's card")
    card = color_probe.align_card(img)
    name = name_ocr.read_friend_name(card, sm.profile)
    if len(name) < 3:
        raise CalibrationError(f"couldn't read the name on a friend's card (got {name!r})")
    hearts = friend_detail_icons.read_status(card, sm.profile)["hearts_relative_fill"]
    return f"{name}, {hearts} hearts, SEND GIFT {color_probe.send_gift_state(img, sm.profile)}"


def walk(sm, log):
    sm.ensure_overworld()
    sm.open_profile()
    sm.open_friends()
    sm.ensure_gift_sort()
    _check_list(sm.nav.capture())
    sm.enter_first_friend()
    sm.skip_preview()
    log(f"  first card: {_read_card(sm)}")
    sm.next_friend()
    sm.skip_preview()
    log(f"  next card: {_read_card(sm)}")
    sm.ensure_overworld()


def calibrate(adb, log):
    """Runs the check and records the result for this phone and size.
    Returns whether it passed. Hold the phone's lock around it.

    Raises AdbError or AppNotInFrontError if the phone was unplugged or
    in use: that says nothing about the screen, so nothing is recorded."""
    size = coordinates.physical_key_for(adb)
    problem = devices.unsupported_shape(adb)
    if problem is None:
        log(f"calibrating {adb.serial} at {size} (nothing is sent or opened)")
        sm = GiftStateMachine(adb, log=log)
        try:
            walk(sm, log)
        except (AdbError, AppNotInFrontError):
            raise
        except (TransitionError, CalibrationError) as e:
            problem = str(e)
            shot = config.SCREENSHOTS_DIR / f"calibrate_{adb.serial}_{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imwrite(str(shot), sm.nav.capture())
            log(f"  saved {shot}")
            try:
                sm.ensure_overworld()
            except TransitionError as left:
                log(f"  couldn't get back to the map: {left}")
    devices.set_calibration(adb.serial, size, problem)
    log(f"calibration of {adb.serial} at {size} " + ("passed" if problem is None else f"failed: {problem}"))
    return problem is None


class WhenIdle:
    """Calibrates a new phone once it's on the map and nobody is using it."""

    IDLE_S = 60       # untouched this long
    ATTEMPTS = 2      # a popup can spoil one
    RETRY_S = 600

    def __init__(self, adb, nav, log, run=calibrate, clock=time.monotonic):
        self.adb = adb
        self.nav = nav
        self.log = log
        self.run = run
        self.clock = clock
        self.failures = 0
        self.next_try = 0.0

    def tick(self):
        """Call while holding the phone's lock. Returns True once it passes."""
        if self.failures >= self.ATTEMPTS or self.clock() < self.next_try:
            return False
        idle = self.adb.seconds_since_touch()
        if self.adb.keyguard_showing() is not False or idle is None or idle < self.IDLE_S:
            return False
        self.adb.check_in_front()
        if self.nav.identify() != "overworld":
            return False
        if self.run(self.adb, self.log):
            return True
        self.failures += 1
        self.next_try = self.clock() + self.RETRY_S
        self.log("  will try once more in 10 minutes" if self.failures < self.ATTEMPTS else
                 f"  not trying again by itself -- to retry: python -m tools.devices calibrate {self.adb.serial}")
        return False
