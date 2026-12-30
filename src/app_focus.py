"""Waiting out another app that has taken Pokemon GO's place on screen
(someone picked the phone up, another tool is testing on it, ...).

AdbClient.required_app is what notices: while it's set, taps and frames
raise AppNotInFrontError unless that app has focus. The scripts catch
that at the top of their loop, wait here, and carry on from a known
screen.

Gift runs also stand back when somebody touches the game itself: see
AdbClient.watch_touches, whose PhoneTouchedError is waited out here too."""

import time

from src.adb_client import AppNotInFrontError

POGO_PACKAGE = "com.nianticlabs.pokemongo"

# "Back" means in front on every look, unlocked and untouched for this
# long. Something that only flashes the game up between two launches of
# its own app (seen live 2026-12-22, 1-2s at a time), or a person who has
# opened it to play, hasn't given the phone back yet.
SETTLED_S = 30
POLL_S = 5
# Per run, over all interruptions. A GO Plus link only lasts about an
# hour, so later than this the next reconnect's run is the better one.
MAX_WAIT_S = 3600


class AppWaiter:
    def __init__(self, adb, log, max_wait_s=MAX_WAIT_S, clock=time.monotonic, sleep=time.sleep):
        self.adb = adb
        self.log = log
        self.max_wait_s = max_wait_s
        self.clock = clock
        self.sleep = sleep
        self.waited = 0.0

    def wait(self, exc):
        """Blocks until the app is back. Returns the seconds it took;
        re-raises `exc` once this run's waiting time is used up."""
        self.log(f"PAUSED: {exc} -- waiting until Pokemon GO is in front and has been left alone for a minute")
        started = self.clock()
        back_since = None
        while True:
            now = self.clock()
            if not self._is_back():
                back_since = None
            elif back_since is None:
                back_since = now
            if back_since is not None and now - back_since >= SETTLED_S:
                self.waited += now - started
                self.log(f"RESUMING: Pokemon GO is free after {now - started:.0f}s")
                return now - started
            if self.waited + now - started >= self.max_wait_s:
                self.log(f"Giving up: waited {self.max_wait_s / 60:.0f} min for Pokemon GO in total")
                raise exc
            self.sleep(POLL_S)

    def _is_back(self):
        idle = self.adb.seconds_since_touch()
        return (POGO_PACKAGE in (self.adb.focused_window() or "")
                and self.adb.keyguard_showing() is False
                and idle is not None and idle >= SETTLED_S)

    def run(self, fn):
        """fn(), started over after each interruption."""
        while True:
            try:
                return fn()
            except AppNotInFrontError as exc:
                self.wait(exc)
