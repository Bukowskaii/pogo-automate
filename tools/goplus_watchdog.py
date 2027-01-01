"""Watchdog: periodically checks whether the GO Plus++ is connected
(via the top-right HUD icon's color -- src.goplus_probe) and taps it
to trigger a reconnect attempt if it's showing disconnected. Only
acts while confirmed on the overworld screen, so it never taps
something unrelated on a different screen.

Each check also keeps wireless ADB alive: if the phone is plugged in
over USB but has no Wi-Fi ADB link (TCP mode is lost on every reboot),
it turns it back on (src.wireless.ensure_wireless) -- so after a
restart, plugging the phone in is all it takes. --no-wireless opts out.

It also closes cards/menus the phone has stalled on, returning it to the
overworld (src.popup_guard has the rules for when it's allowed to tap;
--no-popup-guard opts out), and with --gifts-on-reconnect it starts a
gift run once a reconnect it triggered is confirmed: the link then lasts
about an hour, so that's when a run is least likely to miss a disconnect.
If that run fails, the popup guard clears up after it on a shorter fuse
and the run is tried once more.

After a gift run that worked it also cleans out the item bag, for accounts
where that's switched on and due (src.cleanup_schedule).

It stays off the phone entirely while another tool here is driving it
(src.phone_lock), and while any other app is in front or the phone is
locked it just waits for Pokemon GO to be back.

With --auto-account, which is how tools.watchdog runs it, the account is
read off the overworld on every check (src.accounts) rather than given,
gift runs follow that account's own setting, and a phone with a screen
size nobody has measured is kept on wireless ADB but never tapped.

Only one watchdog runs per phone; a second one exits straight away.

Usage:
    python -m tools.goplus_watchdog
    python -m tools.goplus_watchdog --interval 300 --serial ABC123
    python -m tools.goplus_watchdog --gifts-on-reconnect --account NAME

Ctrl+C to stop.
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, ".")
from src.adb_client import AdbClient, AdbError, AppNotInFrontError
from src.app_focus import POGO_PACKAGE
from src.autocalibrate import WhenIdle
from src.evidence import save_shot_and_state
from src.navigator import Navigator
from src.phone_lock import PhoneBusyError, phone_lock
from src.popup_guard import AMBIGUOUS, PopupGuard, read_screen
from src.run_logger import make_run_logger
from src import account_ocr, accounts, cleanup_schedule, config, coordinates, devices, goplus_probe, questions
from src.wireless import WirelessSetupError, ensure_wireless

# After a failed re-enable (e.g. the phone's on a different network),
# don't retry every check -- the tcpip/connect attempts take a while.
WIRELESS_RETRY_S = 600

# A reconnect normally shows as connected on the very next check. Past
# this, a "connected" reading isn't credited to our tap.
RECONNECT_CONFIRM_S = 600
# Minimum gap between automatic gift runs. Reconnects come ~hourly (the
# shortest clean gap in the December logs was 40 min); this stops a
# flapping link from starting run after run.
GIFT_RUN_COOLDOWN_S = 1800
# A hung run would otherwise park the watchdog forever. Real ones take
# up to ~45 min.
GIFT_RUN_TIMEOUT_S = 7200
# A failed run gets one retry, if the phone is back on the overworld and
# connected within RETRY_WINDOW_S and untouched for RETRY_IDLE_S.
RETRY_WINDOW_S = 1800
RETRY_IDLE_S = 30
# An item cleanup starts within this long after a gift run that worked, once
# the phone has been left alone for CLEANUP_IDLE_S. Otherwise it waits for
# the next gift run.
CLEANUP_WINDOW_S = 1800
CLEANUP_IDLE_S = 45
# The longest one so far took 13 min.
CLEANUP_TIMEOUT_S = 3600
# run.py's exit code when it was interrupted, rather than failing.
INTERRUPTED = 3
# Check interval while cleaning up after a failed run.
QUICK_INTERVAL_S = 15
# Reconnect taps in a row without a connection before saving what the phone
# shows. One or two is normal, four the most seen on a night that recovered.
FAILED_TAPS = 5
# Touches this close to our own reconnect tap are taken to be that tap.
TOUCH_SLACK_S = 5


def wait_for_device(adb, log, poll_interval=15):
    """Blocks until the device is present and authorized. Used both at
    startup and after a mid-run disconnect (phone unplugged, USB
    debugging revoked, emulator restarted, etc.) so the watchdog
    self-heals instead of crashing and staying dead until someone
    notices and restarts it by hand."""
    first = True
    while True:
        try:
            adb.require_device()
            return
        except AdbError:
            if first:
                log("device not available -- waiting for it to (re)connect...")
                first = False
            time.sleep(poll_interval)


def _read_overworld_goplus(nav, profile, log, label="check"):
    """Returns (screen, goplus). `screen` is what read_screen() saw;
    `goplus` is 'connected'/'disconnected' if confidently on overworld
    right now, or None otherwise (wrong screen, unrecognized, or an
    ambiguous identify()). Callers must treat None as "abort, don't
    act" -- never as "assume disconnected". Other automation (e.g. the
    gift-sending flow) can leave the screen in all kinds of transient
    states between polls, and this watchdog must never act on
    anything less than a clean, confident overworld read."""
    img = nav.capture()  # one frame for both answers
    state = read_screen(nav, img)
    if state == AMBIGUOUS:
        log(f"  {label}: could not identify screen (matched more than one)")
        return state, None
    if state != "overworld":
        log(f"  {label}: on '{state}', not overworld")
        return state, None
    box = goplus_probe.find_dot_box(img, profile)
    if box is None:
        log(f"  {label}: overworld, but GO Plus icon not found in HUD column")
        return state, None
    goplus = goplus_probe.goplus_state(img, profile)
    b, g, r = goplus_probe.dot_mean_bgr(img, box)
    log(f"  {label}: overworld, GO Plus={goplus} (dot BGR={b:.0f},{g:.0f},{r:.0f} @ {int(box[0])},{int(box[1])})")
    return state, goplus


def check_once(adb, nav, profile, log, confirm_samples=3, confirm_interval=2.0):
    """A stop's item-reward bubble can transiently cover this same
    icon after an auto-spin -- and stops can auto-spin on roughly the
    same ~5 min cadence as this watchdog's check interval, so this
    isn't a rare coincidence to shrug off. A single "disconnected"
    reading is treated as provisional: re-sample a few times a couple
    seconds apart and only tap if EVERY sample still reads disconnected
    AND is still confidently on overworld -- other automation (e.g.
    the gift-sending flow) can navigate away mid-confirmation, and a
    stale tap point sampled on the wrong screen would land on whatever
    happens to be there instead. Tapping a real connection can also
    knock it out (confirmed live), so the cost of an extra few seconds
    here is much lower than the cost of acting on a false read.

    Returns (screen, goplus) from the first read, with goplus 'tapped'
    if a reconnect was triggered."""
    screen, goplus = _read_overworld_goplus(nav, profile, log)
    if goplus != "disconnected":
        return screen, goplus

    for i in range(confirm_samples - 1):
        time.sleep(confirm_interval)
        _, recheck = _read_overworld_goplus(nav, profile, log, label=f"confirm {i + 1}/{confirm_samples - 1}")
        if recheck != "disconnected":
            log("  reading changed (or left overworld) during confirmation -- not tapping")
            return screen, None

    img = nav.capture()
    if read_screen(nav, img) != "overworld" or goplus_probe.goplus_state(img, profile) != "disconnected":
        log("  no longer disconnected on the final capture -- not tapping")
        return screen, None
    point = goplus_probe.goplus_tap_point(img, profile)
    x, y = point
    log(f"  confirmed disconnected across {confirm_samples} samples -- tap point 'goplus_icon' @ ({x},{y})")
    adb.tap(x, y)
    return screen, "tapped"


class ReconnectMonitor:
    """Records reconnect taps that keep not working. Only looks."""

    def __init__(self, adb, nav, log, clock=time.monotonic, sleep=time.sleep):
        self.adb = adb
        self.nav = nav
        self.log = log
        self.clock = clock
        self.sleep = sleep
        self.taps = 0
        self.since = None

    def note(self, goplus):
        """Feed every check's result in, right after the check."""
        if goplus == "connected":
            if self.taps >= FAILED_TAPS:
                self.log(f"  GO Plus is connected again, after {self.taps} taps over "
                         f"{(self.clock() - self.since) / 60:.0f} min")
            self.taps = 0
        elif goplus == "tapped":
            if self.taps == 0:
                self.since = self.clock()
            self.taps += 1
            if self.taps == FAILED_TAPS:
                self.sleep(3)  # give the tap time to show something
                path = save_shot_and_state(self.adb, self.nav.capture(), "goplus")
                self.log(f"  {self.taps} reconnect taps in a row haven't worked -- saved {path} and .txt")


class GiftRunner:
    """Starts a gift run when a reconnect this watchdog triggered is
    confirmed. A connection that comes back by itself, or was already up
    when the watchdog started, doesn't count."""

    def __init__(self, adb, account, log, clock=time.monotonic, run=subprocess.run):
        self.adb = adb
        self.account = account
        self.log = log
        self.clock = clock
        self.run = run
        self.tapped_at = None  # an unconfirmed (or not yet acted on) reconnect
        self.last_run = None
        self.failed_at = None  # a failed run still owed its one retry
        self.retrying = False
        self.held = None  # last reason given to hold()

    def due(self, goplus):
        """Feed every check's result in; True when a run should start now."""
        now = self.clock()
        if self.failed_at is not None and goplus == "connected":
            if now - self.failed_at > RETRY_WINDOW_S:
                self.failed_at = None
            else:
                idle = self.adb.seconds_since_touch()
                if idle is None or idle < RETRY_IDLE_S:
                    return False
                self.retrying = True
                return True
        if goplus == "tapped":
            self.tapped_at = now
            self.held = None
            return False
        if goplus != "connected" or self.tapped_at is None:
            return False
        if now - self.tapped_at > RECONNECT_CONFIRM_S:
            self.tapped_at = None
            return False
        if self.last_run is not None and now - self.last_run < GIFT_RUN_COOLDOWN_S:
            self.log("  reconnected, but the last gift run was too recent -- not starting another")
            self.tapped_at = None
            return False
        # Our tap should be the last one. A later touch is someone playing:
        # hold off, and try again next check until the window runs out.
        idle = self.adb.seconds_since_touch()
        if idle is None or idle < now - self.tapped_at - TOUCH_SLACK_S:
            self.log("  reconnected, but the phone has been touched since -- holding off the gift run")
            return False
        return True

    def hold(self, why):
        """Not starting a run that's due. It stays due for the rest of the
        confirmation window, so say why only once."""
        self.retrying = False
        if why != self.held:
            self.log(f"  reconnected, but {why} -- holding off the gift run")
        self.held = why

    def cancel_retry(self):
        """Another tool took the phone; the failed run is old news."""
        self.failed_at = None

    def start(self):
        """Runs `run.py gifts` to completion; True if it succeeded. A separate process, so a run
        that crashes can't take the watchdog down with it; blocking, since
        the watchdog has nothing to do while the run has the phone."""
        self.tapped_at = None
        self.failed_at = None
        retry, self.retrying = self.retrying, False
        ok = False
        cmd = [sys.executable, str(config.ROOT_DIR / "run.py"), "--serial", self.adb.serial,
               "--adb-path", self.adb.adb_path, "gifts", "--account", self.account]
        self.log(f"  {'retrying the failed gift run once' if retry else 'reconnect confirmed -- starting a gift run'}"
                 " (it has its own log)")
        try:
            code = self.run(cmd, cwd=config.ROOT_DIR, timeout=GIFT_RUN_TIMEOUT_S).returncode
            ok = code == 0
            if not ok and not retry:
                self.failed_at = self.clock()
            self.log("  gift run finished" if code == 0 else f"  gift run FAILED (exit code {code}) -- see its log")
        except subprocess.TimeoutExpired:
            self.log(f"  gift run still going after {GIFT_RUN_TIMEOUT_S // 60} min -- stopped it")
        except OSError as e:
            self.log(f"  gift run could not start ({e})")
        self.last_run = self.clock()
        return ok


class CleanupRunner:
    """Starts the item cleanups that are due, after a gift run."""

    def __init__(self, adb, log, clock=time.monotonic, run=subprocess.run):
        self.adb = adb
        self.log = log
        self.clock = clock
        self.run = run
        self.gifts_done_at = None

    def gifts_done(self):
        self.gifts_done_at = self.clock()

    def due(self, screen, account):
        """Feed every check's result in; True when a cleanup should start
        now. `account` is the one surely on the phone, or None."""
        if self.gifts_done_at is None:
            return False
        if self.clock() - self.gifts_done_at > CLEANUP_WINDOW_S:
            self.gifts_done_at = None
            return False
        if screen != "overworld" or account is None:
            return False
        try:
            if not cleanup_schedule.due(account):
                return False
        except (OSError, ValueError, TypeError, OverflowError) as e:  # in use, or edited by hand
            self.log(f"  couldn't read when the item bag is due ({e}) -- leaving it until the next gift run")
            self.gifts_done_at = None
            return False
        idle = self.adb.seconds_since_touch()
        return idle is not None and idle >= CLEANUP_IDLE_S

    def start(self, account):
        """Runs `run.py items --throw-away` to completion, like GiftRunner.
        False if it failed. It's marked as stopped beforehand, which run.py
        clears when it finishes: whatever else happens, even to this
        watchdog, it isn't tried again until somebody has looked."""
        self.gifts_done_at = None
        started = f"{datetime.now():%Y-%m-%d %H:%M}"
        cmd = [sys.executable, str(config.ROOT_DIR / "run.py"), "--serial", self.adb.serial,
               "--adb-path", self.adb.adb_path, "items", "--throw-away", "--unattended", "--account", account]
        try:
            cleanup_schedule.stop(account, f"the one started {started} didn't say how it ended")
        except OSError as e:
            self.log(f"  couldn't note that an item cleanup is starting ({e}) -- not starting it")
            return True
        self.log(f"  cleaning out the item bag of {account} (it has its own log)")
        try:
            code = self.run(cmd, cwd=config.ROOT_DIR, timeout=CLEANUP_TIMEOUT_S).returncode
        except OSError as e:
            self.log(f"  item cleanup could not start ({e})")
            return self._carry_on(account)
        except subprocess.TimeoutExpired:
            problem = f"still going after {CLEANUP_TIMEOUT_S // 60} min"
        else:
            if code == 0:
                self.log("  item cleanup finished")
                return True
            if code == INTERRUPTED:
                self.log("  item cleanup interrupted -- trying again after a later gift run")
                return self._carry_on(account)
            problem = f"exit code {code}"
        self._note(account, f"the one started {started} failed ({problem}), see its log")
        self.log(f"  item cleanup FAILED ({problem}) -- see its log. No more automatic ones for {account} "
                 "until it's switched on again with tools.items, or one by hand works")
        return False

    def _carry_on(self, account):
        self._note(account, None)
        return True

    def _note(self, account, why):
        try:
            cleanup_schedule.stop(account, why)
        except OSError as e:
            self.log(f"  couldn't note how the item cleanup ended ({e}) -- no more automatic ones until it's "
                     "switched on again with tools.items")


class WirelessKeeper:
    """Calls ensure_wireless at most once per check, backing off after a
    failure, and logs only on change so a healthy link stays quiet."""

    def __init__(self, adb, log):
        self.adb = adb
        self.log = log
        self.next_attempt = 0.0
        self.last_address = None

    def tick(self):
        if time.monotonic() < self.next_attempt or not self.adb.serial:
            return
        try:
            address = ensure_wireless(self.adb, self.adb.serial, log=self.log)
        except WirelessSetupError as e:
            self.log(f"  wireless ADB: couldn't re-enable ({e}) -- retrying in {WIRELESS_RETRY_S // 60} min")
            self.next_attempt = time.monotonic() + WIRELESS_RETRY_S
            self.last_address = None
            return
        except AdbError as e:
            self.log(f"  wireless ADB: check failed ({e})")
            return
        if address and address != self.last_address:
            self.log(f"  wireless ADB: up at {address}")
        self.last_address = address or self.last_address


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--adb-path", default="adb")
    parser.add_argument("--interval", type=float, default=60, help="Seconds between checks (default 60 = 1 min)")
    parser.add_argument("--no-wireless", action="store_true",
                        help="Don't re-enable wireless ADB when the phone is plugged in without it")
    parser.add_argument("--no-popup-guard", action="store_true",
                        help="Don't close cards/menus the phone has stalled on")
    parser.add_argument("--gifts-on-reconnect", action="store_true",
                        help="Start a gift run after each confirmed GO Plus reconnect (needs --account)")
    parser.add_argument("--account", default=None, help="Account name the automatic gift runs record")
    parser.add_argument("--auto-account", action="store_true",
                        help="Read the account off the screen and send gifts if it's set to (needs --serial)")
    args = parser.parse_args()
    if args.gifts_on_reconnect and not args.account:
        parser.error("--gifts-on-reconnect needs --account")
    if args.auto_account and (args.account or not args.serial):
        parser.error("--auto-account needs --serial and replaces --account")

    # Named after the phone: several of these can start in the same second.
    log = make_run_logger(prefix=f"goplus_watchdog_{args.serial.replace(':', '_')}" if args.serial
                          else "goplus_watchdog")
    adb = AdbClient(adb_path=args.adb_path, serial=args.serial, log=log)
    wait_for_device(adb, log)
    try:
        with phone_lock(f"watchdog_{adb.serial}", "another watchdog", wait_s=0):
            while True:
                watch(args, adb, log)
    except KeyboardInterrupt:
        log("Stopped.")
    except PhoneBusyError:
        sys.exit(f"{adb.serial} already has a watchdog running -- not starting a second one.")


def wait_until_ready(args, adb, nav, log):
    """Holds a phone at a screen size nobody has checked: wireless ADB
    stays on, and it's calibrated once it's on the map and nobody is using
    it. Returns when it may be used."""
    wireless = None if args.no_wireless else WirelessKeeper(adb, log)
    calibrator = said = None
    while True:
        adb.refresh_size()
        try:
            size = coordinates.physical_key_for(adb)
            if devices.ready(adb.serial, size):
                return
            if size != said:
                said, calibrator = size, WhenIdle(adb, nav, log)
                before = devices.calibration(adb.serial, size)
                shape = devices.unsupported_shape(adb)
                if shape or before:
                    calibrator = None
                    log(f"not touching {adb.serial}, only keeping wireless ADB on: {shape or before['problem']}")
                else:
                    log(f"{size} is a new screen size for {adb.serial} -- not touching it until it's calibrated. "
                        "That happens by itself: leave Pokemon GO open on the map for a minute or two")
            if wireless:
                wireless.tick()
            if calibrator:
                with phone_lock(adb.serial, "calibration", wait_s=0):
                    calibrator.tick()
        except (PhoneBusyError, AppNotInFrontError):
            pass  # somebody is using it
        except AdbError as e:
            log(f"device error ({e}) -- waiting for reconnect")
            wait_for_device(adb, log)
        if not devices.ready(adb.serial, said):
            time.sleep(args.interval)


def account_tracker(adb, log):
    path = questions.path_for(adb.serial)
    return accounts.AccountTracker(
        log,
        ask=lambda text, img: questions.ask(adb.serial, text, account_ocr.name_picture(img)),
        answered=lambda: questions.clear(path))


def watch(args, adb, log):
    """Returns only if the phone's screen size changed: start over then."""
    nav = Navigator(adb, log=log)
    adb.required_app = POGO_PACKAGE
    if args.auto_account:
        wait_until_ready(args, adb, nav, log)
    size = coordinates.physical_key_for(adb)
    profile = coordinates.profile_key_for(adb)
    adb.required_app = POGO_PACKAGE
    wireless = None if args.no_wireless else WirelessKeeper(adb, log)

    guard = None if args.no_popup_guard else PopupGuard(adb, nav, log)
    gifts = GiftRunner(adb, args.account, log) if args.gifts_on_reconnect or args.auto_account else None
    cleanup = CleanupRunner(adb, log)
    tracker = account_tracker(adb, log) if args.auto_account else None
    reconnects = ReconnectMonitor(adb, nav, log)
    busy = away = False

    log(f"Starting GO Plus watchdog (device={adb.serial} via {adb.transport}, profile={profile},interval={args.interval}s). Ctrl+C to stop.")
    while True:
        try:
            if wireless:
                wireless.tick()
            try:
                with phone_lock(adb.serial, "the watchdog", wait_s=0):
                    busy = False
                    adb.check_in_front()
                    if away:
                        log("  Pokemon GO is back in front")
                        away = False
                    screen, goplus = check_once(adb, nav, profile, log)
                    reconnects.note(goplus)
                    if tracker and screen == "overworld" and goplus != "tapped":
                        tracker.see(nav.capture())
                    if guard:
                        guard.tick(screen)
            except AppNotInFrontError as e:
                if not away:
                    log(f"  {e} -- waiting for it to be back")
                away = True
                if guard:
                    guard.reset()  # time spent elsewhere isn't a stall
            except PhoneBusyError as e:
                if not busy:
                    log(f"  {e} -- staying off the phone until it's done")
                busy = True
                if guard:
                    guard.stand_down()
                if gifts:
                    gifts.cancel_retry()
            else:
                # Outside the lock: the run takes it for itself.
                if gifts and gifts.due(goplus):
                    why_not = None
                    if tracker:
                        gifts.account, why_not = tracker.for_gifts()
                    if why_not:
                        gifts.hold(why_not)
                    else:
                        ok = gifts.start()
                        if ok:
                            cleanup.gifts_done()
                        elif guard:
                            guard.expect_stall()
                elif goplus != "tapped":  # the account wasn't read then
                    account = tracker.confirmed()[0] if tracker else args.account
                    if cleanup.due(screen, account) and not cleanup.start(account) and guard:
                        guard.expect_stall()
        except AdbError as e:
            log(f"device error during check ({e}) -- waiting for reconnect")
            wait_for_device(adb, log)
            log("device reconnected, resuming")
            continue
        if args.auto_account and (coordinates.physical_key_for(adb) != size
                                  or not devices.ready(adb.serial, size)):
            log("the screen size changed, or its calibration no longer passes -- checking it again")
            return
        quick = guard is not None and guard.quick
        time.sleep(min(args.interval, QUICK_INTERVAL_S) if quick else args.interval)


if __name__ == "__main__":
    main()
