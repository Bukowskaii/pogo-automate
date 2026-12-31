"""Thin wrapper around the adb CLI for device I/O.

Works the same over USB and wireless ADB. Callers always identify a
phone by its HARDWARE serial (e.g. R58N00000AA -- what the launcher
.bat files pass and what gift/roster history records as "device"); the
client finds whichever adb transport currently reaches that phone:

  1. the USB transport, whose adb serial IS the hardware serial;
  2. an already-connected network transport (ip:port, or an mDNS
     "adb-<serial>-xxxx._adb-tls-connect._tcp" name) whose
     ro.serialno matches;
  3. failing both, it tries to (re)connect: the address remembered in
     data/wireless_devices.json (written by tools.wireless_setup and
     on every successful wireless resolve), then any Android 11+
     Wireless-debugging mDNS advert for that serial.

USB is preferred when both are up (faster frames); if the USB link
drops mid-run the next command transparently moves to Wi-Fi.

Wireless links drop far more than USB (Wi-Fi power save, roaming, the
router), so a command that fails because the TRANSPORT went away --
not because the command itself failed -- triggers a reconnect window
and a retry rather than ending the run. See _run.
"""

import gzip
import re
import subprocess
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src import config, jsonfile


class AdbError(RuntimeError):
    pass


class AdbConnectionError(AdbError):
    """The adb transport to the device is gone (offline / not found /
    closed), as opposed to a command running and failing. Safe to
    retry after reconnecting: adb never delivered the command."""


class AdbTimeoutError(AdbError):
    """An adb command didn't finish within its timeout -- slow link or
    busy device, not evidence that the command itself is wrong."""


WIRELESS_DEVICES_FILE = config.DATA_DIR / "wireless_devices.json"

# adb's own messages for "the transport is gone". Anchored at line start
# on adb's phrasing so a device-side "sh: gzip: not found" (output of a
# command that DID run) is never mistaken for a dropped link. The prefix
# varies by adb version/OS -- confirmed live on Windows platform-tools
# 37: "adb.exe: device '192.168.1.23:5555' not found", no "error:" --
# so the device-specific phrases accept any of the prefixes, while the
# generic words ("closed") require adb's "error:".
_CONNECTION_ERROR_RE = re.compile(
    r"^(?:adb(?:\.exe)?: )?(?:error: )?(?:device '[^']*' not found|device offline"
    r"|device still (?:connecting|authorizing)|no devices/emulators found)"
    r"|^(?:adb(?:\.exe)?: )?error: (?:closed|protocol fault|cannot connect|failed to connect)",
    re.MULTILINE,
)

# How long a dropped transport gets to come back before the command
# that hit it is treated as a real failure. Long enough to ride out a
# Wi-Fi roam or an AP hiccup; short enough that a phone that really
# left the house fails the run within a minute.
RECONNECT_WINDOW_S = 60
RECONNECT_POLL_S = 3


def is_network_transport(adb_serial):
    return ":" in adb_serial or "._adb-tls-connect." in adb_serial


def load_wireless_devices(path=None):
    path = path or WIRELESS_DEVICES_FILE
    try:
        return jsonfile.load(path)
    except (OSError, ValueError):
        return {}


def remember_wireless_address(hw_serial, address, path=None):
    """Only ip:port addresses are worth remembering -- an mDNS service
    name is re-discovered fresh each time anyway."""
    if not hw_serial or ":" not in address or "._adb-tls-connect." in address:
        return
    path = path or WIRELESS_DEVICES_FILE
    if load_wireless_devices(path).get(hw_serial) == address:
        return
    try:
        jsonfile.update(path, lambda known: known.update({hw_serial: address}))
    except ValueError:  # the file is damaged; start it again
        jsonfile.save(path, {hw_serial: address})


@dataclass
class ScreenSize:
    width: int
    height: int


class AppNotInFrontError(RuntimeError):
    """AdbClient.required_app isn't the focused app. Not an AdbError:
    the link is fine, the phone is just showing something else."""


class PhoneTouchedError(AppNotInFrontError):
    """Somebody else is using the game. Waited out like another app in
    front -- see AdbClient.watch_touches."""


# Succeeds even if the phone doesn't say, so that can't fail an input
# this is sent along with.
_LAST_TOUCH = "dumpsys power | grep lastUserActivityTime= || true"


class AdbClient:
    # Package that must have focus for tap/swipe/back to be sent and for
    # Navigator.capture() to accept a frame; None means anything goes.
    # Set by whatever drives the game (GiftStateMachine, the watchdog).
    required_app = None
    # False for an input that must not go out later than meant: a lost link
    # then raises instead of waiting for the phone and sending it again.
    resend = True
    # Focus is briefly null while windows change over; only a null that
    # lasts counts as lost.
    FOCUS_ATTEMPTS = 4
    FOCUS_RETRY_S = 0.5
    # Touches up to this moment (the phone's own clock, ms) are ours or
    # forgiven; None means nobody is watching. See watch_touches.
    touch_mark = None

    def __init__(self, adb_path="adb", serial=None, log=print):
        self.adb_path = adb_path
        # The phone's hardware serial (ro.serialno) once resolved -- what
        # history rows record as "device". May be passed as an ip:port
        # instead; resolution replaces it with the hardware serial.
        self.serial = serial
        # The adb-side serial commands are actually sent to (-s): equal to
        # self.serial over USB, an ip:port / mDNS name over Wi-Fi.
        self.transport = None
        self.log = log
        self._hw_serial_cache = {}
        self._screen_size = None
        # None = not probed yet; see screencap_bgr for what each value means.
        self._capture_mode = None
        self._failed_capture_modes = set()

    def _adb(self, args, timeout=15, binary=False, targeted=True):
        """One raw adb invocation. Raises AdbConnectionError if adb says
        the transport is gone, AdbError for any other failure."""
        cmd = [self.adb_path]
        if targeted:
            cmd += ["-s", self.transport or self.serial] if (self.transport or self.serial) else []
        try:
            result = subprocess.run(cmd + args, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise AdbTimeoutError(f"`adb {' '.join(args)}` timed out after {timeout}s") from exc
        if result.returncode != 0:
            # adb can exit non-zero with nothing on stderr, which used to
            # surface as a completely blank error -- a live run died with
            # "All screencap transports failed; last error: " and no way
            # to tell a disconnected phone from a broken command. Always
            # say what was run and how it failed.
            detail = result.stderr.decode(errors="replace").strip()
            message = (f"`adb {' '.join(args)}` exited {result.returncode}"
                       + (f": {detail}" if detail else " with no error output"))
            if _CONNECTION_ERROR_RE.search(detail):
                raise AdbConnectionError(message)
            raise AdbError(message)
        return result.stdout if binary else result.stdout.decode(errors="replace")

    def _run(self, args, timeout=15, binary=False):
        """A device command that survives transport drops: if adb reports
        the link is gone, re-resolve/reconnect for up to
        RECONNECT_WINDOW_S and re-issue. Re-issuing is safe because adb
        rejected the command before it reached the device. (A link that
        dies DURING a command surfaces as a timeout/AdbError instead and
        is NOT retried here -- the flows' own screen verification owns
        that case.)"""
        try:
            return self._adb(args, timeout=timeout, binary=binary)
        except AdbConnectionError as exc:
            if not self.resend:
                raise
            self.log(f"adb link to {self.serial} lost ({exc}) -- reconnecting...")
            self.transport = None
            if not self._wait_for_reconnect(RECONNECT_WINDOW_S):
                raise AdbConnectionError(
                    f"{exc} -- and {self.serial} did not come back within {RECONNECT_WINDOW_S}s"
                ) from exc
            self.log(f"reconnected to {self.serial} via {self.transport}")
            return self._adb(args, timeout=timeout, binary=binary)

    def _wait_for_reconnect(self, window_s):
        deadline = time.monotonic() + window_s
        while True:
            try:
                if self._resolve():
                    return True
            except AdbError:
                pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(RECONNECT_POLL_S)

    def list_devices(self):
        out = self._adb(["devices"], targeted=False)
        devices = []
        for line in out.splitlines()[1:]:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            serial, state = line.split("\t")
            devices.append((serial, state))
        return devices

    def hardware_serial(self, transport):
        """ro.serialno behind an adb transport. Cached per transport --
        it can't change while the transport stays up, and the cache is
        dropped whenever a reconnect happens."""
        if transport not in self._hw_serial_cache:
            out = self._adb(["-s", transport, "shell", "getprop ro.serialno"],
                            timeout=10, targeted=False).strip()
            self._hw_serial_cache[transport] = out or transport
        return self._hw_serial_cache[transport]

    def _online(self):
        return [s for s, state in self.list_devices() if state == "device"]

    def _match_online(self, online):
        """Transport in `online` that reaches self.serial, or None. USB
        (exact match) wins over Wi-Fi."""
        if self.serial in online:
            return self.serial
        for t in online:
            if not is_network_transport(t):
                continue
            # mDNS transport names embed the hardware serial; ip:port
            # needs asking. Either way confirm via getprop.
            try:
                if self.hardware_serial(t) == self.serial:
                    return t
            except AdbError:
                continue
        return None

    def mdns_addresses(self):
        """{hw_serial: ip:port} from Android 11+ Wireless-debugging
        adverts (instance names look like adb-<serial>-<random>)."""
        try:
            out = self._adb(["mdns", "services"], timeout=10, targeted=False)
        except AdbError:
            return {}
        found = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1].startswith("_adb-tls-connect"):
                m = re.match(r"adb-(.+)-[^-]+$", parts[0])
                if m:
                    found[m.group(1)] = parts[2]
        return found

    def connect(self, address, timeout=10):
        """`adb connect`. Returns True if adb reports success. (adb exits
        0 even for "failed to connect", so the output is what counts.)"""
        try:
            out = self._adb(["connect", address], timeout=timeout, targeted=False)
        except AdbError:
            return False
        return "connected to" in out and "failed" not in out and "cannot" not in out

    def _connect_candidates(self):
        cands = []
        if self.serial and ":" in self.serial:
            cands.append(self.serial)  # user passed an address directly
        remembered = load_wireless_devices().get(self.serial)
        if remembered:
            cands.append(remembered)
        mdns = self.mdns_addresses().get(self.serial)
        if mdns:
            cands.append(mdns)
        return list(dict.fromkeys(cands))

    def _resolve(self):
        """Point self.transport at a live transport for self.serial,
        (re)connecting over Wi-Fi if needed. Returns the transport, or
        None if the phone can't be reached right now."""
        self._hw_serial_cache.clear()
        online = self._online()

        if not self.serial:
            if not online:
                return None
            self.transport = online[0]
            self.serial = self.hardware_serial(self.transport)
            return self._adopt(self.transport)

        match = self._match_online(online)
        if match:
            return self._adopt(match)

        states = dict(self.list_devices())
        for address in self._connect_candidates():
            if states.get(address) not in (None, "device"):
                # A dead Wi-Fi link lingers as "offline"; `adb connect`
                # just answers "already connected" to it. Drop it first.
                try:
                    self._adb(["disconnect", address], timeout=10, targeted=False)
                except AdbError:
                    pass
            if not self.connect(address):
                continue
            # A fresh connect can sit in "offline"/"authorizing" briefly.
            for _ in range(5):
                online = self._online()
                if address in online and (
                    self.serial == address or self.hardware_serial(address) == self.serial
                ):
                    return self._adopt(address)
                time.sleep(1)
        return None

    def _adopt(self, transport):
        self.transport = transport
        if is_network_transport(transport):
            hw = self.hardware_serial(transport)
            remember_wireless_address(hw, transport)
            self.serial = hw  # history records the phone, not the address
        return transport

    def require_device(self):
        """Resolves the device (see module docstring) or raises AdbError.
        Returns the hardware serial."""
        if not self._resolve():
            online = self.list_devices()
            if not self.serial:
                raise AdbError("No ADB device connected/authorized. Run `adb devices` to check.")
            raise AdbError(
                f"Device {self.serial} not reachable over USB or Wi-Fi (adb sees: {online}). "
                "Plug it in, or run `python -m tools.wireless_setup --serial "
                f"{self.serial}` once while it's plugged in."
            )
        return self.serial

    # The game scales its UI with the screen's width, and every template,
    # box and tap point here was measured on 1080-wide phones. So this
    # client presents every phone as 1080 wide: captures are scaled on the
    # way in, taps on the way out, and nothing above it knows the real
    # size. Checked by scaling 26 captures to 1440 and 720 wide and back:
    # every screen, button and name read the same, hearts within 0.03.
    BASE_WIDTH = 1080

    def screen_size(self):
        """The screen as the rest of the code sees it: BASE_WIDTH wide."""
        size = self.physical_size()
        return ScreenSize(self.BASE_WIDTH, round(size.height * self.BASE_WIDTH / size.width))

    def _to_base(self, frame):
        """A capture scaled to BASE_WIDTH (the short side, so a sideways
        frame stays recognisably sideways)."""
        h, w = frame.shape[:2]
        if h >= w:
            self._screen_size = ScreenSize(w, h)  # what's really on screen right now
        short = min(h, w)
        if short == self.BASE_WIDTH:
            return frame
        scale = self.BASE_WIDTH / short
        return cv2.resize(frame, (round(w * scale), round(h * scale)),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

    def _to_physical(self, *values):
        scale = self.physical_size().width / self.BASE_WIDTH
        return [round(v * scale) for v in values]

    def refresh_size(self):
        """Reads the resolution again on the next use."""
        self._screen_size = None

    def physical_size(self):
        """The phone's real resolution. Read once, then kept up to date
        from the captures themselves."""
        if self._screen_size is None:
            out = self.shell("wm size")
            # e.g. "Physical size: 1080x2400"
            last_line = [l for l in out.splitlines() if "size" in l.lower()][-1]
            dims = last_line.split(":")[-1].strip()
            w, h = dims.split("x")
            self._screen_size = ScreenSize(int(w), int(h))
        return self._screen_size

    def shell(self, command, timeout=15):
        return self._run(["shell", command], timeout=timeout)

    def screencap_png(self):
        """Returns raw PNG bytes of the current device screen.

        Only for callers that genuinely want a PNG file on disk (e.g.
        `run.py screenshot`, tools/capture_template.py). Anything that
        just wants pixels to analyse should use screencap_bgr instead --
        this path makes the DEVICE do the PNG encoding, which measured
        1.5-2.2s per frame on both test phones (see screencap_bgr)."""
        return self._run(["exec-out", "screencap", "-p"], timeout=self._capture_timeout(), binary=True)

    # Measured live on both test devices -- the device-side PNG encode in
    # `screencap -p` dominates capture cost, and capture in turn dominates
    # every identify()/verify poll in the state machine:
    #
    #                            S20 FE (1080x2400)   S25 Ultra (1080x2340)
    #   screencap -p  + imdecode        2244ms                1501ms
    #   screencap raw + reshape          888ms                 635ms
    #   screencap|gzip -1 + gunzip       800ms                 542ms
    #
    # Raw skips the encode entirely at the cost of pushing ~10MB over USB;
    # piping through the device's own gzip trades a little device CPU for
    # ~4x less to transfer and wins again. gzip is part of toybox on any
    # modern Android, but it's a shell builtin lookup rather than a
    # guarantee, so the mode is probed once and degrades: gzip -> raw ->
    # PNG. Only the probe pays for a wrong guess, not every frame.
    _CAPTURE_MODES = ("gzip", "raw", "png")

    def _decode_raw_screencap(self, raw):
        """`screencap` without -p emits a small header then a raw pixel
        buffer. The header is (width, height, format) uint32s, plus a
        4-byte colorspace field on Android 10+ -- which one it is can't
        be told from a version string alone, so it's inferred from
        whether the remaining byte count is exactly w*h*4."""
        if len(raw) < 16:
            raise AdbError(f"screencap returned {len(raw)} bytes, too short to be a frame")
        width, height, fmt = (int(v) for v in np.frombuffer(raw[:12], dtype=np.uint32))
        expected = width * height * 4
        offset = 16 if len(raw) - 16 == expected else 12
        if len(raw) - offset != expected:
            raise AdbError(
                f"screencap payload is {len(raw) - offset} bytes, expected {expected} "
                f"for {width}x{height} (format {fmt})"
            )
        # format 1 is RGBA_8888, which is what every device tested returns.
        # Anything else isn't safe to reinterpret as RGBA, so fall back.
        if fmt != 1:
            raise AdbError(f"screencap pixel format {fmt} is not RGBA_8888")
        rgba = np.frombuffer(raw, dtype=np.uint8, count=expected, offset=offset).reshape(height, width, 4)
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    # Per-frame capture timeout. USB frames land in ~0.5-2s, so 15s is
    # already generous there; Wi-Fi throughput swings far more -- measured
    # live on the S20 FE over Wi-Fi, a ~1.2MB gzip frame took 4-9s while
    # a gift run and the GO Plus watchdog shared the link -- so a network
    # transport gets more headroom before a frame counts as failed.
    _CAPTURE_TIMEOUT_USB = 15
    _CAPTURE_TIMEOUT_NETWORK = 30

    def _capture_timeout(self):
        t = self.transport or self.serial or ""
        return self._CAPTURE_TIMEOUT_NETWORK if is_network_transport(t) else self._CAPTURE_TIMEOUT_USB

    def _capture_via(self, mode):
        timeout = self._capture_timeout()
        if mode == "gzip":
            return self._decode_raw_screencap(
                gzip.decompress(self._run(["exec-out", "screencap | gzip -1"], timeout=timeout, binary=True))
            )
        if mode == "raw":
            return self._decode_raw_screencap(self._run(["exec-out", "screencap"], timeout=timeout, binary=True))
        payload = cv2.imdecode(np.frombuffer(self.screencap_png(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if payload is None:
            raise AdbError("screencap -p returned bytes that aren't a decodable PNG")
        return payload

    # A capture that fails is usually the USB link hiccupping, not the
    # transport being wrong -- confirmed live: a run died on
    # "All screencap transports failed" while the other phone kept
    # capturing happily, and the same device screencapped fine by hand
    # seconds later. One dropped frame out of the hundreds a run takes
    # must not end it, so a failure is retried before it's believed.
    _CAPTURE_RETRIES = 2
    _CAPTURE_RETRY_DELAY = 0.6

    def screencap_bgr(self):
        """Returns the current device screen as a BGR ndarray, BASE_WIDTH wide.

        This is THE hot path -- the state machine captures a fresh frame
        for every screen-identification poll -- so it uses the fastest
        transport that works on this device (see _CAPTURE_MODES), and
        remembers which one that is.

        Two kinds of failure are treated very differently:

        * A TIMEOUT says the link or device was slow, not that the mode
          is wrong, so it only ever retries the same mode -- never walks
          down the ladder. Confirmed live: one slow gzip frame over Wi-Fi
          used to demote the S20 FE to raw (10MB -- hopeless over a
          congested link) and then pin it to PNG for the whole run, the
          slowest mode by ~2s of on-device encoding per frame; that run
          took >3 minutes to reach its first gift while the USB phone
          sent one every ~20s. (A dropped link is _run's business and
          propagates as AdbConnectionError.)
        * A MODE-LEVEL failure (non-zero exit such as gzip missing from
          toybox, a payload that won't decode) moves an unproven mode
          straight down the ladder. A mode that has already produced
          frames this session is retried first -- one bad frame among
          hundreds is not a broken mode -- and only if it fails every
          retry is it unpinned and the others reconsidered, so a pinned
          mode that genuinely breaks mid-run isn't retried forever.

        Raises only once every attempt is spent, saying what it tried."""
        attempts = []
        last_was_mode_failure = False
        for attempt in range(self._CAPTURE_RETRIES + 1):
            frame, last_was_mode_failure = self._capture_round(attempts)
            if frame is not None:
                return self._to_base(frame)
            if attempt < self._CAPTURE_RETRIES:
                time.sleep(self._CAPTURE_RETRY_DELAY)
            if self._capture_mode is None and not any(
                    m not in self._failed_capture_modes for m in self._CAPTURE_MODES):
                # Every mode failed for mode-level reasons; give them all
                # one more go rather than raising on a probe that may have
                # caught the device mid-hiccup.
                self._failed_capture_modes.clear()
        if self._capture_mode is not None and last_was_mode_failure:
            broken = self._capture_mode
            self.log(f"  screencap mode '{broken}' failed {self._CAPTURE_RETRIES + 1} times in a row "
                     "-- reconsidering the other modes")
            self._capture_mode = None
            self._failed_capture_modes = {broken}
            frame, _ = self._capture_round(attempts)
            if frame is not None:
                return self._to_base(frame)
        raise AdbError(
            "screencap failed after "
            f"{self._CAPTURE_RETRIES + 1} attempts:" + "".join(f"\n  {a}" for a in attempts)
        )

    def _capture_round(self, attempts):
        """One pass: the pinned mode, or else every not-yet-failed mode in
        ladder order. Returns (frame or None, whether the last failure
        was mode-level rather than a timeout). Appends to `attempts`."""
        if self._capture_mode is not None:
            modes = (self._capture_mode,)
        else:
            modes = tuple(m for m in self._CAPTURE_MODES if m not in self._failed_capture_modes)
        mode_failure = False
        for mode in modes:
            started = time.monotonic()
            try:
                payload = self._capture_via(mode)
            except AdbConnectionError:
                # _run already spent the reconnect window on this; the
                # phone is gone, not the transport mode -- don't burn
                # another window per mode/attempt.
                raise
            except AdbTimeoutError as exc:
                attempts.append(f"{mode}: {exc}")
                self.log(f"  screencap ({mode}) timed out after {time.monotonic() - started:.1f}s "
                         f"via {self.transport} -- retrying the same mode")
                return None, False  # transient: retry this same mode, don't walk the ladder
            except Exception as exc:  # noqa: BLE001 -- mode-level failure
                attempts.append(f"{mode}: {type(exc).__name__}: {exc}")
                mode_failure = True
                if self._capture_mode == mode:
                    self.log(f"  screencap ({mode}) failed ({type(exc).__name__}: {exc}) -- retrying")
                    return None, True
                self.log(f"  screencap mode '{mode}' failed on this device "
                         f"({type(exc).__name__}: {exc}) -- trying the next one")
                self._failed_capture_modes.add(mode)
                continue
            if self._capture_mode != mode:
                self.log(f"  screencap mode: {mode} via {self.transport}")
            self._capture_mode = mode
            return payload, False
        return None, mode_failure

    def keyguard_showing(self):
        """True/False if Android's window policy says the lock screen is
        up, or None if that can't be determined on this device.

        Asked of the OS rather than read off a screenshot because the
        lock screen is the one screen in this project that is NOT a fixed
        piece of app UI -- it's mostly wallpaper, which the user (or
        Samsung's rotating lock-screen wallpaper feature) can change at
        any time. Confirmed live: the captured screen_locked template
        scored 0.34-0.43 against the S20 FE's actual lock screen, well
        under the 0.85 threshold, so ensure_awake_and_unlocked never
        recognised it, never swiped, and just watched the phone fall
        back asleep until it timed out. mDreamingLockscreen flipped
        true -> false across exactly that swipe, so the OS knows
        precisely what template matching could only guess at."""
        try:
            out = self.shell("dumpsys window | grep -m1 mDreamingLockscreen")
        except (AdbError, subprocess.SubprocessError):
            return None
        match = re.search(r"mDreamingLockscreen=(true|false)", out)
        return match.group(1) == "true" if match else None

    def seconds_since_touch(self):
        """Seconds since the screen was last touched, or None if Android
        won't say. Counts taps/swipes injected over adb as well as real
        fingers -- see src.popup_guard, which relies on that."""
        try:
            last = self._parse_last_touch(self.shell(_LAST_TOUCH))
        except (AdbError, subprocess.SubprocessError):
            return None
        return (last[1] - last[0]) / 1000 if last else None

    @staticmethod
    def _parse_last_touch(out):
        """(time of the last touch, time now) on the phone's clock in ms,
        or None if `out` doesn't say."""
        # One line per display group; the most recent touch wins.
        times = [(int(when), int(when) + int(ago)) for when, ago in re.findall(
            r"^\s*lastUserActivityTime=(\d+) \((\d+) ms ago\)", out, re.MULTILINE)]
        return max(times) if times else None

    def watch_touches(self):
        """From now on, a touch that isn't this client's own makes the next
        input or check_untouched() raise PhoneTouchedError. Calling it
        again forgives the touches so far."""
        last = self._parse_last_touch(self.shell(_LAST_TOUCH))
        self.touch_mark = last[1] if last else None

    def check_untouched(self):
        """Raises PhoneTouchedError if somebody else touched the screen
        since watch_touches. Another tool's taps over adb count too."""
        if self.touch_mark is None:
            return
        last = self._parse_last_touch(self.shell(_LAST_TOUCH))
        if last and last[0] > self.touch_mark:
            raise PhoneTouchedError(f"somebody touched the screen {(last[1] - last[0]) / 1000:.0f}s ago")

    def focused_window(self):
        """Android's description of the focused window (contains the app's
        package name), or None if it can't be read."""
        try:
            return self.shell("dumpsys window | grep mCurrentFocus=").strip() or None
        except (AdbError, subprocess.SubprocessError):
            return None

    def check_in_front(self):
        """Raises AppNotInFrontError unless required_app has focus."""
        if not self.required_app:
            return
        for attempt in range(self.FOCUS_ATTEMPTS):
            focus = self.focused_window()
            if focus and self.required_app in focus:
                return
            if focus and "mCurrentFocus=null" not in focus:
                break
            if attempt < self.FOCUS_ATTEMPTS - 1:
                time.sleep(self.FOCUS_RETRY_S)
        raise AppNotInFrontError(f"{self.required_app} isn't in front ({focus or 'focus unknown'})")

    def _input(self, command):
        """Sends an input command. With required_app set, the phone itself
        checks the focus right before acting, so an app that opened since
        the last look (adb round-trips take a while) doesn't get the tap."""
        if self.touch_mark is None:
            self._send_input(command)
            return
        self.check_untouched()
        last = self._parse_last_touch(self._send_input(command, then=f" && {{ {_LAST_TOUCH}; }}"))
        if last:
            # The time it was read, not last[0]: Android may note our touch
            # a moment late, but always with the time it happened.
            self.touch_mark = last[1]

    def _send_input(self, command, then=""):
        if not self.required_app:
            return self.shell(f"input {command}{then}")
        guarded = (f"if dumpsys window | grep mCurrentFocus= | grep -qF {self.required_app}; "
                   f"then input {command}{then}; else echo NOT_IN_FRONT; fi")
        for _ in range(self.FOCUS_ATTEMPTS):
            out = self.shell(guarded)
            if "NOT_IN_FRONT" not in out:
                return out
            self.check_in_front()  # raises, unless it was only a passing null
        raise AppNotInFrontError(f"{self.required_app} keeps losing focus")

    def tap(self, x, y):
        x, y = self._to_physical(x, y)
        self._input(f"tap {x} {y}")

    def back(self):
        self._input("keyevent KEYCODE_BACK")

    def swipe(self, x1, y1, x2, y2, duration_ms=300):
        x1, y1, x2, y2 = self._to_physical(x1, y1, x2, y2)
        self._input(f"swipe {x1} {y1} {x2} {y2} {int(duration_ms)}")

    def sleep(self, seconds):
        time.sleep(seconds)
