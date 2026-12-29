"""The phones the watchdog looks after (data/devices.json):
{hardware serial: {"name": ..., "watch": bool, "sizes": ...}}. No account
here -- accounts move between phones; see src.accounts. "sizes" holds the
result of src.autocalibrate for each screen size the phone has had."""

from datetime import date

from src import config, coordinates, jsonfile
from src.adb_client import AdbError, is_network_transport
from src.app_focus import POGO_PACKAGE

DEVICES_FILE = config.DATA_DIR / "devices.json"

# Sizes everything was measured on by hand. Any other has to pass
# src.autocalibrate on the phone itself before it's used.
MEASURED_SIZES = ("1080x2340", "1080x2400")

# Heights that go with a 1080-wide screen, 16:9 to 22:9. On anything
# wider the game shrinks some buttons and not others (seen at 10:16).
HEIGHT_RANGE = (1900, 2650)


def load(path=None):
    return jsonfile.load(path or DEVICES_FILE)


def update(serial, path=None, **fields):
    jsonfile.update(path or DEVICES_FILE, lambda devices: _entry(devices, serial).update(fields))


def _entry(devices, serial):
    return devices.setdefault(serial, {"name": serial, "watch": True})


def unsupported_shape(adb):
    """Why this screen can't be used at all, or None."""
    size, (lo, hi) = adb.screen_size(), HEIGHT_RANGE
    if lo <= size.height <= hi:
        return None
    real = adb.physical_size()
    return (f"a {real.width}x{real.height} screen is too "
            f"{'wide' if size.height < lo else 'tall'} -- tablets, unfolded foldables and landscape don't work")


def calibration(serial, size, path=None):
    """{"ok", "date", "problem"} for a phone at a size, or None if never tried."""
    return load(path or DEVICES_FILE).get(serial, {}).get("sizes", {}).get(size)


def set_calibration(serial, size, problem=None, path=None):
    result = {"ok": problem is None, "date": date.today().isoformat(), "problem": problem}
    jsonfile.update(path or DEVICES_FILE,
                    lambda devices: _entry(devices, serial).setdefault("sizes", {}).update({size: result}))


def ready(serial, size, path=None):
    """Whether a phone may be tapped at this size."""
    result = calibration(serial, size, path)
    return size in MEASURED_SIZES if result is None else result["ok"]


def not_ready(adb):
    """What to tell someone starting a run on this phone, or None if it's ready."""
    size = coordinates.physical_key_for(adb)
    if ready(adb.serial, size):
        return None
    problem = (calibration(adb.serial, size) or {}).get("problem") or "it hasn't been checked yet"
    return (f"{adb.serial} can't be used at {size}: {problem}.\n"
            f"To check it: python -m tools.devices calibrate {adb.serial}")


def forget(serial, path=None):
    return jsonfile.update(path or DEVICES_FILE, lambda devices: devices.pop(serial, None) is not None)


class Enroller:
    """Adds phones plugged in over USB that aren't on the list yet, if
    they have Pokemon GO. Turning on wireless is left to the phone's own
    watchdog, which does it for any phone it finds on USB."""

    def __init__(self, adb, log, path=None):
        self.adb = adb
        self.log = log
        self.path = path
        self.noted = {}  # serial -> last thing said about it

    def _note(self, serial, what):
        if self.noted.get(serial) != what:
            self.log(f"{serial}: {what}")
        self.noted[serial] = what

    def _shell(self, serial, command):
        return self.adb._adb(["-s", serial, "shell", command], timeout=10, targeted=False).strip()

    def tick(self):
        """Returns the serials added."""
        attached = {s: st for s, st in self.adb.list_devices()
                    if not is_network_transport(s) and not s.startswith("emulator-")}
        for gone in set(self.noted) - set(attached):
            del self.noted[gone]  # say it again if it's plugged back in
        known, added = load(self.path), []
        for serial, state in attached.items():
            if serial in known:
                continue
            if state == "unauthorized":
                self._note(serial, "new phone -- unlock it and accept the 'Allow USB debugging' prompt")
                continue
            if state != "device" or self.noted.get(serial, "").startswith("no Pokemon GO"):
                continue
            try:
                if f"package:{POGO_PACKAGE}" not in self._shell(
                        serial, f"pm list packages {POGO_PACKAGE}").split():
                    self._note(serial, "no Pokemon GO on it -- leaving it alone (plug it in again once it's installed)")
                    continue
                name = self._shell(serial, "settings get global device_name")
                if name in ("", "null"):
                    name = self._shell(serial, "getprop ro.product.model") or serial
            except AdbError as e:
                self._note(serial, f"new phone, but couldn't look at it yet ({e})")
                continue
            update(serial, self.path, name=name, watch=True)
            self.log(f"{serial}: new phone '{name}' added")
            added.append(serial)
        return added
