"""The phones the watchdog looks after (data/devices.json):
{hardware serial: {"name": ..., "watch": bool}}. No account here --
accounts move between phones; see src.accounts."""

from src import config, jsonfile
from src.adb_client import AdbError, is_network_transport
from src.app_focus import POGO_PACKAGE

DEVICES_FILE = config.DATA_DIR / "devices.json"

# Screen sizes whose tap points, OCR boxes and templates have all been
# measured on a real phone. Any other size is never tapped.
SUPPORTED_PROFILES = ("1080x2340", "1080x2400")


def load(path=None):
    return jsonfile.load(path or DEVICES_FILE)


def update(serial, path=None, **fields):
    path = path or DEVICES_FILE
    devices = load(path)
    devices.setdefault(serial, {"name": serial, "watch": True}).update(fields)
    jsonfile.save(path, devices)


def forget(serial, path=None):
    path = path or DEVICES_FILE
    devices = load(path)
    found = devices.pop(serial, None) is not None
    jsonfile.save(path, devices)
    return found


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
