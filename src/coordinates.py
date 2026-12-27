"""Named tap points per screen shape (e.g. "1080x2340"), in the 1080-wide
coordinates src.adb_client presents every phone in.

A point measured by hand with tools/calibrate.py wins; otherwise it's
worked out from the screen's height (see _FROM_BOTTOM).
"""

import json

from . import config


def profile_key_for(adb):
    size = adb.screen_size()
    return f"{size.width}x{size.height}"


def physical_key_for(adb):
    """The phone's real resolution, e.g. "1440x3200"."""
    size = adb.physical_size()
    return f"{size.width}x{size.height}"


# The game pins these to the top or bottom edge. The gaps held on five
# screen heights from 1920 to 2400 (two phones, plus the S20 FE set to
# other sizes with `wm size`, 2026-12-26).
_FROM_BOTTOM = {"player_profile": (123, 200), "friends_sort_button": (932, 141)}
_FROM_TOP = {"friends_tab": (539, 135), "first_friend_gift": (154, 842),
             "gift_picker_first_option": (235, 800)}


def _worked_out(profile_key, name):
    if name in _FROM_BOTTOM:
        x, gap = _FROM_BOTTOM[name]
        return x, int(profile_key.split("x")[1]) - gap
    return _FROM_TOP.get(name)


def _load_all():
    if config.CALIBRATION_FILE.exists():
        return json.loads(config.CALIBRATION_FILE.read_text())
    return {}


def _save_all(data):
    config.CALIBRATION_FILE.write_text(json.dumps(data, indent=2, sort_keys=True))


def has_profile(profile_key):
    return profile_key in _load_all()


def load(profile_key):
    """All calibrated points for a given resolution profile (possibly empty)."""
    return _load_all().get(profile_key, {})


def get(profile_key, name):
    points = load(profile_key)
    point = points.get(name) or _worked_out(profile_key, name)
    if point is None:
        raise KeyError(
            f"No calibrated point named '{name}' for profile '{profile_key}'. "
            f"Run `python -m tools.calibrate` on this device to add it."
        )
    return tuple(point)


def set_point(profile_key, name, x, y):
    data = _load_all()
    data.setdefault(profile_key, {})[name] = [int(x), int(y)]
    _save_all(data)
    return data[profile_key]
