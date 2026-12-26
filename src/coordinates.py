"""Named screen coordinates, calibrated once per device resolution via
tools/calibrate.py and auto-selected at runtime by matching the
connected device's current screen resolution (e.g. "1080x2340").

Coordinates are only meaningful for the resolution they were captured
at, so every lookup is scoped to a profile key rather than being global.
"""

import json

from . import config


def profile_key_for(adb):
    size = adb.screen_size()
    return f"{size.width}x{size.height}"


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
    if name not in points:
        raise KeyError(
            f"No calibrated point named '{name}' for profile '{profile_key}'. "
            f"Run `python -m tools.calibrate` on this device to add it."
        )
    return tuple(points[name])


def set_point(profile_key, name, x, y):
    data = _load_all()
    data.setdefault(profile_key, {})[name] = [int(x), int(y)]
    _save_all(data)
    return data[profile_key]
