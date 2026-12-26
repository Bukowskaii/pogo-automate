"""Saves what the phone was showing, and what the game was doing, when
something goes wrong with nobody watching. Files go to screenshots/
(gitignored)."""

import subprocess
from datetime import datetime

import cv2

from src import config
from src.adb_client import AdbError
from src.app_focus import POGO_PACKAGE

# The game logs the phone's exact position every few seconds; those lines
# are dropped on the phone, before anything is saved.
GAME_STATE = (
    "date; dumpsys window | grep mCurrentFocus=; "
    "dumpsys power | grep lastUserActivityTime=; "
    f"p=$(pidof {POGO_PACKAGE}); echo \"pid: $p\"; "
    "if [ -n \"$p\" ]; then top -b -n 1 -p $p | tail -n 2; "
    "logcat -d -v time -t 2000 --pid=$p | grep -viE 'latitude|longitude|location'; fi; true"
)


def save_shot(adb, img, kind="popup"):
    path = config.SCREENSHOTS_DIR / f"{kind}_{adb.serial}_{datetime.now():%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(path), img)
    return path


def save_shot_and_state(adb, img, kind="popup"):
    """The screenshot, plus a .txt of the same name with the game's CPU use
    and recent log. The .txt is best effort."""
    path = save_shot(adb, img, kind)
    try:
        path.with_suffix(".txt").write_text(adb.shell(GAME_STATE, timeout=30), encoding="utf-8")
    except (AdbError, subprocess.SubprocessError, OSError):
        pass
    return path
