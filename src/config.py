"""Shared paths and tuning constants."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = ROOT_DIR / "templates"
SCREENSHOTS_DIR = ROOT_DIR / "screenshots"
LOG_DIR = ROOT_DIR / "logs"
DATA_DIR = ROOT_DIR / "data"
CALIBRATION_FILE = ROOT_DIR / "calibration.json"
GIFT_HISTORY_FILE = DATA_DIR / "gift_history.csv"
ROSTER_HISTORY_FILE = DATA_DIR / "roster_history.csv"

for d in (TEMPLATES_DIR, SCREENSHOTS_DIR, LOG_DIR, DATA_DIR):
    d.mkdir(exist_ok=True)


def _load_dotenv(path=ROOT_DIR / ".env"):
    """Minimal KEY=VALUE reader for the git-ignored .env file (see
    .env.example). Real environment variables win over .env entries."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# cv2.matchTemplate score (TM_CCOEFF_NORMED) required to count as a match.
DEFAULT_MATCH_THRESHOLD = 0.85

# Randomized delay range (seconds) inserted between actions to avoid
# perfectly uniform, obviously-scripted timing. Deliberately NOT tuned
# down alongside the capture/matching speedups: this is the one part of
# a run's cost that exists on purpose, and how much of it to keep is an
# account-risk call, not a performance one.
ACTION_DELAY_RANGE = (0.6, 1.6)

# How many times a send-gift run will absorb a transient mid-send failure
# (back out to friend_detail, retry that one friend) before treating the
# next one as a real breakage and stopping. Bounded per RUN rather than
# per friend so a genuine fault -- a changed layout, a mis-calibrated
# device -- still surfaces quickly instead of being retried down the
# whole friends list. See flows.gifts.process_current_friend_with_retry.
MAX_TRANSIENT_RECOVERIES_PER_RUN = 5

# Hard ceiling on actions per run, independent of any flow-specific limit.
# A crude safety net against a stuck loop hammering the device/account --
# NOT meant to double as the "ran out of gifts" signal, that's
# CONSECUTIVE_SKIP_STOP_THRESHOLD below.
#
# The ceiling is a budget that grows with run time rather than a flat
# number, because how many sends a run legitimately does tracks how long
# it has been going (gifts keep arriving, and a run can walk past a full
# 60-gift inventory). The budget, in sends, is:
#     (CAP_BASE_SENDS + CAP_SENDS_PER_5_MIN per 5 minutes elapsed) x CAP_HEADROOM
# converted to actions at CAP_ACTIONS_PER_SEND. 6 rather than the nominal
# 5 (skip_preview, send_gift, pick_first_gift, confirm_send, next_friend)
# because skipped friends, retries and initial navigation all spend actions
# without sending anything: real logs run 5.3-5.6 actions per send. A flat
# 400 cut off clean runs (75 sends / 396 actions in ~28 min), 200 before it
# did the same. Zero minutes in this is 396 actions, ~470 at 28 min.
CAP_BASE_SENDS = 60
CAP_SENDS_PER_5_MIN = 2
CAP_HEADROOM = 1.10
CAP_ACTIONS_PER_SEND = 6


def max_actions_for_elapsed(elapsed_seconds):
    """Action cap for a run that has been going elapsed_seconds."""
    sends = CAP_BASE_SENDS + CAP_SENDS_PER_5_MIN * (max(elapsed_seconds, 0) / 300)
    return round(sends * CAP_HEADROOM * CAP_ACTIONS_PER_SEND)

# Consecutive skipped friends (SEND GIFT disabled) before the send-gift
# flow gives up and stops, on the assumption we've run out of gifts.
# A backup: the friends list itself normally says when to stop
# (GiftStateMachine.everyone_has_a_gift).
CONSECUTIVE_SKIP_STOP_THRESHOLD = 5

# How many times a run may go back to the friends list after a skip to see
# whether anyone is left. One is the usual number; one-off skips use more.
MAX_LIST_CHECKS_PER_RUN = 5

# Google Apps Script Web App URL (read from .env / the environment -- it
# works like a password, so it's kept out of git) that mirrors (timestamp, friend, state)
# events to the "Friendship Logging" sheet tab -- see tools/sheets_webhook.gs
# for the script to deploy and where this URL comes from. None disables
# Sheets logging entirely; local logs (data/*.csv) are unaffected either way.
SHEETS_WEBHOOK_URL = os.environ.get("SHEETS_WEBHOOK_URL") or None
