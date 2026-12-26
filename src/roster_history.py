"""Persistent per-scan snapshot of every friend's list-visible state:
Lucky Friend status, online status, pending gifts in both directions,
and a relative (not absolute -- see src.roster_icons.hearts_relative_fill)
friendship-hearts fill signal. Appends one wide row per friend per scan
to a CSV under config.DATA_DIR, and mirrors the same row to the
"Friendship Logging" Sheet (see src.sheets_log) for external
time-series analysis.

The ADB serial a scan used is recorded too (as "device"), plus the
account's own OCR'd username (as "account", src.account_ocr) --
confirmed by the user: device and account aren't reliably 1:1 (they
can log different accounts into the same device), so without both,
two accounts' rosters scanned into the same file could read as one
mixed, inconsistent one.
"""

import csv
from datetime import datetime

from . import config, sheets_log

FIELDNAMES = [
    "timestamp", "friend_name", "lucky_friend", "online",
    "gift_from_them", "gift_pending_from_me", "hearts_relative_fill",
    "gift_received_time", "last_online_time", "device", "account",
]


def record_row(row, device=None, account=None, timestamp=None, path=None, log=print):
    timestamp = timestamp or datetime.now().isoformat(timespec="seconds")
    path = path or config.ROSTER_HISTORY_FILE
    is_new = not path.exists()

    record = {
        "timestamp": timestamp,
        "friend_name": row["name"],
        "lucky_friend": row["lucky_friend"],
        "online": row["online"],
        "gift_from_them": row["gift_from_them"],
        "gift_pending_from_me": row["gift_pending_from_me"],
        "hearts_relative_fill": row["hearts_relative_fill"],
        "gift_received_time": row["gift_received_time"],
        "last_online_time": row["last_online_time"],
        "device": device,
        "account": account,
    }

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(record)

    sheets_log.log_row({"friend": record["friend_name"], **{k: v for k, v in record.items() if k != "friend_name"}}, log=log)


def load_events(path=None):
    path = path or config.ROSTER_HISTORY_FILE
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
