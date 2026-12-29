"""Persistent record of gift-send outcomes per friend, across runs.

Appends one row per friend processed (sent or skipped) to a CSV under
config.DATA_DIR. Built to answer: which friends are actually receiving
gifts over time, and which are consistently skipped -- a candidate
signal for friends who never open/return gifts and might be worth
removing.

Also records the same per-friend status signals src.roster_history
captures during a friends-list scan -- Lucky Friend status, friendship
tier, and whether a gift was pending FROM them -- read live off the
friend_detail screen (src.friend_detail_icons) each friend is already
being visited for during a send-gift run, rather than only ever
learning them from a separate roster scan.

The ADB serial a run used is recorded too (as "device"), plus the
account's own OCR'd username (as "account", src.account_ocr) --
confirmed by the user: device and account aren't reliably 1:1 (they
can log different accounts into the same device), so "device" alone
can't be trusted to tell two accounts' runs apart. Without either,
"skipped 5x in a row" from one account's run and another's could mix
into what looks like one continuous streak.

Friend identity is the OCR'd on-screen username (src.name_ocr) --
there's no stable friend ID visible in the UI to key on instead, so
this is the best available proxy. OCR isn't perfect (decorative
unicode characters in some names, occasional misreads), so treat any
single row as noisy; the signal is in the aggregate pattern across
many runs, not any one row.
"""

import csv
from datetime import datetime

from . import config, sheets_log

FIELDNAMES = [
    "timestamp", "friend_name", "sent",
    "lucky_friend", "gift_from_them", "hearts_relative_fill", "device", "account",
]


def record_event(
    friend_name, sent, lucky_friend=None, gift_from_them=None, hearts_relative_fill=None,
    device=None, account=None, timestamp=None, path=None, log=print,
):
    timestamp = timestamp or datetime.now().isoformat(timespec="seconds")
    path = path or config.GIFT_HISTORY_FILE
    is_new = not path.exists()
    record = {
        "timestamp": timestamp,
        "friend_name": friend_name,
        "sent": sent,
        "lucky_friend": lucky_friend,
        "gift_from_them": gift_from_them,
        "hearts_relative_fill": hearts_relative_fill,
        "device": device,
        "account": account,
    }
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(record)
    sheets_log.log_row({"timestamp": timestamp, "friend": friend_name, "gift_sent": sent, **{
        k: v for k, v in record.items() if k not in ("timestamp", "friend_name", "sent") and v is not None
    }}, log=log)


def load_events(path=None):
    path = path or config.GIFT_HISTORY_FILE
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(path=None):
    """Returns {(account, friend_name): {"sent": n, "skipped": n,
    "last_seen": iso_str}}. The account is "" on rows from before it was
    recorded."""
    stats = {}
    for row in load_events(path):
        key = (row.get("account") or "", row["friend_name"])
        entry = stats.setdefault(key, {"sent": 0, "skipped": 0, "last_seen": row["timestamp"]})
        if row["sent"] == "True":
            entry["sent"] += 1
        else:
            entry["skipped"] += 1
        entry["last_seen"] = max(entry["last_seen"], row["timestamp"])
    return stats
