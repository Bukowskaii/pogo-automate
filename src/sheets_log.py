"""Best-effort mirror of gift/roster events to a Google Sheet, via the
Apps Script Web App endpoint in tools/sheets_webhook.gs. POSTs an
arbitrary dict of named fields as JSON; the Apps Script maps whichever
keys are present onto a fixed wide-row column layout (see FIELDS
there), leaving the rest blank -- one row per event, not one row per
observed dimension.

Local logging (data/gift_history.csv, data/roster_history.csv) is
always the source of truth -- this is a convenience mirror for
external analysis, so a network/Sheets failure here is logged and
swallowed, never allowed to interrupt the automation run that
triggered it.

Posting happens on background threads. The endpoint is an Apps Script
Web App, measured at 0.6-1.3s per round trip, and log_row was being
called once per friend from directly inside the scan/send loops -- so a
595-friend roster scan spent something like nine minutes doing nothing
but waiting on this "convenience mirror", with the phone sitting idle.
Handing the POST to a worker takes it off the critical path entirely:
the run continues at device speed and the queue drains alongside it.

The same "never interrupt the run" rule still applies, and now covers
the queue itself -- a full queue drops the row (loudly) rather than
applying backpressure to the automation. Rows can reach the Sheet
slightly out of order, which is why every record carries its own
timestamp field rather than relying on row order.
"""

import atexit
import json
import queue
import threading
import urllib.error
import urllib.request

from . import config

# Enough workers to outpace the loops that feed this (a scan records a
# friend roughly every half second at device speed, a POST takes about a
# second) without hammering a single Apps Script deployment hard enough
# to start contending with itself.
_WORKERS = 3
# Generous next to any real roster (~600 rows) -- this is a runaway
# guard, not a tuning knob.
_MAX_QUEUE = 5000

_queue = None
_lock = threading.Lock()


def _worker():
    while True:
        item = _queue.get()
        try:
            if item is None:  # shutdown sentinel
                return
            payload, log = item
            req = urllib.request.Request(
                config.SHEETS_WEBHOOK_URL, data=payload, headers={"Content-Type": "application/json"}
            )
            try:
                urllib.request.urlopen(req, timeout=10)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                log(f"  sheets log failed (non-fatal): {e}")
        finally:
            _queue.task_done()


def _ensure_started():
    global _queue
    with _lock:
        if _queue is None:
            _queue = queue.Queue(maxsize=_MAX_QUEUE)
            for i in range(_WORKERS):
                threading.Thread(target=_worker, name=f"sheets-log-{i}", daemon=True).start()
            atexit.register(flush)
    return _queue


def log_row(fields, log=print):
    """Queues one row for the Sheet and returns immediately."""
    if not config.SHEETS_WEBHOOK_URL:
        return
    q = _ensure_started()
    try:
        q.put_nowait((json.dumps(fields).encode("utf-8"), log))
    except queue.Full:
        log("  sheets log skipped (non-fatal): backlog full, row is still in the local CSV")


def pending():
    """How many rows are still waiting to reach the Sheet."""
    return 0 if _queue is None else _queue.unfinished_tasks


def flush(timeout=120, log=None):
    """Waits for queued rows to finish posting.

    Registered via atexit so rows aren't lost when a run ends, and
    callable explicitly by a flow that wants the wait to show up in its
    own log. Bounded: an unreachable endpoint must not wedge a finished
    run, and anything still queued is already safe in the local CSV.
    """
    if _queue is None:
        return True
    deadline = threading.Event()
    waiter = threading.Thread(target=lambda: (_queue.join(), deadline.set()), daemon=True)
    waiter.start()
    remaining = pending()
    if remaining and log:
        log(f"Waiting for {remaining} queued Sheets row(s) to finish posting...")
    if deadline.wait(timeout):
        return True
    if log:
        log(f"Gave up waiting on {pending()} queued Sheets row(s) after {timeout}s "
            "-- they're still recorded in the local CSV.")
    return False
