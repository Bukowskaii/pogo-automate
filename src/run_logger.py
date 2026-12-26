"""File+console logger for automation runs.

Console output alone scrolls away, which is a problem for an unbounded
`python run.py gifts` run left going for a while -- if it fails deep
into a friend list there's nothing left to look at afterward. This
writes every log line to both the console and a timestamped file under
config.LOG_DIR, so a run can be debugged after the fact from the log
file alone.
"""

import traceback
from contextlib import contextmanager
from datetime import datetime

from src import config


@contextmanager
def logged_failures(log):
    """Writes any exception escaping the block into the run log before
    re-raising it.

    Without this, a crash printed its traceback to stderr and nowhere
    else -- so every failed run in logs/ is a file that simply stops
    mid-transition, with no record of what was raised. Reconstructing
    the cause of the transient failures this project keeps hitting meant
    inferring them from which log line happened to be last. Whatever
    kills a run belongs in the same file as the run."""
    try:
        yield
    except KeyboardInterrupt:
        log("Interrupted by user (Ctrl-C).")
        raise
    except BaseException as exc:  # noqa: BLE001 -- logged and re-raised, not swallowed
        log(f"FAILED: {type(exc).__name__}: {exc}")
        for line in traceback.format_exc().rstrip().splitlines():
            log(f"  | {line}")
        raise


def make_run_logger(prefix="run"):
    path = config.LOG_DIR / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.log"
    f = path.open("a", encoding="utf-8")

    def log(message):
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        print(line)
        f.write(line + "\n")
        f.flush()

    log(f"Log file: {path}")
    return log
