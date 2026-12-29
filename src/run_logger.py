"""File+console logger for automation runs.

Console output alone scrolls away, which is a problem for an unbounded
`python run.py gifts` run left going for a while -- if it fails deep
into a friend list there's nothing left to look at afterward. This
writes every log line to both the console and a timestamped file under
config.LOG_DIR, so a run can be debugged after the fact from the log
file alone.
"""

import itertools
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


def _new_file(prefix):
    """A log file of this run's own: runs on two phones often start in the
    same second, and used to write into one file."""
    name = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"
    for n in itertools.count(1):
        path = config.LOG_DIR / (f"{name}.log" if n == 1 else f"{name}_{n}.log")
        try:
            return path, path.open("x", encoding="utf-8")
        except FileExistsError:
            pass


def make_run_logger(prefix="run"):
    path, f = _new_file(prefix)

    def log(message):
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        print(line)
        f.write(line + "\n")
        f.flush()

    log(f"Log file: {path}")
    return log
