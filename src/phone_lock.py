"""One-automation-at-a-time ownership of a phone, across processes.

Every tool that drives a phone (gift runs, friend scans, the debug and
calibration tools, and the watchdog while it is acting) holds this lock,
so the watchdog can tell "a gift run is on the gift picker" from
"something stalled on the gift picker" -- from the screen alone those
look identical.

It is an OS file lock, not a marker file: the OS drops it the moment the
holding process ends, however it ends, so a crashed run can never leave
a phone looking busy forever. The file itself stays behind and means
nothing on its own; the text in it only names the last holder, for logs.
"""

import os
import time
from contextlib import contextmanager

from src import config

try:
    import msvcrt
except ImportError:  # not Windows
    msvcrt = None
    import fcntl

LOCK_DIR = config.DATA_DIR / "locks"
# Windows byte-range locks also block READS of the locked byte, so lock
# one far past the holder text (locking beyond end-of-file is allowed).
_LOCK_OFFSET = 1 << 20


class PhoneBusyError(RuntimeError):
    """Another process is driving this phone."""


def _try_lock(f):
    try:
        if msvcrt:
            f.seek(_LOCK_OFFSET)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


@contextmanager
def phone_lock(serial, owner, wait_s=120, log=print):
    """Holds the phone with hardware serial `serial` for the block.

    Waits up to wait_s for another holder to finish (the watchdog holds
    it for a few seconds per check, so a run started by hand shouldn't
    fail on that), then raises PhoneBusyError naming the holder."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    path = LOCK_DIR / f"{serial.replace(':', '_')}.lock"
    path.touch()
    with path.open("r+b", buffering=0) as f:
        deadline = time.monotonic() + wait_s
        announced = False
        while not _try_lock(f):
            f.seek(0)
            holder = f.read(200).decode(errors="replace").strip() or "another process"
            if time.monotonic() >= deadline:
                raise PhoneBusyError(f"{serial} is in use by {holder}")
            if not announced:
                log(f"{serial} is in use by {holder} -- waiting up to {wait_s}s")
                announced = True
            time.sleep(0.5)
        try:
            f.seek(0)
            f.truncate()
            f.write(f"{owner} (pid {os.getpid()})".encode())
            yield
        finally:
            if msvcrt:
                f.seek(_LOCK_OFFSET)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
