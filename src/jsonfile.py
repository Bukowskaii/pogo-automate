"""Small JSON files shared between processes (the watchdogs, their
manager and the confirmation window). Written whole and swapped in, so a
reader never sees half a file. To change one, use update(): two programs
that each load, change and save would undo each other's changes."""

import json
import os
import time

from src.filelock import try_lock, unlock

UPDATE_WAIT_S = 10


def load(path):
    for _ in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except PermissionError:  # Windows: being swapped right now
            time.sleep(0.05)
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader has it open
            if attempt == 19:
                raise
            time.sleep(0.05)


def update(path, change):
    """Loads the file, lets change(data) alter it, and saves it, with
    every other update() of the same file waiting. Returns what change
    returned."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f"{path.name}.lock")
    lock.touch()
    with lock.open("r+b", buffering=0) as f:
        deadline = time.monotonic() + UPDATE_WAIT_S
        while not try_lock(f):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{path} is being changed by another program")
            time.sleep(0.02)
        try:
            data = load(path)
            result = change(data)
            save(path, data)
            return result
        finally:
            unlock(f)
