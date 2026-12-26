"""Small JSON files shared between processes (the watchdogs, their
manager and the confirmation window). Written whole and swapped in, so a
reader never sees half a file."""

import json
import os
import time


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
