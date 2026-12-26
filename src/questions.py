"""Questions a watchdog has for the user: "which account is this?".

A watchdog must never sit waiting for an answer, so it leaves the
question in data/questions/ and carries on. tools.watchdog opens
tools.confirm_account for it; the answer lands in data/accounts.json,
which the watchdog re-reads on every check. A run started by hand does
wait (ask_now): it mustn't start under a name nobody has confirmed.
"""

import subprocess
import sys

import cv2

from src import config, jsonfile

QUESTIONS_DIR = config.DATA_DIR / "questions"


def path_for(serial):
    return QUESTIONS_DIR / f"{serial.replace(':', '_')}.json"


def ask(serial, text, picture):
    path = path_for(serial)
    if jsonfile.load(path).get("text") == text:
        return  # already asked (or put off)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path.with_suffix(".png")), picture)
    jsonfile.save(path, {"serial": serial, "text": text})


def ask_now(serial, text, picture, timeout_s=900, run=subprocess.run):
    """Opens the window and waits: for runs started by hand, where someone
    is there to answer. Returns the confirmed name, or None. Kept apart
    from the watchdogs' questions so their manager doesn't open it too."""
    path = QUESTIONS_DIR / "runs" / path_for(serial).name
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path.with_suffix(".png")), picture)
    jsonfile.save(path, {"serial": serial, "text": text})
    try:
        done = run([sys.executable, "-m", "tools.confirm_account", str(path)], cwd=config.ROOT_DIR,
                   stdout=subprocess.PIPE, encoding="utf-8", timeout=timeout_s)
        return done.stdout.strip() or None if done.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return None
    finally:
        clear(path)


def put_off(path):
    """"Not now": keep it, so the watchdog doesn't ask the same again."""
    question = jsonfile.load(path)
    if question:
        jsonfile.save(path, {**question, "later": True})


def clear(path):
    path.unlink(missing_ok=True)
    path.with_suffix(".png").unlink(missing_ok=True)


def open_questions():
    if not QUESTIONS_DIR.exists():
        return []
    return [p for p in sorted(QUESTIONS_DIR.glob("*.json")) if not jsonfile.load(p).get("later")]
