"""One watchdog for every phone.

Runs tools.goplus_watchdog for each phone in data/devices.json, each in
its own process so trouble with one can't stop the others, and restarts
any that die. Their output is shown here with the phone's name in front;
each also has its own log in logs/.

Plug a new phone in over USB and it's picked up by itself: accept the
'Allow USB debugging' prompt on it, and if it has Pokemon GO it's added
to the list, put on wireless ADB and watched. One with a new screen size
first gets checked by itself (src.autocalibrate) once Pokemon GO is on
the map and nobody is using it; until that passes, it isn't used.

Accounts are read off the screen, so they can move between phones. One
that hasn't been seen before opens a window here asking for its name;
gift runs on that phone wait for the answer.

Usage:
    python -m tools.watchdog

Ctrl+C to stop. To rename, ignore or forget a phone, or turn an
account's gift runs on or off: python -m tools.devices --help
"""

import argparse
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, ".")
from src import config, devices, jsonfile, questions
from src.adb_client import AdbClient, AdbError
from src.phone_lock import PhoneBusyError, phone_lock
from src.run_logger import make_run_logger

POLL_S = 5
RESTART_S = 30          # wait before restarting a watchdog that died...
RESTART_MAX_S = 600     # ...doubling up to this while it keeps dying
STEADY_S = 600          # up this long means it's healthy again


def start_child(serial, name, adb_path):
    """Starts one phone's watchdog, copying its output to this console."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "tools.goplus_watchdog", "--serial", serial, "--adb-path", adb_path, "--auto-account"],
        cwd=config.ROOT_DIR, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace")

    def copy():
        for line in proc.stdout:
            print(f"{name:>10.10} {line}", end="", flush=True)
    threading.Thread(target=copy, daemon=True).start()
    return proc


def stop_child(proc):
    """Stops a phone's watchdog and the gift run it may have started,
    which would otherwise carry on without it."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


class Phone:
    """One phone's watchdog process, and when it may next be started."""

    def __init__(self):
        self.proc = None
        self.started = 0.0
        self.next_start = 0.0
        self.wait = RESTART_S


class Manager:
    def __init__(self, log, start, stop=stop_child, load=devices.load, clock=time.monotonic):
        self.log = log
        self.start = start  # start(serial, name) -> process
        self.stop_child = stop
        self.load = load
        self.clock = clock
        self.phones = {}

    def tick(self):
        wanted = {s: d.get("name") or s for s, d in self.load().items() if d.get("watch", True)}
        for serial in [s for s in self.phones if s not in wanted]:
            self.log(f"{serial}: no longer on the list -- stopping its watchdog")
            self._stop(self.phones.pop(serial))
        for serial, name in wanted.items():
            phone = self.phones.setdefault(serial, Phone())
            now = self.clock()
            if phone.proc is not None and phone.proc.poll() is not None:
                if now - phone.started >= STEADY_S:
                    phone.wait = RESTART_S
                self.log(f"{name}: its watchdog stopped (exit code {phone.proc.returncode}) "
                         f"-- starting it again in {phone.wait}s")
                phone.proc = None
                phone.next_start = now + phone.wait
                phone.wait = min(phone.wait * 2, RESTART_MAX_S)
            if phone.proc is None and now >= phone.next_start:
                self.log(f"{name}: starting its watchdog ({serial})")
                phone.proc = self.start(serial, name)
                phone.started = now

    def _stop(self, phone):
        if phone.proc is not None and phone.proc.poll() is None:
            self.stop_child(phone.proc)

    def stop(self):
        for phone in self.phones.values():
            self._stop(phone)


class Asker:
    """Opens the confirmation window for each open question, once."""

    def __init__(self, log, popen=subprocess.Popen):
        self.log = log
        self.popen = popen
        self.windows = {}  # question path -> process
        for path in questions.QUESTIONS_DIR.glob("*.json"):  # "not now" lasts until a restart
            question = jsonfile.load(path)
            if question.pop("later", None):
                jsonfile.save(path, question)

    def tick(self):
        for path in [p for p, w in self.windows.items() if w.poll() is not None]:
            code = self.windows.pop(path).returncode
            if code:
                self.log(f"the account window failed (exit code {code}) -- confirm it by hand: "
                         "python -m tools.devices account NAME --gifts on")
                questions.put_off(path)
        for path in questions.open_questions():
            if path not in self.windows:
                self.log(f"new account on {jsonfile.load(path).get('serial')} -- see the window that just opened")
                self.windows[path] = self.popen(
                    [sys.executable, "-m", "tools.confirm_account", str(path)], cwd=config.ROOT_DIR)

    def stop(self):
        for window in self.windows.values():
            if window.poll() is None:
                window.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adb-path", default="adb")
    args = parser.parse_args()

    try:
        with phone_lock("watchdog_manager", "another watchdog", wait_s=0):
            run(args)
    except PhoneBusyError:
        sys.exit("The watchdog is already running.")


def run(args):
    log = make_run_logger(prefix="watchdog")
    enroller = devices.Enroller(AdbClient(adb_path=args.adb_path), log)
    manager = Manager(log, lambda serial, name: start_child(serial, name, args.adb_path))
    asker = Asker(log)
    log(f"Watching {len(devices.load())} phone(s); plug in a new one over USB to add it. Ctrl+C to stop.")
    adb_down = False
    try:
        while True:
            try:
                enroller.tick()
                adb_down = False
            except AdbError as e:
                if not adb_down:
                    log(f"couldn't look for new phones ({e}) -- still trying")
                adb_down = True
            manager.tick()
            asker.tick()
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        log("Stopped.")
    finally:
        manager.stop()
        asker.stop()


if __name__ == "__main__":
    main()
