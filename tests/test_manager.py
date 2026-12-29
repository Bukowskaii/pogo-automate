import contextlib
import io
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np

import run
from src import accounts, config, devices, gift_history, jsonfile, questions, run_logger, sheets_log
from src.adb_client import AdbError
from tools import confirm_account, watchdog
from tools.goplus_watchdog import GiftRunner


class FakeAdb:
    def __init__(self, attached, pogo=True, name="Pixel 9"):
        self.attached, self.pogo, self.name = attached, pogo, name
        self.calls = []

    def list_devices(self):
        return list(self.attached.items())

    def _adb(self, args, timeout=None, targeted=True):
        self.calls.append(args)
        if "pm list" in args[-1]:
            return "package:com.nianticlabs.pokemongo\n" if self.pogo else ""
        return self.name + "\n"


class TempFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for target, attr, name in ((devices, "DEVICES_FILE", "devices.json"), (accounts, "ACCOUNTS_FILE", "a.json"),
                                   (questions, "QUESTIONS_DIR", "questions")):
            p = mock.patch.object(target, attr, self.dir / name)
            p.start()
            self.addCleanup(p.stop)
        self.lines = []


class Enrolling(TempFiles):
    def enroller(self, adb):
        return devices.Enroller(adb, self.lines.append)

    def test_new_phone_added_once(self):
        e = self.enroller(FakeAdb({"NEW1": "device"}))
        self.assertEqual(e.tick(), ["NEW1"])
        self.assertEqual(e.tick(), [])
        self.assertEqual(devices.load(), {"NEW1": {"name": "Pixel 9", "watch": True}})

    def test_waits_for_usb_prompt(self):
        adb = FakeAdb({"NEW1": "unauthorized"})
        e = self.enroller(adb)
        e.tick(), e.tick()
        self.assertEqual(len(self.lines), 1)
        self.assertEqual((adb.calls, devices.load()), ([], {}))
        adb.attached["NEW1"] = "device"
        self.assertEqual(e.tick(), ["NEW1"])

    def test_left_alone(self):
        for adb in (FakeAdb({"P": "device"}, pogo=False),
                    FakeAdb({"10.0.0.5:5555": "device", "adb-X-1._adb-tls-connect._tcp": "device",
                             "emulator-5554": "device"})):
            e = self.enroller(adb)
            e.tick(), e.tick()
            self.assertEqual(devices.load(), {})
            self.assertLessEqual(len(adb.calls), 1)

    def test_ignored_phone_stays_ignored(self):
        devices.update("P", name="Spare", watch=False)
        self.enroller(FakeAdb({"P": "device"})).tick()
        self.assertFalse(devices.load()["P"]["watch"])


class FakeProc:
    def __init__(self):
        self.returncode, self.terminated = None, False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True


class Managing(unittest.TestCase):
    def setUp(self):
        self.now, self.list, self.started = 0.0, {"A": {"name": "a"}, "B": {"name": "b"}}, []
        self.m = watchdog.Manager(lambda m: None, self.start, stop=FakeProc.terminate, load=lambda: self.list, clock=lambda: self.now)

    def start(self, serial, name):
        self.started.append((serial, FakeProc()))
        return self.started[-1][1]

    def serials(self):
        return [s for s, _ in self.started]

    def test_one_each_and_additions(self):
        self.m.tick(), self.m.tick()
        self.assertEqual(self.serials(), ["A", "B"])
        self.list["C"] = {"name": "c"}
        self.m.tick()
        self.assertEqual(self.serials(), ["A", "B", "C"])

    def test_restarts_only_the_dead_one_backing_off(self):
        self.m.tick()
        self.started[0][1].returncode = 1
        self.m.tick()
        self.assertEqual(self.serials(), ["A", "B"])
        self.now = 30
        self.m.tick()
        self.assertEqual(self.serials(), ["A", "B", "A"])
        self.started[2][1].returncode = 1
        self.m.tick()
        self.now = 89
        self.m.tick()
        self.assertEqual(len(self.started), 3)
        self.now = 90
        self.m.tick()
        self.assertEqual(len(self.started), 4)

    def test_stops_when_unwatched(self):
        self.m.tick()
        self.list["A"] = {"name": "a", "watch": False}
        self.m.tick()
        self.assertEqual([p.terminated for _, p in self.started], [True, False])


class Stopping(unittest.TestCase):
    def test_the_gift_run_stops_with_its_watchdog(self):
        """child -> grandchild, like watchdog -> gift run."""
        child = ("import subprocess, sys; subprocess.run([sys.executable, '-c', "
                 "'import os, time; print(os.getpid(), flush=True); time.sleep(60)'])")
        proc = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True)
        self.addCleanup(proc.stdout.close)
        grandchild = proc.stdout.readline().strip()
        self.assertTrue(grandchild.isdigit())
        watchdog.stop_child(proc)
        # The pipe only ends once every process holding it is gone.
        ended = threading.Thread(target=proc.stdout.read, daemon=True)
        ended.start()
        ended.join(10)
        self.assertFalse(ended.is_alive(), "the grandchild is still running")


class SharedFiles(TempFiles):
    def test_two_programs_changing_one_file_lose_nothing(self):
        path = self.dir / "shared.json"
        code = ("import sys; from pathlib import Path; from src import jsonfile\n"
                "for i in range(25): jsonfile.update(Path(sys.argv[1]), lambda d: d.update({sys.argv[2] + str(i): i}))")
        procs = [subprocess.Popen([sys.executable, "-c", code, str(path), who], cwd=config.ROOT_DIR) for who in "abc"]
        self.assertEqual([p.wait() for p in procs], [0, 0, 0])
        self.assertEqual(len(jsonfile.load(path)), 75)

    def test_calibrating_a_second_size_keeps_the_first(self):
        path = self.dir / "devices.json"
        devices.set_calibration("A", "1080x2000", path=path)
        devices.set_calibration("A", "1440x3200", problem="too odd", path=path)
        self.assertEqual({s: r["ok"] for s, r in devices.load(path)["A"]["sizes"].items()},
                         {"1080x2000": True, "1440x3200": False})


class RunLogs(TempFiles):
    def test_runs_starting_together_get_a_file_each(self):
        with mock.patch.object(config, "LOG_DIR", self.dir), \
                mock.patch.object(run_logger, "datetime", mock.Mock(now=lambda: datetime(2026, 1, 2, 3, 4, 5))), \
                contextlib.redirect_stdout(io.StringIO()):
            for text in ("one", "two"):
                run_logger.make_run_logger(prefix="gifts")(text)
        logs = {p.name: p.read_text(encoding="utf-8") for p in self.dir.glob("*.log")}
        self.assertEqual(sorted(logs), ["gifts_20260102_030405.log", "gifts_20260102_030405_2.log"])
        self.assertNotIn("two", logs["gifts_20260102_030405.log"])


class GiftReport(TempFiles):
    def test_most_skipped_first_and_accounts_apart(self):
        path = self.dir / "gifts.csv"
        for account, friend, sent in [("A", "Ann", True), ("A", "Ann", False), ("B", "Ann", True),
                                      ("B", "Bob", False), ("B", "Bob", False), (None, "Old", True)]:
            with mock.patch.object(sheets_log, "log_row"):  # never the real Sheet
                gift_history.record_event(friend, sent, account=account, path=path)
        out = io.StringIO()
        with mock.patch.object(config, "GIFT_HISTORY_FILE", path), contextlib.redirect_stdout(out):
            run.cmd_gift_report(mock.Mock(sort="skipped"), None)
        rows = [line.split()[:4] for line in out.getvalue().splitlines()[1:]]
        self.assertEqual(rows, [["B", "Bob", "0", "2"], ["A", "Ann", "1", "1"],
                                ["(unknown)", "Old", "1", "0"], ["B", "Ann", "1", "0"]])


class Asking(TempFiles):
    def test_window_opened_once_then_answered(self):
        questions.ask("P", "NewAcc0unt", np.zeros((30, 30, 3), np.uint8))
        opened = []
        asker = watchdog.Asker(self.lines.append, popen=lambda *a, **k: opened.append(FakeProc()) or opened[-1])
        asker.tick(), asker.tick()
        self.assertEqual(len(opened), 1)
        path = questions.path_for("P")
        self.assertFalse(confirm_account.answer(path, jsonfile.load(path), "  ", True))
        self.assertTrue(confirm_account.answer(path, jsonfile.load(path), "NewAccount", False))
        opened[0].returncode = 0
        asker.tick()
        self.assertEqual(len(opened), 1)
        self.assertEqual(accounts.load(), {"NewAccount": {"gifts": False, "aliases": ["NewAcc0unt"]}})
        self.assertEqual(list(questions.QUESTIONS_DIR.iterdir()), [])

    def test_not_now_until_restart(self):
        picture = np.zeros((30, 30, 3), np.uint8)
        questions.ask("P", "X123", picture)
        questions.put_off(questions.path_for("P"))
        questions.ask("P", "X123", picture)
        self.assertEqual(questions.open_questions(), [])
        watchdog.Asker(self.lines.append)
        self.assertEqual(len(questions.open_questions()), 1)

    def test_failed_window_isnt_reopened_forever(self):
        questions.ask("P", "X123", np.zeros((30, 30, 3), np.uint8))
        opened = []
        asker = watchdog.Asker(self.lines.append, popen=lambda *a, **k: opened.append(FakeProc()) or opened[-1])
        asker.tick()
        opened[0].returncode = 1
        asker.tick(), asker.tick()
        self.assertEqual(len(opened), 1)


class AskingARun(TempFiles):
    def ask(self, **result):
        picture = np.zeros((30, 30, 3), np.uint8)
        name = questions.ask_now("P", "X123", picture, run=lambda *a, **k: mock.Mock(**result))
        self.assertEqual(questions.open_questions(), [])
        self.assertEqual([p for p in questions.QUESTIONS_DIR.rglob("*") if p.is_file()], [])
        return name

    def test_answers(self):
        self.assertEqual(self.ask(returncode=0, stdout="NewAccount\n"), "NewAccount")
        self.assertIsNone(self.ask(returncode=0, stdout=""))
        self.assertIsNone(self.ask(returncode=1, stdout="junk"))


class HeldGiftRun(unittest.TestCase):
    def test_stays_due_and_says_why_once(self):
        now, lines = [0.0], []
        adb = mock.Mock(serial="P", adb_path="adb")
        adb.seconds_since_touch.side_effect = lambda: now[0]
        run = mock.Mock(return_value=mock.Mock(returncode=0))
        g = GiftRunner(adb, None, lines.append, clock=lambda: now[0], run=run)
        g.due("tapped")
        for t in (60, 120):
            now[0] = t
            self.assertTrue(g.due("connected"))
            g.hold("account not confirmed")
        self.assertEqual(len(lines), 1)
        now[0] = 180
        self.assertTrue(g.due("connected"))
        g.account = "Acc"
        self.assertTrue(g.start())
        self.assertEqual(run.call_args[0][0][-1], "Acc")


if __name__ == "__main__":
    unittest.main()
