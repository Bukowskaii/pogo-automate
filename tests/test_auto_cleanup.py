"""When the watchdog cleans out an item bag by itself, and when it must not."""

import argparse
import contextlib
import io
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import run
from src import accounts, cleanup_schedule
from src.adb_client import AdbConnectionError, AdbError, PhoneTouchedError
from src.gift_state_machine import TransitionError
from src.phone_lock import PhoneBusyError
from tools import goplus_watchdog as watchdog
from tools import items as tool

NOW = datetime(2026, 1, 10, 12)


class TempSchedule(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.patch(cleanup_schedule, "SCHEDULE_FILE", Path(folder.name) / "item_cleanups.json")

    def patch(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()


class ScheduleTests(TempSchedule):
    def due(self, days_later=0.0, account="A"):
        return cleanup_schedule.due(account, NOW + timedelta(days=days_later))

    def test_off_until_switched_on_for_that_account(self):
        self.assertFalse(self.due())
        cleanup_schedule.switch("A", 3)
        self.assertTrue(self.due())
        self.assertFalse(self.due(account="B"))
        cleanup_schedule.switch("A", None)
        self.assertFalse(self.due())

    def test_waits_out_the_days_after_any_cleanup(self):
        cleanup_schedule.finished("A", NOW)  # by hand, before it was switched on
        cleanup_schedule.switch("A", 3)
        self.assertFalse(self.due(2.99))
        self.assertTrue(self.due(3))

    def test_a_failure_stops_it_until_somebody_looked(self):
        cleanup_schedule.switch("A", 1)
        cleanup_schedule.stop("A", "why")
        self.assertFalse(self.due(100))
        cleanup_schedule.switch("A", 1)
        self.assertTrue(self.due())
        cleanup_schedule.stop("A", "why")
        cleanup_schedule.finished("A", NOW)
        self.assertFalse(self.due())
        self.assertTrue(self.due(1))


class CommandTests(TempSchedule):
    def setUp(self):
        super().setUp()
        self.patch(accounts, "load", return_value={"A": {}, "B": {}})

    def run_tool(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            tool.main(list(args))
        return out.getvalue()

    def test_on_off_and_what_it_shows(self):
        self.assertIn("no account", self.run_tool())
        self.assertIn("A  every 3 days, not done yet", self.run_tool("auto", "3", "--account", "A"))
        cleanup_schedule.stop("A", "the reason")
        self.assertIn("the reason", self.run_tool())
        self.assertIn("no account", self.run_tool("auto", "off", "--account", "A"))

    def test_refused(self):
        for args in (["auto", "3"], ["auto", "0", "--account", "A"], ["auto", "x", "--account", "A"],
                     ["auto", "1000000000", "--account", "A"],
                     ["auto", "3", "--account", "C"]):
            with self.assertRaises(SystemExit, msg=args):
                self.run_tool(*args)
        self.assertEqual(cleanup_schedule.load(), {})


class RunnerTests(TempSchedule):
    def setUp(self):
        super().setUp()
        cleanup_schedule.switch("A", 3)
        self.now, self.idle, self.result, self.commands, self.logs = 0, 60, 0, [], []
        phone = SimpleNamespace(serial="FAKE", adb_path="adb", seconds_since_touch=lambda: self.idle)

        def start(cmd, **kwargs):
            self.commands.append(cmd)
            if isinstance(self.result, BaseException):
                raise self.result
            return SimpleNamespace(returncode=self.result)
        self.runner = watchdog.CleanupRunner(phone, self.logs.append, clock=lambda: self.now, run=start)

    def test_only_after_a_gift_run_that_worked(self):
        self.assertFalse(self.runner.due("overworld", "A"))
        self.runner.gifts_done()
        self.assertTrue(self.runner.due("overworld", "A"))
        self.now = watchdog.CLEANUP_WINDOW_S + 1
        self.assertFalse(self.runner.due("overworld", "A"))
        self.now = 0
        self.assertFalse(self.runner.due("overworld", "A"))

    def test_not_while_anything_is_unsure(self):
        self.runner.gifts_done()
        for screen, account, idle in ((None, "A", 60), ("ambiguous", "A", 60), ("overworld", None, 60),
                                      ("overworld", "B", 60), ("overworld", "A", 5), ("overworld", "A", None)):
            self.idle = idle
            self.assertFalse(self.runner.due(screen, account), (screen, account, idle))
        self.idle = 60
        self.assertTrue(self.runner.due("overworld", "A"))

    def test_the_command_it_runs(self):
        self.runner.gifts_done()
        self.assertTrue(self.runner.start("A"))
        args = run.build_parser().parse_args(self.commands[0][2:])
        self.assertEqual((args.serial, args.command, args.throw_away, args.only, args.account, args.unattended),
                         ("FAKE", "items", True, None, "A", True))
        self.assertFalse(self.runner.due("overworld", "A"))  # once per gift run

    def test_an_interruption_is_tried_again_after_the_next_gift_run(self):
        for self.result in (watchdog.INTERRUPTED, OSError("no")):
            cleanup_schedule.switch("A", 3)
            self.assertTrue(self.runner.start("A"))
            self.runner.gifts_done()
            self.assertTrue(self.runner.due("overworld", "A"))

    def test_a_failure_is_not_tried_again(self):
        for self.result in (1, subprocess.TimeoutExpired("run.py", 1)):
            cleanup_schedule.switch("A", 3)
            self.assertFalse(self.runner.start("A"))
            self.runner.gifts_done()
            self.assertFalse(self.runner.due("overworld", "A"))
            self.assertIn("FAILED", self.logs[-1])

    def test_nor_is_one_that_never_said_how_it_ended(self):
        self.result = KeyboardInterrupt()  # the watchdog itself is stopped meanwhile
        with self.assertRaises(KeyboardInterrupt):
            self.runner.start("A")
        self.assertFalse(cleanup_schedule.due("A"))
        self.assertIn("didn't say", cleanup_schedule.load()["A"]["stopped"])

    def test_nothing_starts_if_the_schedule_cannot_be_used(self):
        self.patch(cleanup_schedule, "stop", side_effect=TimeoutError("locked"))
        self.assertTrue(self.runner.start("A"))
        self.assertEqual(self.commands, [])
        for broken in ('{"A": {"days": 3, "last": "yesterday"}}', '{"A": {"days": "3"}}', "{"):
            cleanup_schedule.SCHEDULE_FILE.write_text(broken)
            self.runner.gifts_done()
            self.assertFalse(self.runner.due("overworld", "A"), broken)


class RunItemsTests(TempSchedule):
    """What run.py items tells the watchdog."""

    def setUp(self):
        super().setUp()
        self.outcome = None
        self.patch(run, "make_run_logger", return_value=lambda m: None)
        self.patch(run.devices, "not_ready", return_value=None)
        self.lock = self.patch(run, "phone_lock", return_value=contextlib.nullcontext())
        self.flow = SimpleNamespace(run=self.job, account="A", unchecked=None, save_failure_shot=lambda: None)
        for name in ("ItemCleanup", "ItemPreview"):
            self.patch(run, name, return_value=self.flow)
        self.adb = SimpleNamespace(serial="FAKE", transport="FAKE", require_device=lambda: None)

    def job(self):
        if self.outcome:
            raise self.outcome

    def exit_code(self, *args):
        try:
            run.cmd_items(run.build_parser().parse_args(["items", *args]), self.adb)
        except SystemExit as e:
            return e.code
        except Exception:
            return 1  # as Python does
        return 0

    def test_only_a_whole_cleanup_counts(self):
        self.assertEqual(self.exit_code(), 0)
        self.assertEqual(self.exit_code("--throw-away", "--only", "Great Ball"), 0)
        self.assertEqual(cleanup_schedule.load(), {})
        self.assertEqual(self.exit_code("--throw-away"), 0)
        self.assertIn("last", cleanup_schedule.load()["A"])

    def test_interrupted_or_failed(self):
        for self.outcome, code in ((PhoneTouchedError("x"), 3), (AdbConnectionError("x"), 3),
                                   (accounts.AccountNotConfirmed("x"), 3), (TransitionError("x"), 1)):
            self.flow.unchecked = None
            self.assertEqual(self.exit_code("--throw-away"), code, self.outcome)
            self.flow.unchecked = "Great Ball"  # after YES, before the look at what's left
            self.assertEqual(self.exit_code("--throw-away"), 1, self.outcome)
        self.outcome = None
        self.lock.side_effect = PhoneBusyError("x")
        self.assertEqual(self.exit_code("--throw-away"), 3)
        self.adb.require_device = mock.Mock(side_effect=AdbError("x"))
        self.assertEqual(self.exit_code("--throw-away"), 3)
        self.assertEqual(cleanup_schedule.load(), {})


class ExactNameTests(unittest.TestCase):
    """Throwing things away unattended takes the exact name."""

    def check(self, *frames, aliases=()):
        """Each frame is what the three filters read."""
        frames = iter(frames)
        with mock.patch.object(accounts, "load", return_value={"Trainer1234": {"aliases": list(aliases)}}), \
                mock.patch.object(accounts.account_ocr, "read_name_candidates", lambda img: [list(next(frames)), ["ou", "", ""]]):
            accounts.check_exactly("Trainer1234", lambda: None, tries=4, sleep=lambda s: None)

    def test_the_exact_name(self):
        self.check(*[["Trainer1234", "trainer1234", "Trainer1234"]] * 3)
        self.check(["Trainer1284", "", "junk"], ["Trainer1234", "", ""], ["Trainer1234", "Trainer1284", "x"],
                   ["Trainer1234", "", ""])

    def test_another_account_that_looks_like_it(self):
        for reading in (["Trainer1235"] * 3, ["Trainer1235", "Trainer1235", "Trainer1234"], ["Trainer123"] * 3, [""] * 3):
            with self.assertRaises(accounts.AccountNotConfirmed, msg=reading):
                self.check(*[reading] * 4)

    def test_one_capture_is_not_enough(self):
        with self.assertRaises(accounts.AccountNotConfirmed):
            self.check(["Trainer1234"] * 3, *[["Trainer12345"] * 3] * 3)

    def test_a_misreading_the_user_confirmed(self):
        self.check(*[["Trainer12B4"] * 3] * 3, aliases=["Trainer12B4"])


class WatchLoopTests(TempSchedule):
    """The watchdog's own loop, with everything it talks to replaced."""

    def watch(self, checks, results):
        """Runs the loop for these (screen, goplus) checks; returns the
        commands it started. The n-th one exits with results[n]."""
        commands = []

        def start(cmd, **kwargs):
            commands.append(cmd[6:])
            return SimpleNamespace(returncode=results[len(commands) - 1])
        phone = mock.MagicMock(serial="FAKE", adb_path="adb", transport="FAKE")
        phone.seconds_since_touch.return_value = 3600
        tracker = accounts.AccountTracker(lambda m: None, None, None, load=lambda: {"A": {"gifts": True}})
        tracker.current, tracker.read, tracker.pending = "A", True, None
        tracker.see = lambda img: None
        self.guard = mock.MagicMock(quick=False)
        args = argparse.Namespace(auto_account=True, no_wireless=True, no_popup_guard=False, gifts_on_reconnect=False,
                                  account=None, interval=60)
        gifts, cleanup = watchdog.GiftRunner, watchdog.CleanupRunner
        sleeps = iter(range(len(checks) - 1))

        class Done(Exception):
            pass

        def sleep(seconds):
            if next(sleeps, None) is None:
                raise Done
        with mock.patch.multiple(watchdog, Navigator=mock.DEFAULT, wait_until_ready=mock.DEFAULT,
                                 phone_lock=mock.MagicMock(), coordinates=mock.DEFAULT, devices=mock.DEFAULT,
                                 PopupGuard=mock.Mock(return_value=self.guard),
                                 check_once=mock.Mock(side_effect=checks),
                                 account_tracker=mock.Mock(return_value=tracker),
                                 GiftRunner=lambda *a: gifts(*a, run=start),
                                 CleanupRunner=lambda *a: cleanup(*a, run=start)), \
                mock.patch.object(watchdog.time, "sleep", sleep):
            with self.assertRaises(Done):
                watchdog.watch(args, phone, lambda m: None)
        return [cmd[0] for cmd in commands]

    RECONNECT = [("overworld", "tapped"), ("overworld", "connected")]
    QUIET = [("overworld", "connected")] * 3

    def test_gifts_then_one_cleanup(self):
        cleanup_schedule.switch("A", 3)
        self.assertEqual(self.watch(self.RECONNECT + self.QUIET, [0, 0]), ["gifts", "items"])
        self.guard.expect_stall.assert_not_called()

    def test_not_switched_on(self):
        self.assertEqual(self.watch(self.RECONNECT + self.QUIET, [0]), ["gifts"])

    def test_not_after_failed_gifts_or_without_any(self):
        cleanup_schedule.switch("A", 3)
        self.assertEqual(self.watch(self.RECONNECT + self.QUIET, [1, 1]), ["gifts", "gifts"])
        self.assertEqual(self.watch(self.QUIET, []), [])

    def test_a_failed_cleanup_has_its_leftovers_closed_soon(self):
        cleanup_schedule.switch("A", 3)
        self.watch(self.RECONNECT + self.QUIET, [0, 1])
        self.guard.expect_stall.assert_called_once()

    def test_an_interrupted_one_is_left_to_whoever_interrupted_it(self):
        cleanup_schedule.switch("A", 3)
        self.assertEqual(self.watch(self.RECONNECT + self.QUIET, [0, 3]), ["gifts", "items"])
        self.guard.expect_stall.assert_not_called()


if __name__ == "__main__":
    unittest.main()
