"""Screen sizes: which are used, and the check a new one has to pass."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, ".")
from src import autocalibrate, coordinates, devices
from src.adb_client import AppNotInFrontError, ScreenSize
from src.gift_state_machine import TransitionError


def phone(width=1440, height=3200):
    return SimpleNamespace(serial="PHONE1", physical_size=lambda: ScreenSize(width, height),
                           screen_size=lambda: ScreenSize(1080, round(height * 1080 / width)))


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for target, value in ((devices, {"DEVICES_FILE": Path(tmp.name) / "devices.json"}),
                              (autocalibrate.config, {"SCREENSHOTS_DIR": Path(tmp.name)})):
            p = mock.patch.multiple(target, **value)
            p.start()
            self.addCleanup(p.stop)
        self.log = []


class SizeTests(Base):
    def test_shapes(self):
        for size, usable in (((720, 1600), True), ((1080, 1920), True), ((1440, 3200), True), ((1080, 2520), True),
                             ((1600, 2560), False), ((1812, 2176), False), ((2400, 1080), False)):
            with self.subTest(size=size):
                self.assertEqual(devices.unsupported_shape(phone(*size)) is None, usable)

    def test_new_size_has_to_pass_first(self):
        self.assertTrue(devices.ready("PHONE1", "1080x2400"))
        self.assertFalse(devices.ready("PHONE1", "1440x3200"))
        self.assertIn("hasn't been checked", devices.not_ready(phone()))
        devices.set_calibration("PHONE1", "1440x3200")
        self.assertTrue(devices.ready("PHONE1", "1440x3200"))
        self.assertIsNone(devices.not_ready(phone()))
        self.assertFalse(devices.ready("PHONE2", "1440x3200"))

    def test_a_failed_check_overrides_a_measured_size(self):
        devices.set_calibration("PHONE1", "1080x2400", "no list")
        self.assertFalse(devices.ready("PHONE1", "1080x2400"))

    def test_result_keeps_the_phones_other_settings(self):
        devices.update("PHONE1", name="Tab", watch=False)
        devices.set_calibration("PHONE1", "1440x3200")
        devices.set_calibration("PHONE1", "1080x2400")
        saved = devices.load()["PHONE1"]
        self.assertEqual((saved["name"], saved["watch"], len(saved["sizes"])), ("Tab", False, 2))

    def test_points_follow_the_screen_height(self):
        self.assertEqual(coordinates.get("1080x1920", "player_profile"), (123, 1720))
        self.assertEqual(coordinates.get("1080x1920", "friends_tab"), (539, 135))
        self.assertEqual(coordinates.get("1080x2400", "player_profile"), (122, 2180))  # measured wins
        with self.assertRaises(KeyError):
            coordinates.get("1080x1920", "no_such_point")

    def test_worked_out_points_match_the_measured_ones(self):
        for profile in devices.MEASURED_SIZES:
            for name in ("player_profile", "friends_sort_button"):
                x, y = coordinates.load(profile)[name]
                wx, wy = coordinates._worked_out(profile, name)
                self.assertLess(max(abs(x - wx), abs(y - wy)), 30, (profile, name))


class CalibrateTests(Base):
    def run_with(self, effect, adb=None):
        import numpy as np
        sm = mock.Mock()
        sm.nav.capture.return_value = np.zeros((20, 10, 3), np.uint8)
        with mock.patch.object(autocalibrate, "GiftStateMachine", return_value=sm) as made, \
                mock.patch.object(autocalibrate, "walk", side_effect=effect):
            return autocalibrate.calibrate(adb or phone(), self.log.append), made, sm

    def test_pass_is_recorded(self):
        self.assertTrue(self.run_with(None)[0])
        self.assertTrue(devices.ready("PHONE1", "1440x3200"))

    def test_failure_records_why_saves_a_picture_and_goes_home(self):
        ok, _, sm = self.run_with(TransitionError("landed on nothing"))
        self.assertFalse(ok)
        self.assertIn("landed on nothing", devices.not_ready(phone()))
        self.assertEqual(len(list(autocalibrate.config.SCREENSHOTS_DIR.glob("calibrate_*.png"))), 1)
        sm.ensure_overworld.assert_called_once()

    def test_interruption_records_nothing(self):
        with self.assertRaises(AppNotInFrontError):
            self.run_with(AppNotInFrontError("another app"))
        self.assertIsNone(devices.calibration("PHONE1", "1440x3200"))

    def test_tablet_is_never_touched(self):
        ok, made, _ = self.run_with(None, phone(1600, 2560))
        self.assertFalse(ok)
        made.assert_not_called()
        self.assertIn("too wide", devices.calibration("PHONE1", "1600x2560")["problem"])

    def test_the_walk_never_sends_or_opens(self):
        sm = mock.Mock()
        with mock.patch.object(autocalibrate, "_check_list"), mock.patch.object(autocalibrate, "_read_card"):
            autocalibrate.walk(sm, self.log.append)
        used = {c[0] for c in sm.method_calls}
        self.assertEqual(used, {"ensure_overworld", "open_profile", "open_friends", "ensure_gift_sort",
                                "nav.capture", "enter_first_friend", "skip_preview", "next_friend"})


class WhenIdleTests(Base):
    def setUp(self):
        super().setUp()
        self.now, self.idle, self.locked, self.screen = 1000.0, 90, False, "overworld"
        self.result, self.runs = True, 0
        adb = SimpleNamespace(serial="PHONE1", seconds_since_touch=lambda: self.idle,
                              keyguard_showing=lambda: self.locked, check_in_front=lambda: None)

        def run(adb, log):
            self.runs += 1
            return self.result
        self.when = autocalibrate.WhenIdle(adb, SimpleNamespace(identify=lambda: self.screen),
                                           self.log.append, run=run, clock=lambda: self.now)

    def test_waits_for_an_idle_phone_on_the_map(self):
        for field, value in (("idle", 5), ("idle", None), ("locked", True), ("locked", None), ("screen", "friends_list")):
            with self.subTest(field=field, value=value):
                before = getattr(self, field)
                setattr(self, field, value)
                self.assertFalse(self.when.tick())
                setattr(self, field, before)
        self.assertEqual(self.runs, 0)
        self.assertTrue(self.when.tick())

    def test_one_more_try_then_stops(self):
        self.result = False
        self.when.tick()
        self.when.tick()
        self.assertEqual(self.runs, 1)
        for _ in range(3):
            self.now += self.when.RETRY_S
            self.when.tick()
        self.assertEqual(self.runs, 2)
        self.assertIn("devices calibrate PHONE1", self.log[-1])


class WatchdogTests(Base):
    """wait_until_ready: nothing but calibration may touch an unchecked phone."""

    def wait(self, adb, ticks):
        from contextlib import nullcontext

        from tools import goplus_watchdog as w
        args = SimpleNamespace(no_wireless=True, interval=60)
        self.made = []
        ticks, sleeps = iter(ticks), []

        class Stop(Exception):
            pass

        def tick():
            try:
                next(ticks)()
            except StopIteration:
                raise Stop from None

        def sleep(_s):
            sleeps.append(1)
            if len(sleeps) > 5:  # it's just waiting
                raise Stop

        def when_idle(*_):
            self.made.append(1)
            return SimpleNamespace(tick=tick)
        adb.refresh_size = lambda: None
        with mock.patch.object(w, "WhenIdle", when_idle), mock.patch.object(w.time, "sleep", sleep), \
                mock.patch.object(w, "phone_lock", lambda *a, **k: nullcontext()):
            try:
                w.wait_until_ready(args, adb, None, self.log.append)
                return "ready"
            except Stop:
                return "waiting"

    def test_measured_phone_starts_straight_away(self):
        self.assertEqual(self.wait(phone(1080, 2400), []), "ready")
        self.assertEqual(self.log, [])

    def test_new_size_waits_for_its_calibration(self):
        passed = [lambda: None, lambda: devices.set_calibration("PHONE1", "1440x3200")]
        self.assertEqual(self.wait(phone(), passed), "ready")
        self.assertEqual(len(self.log), 1)

    def test_failed_or_tablet_is_left_alone(self):
        self.assertEqual(self.wait(phone(1600, 2560), []), "waiting")
        self.assertIn("too wide", self.log[-1])
        devices.set_calibration("PHONE1", "1440x3200", "no list")
        self.assertEqual(self.wait(phone(), []), "waiting")
        self.assertIn("no list", self.log[-1])


if __name__ == "__main__":
    unittest.main()
