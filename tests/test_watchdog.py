"""The watchdog's popup guard, gift-run trigger and the phone lock.

Mostly about when the guard must NOT tap. No device needed.

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import phone_lock as phone_lock_module  # noqa: E402
from src import evidence  # noqa: E402
from src import popup_guard  # noqa: E402
from src import template_matcher  # noqa: E402
from src import app_focus  # noqa: E402
from src.adb_client import AdbClient, AdbError, AppNotInFrontError, PhoneTouchedError, ScreenSize  # noqa: E402
from src.app_focus import AppWaiter  # noqa: E402
from src.navigator import Navigator  # noqa: E402
from src.phone_lock import PhoneBusyError, phone_lock  # noqa: E402
from src.popup_guard import AMBIGUOUS, MAX_ATTEMPTS, PopupGuard, find_close_button  # noqa: E402
from src.screens import SCREENS  # noqa: E402
from tools.goplus_watchdog import GIFT_RUN_COOLDOWN_S, RECONNECT_CONFIRM_S, RETRY_WINDOW_S, GiftRunner, ReconnectMonitor, check_once  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
POGO = "mCurrentFocus=Window{1 u0 com.nianticlabs.pokemongo/x.UnityMainActivity}"


class FakePhone:
    """A phone showing a stack of screens; tapping the X pops one. Is its
    own adb, navigator and clock."""

    def __init__(self, *stack):
        self.stack = list(stack)
        self.now = 1000.0
        self.last_touch = 0.0
        self.taps = []
        self.serial = "FAKE"
        self.focus = POGO
        self.locked = False
        self.has_x = True
        self.map_behind = False
        self.backs = 0
        self.on_sleep = lambda: None

    # clock
    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s
        self.on_sleep()

    # navigator
    def capture(self):
        return np.full((40, 20, 3), 100 + 20 * len(self.stack), np.uint8)

    def identify(self, screenshot=None):
        return self.stack[-1] if self.stack else "overworld"

    def identify_among(self, candidates, screenshot=None):
        screen = self.identify()
        return screen if screen in candidates else None

    def map_is_dimmed(self, img):
        return self.map_behind

    # adb
    def shell(self, command, timeout=15):
        return "game log"

    def keyguard_showing(self):
        return self.locked

    def focused_window(self):
        return self.focus

    def seconds_since_touch(self):
        return self.now - self.last_touch

    def tap(self, x, y):
        self.taps.append((x, y))
        self.last_touch = self.now
        self.stack.pop()

    def back(self):
        self.backs += 1
        self.last_touch = self.now
        self.stack.pop()


class PopupGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.shots = Path(tmp.name)
        p = mock.patch.object(evidence.config, "SCREENSHOTS_DIR", self.shots)
        p.start()
        self.addCleanup(p.stop)

    def guard(self, phone):
        match = SimpleNamespace(center=(540, 2175), score=0.99)
        p = mock.patch.object(popup_guard, "find_close_button",
                              lambda img, screen=None: match if phone.has_x else None)
        p.start()
        self.addCleanup(p.stop)
        self.logs = []
        return PopupGuard(phone, phone, self.logs.append, clock=phone.clock, sleep=phone.sleep)

    def checks(self, guard, phone, n, every=60):
        """n watchdog checks a minute apart; True if any got home."""
        home = False
        for _ in range(n):
            home = guard.tick(phone.identify()) or home
            phone.now += every
        return home

    def test_closes_an_unrecognized_card_after_the_stall(self):
        phone = FakePhone(None)
        guard = self.guard(phone)
        self.assertFalse(self.checks(guard, phone, 3))
        self.assertEqual(phone.taps, [])
        self.assertTrue(self.checks(guard, phone, 1))
        self.assertEqual(len(phone.taps), 1)

    def test_backs_out_of_a_dead_gift_run(self):
        phone = FakePhone("friends_list", "friend_detail", "gift_picker", "gift_send_confirm")
        self.assertTrue(self.checks(self.guard(phone), phone, 4))
        self.assertEqual(len(phone.taps), 4)

    def test_never_taps_while_something_keeps_touching_the_phone(self):
        """Another automation (even one not taking the lock) or a person."""
        phone = FakePhone("friend_detail")
        guard = self.guard(phone)
        for _ in range(120):
            phone.last_touch = phone.now - 50  # longest gap in real run logs
            guard.tick("friend_detail")
            phone.now += 60
        self.assertEqual(phone.taps, [])

    def test_one_overworld_or_ambiguous_read_restarts_the_count(self):
        for blip in ("overworld", AMBIGUOUS):
            phone = FakePhone(None)
            guard = self.guard(phone)
            for _ in range(5):
                self.checks(guard, phone, 3)
                guard.tick(blip)
            self.assertEqual(phone.taps, [], blip)

    def test_long_interval_still_needs_several_sightings(self):
        phone = FakePhone(None)
        guard = self.guard(phone)
        self.checks(guard, phone, 2, every=600)
        self.assertEqual(phone.taps, [])

    def test_unknown_or_unsuitable_state_means_no_tap(self):
        for attr, value in (("locked", True), ("locked", None), ("focus", None),
                            ("focus", "mCurrentFocus=Window{1 u0 com.discord/x}"),
                            ("focus", "mCurrentFocus=Window{1 u0 NotificationShade}"),
                            ("seconds_since_touch", lambda: None)):
            phone = FakePhone(None)
            setattr(phone, attr, value)
            self.assertFalse(self.checks(self.guard(phone), phone, 10))
            self.assertEqual(phone.taps, [], attr)

    def test_a_blocked_stall_is_logged_once_not_every_minute(self):
        phone = FakePhone(None)
        phone.locked = True
        self.checks(self.guard(phone), phone, 30)
        self.assertEqual(len(self.logs), 1)

    def test_no_close_button_is_screenshotted_and_left(self):
        phone = FakePhone(None)
        phone.has_x = False
        self.checks(self.guard(phone), phone, 60)
        self.assertEqual(phone.taps, [])
        self.assertTrue(list(self.shots.glob("popup_FAKE_*.png")))
        self.assertEqual(sum("no close X" in m for m in self.logs), MAX_ATTEMPTS)

    def test_card_without_x_over_the_map_is_closed_with_back(self):
        phone = FakePhone(None)
        phone.has_x, phone.map_behind = False, True
        self.assertTrue(self.checks(self.guard(phone), phone, 4))
        self.assertEqual((phone.backs, phone.taps), (1, []))

    def dead_x(self, back_works, screen=None):
        phone = FakePhone(screen)
        phone.tap = lambda x, y: (phone.taps.append((x, y)), setattr(phone, "last_touch", phone.now))
        if not back_works:
            phone.back = lambda: (setattr(phone, "backs", phone.backs + 1), setattr(phone, "last_touch", phone.now))
        return phone

    def test_back_is_tried_when_the_x_does_nothing(self):
        phone = self.dead_x(back_works=True)
        self.assertTrue(self.checks(self.guard(phone), phone, 4))
        self.assertEqual((len(phone.taps), phone.backs), (2, 1))

    def test_a_frozen_screen_is_screenshotted_and_left(self):
        phone = self.dead_x(back_works=False)
        self.assertFalse(self.checks(self.guard(phone), phone, 60))
        self.assertEqual((len(phone.taps), phone.backs), (2 * MAX_ATTEMPTS, MAX_ATTEMPTS))
        self.assertEqual(sum("isn't responding" in m for m in self.logs), MAX_ATTEMPTS)
        self.assertTrue(list(self.shots.glob("popup_FAKE_*.png")))

    def test_a_stall_is_photographed_once_before_anything_is_tapped(self):
        phone = FakePhone(None)
        guard = self.guard(phone)
        self.checks(guard, phone, 3)
        self.assertEqual(phone.taps, [])
        self.assertEqual(len(list(self.shots.glob("stall_FAKE_*.png"))), 1)
        phone.stack = []  # somebody else cleared it
        self.checks(guard, phone, 2)
        self.assertEqual(sum("not by the guard" in m for m in self.logs), 1)

    def test_no_photographs_of_someone_playing_or_other_apps(self):
        for attr, value in (("seconds_since_touch", lambda: 20), ("locked", True),
                            ("focus", "mCurrentFocus=Window{1 u0 com.discord/x}")):
            phone = FakePhone(None)
            setattr(phone, attr, value)
            self.checks(self.guard(phone), phone, 10)
            self.assertEqual(list(self.shots.iterdir()), [], attr)

    def test_a_frozen_screen_records_what_the_game_was_doing(self):
        phone = self.dead_x(back_works=False)
        self.checks(self.guard(phone), phone, 4)
        self.assertEqual([p.read_text() for p in self.shots.glob("popup_FAKE_*.txt")], ["game log"])

    def test_reconnects_that_keep_failing_are_recorded_once(self):
        phone, logs = FakePhone(), []
        monitor = ReconnectMonitor(phone, phone, logs.append, clock=phone.clock, sleep=phone.sleep)
        for state in ["tapped"] * 4 + ["connected"] + ["tapped", None] * 4:
            monitor.note(state)
        self.assertEqual(logs, [])
        for state in ["tapped"] * 20 + ["connected"] * 2:
            monitor.note(state)
        self.assertEqual(len(logs), 2)
        self.assertEqual(len(list(self.shots.glob("goplus_FAKE_*.png"))), 1)

    def test_the_warnings_never_get_back(self):
        for screen in ("safety_warning", "weather_warning"):
            phone = self.dead_x(back_works=True, screen=screen)
            self.checks(self.guard(phone), phone, 60)
            self.assertEqual(phone.backs, 0, screen)

    def test_a_card_that_keeps_moving_is_still_screenshotted(self):
        phone = self.dead_x(back_works=False)
        phone.capture = lambda: np.full((40, 20, 3), 100 + int(phone.now * 7) % 100, np.uint8)
        self.checks(self.guard(phone), phone, 4)
        self.assertTrue(list(self.shots.glob("popup_FAKE_*.png")))

    def test_same_picture_on_real_screens(self):
        shot = cv2.imread(str(FIXTURES / "weekly_challenge_1080x2340.png"))
        clock_ticked = shot.copy()
        clock_ticked[:100] = 0
        self.assertTrue(popup_guard.same_picture(shot, clock_ticked))
        self.assertFalse(popup_guard.same_picture(shot, cv2.imread(str(FIXTURES / "overworld_1080x2340.png"))))

    def test_back_obeys_the_same_rules_as_a_tap(self):
        for attr, value in (("locked", True), ("focus", "mCurrentFocus=Window{1 u0 com.discord/x}"),
                            ("on_sleep", None)):
            phone = FakePhone(None)
            phone.has_x, phone.map_behind = False, True
            setattr(phone, attr, value or (lambda: setattr(phone, "last_touch", phone.now)))
            self.checks(self.guard(phone), phone, 10)
            self.assertEqual(phone.backs, 0, attr)

    def test_back_is_only_for_unknown_cards_over_the_map(self):
        for screen, behind in ((None, False), ("friend_detail", True), ("locked", True)):
            phone = FakePhone(screen)
            phone.has_x, phone.map_behind = False, behind
            self.checks(self.guard(phone), phone, 10)
            self.assertEqual((phone.backs, phone.taps), (0, []), screen)

    def eggs(self, ends_on=(None,), animation_s=40, taps_that_miss=0):
        """A phone on the eggs screen: a tap plays the animation, which
        shows nothing closable until it ends on `ends_on`."""
        phone = FakePhone("eggs_ready")
        phone.has_x = False
        phone.misses = taps_that_miss
        close = phone.tap

        def tap(x, y):
            if phone.stack[-1] != "eggs_ready":
                return close(x, y)
            phone.taps.append((x, y))
            phone.last_touch = phone.now
            if phone.misses:
                phone.misses -= 1
                return
            phone.stack = ["animation"]
            phone.done_at = phone.now + animation_s

        def play():
            if phone.stack == ["animation"] and phone.now >= phone.done_at:
                phone.stack = list(ends_on)
                phone.has_x = bool(ends_on)
        phone.tap, phone.on_sleep = tap, play
        return phone

    def test_eggs_get_one_tap_then_the_list_they_end_on_is_closed(self):
        phone = self.eggs()
        guard = self.guard(phone)
        self.assertFalse(self.checks(guard, phone, 3))
        self.assertEqual(phone.taps, [])  # not before the usual stall
        self.assertTrue(self.checks(guard, phone, 1))
        self.assertEqual(phone.taps, [(10, 20), (540, 2175)])  # mid-screen, then the X

    def test_eggs_that_end_on_the_map_need_nothing_more(self):
        phone = self.eggs(ends_on=())
        self.assertTrue(self.checks(self.guard(phone), phone, 4))
        self.assertEqual(len(phone.taps), 1)

    def test_a_missed_egg_tap_is_repeated(self):
        phone = self.eggs(taps_that_miss=1)
        self.assertTrue(self.checks(self.guard(phone), phone, 4))
        self.assertEqual(len(phone.taps), 3)

    def test_a_touch_during_the_hatching_leaves_the_rest_alone(self):
        phone = self.eggs()
        play = phone.on_sleep

        def touched():
            if phone.stack == ["animation"] and phone.now > phone.done_at - 10:
                phone.last_touch = phone.now
            play()
        phone.on_sleep = touched
        self.assertFalse(self.checks(self.guard(phone), phone, 4))
        self.assertEqual(len(phone.taps), 1)

    def test_a_touch_just_before_the_tap_aborts_it(self):
        phone = FakePhone(None)
        phone.on_sleep = lambda: setattr(phone, "last_touch", phone.now)
        self.checks(self.guard(phone), phone, 4)
        self.assertEqual(phone.taps, [])

    def test_someone_joining_midway_stops_the_rest(self):
        phone = FakePhone("friends_list", "friend_detail")

        def touched_after_first_tap():
            if phone.taps:
                phone.last_touch = phone.now
        phone.on_sleep = touched_after_first_tap
        self.checks(self.guard(phone), phone, 4)
        self.assertEqual(len(phone.taps), 1)


    def test_cleans_up_sooner_after_our_own_failed_run(self):
        phone = FakePhone("friend_detail", None)
        guard = self.guard(phone)
        guard.expect_stall()
        self.assertTrue(guard.quick)
        phone.last_touch = phone.now
        self.assertTrue(self.checks(guard, phone, 3, every=15))
        self.assertEqual(len(phone.taps), 2)
        self.assertFalse(guard.quick)

    def test_the_short_fuse_still_respects_touches_and_other_apps(self):
        phone = FakePhone(None)
        guard = self.guard(phone)
        guard.expect_stall()
        for _ in range(40):
            phone.last_touch = phone.now - 20
            guard.tick(None)
            phone.now += 15
        phone.last_touch = 0
        phone.focus = "mCurrentFocus=Window{1 u0 com.duosecurity.duomobile/x}"
        self.checks(guard, phone, 5, every=15)
        self.assertEqual(phone.taps, [])

    def test_the_short_fuse_ends(self):
        for end in (lambda g, p: g.tick("overworld"), lambda g, p: g.stand_down(),
                    lambda g, p: p.sleep(popup_guard.QUICK_WINDOW_S)):
            phone = FakePhone(None)
            guard = self.guard(phone)
            guard.expect_stall()
            end(guard, phone)
            self.assertFalse(guard.quick)
            self.checks(guard, phone, 5, every=15)
            self.assertEqual(phone.taps, [])


class MapBehindCardTests(unittest.TestCase):
    """Captured live on the S25 (cropped to the bottom quarter)."""

    def read(self, name):
        nav = Navigator(None)
        img = cv2.imread(str(FIXTURES / name))
        return nav.identify(screenshot=img), nav.map_is_dimmed(img), find_close_button(img)

    def test_weekly_challenge_card_is_not_the_overworld(self):
        self.assertEqual(self.read("weekly_challenge_1080x2340.png"), (None, True, None))

    def test_the_weekly_challenge_invitation_is_declined(self):
        screen, _, button = self.read("weekly_challenge_invite_1080x2400.png")
        self.assertIsNone(screen)
        x, y = button.center  # MAYBE LATER, well below CHOOSE GROUP (1620-1763)
        self.assertAlmostEqual(x, 540, delta=10)
        self.assertAlmostEqual(y, 1838, delta=10)

    def test_eggs_ready_to_hatch(self):
        self.assertEqual(self.read("eggs_ready_1080x2340.png"), ("eggs_ready", False, None))

    def test_the_startup_warning_and_its_ok_button(self):
        img = cv2.imread(str(FIXTURES / "safety_warning_1080x2400.png"))
        self.assertEqual(Navigator(None).identify(screenshot=img), "safety_warning")
        x, y = find_close_button(img, "safety_warning").center
        self.assertAlmostEqual(x, 540, delta=10)
        self.assertAlmostEqual(y, 1750, delta=10)
        # Unrecognized, it would be left alone, as is any other card's OK.
        self.assertIsNone(find_close_button(img))
        card = cv2.imread(str(FIXTURES / "weekly_challenge_1080x2340.png"))
        self.assertIsNone(find_close_button(card, "safety_warning"))

    def test_the_weather_warning_is_not_the_map(self):
        img = cv2.imread(str(FIXTURES / "weather_warning_1080x2400.png"))
        nav = Navigator(None)
        self.assertEqual(nav.identify(screenshot=img), "weather_warning")
        # The map's own anchor still matches, at full brightness.
        self.assertTrue(nav._anchor_matches(img, SCREENS["overworld"][0]))
        self.assertIsNone(nav.identify_among(("overworld", "eggs_ready"), screenshot=img))
        x, y = find_close_button(img, "weather_warning").center
        self.assertAlmostEqual(x, 540, delta=10)
        self.assertAlmostEqual(y, 1593, delta=10)
        self.assertIsNone(find_close_button(img))

    def test_either_mark_of_the_weather_warning_will_do(self):
        for top, bottom in ((860, 1035), (1515, 1670)):
            img = cv2.imread(str(FIXTURES / "weather_warning_1080x2400.png"))
            img[top:bottom, 300:780] = 90
            self.assertEqual(Navigator(None).identify(screenshot=img), "weather_warning")

    def test_a_weather_warning_drawn_bigger_is_not_the_map_either(self):
        img = cv2.imread(str(FIXTURES / "weather_warning_1080x2400.png"))
        for (y1, y2, x1, x2) in ((860, 1035, 440, 640), (1565, 1625, 405, 665)):
            big = cv2.resize(img[y1:y2, x1:x2], None, fx=1.2, fy=1.2)
            top, left = (y1 + y2 - big.shape[0]) // 2, (x1 + x2 - big.shape[1]) // 2
            img[top:top + big.shape[0], left:left + big.shape[1]] = big
        nav = Navigator(None)
        with mock.patch.dict(template_matcher._SCALE_HINTS, clear=True), \
                mock.patch.object(template_matcher, "_save_scale_hint"):
            self.assertFalse(any(nav._anchor_matches(img, a) for a in SCREENS["weather_warning"]))
            self.assertFalse(nav.matches(img, "overworld"))
            template_matcher._SCALE_HINTS.clear()
            self.assertEqual(nav.identify(screenshot=img), "weather_warning")

    def test_hatching_that_ends_under_the_weather_warning_is_over(self):
        nav, now = mock.Mock(), [0.0]
        nav.capture.return_value = np.full((2400, 1080, 3), 90, np.uint8)
        nav.identify_among.side_effect = lambda names, **kw: "weather_warning" if "weather_warning" in names else None

        def sleep(seconds):
            now[0] += seconds
        self.assertTrue(popup_guard.hatch_eggs(mock.Mock(), nav, lambda m: None, lambda: now[0], sleep))
        self.assertLess(now[0], 10)

    def test_no_reconnect_tap_under_the_weather_warning(self):
        img = cv2.imread(str(FIXTURES / "weather_warning_1080x2400.png"))
        adb = mock.Mock()
        adb.screencap_bgr.return_value = img
        screen, goplus = check_once(adb, Navigator(adb, log=lambda m: None), mock.Mock(), lambda m: None)
        self.assertEqual((screen, goplus), ("weather_warning", None))
        adb.tap.assert_not_called()

    def test_the_open_map_still_is(self):
        self.assertEqual(self.read("overworld_1080x2340.png"), ("overworld", False, None))


class CloseButtonTests(unittest.TestCase):
    def test_found_on_real_closable_screens_only_at_the_bottom_centre(self):
        paths = sorted(FIXTURES.glob("friend*.png")) + sorted(FIXTURES.glob("gift_picker*.png"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path.name):
                match = find_close_button(cv2.imread(str(path)))
                self.assertIsNotNone(match)
                self.assertAlmostEqual(match.center[0], 540, delta=5)

    def test_the_weekly_summary_cards_bigger_x(self):
        # Captured live on the S20 FE; everything but the card's foot is blanked.
        x, y = find_close_button(cv2.imread(str(FIXTURES / "weekly_summary_1080x2400.png"))).center
        self.assertAlmostEqual(x, 540, delta=5)
        self.assertAlmostEqual(y, 2075, delta=5)

    def test_not_found_without_one(self):
        rng = np.random.default_rng(0)
        self.assertIsNone(find_close_button(rng.integers(0, 255, (2340, 1080, 3), np.uint8)))
        # A real card with its X painted out.
        img = cv2.imread(str(FIXTURES / "gift_picker_1080x2340.png"))
        img[2090:2260, 440:640] = img[2050, 540]
        self.assertIsNone(find_close_button(img))


class GoPlusTapTests(unittest.TestCase):
    """Tapping a connected GO Plus disconnects it, so the frame the tap is
    aimed on has to say it's disconnected too."""

    def taps(self, *frames):
        """Each frame is (screen, GO Plus state)."""
        frames, taps = iter(frames), []
        nav = SimpleNamespace(capture=lambda: next(frames), identify=lambda screenshot: screenshot[0])
        probe = "tools.goplus_watchdog.goplus_probe."
        with mock.patch(probe + "find_dot_box", lambda img, profile: (0, 0, 2, 2)), \
                mock.patch(probe + "dot_mean_bgr", lambda img, box: (0, 0, 0)), \
                mock.patch(probe + "goplus_state", lambda img, profile: img[1]), \
                mock.patch("tools.goplus_watchdog.time.sleep"):
            result = check_once(SimpleNamespace(tap=lambda x, y: taps.append((x, y))), nav, None, lambda m: None)
        return result[1], len(taps)

    def test_only_taps_if_the_last_look_is_still_disconnected(self):
        off, on = ("overworld", "disconnected"), ("overworld", "connected")
        self.assertEqual(self.taps(off, off, off, off), ("tapped", 1))
        self.assertEqual(self.taps(off, off, off, on), (None, 0))
        self.assertEqual(self.taps(off, off, off, ("gift_picker", "disconnected")), (None, 0))


class GiftRunnerTests(unittest.TestCase):
    def setUp(self):
        self.phone = FakePhone()
        self.phone.adb_path = "adb"
        self.started = []
        self.code = 0

        def run(cmd, **kw):
            self.started.append(cmd)
            return SimpleNamespace(returncode=self.code)
        self.logs = []
        self.gifts = GiftRunner(self.phone, "ME", self.logs.append, clock=self.phone.clock, run=run)

    def tap_goplus(self):
        self.phone.last_touch = self.phone.now
        self.assertFalse(self.gifts.due("tapped"))
        self.phone.now += 60

    def test_runs_once_after_a_confirmed_reconnect(self):
        self.assertFalse(self.gifts.due("connected"))  # was already up
        self.tap_goplus()
        self.assertTrue(self.gifts.due("connected"))
        self.gifts.start()
        self.assertFalse(self.gifts.due("connected"))
        self.assertEqual(self.started[0][-3:], ["gifts", "--account", "ME"])
        import run
        args = run.build_parser().parse_args(self.started[0][2:])
        self.assertEqual((args.serial, args.command, args.account, args.dry_run), ("FAKE", "gifts", "ME", False))

    def test_no_run_until_it_actually_connects(self):
        self.tap_goplus()
        self.assertFalse(self.gifts.due("disconnected"))
        self.assertFalse(self.gifts.due(None))
        self.assertTrue(self.gifts.due("connected"))

    def test_a_late_connection_is_not_credited_to_the_tap(self):
        self.tap_goplus()
        self.phone.now += RECONNECT_CONFIRM_S
        self.assertFalse(self.gifts.due("connected"))

    def test_holds_off_while_someone_is_playing(self):
        self.tap_goplus()
        self.phone.last_touch = self.phone.now - 10
        self.assertFalse(self.gifts.due("connected"))
        self.phone.seconds_since_touch = lambda: None
        self.assertFalse(self.gifts.due("connected"))

    def test_a_flapping_link_does_not_start_run_after_run(self):
        self.tap_goplus()
        self.assertTrue(self.gifts.due("connected"))
        self.gifts.start()
        self.tap_goplus()
        self.assertFalse(self.gifts.due("connected"))
        self.phone.now += GIFT_RUN_COOLDOWN_S
        self.tap_goplus()
        self.assertTrue(self.gifts.due("connected"))

    def test_a_failed_run_is_reported_not_raised(self):
        self.code = 1
        self.tap_goplus()
        self.gifts.start()
        self.assertTrue(any("FAILED" in m for m in self.logs))


    def fail_a_run(self):
        self.code = 1
        self.tap_goplus()
        self.assertTrue(self.gifts.due("connected"))
        self.assertFalse(self.gifts.start())
        self.phone.last_touch = self.phone.now

    def test_a_failed_run_is_retried_exactly_once(self):
        self.fail_a_run()
        self.assertFalse(self.gifts.due(None))  # still stuck off home
        self.assertFalse(self.gifts.due("connected"))  # just touched
        self.phone.now += 60
        self.assertTrue(self.gifts.due("connected"))
        self.gifts.start()  # fails too
        self.phone.now += 60
        self.assertFalse(self.gifts.due("connected"))
        self.assertEqual(len(self.started), 2)

    def test_no_retry_when_late_disconnected_or_taken_over(self):
        self.fail_a_run()
        self.phone.now += 60
        self.assertFalse(self.gifts.due("disconnected"))
        self.gifts.cancel_retry()
        self.assertFalse(self.gifts.due("connected"))
        self.phone.now += GIFT_RUN_COOLDOWN_S
        self.fail_a_run()
        self.phone.now += RETRY_WINDOW_S + 1
        self.assertFalse(self.gifts.due("connected"))

    def test_no_retry_after_success(self):
        self.tap_goplus()
        self.assertTrue(self.gifts.start())
        self.phone.now += 60
        self.assertFalse(self.gifts.due("connected"))


class FailureShotTests(unittest.TestCase):
    def test_saves_and_never_raises(self):
        from flows.gifts import SendGiftFlow
        flow = SendGiftFlow.__new__(SendGiftFlow)
        phone = FakePhone(None)
        flow.adb, flow.sm, logs = phone, SimpleNamespace(nav=phone), []
        flow.log = logs.append
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(evidence.config, "SCREENSHOTS_DIR", Path(tmp)):
            flow.save_failure_shot()
            self.assertEqual(len(list(Path(tmp).glob("gift_failure_FAKE_*.png"))), 1)
        self.assertIn("pokemongo", logs[0])
        phone.capture = mock.Mock(side_effect=AdbError("gone"))
        flow.save_failure_shot()
        self.assertIn("gone", logs[1])


class PhoneLockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        p = mock.patch.object(phone_lock_module, "LOCK_DIR", self.dir)
        p.start()
        self.addCleanup(p.stop)

    def test_excludes_the_same_phone_only_and_releases(self):
        with phone_lock("A", "a gift run"):
            with self.assertRaisesRegex(PhoneBusyError, "a gift run"):
                with phone_lock("A", "the watchdog", wait_s=0):
                    pass
            with phone_lock("B", "the watchdog", wait_s=0):
                pass
        with phone_lock("A", "the watchdog", wait_s=0):
            pass

    def test_a_killed_process_releases_it(self):
        code = ("import sys,time; from pathlib import Path; from src import phone_lock as m;"
                "m.LOCK_DIR=Path(sys.argv[1]); c=m.phone_lock('A','a gift run'); c.__enter__();"
                "print('held',flush=True); time.sleep(60)")
        proc = subprocess.Popen([sys.executable, "-c", code, str(self.dir)], cwd=ROOT,
                                stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(proc.stdout.readline().strip(), "held")
            with self.assertRaises(PhoneBusyError):
                with phone_lock("A", "the watchdog", wait_s=0):
                    pass
        finally:
            proc.kill()
            proc.wait()
            proc.stdout.close()
        with phone_lock("A", "the watchdog", wait_s=5, log=lambda m: None):
            pass


OTHER_APP = "mCurrentFocus=Window{1 u0 com.example.game/x.Main}"


class RequiredAppTests(unittest.TestCase):
    """AdbClient.required_app: nothing is tapped or read elsewhere."""

    def client(self, *focus):
        """An AdbClient on a fake shell. `focus` is what each look at the
        focused window finds, the last one repeating."""
        adb = AdbClient(serial="X")
        adb._screen_size = ScreenSize(1080, 2400)
        adb.required_app = app_focus.POGO_PACKAGE
        adb.FOCUS_RETRY_S = 0
        looks, self.done = list(focus), []

        def shell(command, timeout=15):
            now = looks.pop(0) if len(looks) > 1 else looks[0]
            if command.startswith("if dumpsys"):
                if app_focus.POGO_PACKAGE not in now:
                    return "NOT_IN_FRONT\n"
                self.done.append(command.split("then input ")[1].split(";")[0])
                return ""
            return now
        adb.shell = shell
        return adb

    def test_input_goes_through_with_the_game_in_front(self):
        adb = self.client(POGO)
        adb.tap(1, 2)
        adb.swipe(1, 2, 3, 4, 5)
        adb.back()
        self.assertEqual(self.done, ["tap 1 2", "swipe 1 2 3 4 5", "keyevent KEYCODE_BACK"])

    def test_no_input_or_frame_with_another_app_in_front(self):
        for focus in (OTHER_APP, "mCurrentFocus=Window{1 u0 NotificationShade}", "mCurrentFocus=null", ""):
            adb = self.client(focus)
            adb.screencap_bgr = lambda: np.zeros((4, 4, 3), np.uint8)
            for act in (lambda: adb.tap(1, 2), adb.back, Navigator(adb).capture):
                with self.assertRaises(AppNotInFrontError):
                    act()
            self.assertEqual(self.done, [])

    def test_a_passing_null_focus_is_ridden_out(self):
        adb = self.client("mCurrentFocus=null", "mCurrentFocus=null", POGO)
        adb.tap(1, 2)
        self.assertEqual(self.done, ["tap 1 2"])

    def test_unrestricted_by_default(self):
        adb = self.client(OTHER_APP)
        adb.required_app = None
        sent = []
        adb.shell = lambda command, timeout=15: sent.append(command)
        adb.tap(1, 2)
        self.assertEqual(sent, ["input tap 1 2"])


class WatchTouchesTests(unittest.TestCase):
    """AdbClient.watch_touches: tells our own taps from anybody else's."""

    def setUp(self):
        self.now = 2482452069  # ms; beyond 32 bits signed, as on the S20 FE
        self.touch = self.now - 60000
        self.noted_late = False  # our tap shows up only after the answer
        self.says = True
        self.done = []
        self.adb = AdbClient(serial="X")
        self.adb._screen_size = ScreenSize(1080, 2400)
        self.adb.required_app = app_focus.POGO_PACKAGE
        self.adb.shell = self.shell

    def shell(self, command, timeout=15):
        self.now += 400
        own = None
        if "input " in command:
            self.done.append(command.split("input ")[1].split(" &&")[0].split(";")[0])
            own = self.now - 20
            if not self.noted_late:
                self.touch = own
        out = ""
        if "dumpsys power" in command and self.says:
            out = (f"  lastUserActivityTime={self.touch} ({self.now - self.touch} ms ago)\n"
                   f"  lastUserActivityTimeNoChangeLights=1 ({self.now - 1} ms ago)\n")
        if own is not None:
            self.touch = own
        return out

    def test_our_own_input_is_not_somebody_else(self):
        for self.noted_late in (False, True):
            self.adb.watch_touches()
            self.adb.tap(1, 2)
            self.adb.check_untouched()
            self.adb.swipe(1, 2, 3, 4, 5)
            self.adb.back()
            self.adb.check_untouched()
        self.assertEqual(self.done, ["tap 1 2", "swipe 1 2 3 4 5", "keyevent KEYCODE_BACK"] * 2)

    def test_nothing_is_tapped_once_somebody_touched_the_screen(self):
        for app in (app_focus.POGO_PACKAGE, None):
            self.adb.required_app = app
            self.adb.watch_touches()
            self.adb.tap(1, 2)
            self.now += 2000
            self.touch = self.now
            self.done.clear()
            for act in (self.adb.check_untouched, self.adb.back, lambda: self.adb.tap(1, 2)):
                with self.assertRaises(PhoneTouchedError):
                    act()
            self.assertEqual(self.done, [])
            self.adb.watch_touches()  # forgiven
            self.adb.tap(1, 2)
            self.assertEqual(self.done, ["tap 1 2"])

    def test_a_touch_right_after_ours_is_noticed(self):
        self.adb.watch_touches()
        self.adb.tap(1, 2)
        self.touch = self.now + 50
        with self.assertRaises(PhoneTouchedError):
            self.adb.check_untouched()

    def test_not_watching_by_default(self):
        self.touch = self.now
        self.adb.check_untouched()
        self.adb.tap(1, 2)
        self.assertEqual(self.done, ["tap 1 2"])

    def test_a_phone_that_does_not_say_is_still_tapped(self):
        self.says = False
        self.adb.watch_touches()
        self.adb.check_untouched()
        self.adb.tap(1, 2)
        self.says = True
        self.adb.watch_touches()
        self.says = False
        self.adb.tap(1, 2)
        self.assertEqual(self.done, ["tap 1 2"] * 2)


class AppWaiterTests(unittest.TestCase):
    def waiter(self, phone, **kw):
        self.logs = []
        return AppWaiter(phone, self.logs.append, clock=phone.clock, sleep=phone.sleep, **kw)

    def test_waits_until_the_game_is_back_and_left_alone(self):
        phone = FakePhone()
        phone.focus = OTHER_APP
        start = phone.now

        def script():
            t = phone.now - start
            # The game shows for a moment between two launches, then for good
            # at 300s, with someone still touching it until 400s.
            phone.focus = POGO if 100 <= t < 105 or t >= 300 else OTHER_APP
            if 300 <= t < 400:
                phone.last_touch = phone.now
        phone.on_sleep = script
        took = self.waiter(phone).wait(AppNotInFrontError("gone"))
        self.assertGreaterEqual(took, 400 + app_focus.SETTLED_S)
        self.assertLess(took, 500)

    def test_gives_up_after_the_total_waiting_time(self):
        phone = FakePhone()
        phone.focus = OTHER_APP
        with self.assertRaises(AppNotInFrontError):
            self.waiter(phone, max_wait_s=600).wait(AppNotInFrontError("gone"))
        self.assertAlmostEqual(phone.now - 1000, 600, delta=10)

    def test_a_locked_phone_is_not_back(self):
        phone = FakePhone()
        phone.locked = True
        with self.assertRaises(AppNotInFrontError):
            self.waiter(phone, max_wait_s=600).wait(AppNotInFrontError("gone"))


class DeviceQueryTests(unittest.TestCase):
    def client(self, output):
        adb = AdbClient(serial="X")
        adb.shell = mock.Mock(side_effect=output if isinstance(output, Exception) else None,
                              return_value=output)
        return adb

    def test_touch_age_parses_real_output(self):
        # Android 17 (S25 Ultra) and 13 (S20 FE) differ only in indent.
        for indent in ("", "  "):
            out = (f"{indent}lastUserActivityTime=133008660 (6485 ms ago)\n"
                   f"{indent}lastUserActivityTimeNoChangeLights=131562673 (1257561 ms ago)\n")
            self.assertEqual(self.client(out).seconds_since_touch(), 6.485)

    def test_unreadable_is_none(self):
        for bad in ("", "garbage", AdbError("x")):
            self.assertIsNone(self.client(bad).seconds_since_touch())
        self.assertIsNone(self.client(AdbError("x")).focused_window())


if __name__ == "__main__":
    unittest.main()
