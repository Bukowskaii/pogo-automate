"""Tests for the transition/recovery control flow and the capture and
matching fast paths.

Everything here runs against fakes -- no device, no Tesseract, no
network -- because the behaviour being pinned down is precisely the
behaviour that's hard to reproduce on a real phone on purpose: a tap the
game swallowed, a swipe that didn't advance the card, a screen read one
frame too early. Those were previously only observable as a run that
stopped, and stdlib unittest keeps them runnable in the existing venv:

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, sheets_log  # noqa: E402
from src.adb_client import AdbClient, AdbError  # noqa: E402
from src.gift_state_machine import (  # noqa: E402
    NEXT_FRIEND_CHANGE_THRESHOLD,
    GiftStateMachine,
    TransitionError,
)
from src.navigator import Navigator  # noqa: E402
from src.template_matcher import _SCALE_HINTS, find, load_template  # noqa: E402

PROFILE = "1080x2400"
FIXTURES = Path(__file__).resolve().parent / "fixtures"


class FakeNav:
    """Stands in for Navigator. `current` is whatever screen the fake
    device is showing; tests move it around to script a scenario."""

    def __init__(self, current=None, frame=None, only_visible_when_swept=()):
        self.current = current
        self.frame = frame if frame is not None else np.zeros((2400, 1080, 3), np.uint8)
        self.captures = 0
        # Screens whose anchor this device renders at a non-native scale,
        # so only a scale-sweeping check can see them.
        self.only_visible_when_swept = set(only_visible_when_swept)
        self.sweeps = 0

    def capture(self):
        self.captures += 1
        return self.frame

    def identify(self, screenshot=None, **kwargs):
        return self.current

    card_over_map = False

    def map_is_dimmed(self, img):
        return self.card_over_map

    def identify_among(self, candidates, screenshot=None, scales=None):
        if scales is not None:
            self.sweeps += 1
        if self.current in self.only_visible_when_swept and scales is None:
            return None
        return self.current if self.current in candidates else None


class FakeAdb:
    def __init__(self):
        self.taps = []
        self.swipes = []
        self.shell_calls = []
        self.serial = "FAKE"
        self.locked = False

    def keyguard_showing(self):
        return self.locked

    def tap(self, x, y):
        self.taps.append((x, y))

    def swipe(self, *args):
        self.swipes.append(args)

    def shell(self, cmd, timeout=15):
        self.shell_calls.append(cmd)
        return ""

    def watch_touches(self):
        pass

    def check_untouched(self):
        pass


def make_sm(nav, verify_timeout=1.0):
    """Builds a GiftStateMachine around fakes, bypassing __init__ (which
    would otherwise go out to a real device for its resolution)."""
    sm = GiftStateMachine.__new__(GiftStateMachine)
    sm.adb = FakeAdb()
    sm.nav = nav
    sm.log = lambda msg: None
    sm.verify_timeout = verify_timeout
    sm.profile = PROFILE
    sm.had_gift_preview = None
    return sm


class VerifyLandedTests(unittest.TestCase):
    def test_returns_as_soon_as_the_screen_lands(self):
        nav = FakeNav("gift_picker")
        sm = make_sm(nav)
        self.assertEqual(sm._verify_landed("send_gift", {"gift_picker"}), "gift_picker")

    def test_reissues_a_swallowed_tap_and_then_succeeds(self):
        """The core transient: the tap was dropped mid-animation, so the
        app never left the screen it started on. Re-issuing is what turns
        this from a dead run into a blip."""
        nav = FakeNav("friend_detail")
        sm = make_sm(nav, verify_timeout=1.0)
        calls = []

        def reissue():
            calls.append(True)
            nav.current = "gift_picker"  # the second tap takes

        landed = sm._verify_landed(
            "send_gift", {"gift_picker"}, reissue=reissue, reissue_from={"friend_detail"}
        )
        self.assertEqual(landed, "gift_picker")
        self.assertEqual(len(calls), 1)

    def test_does_not_reissue_when_the_app_has_already_moved_on(self):
        """If we're no longer on the start screen, the tap DID register
        and something else is just slow -- tapping again would be acting
        on a screen we can't see."""
        nav = FakeNav("mystery_postcard")
        sm = make_sm(nav, verify_timeout=0.5)
        calls = []
        with self.assertRaises(TransitionError):
            sm._verify_landed(
                "send_gift", {"gift_picker"},
                reissue=lambda: calls.append(True), reissue_from={"friend_detail"},
            )
        self.assertEqual(calls, [])

    def test_reissues_at_most_once(self):
        nav = FakeNav("friend_detail")
        sm = make_sm(nav, verify_timeout=0.6)
        calls = []
        with self.assertRaises(TransitionError):
            sm._verify_landed(
                "send_gift", {"gift_picker"},
                reissue=lambda: calls.append(True), reissue_from={"friend_detail"},
            )
        self.assertEqual(len(calls), 1)

    def test_finds_a_screen_only_a_scale_sweep_can_see(self):
        """Regression: on the S25 Ultra, gift_picker's anchor scores 0.482
        at native scale and only matches at 1.05x. The plain per-poll
        check can never see it, so without a probing sweep in the loop
        send_gift burned its whole 20s budget and then failed with
        "landed on 'gift_picker' (expected one of ['gift_picker'])" --
        the error path's full identify() swept and found the very screen
        the loop had just failed to see."""
        nav = FakeNav("gift_picker", only_visible_when_swept={"gift_picker"})
        sm = make_sm(nav, verify_timeout=1.0)
        self.assertEqual(sm._verify_landed("send_gift", {"gift_picker"}), "gift_picker")
        self.assertGreaterEqual(nav.sweeps, 1)

    def test_plain_polls_do_not_sweep_when_the_screen_is_visible(self):
        """The sweep is a fallback, not the normal path -- paying it on
        every poll is the cost candidate-first identification exists to
        remove."""
        nav = FakeNav("gift_picker")
        sm = make_sm(nav, verify_timeout=1.0)
        sm._verify_landed("send_gift", {"gift_picker"})
        self.assertEqual(nav.sweeps, 0)

    def test_failure_names_the_screen_we_actually_ended_up_on(self):
        nav = FakeNav("mystery_postcard")
        sm = make_sm(nav, verify_timeout=0.3)
        with self.assertRaises(TransitionError) as caught:
            sm._verify_landed("skip_preview", {"friend_detail"})
        self.assertIn("mystery_postcard", str(caught.exception))

    def test_polls_rather_than_reading_once(self):
        """A screen that needs a moment to render must not be treated as
        a wrong screen."""
        nav = FakeNav(None)
        sm = make_sm(nav, verify_timeout=3.0)
        landed_at = time.time() + 0.4

        original = nav.identify_among

        def delayed(candidates, screenshot=None, scales=None):
            if time.time() >= landed_at:
                nav.current = "friend_detail"
            return original(candidates, screenshot, scales)

        nav.identify_among = delayed
        self.assertEqual(sm._verify_landed("skip_preview", {"friend_detail"}), "friend_detail")


class RequireStateTests(unittest.TestCase):
    def test_accepts_a_screen_that_settles_late(self):
        nav = FakeNav(None)
        sm = make_sm(nav)
        ready_at = time.time() + 0.3
        original = nav.identify_among

        def delayed(candidates, screenshot=None, scales=None):
            if time.time() >= ready_at:
                nav.current = "friends_list"
            return original(candidates, screenshot, scales)

        nav.identify_among = delayed
        self.assertEqual(sm._require_state("enter_first_friend", {"friends_list"}, settle_timeout=3), "friends_list")

    def test_rejects_a_genuinely_wrong_screen(self):
        sm = make_sm(FakeNav("overworld"))
        with self.assertRaises(TransitionError):
            sm._require_state("pick_first_gift", {"gift_picker"}, settle_timeout=0.3)


class NextFriendTests(unittest.TestCase):
    """next_friend can't trust the screen type alone -- friend_detail is
    both where it starts and where it lands -- so it compares the
    character-model area. These pin down what happens when that
    comparison says the card didn't move."""

    def _sm_with_frames(self, frames):
        nav = FakeNav("friend_detail")
        seq = list(frames)

        def capture():
            nav.captures += 1
            return seq[min(nav.captures - 1, len(seq) - 1)]

        nav.capture = capture
        sm = make_sm(nav, verify_timeout=0.5)
        return sm, nav

    @staticmethod
    def _frame(value):
        return np.full((2400, 1080, 3), value, np.uint8)

    def test_accepts_a_swipe_that_changed_the_friend(self):
        same, different = self._frame(10), self._frame(200)
        sm, _ = self._sm_with_frames([same, different])
        self.assertEqual(sm.next_friend(), "friend_detail")
        self.assertEqual(len(sm.adb.swipes), 1)

    def test_reswipes_when_the_card_did_not_advance(self):
        """A swipe the game dropped used to end the run outright."""
        stuck = self._frame(10)
        moved = self._frame(200)
        # 1st swipe: before + 3 unchanged samples. 2nd swipe: before, then moved.
        frames = [stuck, stuck, stuck, stuck, stuck, moved]
        sm, _ = self._sm_with_frames(frames)
        self.assertEqual(sm.next_friend(max_swipes=2), "friend_detail")
        self.assertEqual(len(sm.adb.swipes), 2)

    def test_gives_up_after_max_swipes(self):
        sm, _ = self._sm_with_frames([self._frame(10)])
        with self.assertRaises(TransitionError) as caught:
            sm.next_friend(max_swipes=2)
        self.assertEqual(len(sm.adb.swipes), 2)
        self.assertIn("same friend", str(caught.exception))

    def test_a_settling_frame_is_not_mistaken_for_a_failed_swipe(self):
        """The first post-swipe capture can still show the old friend;
        only an area that stays unchanged means the swipe was dropped."""
        old, new = self._frame(10), self._frame(200)
        sm, _ = self._sm_with_frames([old, old, new])
        self.assertEqual(sm.next_friend(), "friend_detail")
        self.assertEqual(len(sm.adb.swipes), 1)

    def test_change_threshold_actually_discriminates(self):
        sm = make_sm(FakeNav("friend_detail"))
        idle_pose = self._frame(10).copy()
        idle_pose[500:520, 500:520] = 12  # a tiny idle-animation shift
        self.assertLess(sm._character_model_diff(self._frame(10), idle_pose), NEXT_FRIEND_CHANGE_THRESHOLD)
        self.assertGreater(sm._character_model_diff(self._frame(10), self._frame(200)),
                           NEXT_FRIEND_CHANGE_THRESHOLD)


class WakeAndSettleTests(unittest.TestCase):
    def test_waits_for_the_app_to_redraw_after_a_wake(self):
        """A woken device is lit long before the game has redrawn.
        Returning at 'lit' made ensure_overworld read an unrecognized
        screen and kill the run on a phone that was simply asleep."""
        nav = FakeNav(None)
        sm = make_sm(nav)
        sm.POST_WAKE_SETTLE_TIMEOUT = 3
        frames = [np.zeros((2400, 1080, 3), np.uint8)]  # first read: screen off
        lit = np.full((2400, 1080, 3), 128, np.uint8)

        def capture():
            nav.captures += 1
            return frames.pop(0) if frames else lit

        nav.capture = capture
        ready_at = time.time() + 0.6

        def identify(screenshot=None, **kw):
            return "overworld" if time.time() >= ready_at else None

        nav.identify = identify
        self.assertTrue(sm.ensure_awake_and_unlocked())
        self.assertEqual(sm.adb.shell_calls, ["input keyevent KEYCODE_WAKEUP"])
        self.assertEqual(nav.identify(), "overworld")

    def test_no_wake_wait_when_the_screen_was_already_on(self):
        nav = FakeNav("overworld", frame=np.full((2400, 1080, 3), 128, np.uint8))
        sm = make_sm(nav)
        started = time.time()
        self.assertTrue(sm.ensure_awake_and_unlocked())
        self.assertLess(time.time() - started, 1.0)
        self.assertEqual(sm.adb.shell_calls, [])

    def test_transient_ambiguity_settles_instead_of_raising(self):
        """identify() raising on a cross-fade must not kill a recovery
        read -- it's the same 'not settled yet' as an unrecognized frame."""
        from src.navigator import NavigatorError
        nav = FakeNav(None)
        sm = make_sm(nav)
        calls = []

        def identify(screenshot=None, **kw):
            calls.append(True)
            if len(calls) < 3:
                raise NavigatorError("Ambiguous screen: matched ['gift_preview', 'friend_detail']")
            return "friend_detail"

        nav.identify = identify
        self.assertEqual(sm._settled_state(attempts=5, interval=0.05), "friend_detail")

    def test_swipes_past_a_lock_screen_the_os_reports(self):
        """The lock screen is mostly wallpaper, so the template scored
        0.34 against the real thing and the unlock swipe never fired --
        the phone just fell back asleep. Android's own keyguard flag is
        what this trusts now."""
        nav = FakeNav("overworld", frame=np.full((2400, 1080, 3), 128, np.uint8))
        sm = make_sm(nav)
        sm.adb.locked = True

        def swipe(*args):
            sm.adb.swipes.append(args)
            sm.adb.locked = False  # the swipe does unlock it -- confirmed live

        sm.adb.swipe = swipe
        self.assertTrue(sm.ensure_awake_and_unlocked())
        self.assertEqual(len(sm.adb.swipes), 1)

    def test_gives_up_rather_than_swiping_forever(self):
        nav = FakeNav("overworld", frame=np.full((2400, 1080, 3), 128, np.uint8))
        sm = make_sm(nav)
        sm.adb.locked = True  # never clears
        with self.assertRaises(TransitionError) as caught:
            sm.ensure_awake_and_unlocked(max_attempts=2)
        self.assertIn("lock screen", str(caught.exception))

    def test_falls_back_to_the_template_when_the_os_will_not_say(self):
        nav = FakeNav("overworld", frame=np.full((2400, 1080, 3), 128, np.uint8))
        sm = make_sm(nav)
        sm.adb.keyguard_showing = lambda: None  # e.g. an unparseable dumpsys
        # A flat grey frame matches no template, so this reads as unlocked
        # via the fallback rather than blowing up.
        self.assertTrue(sm.ensure_awake_and_unlocked())
        self.assertEqual(sm.adb.swipes, [])

    def test_an_unrecognized_screen_says_so(self):
        nav = FakeNav(None, frame=np.full((2400, 1080, 3), 128, np.uint8))
        sm = make_sm(nav)
        with self.assertRaises(TransitionError) as caught:
            sm.ensure_overworld()
        self.assertIn("isn't recognized", str(caught.exception))
        self.assertNotIn("back out of 'None'", str(caught.exception))

    def test_a_card_that_pops_up_after_the_map_was_reached(self):
        """Cards queue; the next one can beat open_profile to it."""
        nav = FakeNav(None, frame=np.full((2400, 1080, 3), 128, np.uint8))
        sm = make_sm(nav)
        sm._require_state = lambda action, ok, real=sm._require_state: real(action, ok, settle_timeout=0.1)

        def tap(x, y):
            sm.adb.taps.append((x, y))
            nav.current = "overworld" if nav.current is None else "friends_list"
        sm.adb.tap = tap
        sm._tap_point = lambda name: tap(1, 1)
        match = mock.Mock(center=(540, 2176), score=0.9)
        with mock.patch("src.gift_state_machine.find_close_button", lambda img: match):
            self.assertEqual(sm.open_profile(), "friends_list")
        self.assertEqual(sm.adb.taps, [(540, 2176), (1, 1)])

    def test_a_card_over_the_map_is_closed_with_back(self):
        nav = FakeNav(None, frame=np.full((2400, 1080, 3), 128, np.uint8))
        nav.card_over_map = True
        sm = make_sm(nav)
        presses = []

        def back():
            presses.append(True)
            nav.current, nav.card_over_map = "overworld", False
        sm.adb.back = back
        self.assertEqual(sm.ensure_overworld(), "overworld")
        self.assertEqual(len(presses), 1)
        self.assertEqual(sm.adb.taps, [])

    def test_warnings_are_acknowledged(self):
        for screen in ("safety_warning", "weather_warning"):
            nav = FakeNav(screen, frame=np.full((2400, 1080, 3), 128, np.uint8))
            sm = make_sm(nav)
            tapped = []

            def tap(name, **kw):
                tapped.append(name)
                nav.current = "overworld"
                return True
            sm._tap_template = tap
            self.assertEqual(sm.ensure_overworld(), "overworld")
            self.assertEqual(tapped, [f"{screen}_ok"])

    def test_eggs_ready_to_hatch_are_hatched(self):
        nav = FakeNav("eggs_ready", frame=np.full((2400, 1080, 3), 128, np.uint8))
        sm = make_sm(nav)
        hatched = []

        def hatch(adb, nav_, log):
            hatched.append(True)
            nav.current = "overworld"
        with mock.patch("src.gift_state_machine.hatch_eggs", hatch):
            self.assertEqual(sm.ensure_overworld(), "overworld")
        self.assertEqual(len(hatched), 1)


class BlockingOverlayTests(unittest.TestCase):
    """A pending Remote Trade Request covers the friend card without
    changing what identify() reports, so every read off that card is
    wrong until it's cleared."""

    def _sm(self, overlays, screen="friend_detail"):
        """overlays: list popped one per detection call, None = clear."""
        sm = make_sm(FakeNav(screen))
        seq = list(overlays)
        sm._OVERLAY_DETECTORS = {screen: lambda self_, img: seq.pop(0) if seq else None}
        sm._tap_template = lambda name, **kw: sm.adb.taps.append(name) or True
        return sm

    def test_no_overlay_means_no_tap(self):
        """The dismiss button and friend_detail's own close button are
        the same control, so tapping speculatively would close the
        friend."""
        sm = self._sm([None])
        self.assertFalse(sm.dismiss_blocking_overlay())
        self.assertEqual(sm.adb.taps, [])

    def test_dismisses_once_and_stops(self):
        sm = self._sm(["overlay_remote_trade_request", None])
        self.assertTrue(sm.dismiss_blocking_overlay())
        self.assertEqual(sm.adb.taps, ["close_x_icon_solid"])

    def test_raises_if_the_close_button_is_not_matchable(self):
        sm = self._sm(["overlay_remote_trade_request"])
        sm._tap_template = lambda name, **kw: False
        with self.assertRaises(TransitionError) as caught:
            sm.dismiss_blocking_overlay()
        self.assertIn("close button", str(caught.exception))
        self.assertEqual(sm.adb.taps, [])

    def test_raises_if_dismissing_left_the_friend_card(self):
        sm = self._sm(["overlay_remote_trade_request", None])
        sm.nav.current = "friends_list"
        with self.assertRaises(TransitionError) as caught:
            sm.dismiss_blocking_overlay()
        self.assertIn("other than friend_detail", str(caught.exception))

    def test_gives_up_if_it_will_not_clear(self):
        sm = self._sm(["overlay_remote_trade_request"] * 6)
        with self.assertRaises(TransitionError) as caught:
            sm.dismiss_blocking_overlay(max_attempts=2)
        self.assertIn("still up", str(caught.exception))
        self.assertEqual(len(sm.adb.taps), 2)

    def test_skip_preview_clears_it_on_the_way_through(self):
        """skip_preview is the one step every friend passes through
        before being read, which is why the hook lives there."""
        sm = make_sm(FakeNav("friend_detail"))
        called = []
        sm.dismiss_blocking_overlay = lambda: called.append(True)
        sm.skip_preview()
        self.assertEqual(len(called), 1)

    def test_detects_the_real_thing_on_a_friend_card(self):
        import cv2
        from src.gift_state_machine import GiftStateMachine
        up = cv2.imread(str(FIXTURES / "friend_detail_1080x2340_trade_overlay.png"))
        clear = cv2.imread(str(FIXTURES / "friend_detail_1080x2340_overlay_cleared.png"))
        self.assertEqual(GiftStateMachine._detect_card_overlay(GiftStateMachine, up),
                         "overlay_remote_trade_request")
        self.assertIsNone(GiftStateMachine._detect_card_overlay(GiftStateMachine, clear))

    # test_the_overlay_is_what_makes_the_card_unreadable was removed
    # 2026-11-06: its fixtures are the pre-update card layout, which the
    # friend_detail readers no longer target. The measured before/after
    # values are kept in GiftStateMachine.BLOCKING_OVERLAYS' comment;
    # the new layout's readers are covered by test_friend_detail_layout.

    def test_detects_the_real_thing_on_the_friends_list(self):
        import cv2
        from src.gift_state_machine import GiftStateMachine as G
        up = cv2.imread(str(FIXTURES / "friends_list_1080x2340_trade_overlay.png"))
        normal = cv2.imread(str(FIXTURES / "friends_list_1080x2340_normal.png"))
        self.assertIsNotNone(G._detect_dimmed_list(G, up))
        self.assertIsNone(G._detect_dimmed_list(G, normal))

    def test_a_covered_list_parses_into_rows_that_are_not_rows(self):
        """Why the dim check is needed at all -- the parse doesn't fail,
        it succeeds and returns nonsense."""
        import cv2
        from src import friends_list_parser as flp
        up = cv2.imread(str(FIXTURES / "friends_list_1080x2340_trade_overlay.png"))
        normal = cv2.imread(str(FIXTURES / "friends_list_1080x2340_normal.png"))
        self.assertIsNotNone(flp.unreadable_reason(flp.plausible_rows(flp.row_bounds(up))))
        self.assertIsNone(flp.unreadable_reason(flp.plausible_rows(flp.row_bounds(normal))))

    def test_a_readable_list_is_never_treated_as_covered(self):
        """The invariant that keeps the dismiss tap safe: if a capture
        parses into row-shaped rows, we must not tap anything on it."""
        import cv2
        from src import friends_list_parser as flp
        from src.gift_state_machine import GiftStateMachine as G
        corpus = sorted(config.SCREENSHOTS_DIR.glob("scan_*/scroll_*.png"))
        if len(corpus) < 50:
            self.skipTest("no saved scan captures to check against")

        def covered(p):
            img = cv2.imread(str(p))
            if img is None or flp.unreadable_reason(flp.plausible_rows(flp.row_bounds(img))):
                return None  # already rejected by the structural guard
            return G._detect_dimmed_list(G, img)
        with ThreadPoolExecutor(6) as pool:  # hundreds of captures
            for p, reason in zip(corpus, pool.map(covered, corpus)):
                self.assertIsNone(reason, f"{p.parent.name}/{p.name} parses fine but reads as covered")

    def test_dismissal_dispatches_per_screen(self):
        sm = self._sm([None])
        sm._OVERLAY_DETECTORS = {"friends_list": lambda self_, img: None}
        self.assertFalse(sm.dismiss_blocking_overlay("friends_list"))

    def test_overlay_anchor_does_not_fire_on_ordinary_screens(self):
        """A false positive here closes the friend instead of an
        overlay, so the margin matters more than the hit."""
        import cv2
        from src.template_matcher import find
        corpus = sorted(config.SCREENSHOTS_DIR.glob("scan_*/scroll_*.png"))
        if len(corpus) < 50:
            self.skipTest("no saved scan captures to check against")
        worst = max(find(cv2.imread(str(p)), "overlay_remote_trade_request",
                         threshold=0.0).score for p in corpus)
        self.assertLess(worst, 0.6, "overlay anchor is too close to firing on a friends list")


class TintedRowTests(unittest.TestCase):
    """A raid invite and a remote trade request are the same colour but
    demand opposite responses: an invite clears within 120s and is worth
    waiting out, a trade request runs for ~46 hours and never will be."""

    def setUp(self):
        import cv2
        self.cv2 = cv2
        self.trade = cv2.imread(str(FIXTURES / "friends_list_1080x2340_trade_request_row.png"))
        self.raid = cv2.imread(str(FIXTURES / "friends_list_1080x2340_raid_invite_row.png"))
        self.normal = cv2.imread(str(FIXTURES / "friends_list_1080x2340_normal.png"))

    def test_both_look_identical_by_colour(self):
        """Why classification is needed at all."""
        from src import friends_list_parser as flp
        import numpy as np
        for img in (self.trade, self.raid):
            band = flp.tinted_bands(img)[0]
            median = float(np.median(img[band[0]:band[1], 300:1050, 0]))
            self.assertLess(median, flp.TINTED_ROW_MAX_BLUE)

    def test_a_trade_request_is_told_apart_from_an_invite(self):
        from src import friends_list_parser as flp
        self.assertEqual(
            [flp.classify_tinted_band(self.trade, b) for b in flp.tinted_bands(self.trade)],
            ["trade_request"])
        self.assertEqual(
            [flp.classify_tinted_band(self.raid, b) for b in flp.tinted_bands(self.raid)],
            ["raid_invite"])

    def test_a_normal_list_has_no_tinted_rows(self):
        from src import friends_list_parser as flp
        self.assertEqual(flp.tinted_bands(self.normal), [])

    def test_the_scanner_waits_for_an_invite_but_not_for_a_trade_request(self):
        from tools.scan_friends import _classify_tinted_rows
        quiet = lambda _m: None
        trade_bands, wait_bands = _classify_tinted_rows(self.trade, quiet)
        self.assertTrue(trade_bands)
        self.assertFalse(wait_bands, "a trade request must not trigger the 130s invite wait")
        _, wait_bands = _classify_tinted_rows(self.raid, quiet)
        self.assertTrue(wait_bands, "a raid invite must still be waited out")

    def test_a_trade_banner_costs_only_its_own_rows(self):
        """The banner and the row it distorts are dropped; the friends
        below it are still recorded."""
        from src import friends_list_parser as flp
        from tools.scan_friends import _classify_tinted_rows, _rows_overlapping
        trade_bands, _ = _classify_tinted_rows(self.trade, lambda _m: None)
        bounds = flp.row_bounds(self.trade)
        usable = flp.plausible_rows(
            [b for i, b in enumerate(bounds) if i not in _rows_overlapping(bounds, trade_bands)])
        self.assertIsNone(flp.unreadable_reason(usable))
        self.assertEqual(len(usable), 3, f"expected 3 clean rows, got heights "
                                         f"{[b[1] - b[0] for b in usable]}")

    def test_the_distorted_neighbour_is_dropped_on_height(self):
        from src import friends_list_parser as flp
        heights = [b[1] - b[0] for b in flp.row_bounds(self.trade)]
        self.assertIn(447, heights, "fixture should still contain the distorted 447px row")
        self.assertNotIn(447, [b[1] - b[0] for b in flp.plausible_rows(flp.row_bounds(self.trade))])

    def test_the_height_band_barely_touches_real_rows(self):
        """The band must reject distortion without discarding legitimate
        two-line rows. The Friend Requests banner is not a friend's row (it
        stays pinned for a whole scan while requests are waiting), so
        rejecting it doesn't count."""
        from src import friends_list_parser as flp
        from tools.scan_friends import _rows_overlapping
        corpus = sorted(config.SCREENSHOTS_DIR.glob("scan_*/scroll_*.png"))
        if len(corpus) < 50:
            self.skipTest("no saved scan captures to check against")
        total = dropped = 0
        for path in corpus:
            img = self.cv2.imread(str(path))
            if img is None:
                continue
            bounds = flp.row_bounds(img)
            banner = [b for b in flp.tinted_bands(img)
                      if flp.classify_tinted_band(img, b) == "friend_requests"]
            skip = _rows_overlapping(bounds, banner)
            bounds = [b for i, b in enumerate(bounds) if i not in skip]
            total += len(bounds)
            dropped += len(bounds) - len(flp.plausible_rows(bounds))
        self.assertLess(dropped / max(total, 1), 0.02,
                        f"height band rejects {dropped}/{total} rows -- too aggressive")


class BackToFriendDetailTests(unittest.TestCase):
    def test_already_there_is_a_no_op(self):
        sm = make_sm(FakeNav("friend_detail"))
        self.assertTrue(sm.back_to_friend_detail())

    def test_unwinds_from_the_gift_picker(self):
        nav = FakeNav("gift_picker")
        sm = make_sm(nav)
        sm._tap_template = lambda name, **kw: (setattr(nav, "current", "friend_detail"), True)[1]
        self.assertTrue(sm.back_to_friend_detail())

    def test_reports_failure_instead_of_flailing_on_an_unknown_screen(self):
        sm = make_sm(FakeNav("mystery_postcard"))
        self.assertFalse(sm.back_to_friend_detail())


class IdentifyAmongTests(unittest.TestCase):
    def test_narrows_the_question_to_the_candidates(self):
        nav = Navigator(adb=None, log=lambda m: None)
        nav.matches = lambda img, name, scales=None: name == "gift_picker"
        img = np.zeros((10, 10, 3), np.uint8)
        self.assertEqual(nav.identify_among(["gift_picker", "friend_detail"], screenshot=img), "gift_picker")
        self.assertIsNone(nav.identify_among(["friend_detail"], screenshot=img))

    def test_a_cross_fade_matching_two_screens_reads_as_not_yet(self):
        """Two anchors satisfied at once is a mid-transition frame, not an
        answer -- the caller polls again rather than crashing, which is
        what the old ambiguity path did."""
        nav = Navigator(adb=None, log=lambda m: None)
        nav.matches = lambda img, name, scales=None: True
        img = np.zeros((10, 10, 3), np.uint8)
        self.assertIsNone(nav.identify_among(["gift_preview", "friend_detail"], screenshot=img))


class ScaleHintTests(unittest.TestCase):
    """The learned-scale cache is what stops a device whose UI renders at
    a non-native size from paying a full scale sweep on every single
    poll -- the direct cause of the most common crash in logs/."""

    def setUp(self):
        import tempfile
        from src import template_matcher

        # find() persists learned hints, so without redirecting the cache
        # these tests would write their synthetic scales into the real
        # data/template_scales.json -- which they did once, inventing a
        # hint for a device/scale combination that had never been seen.
        tmp = Path(tempfile.mkdtemp()) / "template_scales.json"
        self.addCleanup(lambda: tmp.exists() and tmp.unlink())
        original_path, original_loaded = template_matcher._hints_path, template_matcher._hints_loaded
        template_matcher._hints_path = lambda: tmp
        template_matcher._hints_loaded = True  # don't read the real cache either
        self.addCleanup(setattr, template_matcher, "_hints_path", original_path)
        self.addCleanup(setattr, template_matcher, "_hints_loaded", original_loaded)

        # Restore the dict's CONTENTS, not just empty it. _SCALE_HINTS is
        # process-global and find() writes it through to disk, so leaving
        # it cleared let a later save persist the emptied version over the
        # real cache -- which is exactly what happened the first time.
        snapshot = dict(_SCALE_HINTS)

        def restore():
            _SCALE_HINTS.clear()
            _SCALE_HINTS.update(snapshot)

        self.addCleanup(restore)
        _SCALE_HINTS.clear()
        self.template = load_template("which_gift_header")

    def _scene(self, scale):
        import cv2
        scaled = cv2.resize(self.template, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        scene = np.zeros((2400, 1080, 3), np.uint8)
        h, w = scaled.shape[:2]
        scene[300:300 + h, 100:100 + w] = scaled
        return scene

    def test_native_scale_needs_no_hint(self):
        self.assertIsNotNone(find(self._scene(1.0), "which_gift_header"))
        self.assertEqual(_SCALE_HINTS, {})

    def test_a_sweep_learns_the_scale_and_a_later_plain_call_reuses_it(self):
        from src.template_matcher import SCALE_SEARCH
        scene = self._scene(1.05)

        # Native-only, no hint yet: this is the miss that used to force a
        # sweep on every poll for the whole run.
        self.assertIsNone(find(scene, "which_gift_header"))

        self.assertIsNotNone(find(scene, "which_gift_header", scales=SCALE_SEARCH))
        self.assertEqual(_SCALE_HINTS[("which_gift_header", scene.shape[:2])], 1.05)

        # Same call as the first one, now answered without a sweep.
        self.assertIsNotNone(find(scene, "which_gift_header"))

    def test_hints_are_kept_per_device_frame_size(self):
        from src.template_matcher import SCALE_SEARCH
        scene = self._scene(1.05)
        find(scene, "which_gift_header", scales=SCALE_SEARCH)
        other_device = np.zeros((2340, 1080, 3), np.uint8)
        self.assertNotIn(("which_gift_header", other_device.shape[:2]), _SCALE_HINTS)

    def test_a_stale_hint_is_dropped_once_native_works(self):
        from src.template_matcher import SCALE_SEARCH
        scaled_scene = self._scene(1.05)
        find(scaled_scene, "which_gift_header", scales=SCALE_SEARCH)
        native_scene = self._scene(1.0)
        # Same frame size, template now rendering at native scale again.
        self.assertEqual(native_scene.shape, scaled_scene.shape)
        self.assertIsNotNone(find(native_scene, "which_gift_header"))
        self.assertNotIn(("which_gift_header", native_scene.shape[:2]), _SCALE_HINTS)


class RawScreencapTests(unittest.TestCase):
    """The fast capture path reinterprets a raw framebuffer, so it has to
    be strict about headers rather than trusting the byte count."""

    def setUp(self):
        # The frames here are tiny; scaling them is ScreenSizeTests' business.
        p = mock.patch.object(AdbClient, "_to_base", lambda self, frame: frame)
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def _buffer(width, height, header_words, fmt=1):
        header = np.array([width, height, fmt] + [0] * (header_words - 3), dtype=np.uint32).tobytes()
        pixels = np.random.randint(0, 255, (height, width, 4), dtype=np.uint8)
        return header + pixels.tobytes(), pixels

    def test_decodes_a_modern_16_byte_header(self):
        raw, pixels = self._buffer(40, 30, header_words=4)
        img = AdbClient()._decode_raw_screencap(raw)
        self.assertEqual(img.shape, (30, 40, 3))
        np.testing.assert_array_equal(img[:, :, 2], pixels[:, :, 0])  # R lands in BGR's blue-index slot

    def test_decodes_a_legacy_12_byte_header(self):
        raw, _ = self._buffer(40, 30, header_words=3)
        self.assertEqual(AdbClient()._decode_raw_screencap(raw).shape, (30, 40, 3))

    def test_rejects_a_truncated_frame(self):
        raw, _ = self._buffer(40, 30, header_words=4)
        with self.assertRaises(AdbError):
            AdbClient()._decode_raw_screencap(raw[:-500])

    def test_rejects_a_pixel_format_it_cannot_reinterpret(self):
        raw, _ = self._buffer(40, 30, header_words=4, fmt=4)
        with self.assertRaises(AdbError):
            AdbClient()._decode_raw_screencap(raw)

    def test_a_transient_hiccup_is_retried_not_fatal(self):
        """One dropped frame out of the hundreds a run takes used to end
        the run -- confirmed live, on a phone that was connected and
        capturing fine seconds later."""
        adb = AdbClient()
        adb._CAPTURE_RETRY_DELAY = 0.01
        calls = []

        def flaky(mode):
            calls.append(mode)
            if len(calls) == 1:
                raise AdbError("`adb exec-out screencap` exited 1 with no error output")
            return np.zeros((4, 4, 3), np.uint8)

        adb._capture_via = flaky
        self.assertEqual(adb.screencap_bgr().shape, (4, 4, 3))
        self.assertGreaterEqual(len(calls), 2)

    def test_reports_everything_it_tried_when_it_really_cannot_capture(self):
        adb = AdbClient()
        adb._CAPTURE_RETRY_DELAY = 0.01

        def dead(mode):
            raise AdbError(f"{mode} is dead")

        adb._capture_via = dead
        with self.assertRaises(AdbError) as caught:
            adb.screencap_bgr()
        message = str(caught.exception)
        for mode in AdbClient._CAPTURE_MODES:
            self.assertIn(mode, message)
        self.assertNotIn("last error: \n", message)

    def test_a_pinned_transport_unpins_after_failing(self):
        """Otherwise a pinned mode that breaks mid-run is retried forever
        and the other transports are never reconsidered."""
        adb = AdbClient()
        adb._CAPTURE_RETRY_DELAY = 0.01
        adb._capture_mode = "gzip"
        tried = []

        def only_png_works(mode):
            tried.append(mode)
            if mode != "png":
                raise AdbError(f"{mode} broke")
            return np.zeros((4, 4, 3), np.uint8)

        adb._capture_via = only_png_works
        self.assertEqual(adb.screencap_bgr().shape, (4, 4, 3))
        self.assertEqual(adb._capture_mode, "png")
        self.assertIn("raw", tried)

    def test_adb_errors_are_never_blank(self):
        adb = AdbClient()

        class Result:
            returncode = 1
            stdout = b""
            stderr = b""

        import subprocess as sp
        original = sp.run
        sp.run = lambda *a, **kw: Result()
        self.addCleanup(setattr, sp, "run", original)
        with self.assertRaises(AdbError) as caught:
            adb._run(["exec-out", "screencap"])
        self.assertIn("screencap", str(caught.exception))
        self.assertIn("exited 1", str(caught.exception))

    def test_falls_back_when_the_fast_transport_fails(self):
        adb = AdbClient()
        attempted = []

        def fake_run(args, timeout=15, binary=False):
            attempted.append(args[1])
            if "gzip" in args[1] or args[1] == "screencap":
                raise AdbError("nope")
            raise AssertionError("unexpected call")

        adb._run = fake_run
        adb.screencap_png = lambda: _one_pixel_png()
        img = adb.screencap_bgr()
        self.assertEqual(adb._capture_mode, "png")
        self.assertEqual(img.shape[:2], (1, 1))
        # And the chosen mode sticks, so later frames skip the dead ones.
        attempted.clear()
        adb.screencap_bgr()
        self.assertEqual(attempted, [])


def _one_pixel_png():
    import cv2
    return cv2.imencode(".png", np.zeros((1, 1, 3), np.uint8))[1].tobytes()


class SheetsLogTests(unittest.TestCase):
    """Sheets mirroring is explicitly best-effort and must never hold up
    a run -- including now that it happens off-thread."""

    def test_log_row_returns_without_waiting_for_the_post(self):
        posted = []
        released = __import__("threading").Event()

        def slow_post(req, timeout=None):
            released.wait(5)
            posted.append(req)

        import urllib.request
        original = urllib.request.urlopen
        urllib.request.urlopen = slow_post
        self.addCleanup(setattr, urllib.request, "urlopen", original)

        # Whether or not this machine has one set up in .env.
        self.addCleanup(setattr, config, "SHEETS_WEBHOOK_URL", config.SHEETS_WEBHOOK_URL)
        config.SHEETS_WEBHOOK_URL = "https://example.invalid/hook"
        started = time.time()
        sheets_log.log_row({"friend": "someone"}, log=lambda m: None)
        elapsed = time.time() - started
        released.set()
        sheets_log.flush(timeout=10)
        self.assertLess(elapsed, 0.5, "log_row blocked the caller on the network round trip")
        self.assertEqual(len(posted), 1)


class VerifySendTests(unittest.TestCase):
    def verify(self, *states):
        from src import color_probe
        looks = iter(states)
        sm = make_sm(FakeNav("friend_detail"))
        with mock.patch.object(color_probe, "send_gift_state", lambda img, profile: next(looks, states[-1])), \
                mock.patch("src.gift_state_machine.time.sleep"):
            return sm.verify_send_succeeded()

    def test_grey_has_to_last(self):
        self.assertTrue(self.verify("disabled"))
        self.assertTrue(self.verify("active", "active", "disabled"))
        # Not sent: grey only while the button was still fading in.
        self.assertFalse(self.verify("disabled", "active"))
        self.assertFalse(self.verify("disabled", "disabled", "active"))
        self.assertFalse(self.verify("active"))


class ScanRestartTests(unittest.TestCase):
    """A list 30 screens long, left at screen 20 during an invite wait."""

    def test_leaving_the_list_during_an_invite_wait_is_not_a_jump_backwards(self):
        from tools import scan_friends as sf
        pos, invites, checked, recorded = [0], [20], [], []
        sm = make_sm(FakeNav("friends_list"))
        states = ["friends_list"]
        sm.ensure_overworld = sm.open_profile = lambda: None
        sm.dismiss_blocking_overlay = lambda screen: False

        def open_friends():
            pos[0], states[0] = 0, "friends_list"
        sm.open_friends = open_friends

        def tinted(img, log):
            return ([], [(0, 200)]) if invites and pos[0] == invites[0] else ([], [])

        def wait(nav, log):
            invites.pop()
            states[0] = "overworld"
        adb = sm.adb
        adb.screen_size = lambda: mock.Mock(height=2400)
        adb.swipe = lambda *a: pos.__setitem__(0, min(pos[0] + 1, 30))
        rows = lambda img, usable: [dict.fromkeys(
            ("lucky_friend", "online", "gift_from_them", "gift_pending_from_me", "hearts_relative_fill"), 0)
            | {"name": f"friend{pos[0] + i}"} for i in range(3)]
        bounds = [(0, 340), (340, 680), (680, 1020)]
        parser = sf.friends_list_parser
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(type(sm), "state", property(lambda self: states[0])), \
                mock.patch.object(sf, "GiftStateMachine", lambda adb, log: sm), \
                mock.patch.object(sf, "_classify_tinted_rows", tinted), \
                mock.patch.object(sf, "_wait_for_invites_to_clear", wait), \
                mock.patch.object(sf.accounts, "check_still_on", lambda name, *a, **k: checked.append(name)), \
                mock.patch.object(sf.roster_history, "record_row", lambda row, **k: recorded.append(row["name"])), \
                mock.patch.object(sf.sheets_log, "flush"), \
                mock.patch.object(parser, "row_bounds", lambda img: bounds), \
                mock.patch.object(parser, "parse_rows", rows), \
                mock.patch.object(sf.time, "sleep"), mock.patch.object(sf.cv2, "imwrite"):
            sf.scan(adb, lambda m: None, debug_dir=Path(tmp), account="Marigoldii")
        self.assertEqual(sorted(recorded), sorted(f"friend{i}" for i in range(33)))
        self.assertEqual(checked, ["Marigoldii"])


class FlowRetryTests(unittest.TestCase):
    """A transient failure partway through one friend should cost that
    friend a retry, not end the run -- and must never turn into a second
    gift for someone who already got one."""

    def _flow(self, max_recoveries=config.MAX_TRANSIENT_RECOVERIES_PER_RUN):
        from flows.gifts import SendGiftFlow
        flow = SendGiftFlow.__new__(SendGiftFlow)
        flow.adb = FakeAdb()
        flow.log = lambda msg: None
        flow.dry_run = False
        flow.track_history = False
        flow.max_friends = None
        flow.actions_taken = 0
        flow.started_at = time.monotonic()
        flow.account_name = None
        flow.max_recoveries = max_recoveries
        flow.recoveries_used = 0
        flow.recheck_account = False
        flow.confirming = None
        flow.sm = make_sm(FakeNav("friend_detail"))
        self.shots = []
        flow.save_failure_shot = lambda: self.shots.append(flow.sm.nav.current)
        return flow

    def test_retries_the_friend_after_backing_out(self):
        flow = self._flow()
        attempts = []

        def flaky():
            attempts.append(True)
            if len(attempts) == 1:
                raise TransitionError("swallowed tap")
            return True

        flow.process_current_friend = flaky
        # The screenshot has to come before the taps that clear the evidence.
        flow.sm.back_to_friend_detail = lambda: self.assertEqual(len(self.shots), 1) or True
        self.assertTrue(flow.process_current_friend_with_retry())
        self.assertEqual(len(attempts), 2)
        self.assertEqual(flow.recoveries_used, 1)

    def _confirm_times_out(self, icon_after):
        """A send whose confirm never shows its result, retried with SEND
        GIFT then reading `icon_after`. Returns (result, recorded sends)."""
        flow = self._flow()
        flow._delay = lambda: None
        recorded = []
        flow._record_history = lambda name, sent, status: recorded.append(sent)
        opened = iter(["gift_picker", "friend_detail" if icon_after == "disabled" else "gift_picker"])
        confirms = iter([TransitionError("After 'confirm_send', landed on 'gift_send_confirm'"), None])

        def confirm():
            result = next(confirms)
            if result:
                raise result
        flow.sm.skip_preview = lambda: None
        flow.sm.send_gift = lambda: next(opened)
        flow.sm.pick_first_gift = lambda: None
        flow.sm.confirm_send = confirm
        flow.sm.verify_send_succeeded = lambda: True
        flow.sm.back_to_friend_detail = lambda: True
        return flow.process_current_friend_with_retry(), recorded, flow

    def test_a_gift_that_went_out_after_all_is_recorded_as_sent(self):
        result, recorded, flow = self._confirm_times_out("disabled")
        self.assertEqual((result, recorded), (True, [True]))
        # and the next friend, who really is disabled, is still a skip
        flow.sm.send_gift = lambda: "friend_detail"
        self.assertFalse(flow.process_current_friend_with_retry())
        self.assertEqual(recorded, [True, False])

    def test_a_gift_that_did_not_go_out_is_sent_once(self):
        self.assertEqual(self._confirm_times_out("active")[:2], (True, [True]))

    def _first_friend(self, flow, steps):
        for name in ("ensure_overworld", "open_profile", "open_friends", "ensure_gift_sort", "enter_first_friend"):
            setattr(flow.sm, name, lambda name=name: steps.append(name))
        flow.sm.everyone_has_a_gift = lambda: False
        flow.sm.dismiss_blocking_overlay = lambda screen: steps.append(f"clear {screen}")
        flow._delay = lambda: None

    def test_a_modal_over_the_list_is_cleared_before_each_use_of_it(self):
        flow, steps = self._flow(), []
        self._first_friend(flow, steps)
        self.assertTrue(flow._go_to_first_friend())
        self.assertEqual(steps, ["ensure_overworld", "open_profile", "open_friends", "clear friends_list",
                                 "ensure_gift_sort", "clear friends_list", "enter_first_friend"])

    def test_the_account_is_checked_again_after_an_interruption(self):
        from src import accounts
        flow, steps = self._flow(), []
        self._first_friend(flow, steps)
        flow.track_history, flow.account_name = True, "Marigoldii"
        with mock.patch.object(accounts, "check_still_on") as check:
            flow._go_to_first_friend()
            check.assert_not_called()
            flow.recheck_account = True
            flow._go_to_first_friend()
            flow._go_to_first_friend()
            self.assertEqual(check.call_count, 1)
            flow.recheck_account, check.side_effect = True, accounts.AccountNotConfirmed("other")
            steps.clear()
            with self.assertRaises(accounts.AccountNotConfirmed):
                flow._go_to_first_friend()
        self.assertEqual(steps, ["ensure_overworld"])

    def test_gives_up_once_the_run_budget_is_spent(self):
        flow = self._flow(max_recoveries=1)
        flow.sm.back_to_friend_detail = lambda: True

        def always_fails():
            raise TransitionError("still broken")

        flow.process_current_friend = always_fails
        with self.assertRaises(TransitionError):
            flow.process_current_friend_with_retry()  # spends the one recovery
        self.assertEqual(flow.recoveries_used, 1)
        with self.assertRaises(TransitionError):
            flow.process_current_friend_with_retry()  # no budget left, straight through
        self.assertEqual(flow.recoveries_used, 1)

    def test_run_ends_on_the_overworld(self):
        """The GO Plus watchdog only acts when it can confirm it's on
        overworld, so a run that ends parked on a friend card leaves it
        inert."""
        flow = self._flow()
        flow.max_friends = 1
        flow.process_current_friend = lambda: True
        calls = []
        flow.sm.ensure_overworld = lambda: calls.append(True)
        flow.run(resume=True)
        self.assertEqual(len(calls), 1)

    def test_a_failed_walk_back_does_not_fail_a_successful_run(self):
        flow = self._flow()
        flow.max_friends = 1
        flow.process_current_friend = lambda: True

        def boom():
            raise TransitionError("stuck on something unmapped")

        flow.sm.ensure_overworld = boom
        self.assertEqual(flow.run(resume=True), 1)  # still reports the gift it sent

    def test_pauses_for_another_app_then_starts_from_the_first_friend(self):
        """Another app opening mid-friend costs no recovery, records
        nothing for that friend, and doesn't end the run."""
        from src.adb_client import AppNotInFrontError
        flow = self._flow()
        flow.max_friends = 3
        log = []
        results = iter([True, AppNotInFrontError("gone"), True, True])

        def friend():
            result = next(results)
            if isinstance(result, Exception):
                raise result
            log.append("sent")
            return result

        class Waiter:
            def wait(self, exc):
                log.append("waited")
                return 5
        flow.app_waiter = Waiter()
        flow.process_current_friend = friend
        flow._delay = lambda: None
        flow.sm.next_friend = lambda: None
        flow._go_to_first_friend = lambda: log.append("top")
        flow.sm.ensure_overworld = lambda: None
        self.assertEqual(flow.run(), 3)
        self.assertEqual(log, ["top", "sent", "waited", "top", "sent", "sent"])
        self.assertTrue(flow.recheck_account)
        self.assertEqual(flow.recoveries_used, 0)
        self.assertEqual(self.shots, [])

    def _touched_run(self, **steps):
        """Runs a flow where somebody touches the phone once, at the first
        step that looks for it. Returns (flow, recorded history, waits)."""
        from src.adb_client import PhoneTouchedError
        flow = self._flow()
        flow._delay = lambda: None
        flow.max_friends = 1
        flow.track_history = True
        touched, recorded, waits = [True], [], []

        def check():
            if touched:
                raise PhoneTouchedError("somebody touched the screen")

        class Waiter:
            def wait(self, exc):
                waits.append(type(exc).__name__)
                touched.clear()
                return 5
        flow.adb.check_untouched = check
        flow.app_waiter = Waiter()
        flow._record_history = lambda name, sent, status: recorded.append(sent)
        flow._go_to_first_friend = steps.pop("top", lambda: True)
        flow.sm.had_gift_preview = False
        for name in ("skip_preview", "pick_first_gift", "confirm_send", "ensure_overworld"):
            setattr(flow.sm, name, lambda: None)
        flow.sm.verify_send_succeeded = lambda: True
        for name, fn in steps.items():
            setattr(flow.sm, name, fn)
        flow.sm.profile = PROFILE
        with mock.patch("flows.gifts.name_ocr.read_friend_name", return_value="A"), \
                mock.patch("flows.gifts.friend_detail_icons.read_status", return_value={}), \
                mock.patch("flows.gifts.color_probe.align_card", side_effect=lambda img: img):
            flow.run()
        return flow, recorded, waits

    def test_a_tap_by_somebody_else_is_waited_out_not_a_failure(self):
        """Seen live 2026-12-29: a person closed the friend card, so
        send_gift found itself on the map and the run died."""
        results = iter([TransitionError("After 'send_gift', landed on 'overworld'"), "gift_picker"])

        def send_gift():
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result
        flow, recorded, waits = self._touched_run(send_gift=send_gift)
        self.assertEqual((recorded, waits, flow.sent), ([True], ["PhoneTouchedError"], 1))
        self.assertEqual((flow.recoveries_used, self.shots), (0, []))
        self.assertTrue(flow.recheck_account)

    def test_a_disabled_send_gift_is_not_believed_after_a_touch(self):
        results = iter(["friend_detail", "gift_picker"])
        flow, recorded, waits = self._touched_run(send_gift=lambda: next(results))
        self.assertEqual((recorded, waits, flow.sent), ([True], ["PhoneTouchedError"], 1))

    def test_a_list_closed_by_somebody_else_is_waited_out(self):
        """The same day's retry: the list was closing under a finger, which
        looked like something covering it."""
        results = iter([TransitionError("an overlay is up on friends_list"), True])

        def top():
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result
        flow, recorded, waits = self._touched_run(top=top, send_gift=lambda: "gift_picker")
        self.assertEqual((recorded, waits, flow.sent), ([True], ["PhoneTouchedError"], 1))

    def test_waking_the_phone_is_not_somebody_elses_touch(self):
        sm = make_sm(FakeNav("friend_detail"))
        sm.adb.touch_mark = 5
        calls = []

        def wake(max_attempts):
            calls.append(sm.adb.touch_mark)  # not watching meanwhile
            sm._woke_phone = woke
            return True
        sm._wake_and_unlock = wake
        sm.adb.watch_touches = lambda: calls.append("again")
        for woke, expected in ((False, [None]), (True, [None, "again"])):
            calls.clear()
            sm.ensure_awake_and_unlocked()
            self.assertEqual(calls, expected)
            self.assertEqual(sm.adb.touch_mark, 5)

    def test_stops_when_it_cannot_get_back_to_a_friend(self):
        """Retrying from an unknown screen would be guessing."""
        flow = self._flow()
        flow.sm.back_to_friend_detail = lambda: False
        attempts = []

        def flaky():
            attempts.append(True)
            raise TransitionError("lost")

        flow.process_current_friend = flaky
        with self.assertRaises(TransitionError):
            flow.process_current_friend_with_retry()
        self.assertEqual(len(attempts), 1)


class ActiveInviteTests(unittest.TestCase):
    """Run against the real captures under screenshots/, because the
    thing this detector kept getting wrong was a specific piece of real
    screen furniture (the game's floating teal buttons) that no
    synthetic fixture would have reproduced.

    Skips itself if those captures aren't present -- they're debug
    output, not fixtures anyone is obliged to keep."""

    CORPUS = sorted((config.SCREENSHOTS_DIR).glob("scan_*/scroll_*.png"))
    # The only two captures in the corpus with a genuinely tinted row,
    # both visually confirmed:
    #   - "Has joined a Dynamax Beldum battle"  (raid invite)
    #   - "...sent you a Lucky Remote Trade request." (trade request)
    TINTED = {
        "scan_20260807_165037/scroll_0010.png": "raid_invite",
        "scan_20260813_231307/scroll_0000.png": "trade_request",
        # The same trade banner, scrolled half off the top of the screen:
        # a 155px clipped band, still classified correctly.
        "scan_20260813_225215/scroll_0001.png": "trade_request",
    }

    @classmethod
    def setUpClass(cls):
        if len(cls.CORPUS) < 50:
            raise unittest.SkipTest("no saved scan captures to check against")
        import cv2
        cls.cv2 = cv2

    # Ceiling on how many captures may contain a tinted row. Deliberately
    # generous -- new scans land in screenshots/ all the time and any of
    # them may legitimately catch a banner, so this asserts a rate rather
    # than an exact set of paths. It still fails decisively on the
    # regression it guards: the original fixed-box detector sampled the
    # row's bottom-right corner, which is where the game parks floating
    # chrome, and flagged 32.6% of the corpus (98 of 301). Each of those
    # cost the scanner up to INVITE_WAIT_TIMEOUT (130s) waiting for
    # something that was never going to clear.
    MAX_TINTED_FRACTION = 0.15

    def test_tinted_rows_are_rare_and_always_identifiable(self):
        from src import friends_list_parser as flp
        readable = 0
        found = {}
        for path in self.CORPUS:
            img = self.cv2.imread(str(path))
            if img is None:
                continue
            # Only captures the scanner would get this far with: a covered
            # or half-loaded list is rejected as unreadable first, and it
            # reads as tinted for an unrelated reason (see
            # GiftStateMachine.LIST_DIM_THRESHOLD).
            if flp.unreadable_reason(flp.plausible_rows(flp.row_bounds(img))):
                continue
            readable += 1
            bands = flp.tinted_bands(img)
            if bands:
                found[path.parent.name + "/" + path.name] = [
                    flp.classify_tinted_band(img, b) for b in bands]

        # The Friend Requests banner is pinned for a whole scan while requests
        # are waiting, so a capture with nothing else tinted isn't a misfire.
        suspect = [kinds for kinds in found.values() if set(kinds) != {"friend_requests"}]
        self.assertLess(len(suspect) / max(readable, 1), self.MAX_TINTED_FRACTION,
                        f"{len(suspect)} of {readable} readable captures read as having a "
                        "tinted row -- the detector is firing on ordinary screen furniture")

        # Whatever IS flagged must be identifiable, because the response
        # differs: wait out a raid invite, never wait on a trade request.
        for name, kinds in found.items():
            self.assertNotIn("unknown", kinds,
                             f"{name} has a tinted row that couldn't be classified")

        # And the visually-confirmed ones must classify correctly.
        for name, expected in self.TINTED.items():
            if name in found:
                self.assertEqual(found[name], [expected], f"{name} classified wrongly")


class NobodyLeftTests(unittest.TestCase):
    """Stopping because the list says so, not after a string of skips."""

    def _flow(self, results, top):
        flow = FlowRetryTests._flow(self)
        results, top = iter(results), iter(top)
        flow.process_current_friend = lambda: next(results)
        flow._go_to_first_friend = lambda: next(top)
        flow._step = lambda *a, **k: None
        flow.sm.ensure_overworld = lambda: None
        return flow

    def test_stops_at_the_first_skip_once_everyone_has_one(self):
        flow = self._flow([True, True, False], [True, False])
        self.assertEqual((flow.run(), flow.walked), (2, 3))

    def test_opens_nobody_when_there_is_nobody(self):
        flow = self._flow([], [False])
        self.assertEqual((flow.run(), flow.walked), (0, 0))

    def test_a_one_off_skip_carries_on(self):
        flow = self._flow([True, False, True, True, False], [True, True, False])
        self.assertEqual(flow.run(), 3)

    def test_five_skips_still_stop_it(self):
        flow = self._flow([True] + [False] * 5, [True, True])
        self.assertEqual((flow.run(), flow.walked), (1, 5))

    def test_reading_the_list(self):
        import cv2
        img = cv2.imread(str(FIXTURES / "friends_list_1080x2340_friend_requests_banner.png"))
        sm = make_sm(FakeNav("friends_list", frame=img))
        self.assertFalse(sm.everyone_has_a_gift())  # only the first has the arrow
        for y in (1180, 1525):
            img[y + 160:y + 230, 185:260] = img[835 + 160:835 + 230, 185:260]
        self.assertTrue(sm.everyone_has_a_gift())
        # The same without the Friend Requests banner above the strip.
        bare = np.vstack([img[:250], img[466:], np.full_like(img[:216], 255)])
        self.assertTrue(make_sm(FakeNav("friends_list", frame=bare)).everyone_has_a_gift())
        # Scrolled, or with a trade request pinned on top: can't tell.
        for name in ("normal", "trade_request_row"):
            img = cv2.imread(str(FIXTURES / f"friends_list_1080x2340_{name}.png"))
            self.assertFalse(make_sm(FakeNav("friends_list", frame=img)).everyone_has_a_gift())


class FriendRequestsBannerTests(unittest.TestCase):
    def test_the_banner_is_never_waited_on(self):
        import cv2
        from pathlib import Path
        from tools.scan_friends import _classify_tinted_rows
        img = cv2.imread(str(Path(__file__).parent / "fixtures" /
                             "friends_list_1080x2340_friend_requests_banner.png"))
        skip, wait = _classify_tinted_rows(img, lambda m: None)
        self.assertEqual((len(skip), wait), (1, []))

    def test_only_the_row_cut_off_by_the_header_is_skipped(self):
        from tools.scan_friends import _rows_to_record
        bounds = [(320, 527), (527, 815), (815, 1159), (1159, 1505)]
        self.assertEqual(_rows_to_record(["a", "b"], bounds[2:], bounds, False), ["a", "b"])
        self.assertEqual(_rows_to_record(["x", "a"], bounds[2:], bounds[2:], False), ["a"])
        self.assertEqual(_rows_to_record(["x", "a"], bounds[2:], bounds[2:], True), ["x", "a"])


class ConfigTests(unittest.TestCase):
    def test_recovery_budget_is_bounded(self):
        self.assertGreater(config.MAX_TRANSIENT_RECOVERIES_PER_RUN, 0)
        self.assertLess(config.MAX_TRANSIENT_RECOVERIES_PER_RUN, 50)


class ActionCapTests(unittest.TestCase):
    def test_cap_formula(self):
        # (60 sends + 2 per 5 min) x 1.10 x 6 actions/send
        self.assertEqual(config.max_actions_for_elapsed(0), 396)
        self.assertEqual(config.max_actions_for_elapsed(5 * 60), 409)  # 62 x 6.6 = 409.2
        self.assertEqual(config.max_actions_for_elapsed(28 * 60), 470)

    def test_cap_covers_the_longest_clean_run_on_record(self):
        # 75 sends / 396 actions in ~28 min, which the old flat 400 only just survived
        self.assertGreater(config.max_actions_for_elapsed(28 * 60), 396)

    def test_cap_never_shrinks(self):
        caps = [config.max_actions_for_elapsed(m * 60) for m in range(0, 120, 5)]
        self.assertEqual(caps, sorted(caps))
        self.assertEqual(config.max_actions_for_elapsed(-10), config.max_actions_for_elapsed(0))

    def test_guard_stops_at_the_time_scaled_cap(self):
        from flows.gifts import SendGiftFlow, SendGiftFlowError
        flow = SendGiftFlow.__new__(SendGiftFlow)
        flow.started_at = time.monotonic()
        flow.actions_taken = config.max_actions_for_elapsed(0) - 1
        flow._guard_action_budget()  # the last allowed action
        with self.assertRaises(SendGiftFlowError):
            flow._guard_action_budget()
        # Same count, but 30 minutes in: the cap has grown, so it passes.
        flow.started_at = time.monotonic() - 30 * 60
        flow._guard_action_budget()


if __name__ == "__main__":
    unittest.main()
