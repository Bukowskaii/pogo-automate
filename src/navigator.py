"""Screen identification and verified navigation.

identify() matches the current screenshot against every registered
anchor in screens.SCREENS and returns the single matching screen name
(or None if nothing matches -- an unmapped screen). Used to verify
where a tap/swipe actually landed instead of assuming.
"""

import time

from src import config, screens
from src.template_matcher import find, load_template, SCALE_SEARCH


class NavigatorError(RuntimeError):
    pass


class Navigator:
    def __init__(self, adb, threshold=config.DEFAULT_MATCH_THRESHOLD, log=print):
        self.adb = adb
        self.threshold = threshold
        self.log = log

    def capture(self):
        """A frame, guaranteed to be of the game if adb.required_app is
        set: checked after the capture, so an app that opened during it
        can't be read as (say) a disabled SEND GIFT button."""
        img = self.adb.screencap_bgr()
        self.adb.check_in_front()
        return img

    def identify(self, screenshot=None, ambiguity_retries=2, ambiguity_retry_delay=0.25):
        """A transient animation frame -- e.g. a gift_preview modal
        fading out while friend_detail fades in behind it -- can
        briefly satisfy two screens' anchors at once. Confirmed live:
        exactly this crashed a mid-run gift-sending automation on a
        single bad frame between otherwise-clean transitions. Retry a
        couple of times on a fresh live capture (the animation is gone
        within a few hundred ms) before treating it as a genuine,
        persistent ambiguity worth raising on. A caller-supplied
        screenshot can't self-resolve by retrying, so it raises
        immediately."""
        retries = ambiguity_retries if screenshot is None else 0
        hits = []
        for attempt in range(retries + 1):
            img = screenshot if screenshot is not None else self.capture()
            hits = [name for name in screens.SCREENS if self.matches(img, name)]
            if not hits:
                # Native scale found nothing at all -- before concluding
                # "unrecognized screen", retry with a scale sweep. Confirmed
                # live: which_gift_header matches at 0.877 on a S25 Ultra
                # (different DPI than the device templates were captured
                # on) but only 0.485 at native scale, below threshold. Only
                # paid on the already-rare "nothing matched" case, so this
                # doesn't reintroduce the per-anchor slowdown that made
                # scale search a bad DEFAULT for every identify() call.
                hits = [name for name in screens.SCREENS if self.matches(img, name, scales=SCALE_SEARCH)]
            if len(hits) <= 1:
                return hits[0] if hits else None
            if attempt < retries:
                time.sleep(ambiguity_retry_delay)
        raise NavigatorError(f"Ambiguous screen: matched {hits}")

    def matches(self, img, screen_name, scales=None):
        """Whether `img` looks like one specific screen. Cheap next to
        identify(), which has to rule out every OTHER registered screen
        as well."""
        if not any(self._anchor_matches(img, anchor, scales=scales)
                   for anchor in screens.SCREENS[screen_name]):
            return False
        # Always swept: missing one of these would mean tapping the map under it.
        return screen_name != "overworld" or not any(
            self.matches(img, card, scales=SCALE_SEARCH) for card in screens.CARDS_OVER_BRIGHT_MAP)

    def identify_among(self, candidates, screenshot=None, scales=None):
        """Like identify(), but only asks "is it one of THESE screens?".

        Returns the single matching candidate, or None for "not one of
        them (yet)" -- including the case where two candidates match at
        once, which on a live capture means a cross-fade mid-transition,
        not a real answer worth acting on.

        This is what the state machine's polling loops use, and it's the
        difference between a poll costing one or two template matches and
        costing all ten plus (when nothing matches at native scale) a
        full scale sweep. Measured on the S20 FE: a full identify() ran
        946ms of matching per poll and up to 4.1s more on the sweep, so a
        20s transition budget bought only about four attempts. Narrowing
        the question to the screens a transition can legitimately land on
        buys roughly twenty attempts in the same wall time -- which is
        why this is as much a reliability fix as a speed one.

        Does not scale-sweep by default: "none of the expected screens
        are here yet" is the normal answer while a transition is still
        animating, and paying a sweep for it every poll is exactly the
        cost this exists to remove. Callers polling over time should
        instead pass scales=SCALE_SEARCH on an occasional probe poll --
        see GiftStateMachine._poll_for -- which both answers the question
        and teaches src.template_matcher the scale this device needs, so
        the plain polls that follow can resolve it on their own."""
        img = self.capture() if screenshot is None else screenshot
        hits = [name for name in candidates if self.matches(img, name, scales=scales)]
        return hits[0] if len(hits) == 1 else None

    def _anchor_matches(self, img, anchor, scales=None):
        # str | (name, region) | (name, region, {"ink": True}) -- see src.screens
        if not isinstance(anchor, tuple):
            anchor = (anchor, None)
        name, region, opts = (anchor + ({},))[:3]
        match = find(img, name, threshold=self.threshold, region=region, scales=scales,
                     ink=opts.get("ink", False))
        if match is None:
            return False
        return self._brightness(img, name, match) >= opts.get("min_brightness", 0)

    @staticmethod
    def _brightness(img, name, match):
        """Mean brightness of a match relative to its template's."""
        found = img[match.y:match.y + match.height, match.x:match.x + match.width]
        return found.mean() / load_template(name).mean()

    def map_is_dimmed(self, img):
        """Whether the overworld is showing, darkened, behind something --
        a pop-up card, or the phone's own touch lock."""
        name, region, opts = screens.SCREENS["overworld"][0]
        match = find(img, name, threshold=self.threshold, region=region)
        return match is not None and self._brightness(img, name, match) < opts["min_brightness"]

    def wait_for_change(self, timeout=6, poll=0.4):
        """Polls until identify() returns something other than None,
        or the timeout elapses. Returns the last identify() result."""
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            last = self.identify()
            if last is not None:
                return last
            time.sleep(poll)
        return last
