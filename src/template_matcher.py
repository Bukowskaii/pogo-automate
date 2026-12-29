"""Locate reference button/icon images inside a device screenshot."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from . import config, jsonfile


@dataclass
class Match:
    x: int
    y: int
    width: int
    height: int
    score: float

    @property
    def center(self):
        return self.x + self.width // 2, self.y + self.height // 2


def decode_png(png_bytes):
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# Templates are small, immutable, read-only files re-read on EVERY find()
# call -- and identify() calls find() once per registered anchor, several
# times a second, for the whole length of a run. Cached by name for the
# process lifetime. Callers must treat the returned array as read-only
# (nothing here mutates it); tools that re-capture a template mid-process
# should call load_template.cache_clear() afterwards.
@lru_cache(maxsize=None)
def load_template(name):
    path = name if str(name).endswith(".png") else config.TEMPLATES_DIR / f"{name}.png"
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(
            f"Template '{name}' not found at {path}. "
            "Capture it first with tools/capture_template.py."
        )
    return img


# "Ink" matching: compare only WHERE the dark UI text/rules are, not
# their surroundings. Exists for anchors whose background isn't fixed --
# the ME tab is tinted by team colour (confirmed live: Mystic blue on
# the S20 FE's account, Valor red on the S25's) and has the buddy and
# team emblem drawn behind it, which held plain colour matching of the
# same crop to ~0.79 across teams. The active tab's label and underline
# are dark slate (brightest channel <=~110 measured on both phones);
# the INACTIVE label is light grey (>=161) and the team backgrounds are
# >=250, so a pixel counts as ink when every channel is under this.
# Kept below ~130 so a dark-navy buddy (Eternatus, measured on the FE)
# doesn't bleed into the mask.
INK_MAX_CHANNEL = 125


def ink_mask(img):
    return ((img.max(axis=2) < INK_MAX_CHANNEL) * 255).astype(np.uint8)


# "Light ink": the same idea inverted, for when the game draws the SAME
# UI element in white instead of dark slate. Confirmed live 2026-11-22 on
# the S25 Ultra: a buddy with a photo background (city skyline) turns the
# whole ME-tab header into that photo, and the active "ME" label +
# underline are then drawn pure white -- the dark-ink anchor found no ink
# at all there and open_profile couldn't recognise the screen. The glyph
# SHAPES are unchanged, so find(ink="light") matches the dark template's
# ink mask against the screenshot's white-pixel mask; no extra template.
# The label itself is 255,255,255; the cutoff is that high because lower
# ones let anti-aliased halo and pale sky thicken the strokes (measured on
# the same frame: >235 scored 0.807, >245 scored 0.934).
LIGHT_INK_MIN_CHANNEL = 245


def light_ink_mask(img):
    return ((img.min(axis=2) > LIGHT_INK_MIN_CHANNEL) * 255).astype(np.uint8)


@lru_cache(maxsize=None)
def _ink_template(name, scale):
    return ink_mask(_scaled_template(name, scale))


@lru_cache(maxsize=None)
def _scaled_template(name, scale):
    """Resizing a template is pure work repeated identically on every
    scale-sweep call -- there are only a handful of (template, scale)
    pairs in play, so memoize them too."""
    template = load_template(name)
    if scale == 1.0:
        return template
    return cv2.resize(template, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)


# (template_name, (frame_h, frame_w)) -> the scale that last produced a
# real match there. Keyed by frame size because "which scale does this
# template need" is a property of the device's DPI, and frame size is the
# one device identifier already available inside find() without plumbing a
# profile through every call site.
#
# This exists because the cost of a scale sweep was being paid over and
# over for a permanently-known answer. Confirmed live: which_gift_header
# scores 0.482 at native scale on the S25 Ultra and 0.876 at 1.05x, so
# EVERY poll of the gift_picker screen on that device fell through to the
# full sweep -- measured at 4.1s across all anchors, against a 20s
# transition budget. That is the direct cause of the most common crash in
# logs/ (a run dying right after 'tap dynamic point send_gift_icon',
# i.e. send_gift timing out on its way to gift_picker): only ~4 polls fit
# in the budget. Remembering the winning scale turns the second and every
# later lookup into one extra matchTemplate instead of seven.
#
# Persisted to disk so it's learned once per device, ever, instead of
# once per run -- the first encounter with such a screen still costs one
# sweep, and there's no reason for every future run to repeat it. Purely
# a cache: deleting the file only costs that one re-probe, and a stale
# entry self-corrects (find() drops a hint as soon as native scale
# works again).
_SCALE_HINTS = {}
_hints_loaded = False


def _hints_path():
    return config.DATA_DIR / "template_scales.json"


def _load_scale_hints():
    global _hints_loaded
    if _hints_loaded:
        return
    _hints_loaded = True
    try:
        stored = jsonfile.load(_hints_path())
    except (OSError, ValueError):
        return  # no cache yet, or an unreadable one -- re-probing is cheap
    for frame, entries in stored.items():
        try:
            h, w = (int(v) for v in frame.split("x"))
        except ValueError:
            continue
        for name, scale in entries.items():
            _SCALE_HINTS[(name, (h, w))] = float(scale)


def _save_scale_hint(key, scale):
    """Stores one hint, or drops it if scale is None. Only that one: the
    file also holds what other phones' runs learned meanwhile."""
    name, (h, w) = key

    def change(stored):
        entries = stored.setdefault(f"{h}x{w}", {})
        if scale is None:
            entries.pop(name, None)
        else:
            entries[name] = scale
    try:
        jsonfile.update(_hints_path(), change)
    except (OSError, ValueError):
        pass  # a cache that can't be written is not worth failing a run over


# Default is single-scale (native size only) -- fast, and confirmed live
# to already be sufficient across two real devices with matching width and
# similar density (a 1080x2340 and a 1080x2400 Samsung phone): the
# overworld anchor scored 0.999 with zero scale adjustment needed. An
# earlier attempt at making multi-scale the DEFAULT for every find() call
# was reverted -- confirmed live, it made identify() up to 7x slower,
# because checking "is this the right screen" against every OTHER
# (correctly non-matching) registered screen's anchor is the majority case,
# and a wrong screen stays wrong at every scale, so that cost bought nothing.
# Pass scales=SCALE_SEARCH explicitly for a genuinely different-DPI device
# where native scale is confirmed NOT to be enough -- check that first
# rather than assuming, the way this one turned out not to need it.
SCALE_SEARCH = [1.0, 0.95, 1.05, 0.9, 1.1, 0.85, 1.15]
EARLY_EXIT_SCORE = 0.97
# If native scale doesn't even get this close, the element probably isn't
# on screen at all (wrong screen entirely) rather than just wrongly sized --
# trying other scales won't rescue that, so don't pay for it when scales=
# IS passed explicitly. Confirmed live NOT to hold at 0.5: which_gift_header
# on a genuinely different-DPI device (S25 Ultra) scored 0.4854 at native
# scale while actually present on screen -- it just needed a 1.05x scale
# (0.8773 there). Lowered so that real case isn't discarded before the
# scale sweep ever reaches it.
SCALE_SEARCH_WORTHWHILE = 0.4


def find(screenshot, template_name, threshold=config.DEFAULT_MATCH_THRESHOLD, region=None, scales=None,
         ink=False):
    """Returns the best Match for template_name in screenshot, or None.

    ink=True matches the dark-ink masks of template and screenshot
    instead of their colours -- see INK_MAX_CHANNEL. Use it (with a
    region) for anchors drawn over a background that varies.
    ink="light" matches the template's dark-ink mask against the
    screenshot's WHITE pixels instead -- for the same element drawn
    white-on-photo; see LIGHT_INK_MIN_CHANNEL.

    region, if given, is (x1_frac, y1_frac, x2_frac, y2_frac) -- screen
    fractions, not raw pixels, so it stays correct if the device
    resolution changes. The search is restricted to that crop and the
    returned Match is translated back to full-image coordinates.

    Use this for anchors that only ever legitimately appear in one
    part of the screen -- confirmed live: a friend's Poke Ball-themed
    avatar cosmetic near the TOP of their profile screen visually
    matched the overworld anchor (the bottom action-bar Poke Ball
    button) closely enough to cross threshold. Restricting the search
    to where the real button can appear rules that out entirely,
    independent of template/threshold tuning.

    scales, if given, tries multiple scale factors (e.g. SCALE_SEARCH) so
    a template captured on one device can still match on another where
    the same UI element renders at a different pixel size -- plain 1:1
    matchTemplate isn't scale-invariant (confirmed live: the same icon on
    the same device broke matching just from gaining a 4th sibling icon
    that shrank the row). Defaults to native size only; see SCALE_SEARCH's
    comment for why that's the right default despite this.

    Whichever scale ends up producing a real match is remembered per
    device frame size (see _SCALE_HINTS) and retried first on later
    calls, so a device that genuinely needs a non-native scale pays for
    discovering that once rather than on every single poll."""
    search_img = screenshot
    offset_x, offset_y = 0, 0
    if region is not None:
        img_h, img_w = screenshot.shape[:2]
        x1f, y1f, x2f, y2f = region
        x1, y1, x2, y2 = int(x1f * img_w), int(y1f * img_h), int(x2f * img_w), int(y2f * img_h)
        search_img = screenshot[y1:y2, x1:x2]
        offset_x, offset_y = x1, y1

    _load_scale_hints()
    hint_key = (template_name, screenshot.shape[:2])
    attempts = list(scales) if scales else [1.0]
    sweeping = scales is not None
    hint = _SCALE_HINTS.get(hint_key)
    if hint is not None and hint in attempts:
        # Try the known-good scale first; a sweep that already contains it
        # shouldn't grind through six wrong sizes to reach it again.
        attempts.remove(hint)
        attempts.insert(0, hint)
    elif hint is not None:
        # Not sweeping, but this template is known to need a non-native
        # scale here -- one extra matchTemplate instead of a whole sweep.
        attempts.append(hint)

    if ink == "light":
        search_img = light_ink_mask(search_img)
    elif ink:
        search_img = ink_mask(search_img)
    search_h, search_w = search_img.shape[:2]
    best = None  # (score, x, y, w, h, scale)
    for i, scale in enumerate(attempts):
        t = _ink_template(template_name, scale) if ink else _scaled_template(template_name, scale)
        th, tw = t.shape[:2]
        if th > search_h or tw > search_w or th < 4 or tw < 4:
            continue
        result = cv2.matchTemplate(search_img, t, cv2.TM_CCOEFF_NORMED)
        if ink:
            # An all-blank mask window (no ink at all -- e.g. the ME tab
            # inactive) has zero variance; OpenCV can report that as
            # inf/nan rather than "no match".
            result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if best is None or max_val > best[0]:
            best = (max_val, max_loc[0], max_loc[1], tw, th, scale)
        if best[0] >= EARLY_EXIT_SCORE:
            break
        # Once we've cleared the caller's bar there's nothing left to buy
        # by trying more sizes -- the old code kept sweeping for a merely
        # higher score. Only applies mid-sweep; a single-scale call has
        # nothing after it anyway.
        if best[0] >= threshold and i < len(attempts) - 1:
            break
        # If native scale isn't even close, this element almost certainly
        # isn't on screen and no resize will rescue it. Only bail here on
        # a full sweep -- a lone hint retry is one cheap call and exists
        # precisely for templates whose native score is misleadingly low.
        if sweeping and scale == 1.0 and best[0] < SCALE_SEARCH_WORTHWHILE:
            break

    if best is None or best[0] < threshold:
        return None
    score, x, y, w, h, scale = best
    if scale != 1.0:
        if _SCALE_HINTS.get(hint_key) != scale:
            _SCALE_HINTS[hint_key] = scale
            _save_scale_hint(hint_key, scale)
    else:
        # Native works again (e.g. the layout that shrank this element is
        # gone) -- drop the hint so we stop paying for the extra attempt.
        # pop, not del: find() runs on several threads at once during a
        # friends-list parse (see friends_list_parser._OCR_POOL).
        if _SCALE_HINTS.pop(hint_key, None) is not None:
            _save_scale_hint(hint_key, None)
    return Match(x=x + offset_x, y=y + offset_y, width=w, height=h, score=score)
