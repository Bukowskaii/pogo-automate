"""Icon/badge presence checks within a single friends-list row crop
(src.friends_list_parser.parse_row passes a screenshot slice spanning
just that one row).

ONLINE_DOT_REGION and its threshold were calibrated against real
online vs. offline friends -- confirmed live, online reads at HSV
saturation ~93-95 (a saturated green dot), offline at ~14-38
(white/near-white avatar edge) regardless of hue, a wide clean margin.
"""

import cv2
import numpy as np

from src.template_matcher import find

ONLINE_DOT_REGION = (195, 70, 255, 130)  # x1,y1,x2,y2 relative to row top
ONLINE_SATURATION_THRESHOLD = 60


def _safe_crop(row_crop, region):
    """Clips a row-relative region to row_crop's actual bounds, returning
    None if nothing is left. A row's true on-screen height is normally
    >= every region's y2, but an active invite banner on the PRECEDING row
    can distort divider detection enough to make the row right after it
    abnormally short (confirmed live, see tools.scan_friends's
    REGRESSION_GAP/invite-handling comments) -- that's an already-expected,
    already-recoverable condition (a later overlapping capture, taken once
    the invite clears, picks up the same friend correctly), so a region
    that doesn't fit here should degrade to 'unreliable this one time', not
    crash the whole scan on an empty cv2 buffer."""
    h, w = row_crop.shape[:2]
    x1, y1, x2, y2 = region
    x2, y2 = min(x2, w), min(y2, h)
    if x1 >= x2 or y1 >= y2:
        return None
    return row_crop[y1:y2, x1:x2]

# The 5-heart friendship row below the avatar, mapping to the game's
# actual tiers:
#   0 None   1 Good   2 Great   3 Ultra   4 Best   5 Forever
#
# A naive per-heart segmentation (divide the strip into 5 equal boxes,
# average each box's orange fraction) came back low and inconsistent
# -- confirmed live: the 5 heart icons touch with no gap between them,
# and being heart-*shaped* (not filled rectangles), even a fully-filled
# heart only covers a fraction of its own bounding box, diluting a
# per-box average well below anything resembling "1.0 = full".
#
# What works instead: hearts fill left-to-right in tier order, so the
# rightmost edge of ORANGE-colored pixels marks the fill boundary,
# while the rightmost edge of ANY non-background pixel (filled or
# empty hearts both have a visible outline) marks the full 5-heart
# strip's true width. The ratio of (orange edge - strip start) to
# (strip end - strip start), times 5, estimates hearts on the same 0-5
# scale as the tier list above -- confirmed live against a friend
# visually at "4 full + 1 half" heart: estimated 4.46, a close match.
# Still an estimate, not the exact in-game day count (that needs
# tapping into each friend's profile -- too slow for the whole roster,
# see tools/scan_friends.py), but a meaningfully closer read of the
# actual tier position than a raw whole-strip pixel average was.
HEARTS_REGION = (20, 232, 280, 280)  # x1,y1,x2,y2 relative to row top
HEARTS_ORANGE_HSV_RANGE = ((10, 120, 120), (30, 255, 255))


def has_online_dot(row_crop):
    region = _safe_crop(row_crop, ONLINE_DOT_REGION)
    if region is None:
        return False
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    return bool(hsv[:, :, 1].mean() > ONLINE_SATURATION_THRESHOLD)


def hearts_relative_fill(row_crop):
    """Estimated friendship tier, 0-5 (see the tier list above).
    Fractional (e.g. 4.46) -- treat as a continuous position on the
    tier scale, not a rounded discrete count."""
    region = _safe_crop(row_crop, HEARTS_REGION)
    if region is None:
        return 0.0
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

    ink_cols = np.where((gray < 240).any(axis=0))[0]
    if len(ink_cols) == 0:
        return 0.0
    strip_start, strip_end = int(ink_cols.min()), int(ink_cols.max())
    total_width = strip_end - strip_start
    if total_width <= 0:
        return 0.0

    lo, hi = HEARTS_ORANGE_HSV_RANGE
    mask = cv2.inRange(hsv, lo, hi)
    orange_cols = np.where(mask.any(axis=0))[0]
    if len(orange_cols) == 0:
        return 0.0

    orange_extent = max(0, int(orange_cols.max()) - strip_start)
    return round(5 * min(orange_extent, total_width) / total_width, 2)


def has_gift_icon(row_crop):
    return find(row_crop, "gift_box_icon") is not None


def has_pending_arrow(row_crop):
    return find(row_crop, "gift_pending_arrow") is not None


# A friend with an active raid/battle invite pending gets their whole row
# tinted pale yellow, replacing the normal white background -- confirmed
# live: BGR ~(207,246,255) vs ~(255,255,255) on a normal row, a clean
# ~48-point gap on the blue channel alone. This matters beyond cosmetics:
# the invite banner also REPLACES the gift icon in the activity line, so
# gift_from_them reads false for a friend who may genuinely have a pending
# gift the UI just isn't showing right now -- confirmed by the user. Every
# field derived from this row should be treated as unreliable while this
# is true, not just the status text.
#
# The tint is measured as the MEDIAN over a wide band of the row rather
# than the mean of one small fixed box, because "the whole row is tinted"
# is the actual signal and a median is the cheapest way to say that.
#
# The small-box version this replaced sampled a fixed rectangle in the
# row's bottom-right, which is exactly where the game parks persistent
# floating chrome (the teal dismiss/share buttons that sit above the
# friends list). Any row that happened to be scrolled under those buttons
# read as "invited". Measured over the 301 saved scan captures in
# screenshots/: it fired on 98 of them (32.6%), and 97 of those 98 hits
# were on a capture's FIRST or LAST row -- i.e. on screen chrome, not on
# friends. Each one cost the scanner up to INVITE_WAIT_TIMEOUT (130s) of
# waiting for an "invite" that was never going to clear, which was by a
# wide margin the largest single cost in a roster scan.
#
# Re-measured with the median over the same 1399 rows: every normal row
# reads exactly 255, and the one row with a genuine invite (a friend who
# "Has joined a Dynamax Beldum battle", visually confirmed in
# screenshots/scan_20260807_165037/scroll_0010.png) reads 207. Same
# threshold, no overlap, and a partial overlay can no longer move it --
# a button covering a fraction of the row leaves the median untouched.
INVITE_BG_X_BAND = (300, 1050)  # avoids the avatar/hearts column on the left
INVITE_BG_BLUE_THRESHOLD = 240


def has_active_invite(row_crop):
    x1, x2 = INVITE_BG_X_BAND
    band = row_crop[:, x1:min(x2, row_crop.shape[1])]
    if band.size == 0:
        # Nothing to read. Unlike the old fixed-box version, this is now a
        # genuinely degenerate row rather than a routinely-clipped one, so
        # treat it as unreliable and let the caller's wait-and-re-capture
        # recovery decide.
        return True
    return bool(np.median(band[:, :, 0]) < INVITE_BG_BLUE_THRESHOLD)
