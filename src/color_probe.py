"""Color-based state classification, for cases where template
correlation is too fragile (see send_gift icon below).

The SEND GIFT icon's active-vs-disabled template match scores turned
out to overlap too much to threshold reliably -- likely a subtle
shimmer/shine render effect on the icon makes same-state crops from
different friends correlate no better than ~0.65-0.74, while
different-state crops score ~0.60-0.70. But the color signal is
unambiguous: active is a saturated pink/yellow gift box, disabled is
desaturated grey/white.

IMPORTANT: this icon's position is NOT pixel-stable even on one
device (a "Lucky Friend" badge, or other per-friend layout
differences, shift it vertically by up to ~40px -- confirmed live: a
tightly-cropped fixed box missed the icon entirely for a shifted
friend and read pure background as "disabled" when the friend was
genuinely active). So the sample box is deliberately oversized to
fully contain the icon across the whole range of shift observed, and
send_gift_tap_point locates the icon dynamically within that box
rather than trusting a single fixed point.

The box itself is ALSO genuinely device-specific, not just resolution-
scaled -- confirmed live across two Samsung phones with a status-bar
offset between them: the same box read saturation 5.0 (looked
"disabled") on a friend who was actually active, because the box
simply wasn't over the icon on that device at all. A pure
fraction-of-screen-height conversion doesn't cleanly fix this either,
since a status bar is a fixed pixel offset, not a proportional one.
So this is keyed by resolution profile (same convention as
src.coordinates), not auto-scaled -- a new device needs its box
measured once, the same as any other calibration.
"""

import numpy as np
import cv2

# 2026-11-06 game update -- friend card re-laid out. The icon row moved up
# ~150px, and the card now renders at the SAME pixel positions on both
# test phones (measured over 31 live cards: 18 S25 Ultra, 13 S20 FE), so
# both profiles share one box. The old boxes (y 1650-1820 / 1786-1956)
# now sit over the bottom of the icon plus its teal "SEND GIFT" label, or
# below the row entirely, which is why every friend read "disabled".
#
# Icon bounds measured live:
#   3-icon layout (SEND GIFT/TRADE/BATTLE):          x 149-267, y 1546-1690
#   4-icon layout (+LOCAL/REMOTE TRADE, smaller):    x 117-211, y 1536-1651
# The 4-icon layout's teal label (y ~1665-1695) overlaps the 3-icon
# layout's icon span, so the box can't simply stop above the label --
# instead teal pixels are excluded by hue (label hue ~80-100; the active
# icon is pink box + yellow ribbon, nowhere near teal).
#
# (x1, y1, x2, y2), the same on every phone once captures are 1080 wide.
SEND_GIFT_SAMPLE_BOX = (95, 1525, 300, 1700)
ICON_MIN_SATURATION = 70
LABEL_TEAL_HUE_RANGE = (70, 110)  # OpenCV hue scale (0-179)
# Count of saturated non-teal pixels in the box. Measured live: active
# icon 5,422-8,467 px; disabled (grey) icon 0 px, on Mystic/Valor/
# Instinct card tints alike (background tint saturation <= ~30).
ACTIVE_PIXEL_THRESHOLD = 1500


def mean_saturation(screenshot, box):
    x1, y1, x2, y2 = box
    region = screenshot[y1:y2, x1:x2]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean())


def _send_gift_box(screenshot, profile):
    x1, y1, x2, y2 = SEND_GIFT_SAMPLE_BOX
    shift = card_shift(screenshot)
    return x1, y1 + shift, x2, y2 + shift


def _icon_mask(screenshot, profile):
    x1, y1, x2, y2 = _send_gift_box(screenshot, profile)
    hsv = cv2.cvtColor(screenshot[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h, s = hsv[:, :, 0], hsv[:, :, 1]
    teal = (h >= LABEL_TEAL_HUE_RANGE[0]) & (h <= LABEL_TEAL_HUE_RANGE[1])
    return (s > ICON_MIN_SATURATION) & ~teal


def send_gift_state(screenshot, profile):
    """Returns 'active' or 'disabled' for the SEND GIFT icon."""
    n = int(_icon_mask(screenshot, profile).sum())
    return "active" if n > ACTIVE_PIXEL_THRESHOLD else "disabled"


def send_gift_tap_point(screenshot, profile):
    """Where to actually tap the SEND GIFT icon: the centroid of its
    colourful pixels, which tracks the icon across the 3- vs 4-icon
    layouts (centres measured ~(212,1620) and ~(167,1595)). Falls back to
    the box centre if nothing colourful is found -- callers only tap
    after send_gift_state said 'active', so that shouldn't happen."""
    x1, y1, x2, y2 = _send_gift_box(screenshot, profile)
    ys, xs = np.nonzero(_icon_mask(screenshot, profile))
    if len(xs) == 0:
        return (x1 + x2) // 2, (y1 + y2) // 2
    return x1 + int(xs.mean()), y1 + int(ys.mean())


# The thin grey divider between the Level/FRIENDSHIP LEVEL block and the
# SEND GIFT / TRADE / BATTLE button row. The next-friend swipe has to run
# along a strip that isn't interactive: higher up it lands on the
# character model and ROTATES it instead of paging to the next friend,
# lower down it starts on a button. This line is exactly that strip.
#
# It isn't at one fixed y: measured on the post-2026-11-06 fixtures it sits
# at 1455-1457 on a normal card (both phones) but 1423-1426 on a card with
# a buddy photo background. A 3px line, near-flat across the card
# (std < 3 over x 80-1000, grey ~229-241) with brighter card either side.
CARD_DIVIDER_X_BAND = (80, 1000)
CARD_DIVIDER_SEARCH_Y = (1250, 1650)
CARD_DIVIDER_GREY = (215, 242)
CARD_DIVIDER_MAX_STD = 3
CARD_DIVIDER_MIN_CONTRAST = 8  # vs. 4px above and below


def card_divider_y(screenshot):
    """Y of the friend card's divider above the button row, or None."""
    x1, x2 = CARD_DIVIDER_X_BAND
    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)[:, x1:x2].astype(np.float32)
    mean, std = gray.mean(axis=1), gray.std(axis=1)
    lo, hi = CARD_DIVIDER_SEARCH_Y
    hi = min(hi, len(mean) - 5)
    lo_grey, hi_grey = CARD_DIVIDER_GREY
    hits = [
        y for y in range(lo, hi)
        if std[y] < CARD_DIVIDER_MAX_STD and lo_grey <= mean[y] <= hi_grey
        and mean[y - 4] > mean[y] + CARD_DIVIDER_MIN_CONTRAST
        and mean[y + 4] > mean[y] + CARD_DIVIDER_MIN_CONTRAST
    ]
    if not hits:
        return None
    # One line is a handful of consecutive rows; take the middle of the first.
    run = [hits[0]]
    for y in hits[1:]:
        if y - run[-1] > 2:
            break
        run.append(y)
    return run[len(run) // 2]


# "Which Gift do you want to send?" picker: a two-column grid, each gift a
# magenta bow on top of a postcard. Located by the bows rather than a
# fixed point so the tap follows the grid if anything above it (header,
# notices) moves it. Measured live on the S25 (4 captures, 2026-12-08):
# every bow is one ~116x133 blob of ~7,350 magenta pixels; the first one's
# pixel centroid is (293, 545), and the long-calibrated, known-good tap
# (235, 800) sits at (-58, +255) from it -- on the first postcard's photo.
GIFT_BOW_HSV = ((140, 120, 120), (175, 255, 255))
GIFT_BOW_AREA = (4000, 12000)
GIFT_TAP_OFFSET_FROM_BOW = (-58, 255)
GIFT_ROW_TOLERANCE_PX = 60  # bows in one grid row share a y to the pixel


def first_gift_tap_point(screenshot):
    """Where to tap the first (top-left) gift in the picker, or None if
    no gift bow is visible."""
    hsv = cv2.cvtColor(screenshot, cv2.COLOR_BGR2HSV)
    lo, hi = GIFT_BOW_HSV
    mask = cv2.inRange(hsv, lo, hi)
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    min_a, max_a = GIFT_BOW_AREA
    bows = [tuple(centroids[k]) for k in range(1, n) if min_a <= stats[k][4] <= max_a]
    if not bows:
        return None
    top = min(y for _, y in bows)
    first_row = [b for b in bows if b[1] - top <= GIFT_ROW_TOLERANCE_PX]
    bx, by = min(first_row, key=lambda b: b[0])
    dx, dy = GIFT_TAP_OFFSET_FROM_BOW
    h, w = screenshot.shape[:2]
    return min(max(int(bx + dx), 0), w - 1), min(max(int(by + dy), 0), h - 1)


# The whole friend card can sit lower: since 2026-12-10 the S20 FE leaves
# room for its status bar, putting the divider at 1519 instead of 1456 and
# every box measured on the old layout ~62px too high -- the name read as
# "Bn" and the hearts as 0 on every card. How much room depends on the
# phone, so it's measured from the divider. A photo background puts the
# divider ~31px higher while the name stays put, so those cards (white name
# on a dark banner) are measured from there instead.
CARD_DIVIDER_HOME = 1456
CARD_DIVIDER_HOME_PHOTO = 1425
CARD_SHIFT_MIN = 16  # less than this is only the line's own wobble


def card_shift(screenshot):
    """How far down the friend card sits from where it was measured."""
    from src import name_ocr  # local import: pulls in pytesseract

    y = card_divider_y(screenshot)
    if y is None:
        return 0
    for home in (CARD_DIVIDER_HOME_PHOTO, CARD_DIVIDER_HOME):
        shift = max(y - home, 0)
        if home == CARD_DIVIDER_HOME_PHOTO and not name_ocr.is_dark_header(screenshot, shift):
            continue
        return shift if shift >= CARD_SHIFT_MIN else 0
    return 0


def align_card(screenshot):
    """The capture with the friend card moved up to where the name and
    icon readers expect it."""
    shift = card_shift(screenshot)
    if not shift:
        return screenshot
    return np.vstack([screenshot[shift:], np.zeros_like(screenshot[:shift])])
