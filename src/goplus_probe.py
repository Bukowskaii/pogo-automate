"""Color-based connection-state classification for the GO Plus++
status icon (top-right HUD, in the stack of icons below the weather
icon).

Classifies on the icon's small CENTER DOT specifically, not the whole
icon -- confirmed live, averaging saturation over the whole icon (red
top half + white bottom half + background bleed) only gave a ~2x
margin (connected ~221 vs disconnected ~94) and was measured to
mis-tap during a real connect/disconnect cycle. The center dot alone
is a much cleaner, near-binary signal: connected reads as pure
saturated green (BGR ~1,252,1), disconnected reads dark with red
actually exceeding green (BGR ~117,82,48) -- i.e. whether the dot is
green-dominant at all, not just "how saturated is it".

The icon is LOCATED per screenshot, not read from a fixed box --
confirmed live (2026-10-16, S25 Ultra): the right-hand HUD icons stack
vertically, and when the compass above the GO Plus icon stopped being
shown, the icon slid up ~131px (dot center y 434 -> 303). The old
fixed box then sampled empty map, which reads as "disconnected"
(dark, not green-dominant) regardless of the real state, so the
watchdog silently "confirmed" a disconnect and tapped the map every
minute. The same trap bit the earlier per-screen-fraction box across
devices (status bar is a fixed pixel offset -- see src.color_probe /
src.name_ocr), so a fixed position of either kind is not safe here.

Locating keys off the icon's red top cap: a red-DOMINANT half-disc of
a fixed size (~72x35px, ~1300-1800px area on both the S25 Ultra and
S20 FE). Red-dominant rather than pure red because the disconnected
icon is drawn translucent -- confirmed live, its cap reads ~BGR
122,97,149 over the night map (blended with whatever is behind it),
while the connected cap is pure red; a pure-red mask only ever found
the connected icon, i.e. exactly the state where no tap is needed.
Width/height/fill limits reject the compass needle (red but narrow)
and other red HUD/sprite blobs. The dot sits centered horizontally on the
cap, on the red/white seam, ~0.51 cap-widths below the cap's top.
If no cap is found the state is None -- callers must treat that as
"don't act", never as "disconnected".
"""

import cv2
import numpy as np

# Right-hand HUD column to search, absolute pixels (x1, y1, x2, y2).
# Width-based x is the same on both supported profiles (both 1080
# wide); y spans every slot the icon has been observed in (S25: 303
# and 434, S20 FE: 523) with margin for other HUD icons appearing.
SEARCH_BOX = (920, 100, 1060, 1000)
RED_DOMINANCE = 20  # R - max(G, B); translucent disconnected cap ~27
CAP_MIN_WIDTH, CAP_MAX_WIDTH = 55, 90  # observed 68-74
CAP_MIN_HEIGHT, CAP_MAX_HEIGHT = 26, 44  # observed 32-36
CAP_MIN_AREA = 1000  # observed ~1300-1800; compass needle ~600
CAP_FILL = (0.45, 0.85)  # area / bbox area; observed 0.60-0.67
DOT_Y_PER_CAP_WIDTH = 0.51  # dot center = cap top + this * cap width
DOT_HALF = 10  # dot is ~24px across; sample its inner 20x20
GREEN_CHANNEL_THRESHOLD = 150  # connected ~252, disconnected ~82 -- confirmed live


def find_dot_box(screenshot, profile=None):
    """Returns the (x1, y1, x2, y2) box over the GO Plus icon's center
    dot, or None if the icon isn't visible. `profile` is accepted for
    call-site symmetry with the other probes but isn't needed."""
    sx1, sy1, sx2, sy2 = SEARCH_BOX
    region = screenshot[sy1:sy2, sx1:sx2].astype(np.int16)
    if region.size == 0:
        return None  # screenshot smaller than the HUD column
    b, g, r = region[..., 0], region[..., 1], region[..., 2]
    red = np.ascontiguousarray(((r - np.maximum(g, b)) > RED_DOMINANCE).astype(np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(red)
    caps = []
    for x, y, w, h, area in stats[1:]:
        if (CAP_MIN_WIDTH <= w <= CAP_MAX_WIDTH
                and CAP_MIN_HEIGHT <= h <= CAP_MAX_HEIGHT
                and area >= CAP_MIN_AREA
                and CAP_FILL[0] <= area / (w * h) <= CAP_FILL[1]):
            caps.append((x, y, w))
    if len(caps) != 1:
        return None  # not visible, or ambiguous -- don't guess
    x, y, w = caps[0]
    cx = sx1 + x + w // 2
    cy = sy1 + y + round(w * DOT_Y_PER_CAP_WIDTH)
    return cx - DOT_HALF, cy - DOT_HALF, cx + DOT_HALF, cy + DOT_HALF


def dot_mean_bgr(screenshot, box):
    x1, y1, x2, y2 = box
    return screenshot[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)  # (B, G, R)


def goplus_state(screenshot, profile=None):
    """Returns 'connected' if the center dot is bright and
    green-dominant, 'disconnected' otherwise (dark/desaturated, or a
    color where green isn't actually the strongest channel), or None
    if the icon couldn't be located."""
    box = find_dot_box(screenshot, profile)
    if box is None:
        return None
    b, g, r = dot_mean_bgr(screenshot, box)
    is_connected = g > GREEN_CHANNEL_THRESHOLD and g > r and g > b
    return "connected" if is_connected else "disconnected"


def goplus_tap_point(screenshot, profile=None):
    """Center of the dot -- also the center of the overall icon, so
    it's a valid tap target either way. None if not located."""
    box = find_dot_box(screenshot, profile)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, (y1 + y2) // 2
