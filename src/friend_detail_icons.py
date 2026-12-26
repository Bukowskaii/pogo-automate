"""Lucky-status and friendship-tier reads from the friend_detail screen
(src.gift_state_machine's "friend_detail" state) -- the single-friend
profile view reached via skip_preview during a send-gift run.

Distinct from src.roster_icons/friends_list_parser, which read the same
two signals from a friends-LIST row crop.

LAYOUT (game update, first seen 2026-11-06 -- the previous layout put a
5-heart strip and the Lucky badge directly under the name, top-left;
every read here returned 0.0 / False once it moved):

    name                       y ~145-200 (top-left)
    ["nickname"]               optional quoted line
    & BuddyName                optional
    Lucky Friend               orange badge line, lucky friends only
    ...character art...
    Level N  |  FRIENDSHIP LEVEL
             |  (o)(o)(o)(o)(o) >     5 circled hearts, x ~445-792,
                                      y ~1262-1330
    SEND GIFT  TRADE  BATTLE           icon row (src.color_probe)

The friendship block sits at the SAME pixel position on both test
phones (1080x2340 S25 Ultra and 1080x2400 S20 FE -- measured over 31
live cards), and doesn't move with the number of text lines above it,
so it's read at fixed geometry rather than searched for.

Hearts: each circle is orange when earned, grey when not, and a
partially-earned tier shows a partly-orange circle. Fill is measured per
circle as the fraction of its columns containing orange, summed -- same
0-5 continuous scale as src.roster_icons.hearts_relative_fill.

At max friendship (Forever Friend) the game replaces the 5 circles with
a single heart + a wide progress bar (unrelated to friendship -- its
orange fill is some other track), so the bar's presence alone forces
5.0. Detected by the bar extending past where the 5-circle layout ends
(its ">" chevron at x ~815-840): at x 860-920 the bar reads light grey
(V ~216) or orange, while the 5-circle layout shows bare background
(V >= 252 on every team tint).

Lucky: the "Lucky Friend" badge's line number varies (a nickname and/or
buddy line push it down), and colour alone can't find it -- Team
Instinct names render in nearly the same orange. So it's a template
match over the top-left text block. Two anchors because the FE renders
that text ~5% smaller (cv2.matchTemplate isn't scale-invariant):
measured 0.75-1.00 on lucky friends, <= 0.43 on all others.
"""

import cv2
import numpy as np

from .template_matcher import load_template

# Same geometry on both calibrated profiles -- see module docstring.
# Kept keyed by profile so an uncalibrated device fails loudly instead of
# silently reading the wrong pixels.
HEARTS_GEOMETRY_BY_PROFILE = {
    # (first circle x, circle pitch, circle width, y1, y2)
    "1080x2340": (445, 70.8, 66, 1262, 1332),
    "1080x2400": (445, 70.8, 66, 1262, 1332),
}
FOREVER_BAR_PROBE_BY_PROFILE = {
    # (x1, y1, x2, y2) -- past the 5-circle layout's chevron, on the bar
    "1080x2340": (860, 1288, 920, 1302),
    "1080x2400": (860, 1288, 920, 1302),
}
LUCKY_SEARCH_BY_PROFILE = {
    # (x1, y1, x2, y2) -- the whole top-left text block, any line count
    "1080x2340": (0, 120, 540, 460),
    "1080x2400": (0, 120, 540, 460),
}

HEARTS_ORANGE_HSV_RANGE = ((0, 100, 120), (30, 255, 255))
FOREVER_BAR_MAX_V = 235       # grey bar ~216; background >= 252
FOREVER_BAR_MIN_SAT = 100     # or the bar's orange fill reaching this far

LUCKY_TEMPLATES = ("lucky_friend_badge", "lucky_friend_badge_1080x2400")
LUCKY_MATCH_THRESHOLD = 0.6


def _geometry(profile):
    try:
        return (HEARTS_GEOMETRY_BY_PROFILE[profile],
                FOREVER_BAR_PROBE_BY_PROFILE[profile],
                LUCKY_SEARCH_BY_PROFILE[profile])
    except KeyError:
        raise KeyError(
            f"No friend_detail icon regions calibrated for profile '{profile}'. "
            "Measure them live against a real friend_detail screen and add them to "
            "HEARTS_GEOMETRY_BY_PROFILE / FOREVER_BAR_PROBE_BY_PROFILE / "
            "LUCKY_SEARCH_BY_PROFILE."
        ) from None


def is_forever_bar(screenshot, profile):
    _, (x1, y1, x2, y2), _ = _geometry(profile)
    hsv = cv2.cvtColor(screenshot[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    s, v = float(hsv[:, :, 1].mean()), float(hsv[:, :, 2].mean())
    return v < FOREVER_BAR_MAX_V or s > FOREVER_BAR_MIN_SAT


def hearts_fill(screenshot, profile):
    """0-5, continuous. 5.0 for the Forever-Friend bar layout."""
    if is_forever_bar(screenshot, profile):
        return 5.0
    (x0, pitch, width, y1, y2), _, _ = _geometry(profile)
    total = 0.0
    for k in range(5):
        cx1 = int(round(x0 + k * pitch))
        hsv = cv2.cvtColor(screenshot[y1:y2, cx1:cx1 + width], cv2.COLOR_BGR2HSV)
        orange_cols = cv2.inRange(hsv, *HEARTS_ORANGE_HSV_RANGE).any(axis=0)
        total += float(orange_cols.mean())
    return round(total, 2)


# Buddy photo backgrounds put the "Lucky Friend" line on a dark photo
# banner instead of the plain header, and the colour template then scored
# only 0.174 on a real Lucky friend (live, S25 Ultra, 2026-11-22). The
# badge text stays the same gold, so the badge is ALSO matched as an
# orange-pixel mask (template mask vs screen mask). Measured on fixtures
# plus a 25-friend live S25 sweep: >= 0.847 on every Lucky card (incl.
# the background one), <= 0.344 on every non-Lucky card (incl. two with
# backgrounds), against LUCKY_MATCH_THRESHOLD 0.6. The higher of the two
# scores is used, so plain-header cards keep their previous result.
LUCKY_ORANGE_HSV_RANGE = ((5, 90, 150), (35, 255, 255))


def _orange_mask(img):
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), *LUCKY_ORANGE_HSV_RANGE)


def lucky_score(screenshot, profile):
    _, _, (x1, y1, x2, y2) = _geometry(profile)
    region = screenshot[y1:y2, x1:x2]
    region_mask = _orange_mask(region)
    best = 0.0
    for name in LUCKY_TEMPLATES:
        tpl = load_template(name)
        if tpl.shape[0] > region.shape[0] or tpl.shape[1] > region.shape[1]:
            continue
        best = max(best, float(cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED).max()))
        # A mask window with no orange at all has zero variance -> nan.
        masked = cv2.matchTemplate(region_mask, _orange_mask(tpl), cv2.TM_CCOEFF_NORMED)
        best = max(best, float(np.nan_to_num(masked, nan=0.0, posinf=0.0, neginf=0.0).max()))
    return best


def read_status(screenshot, profile):
    """Returns {"lucky_friend": bool, "hearts_relative_fill": float}
    read from the current friend_detail screen."""
    return {
        "lucky_friend": lucky_score(screenshot, profile) >= LUCKY_MATCH_THRESHOLD,
        "hearts_relative_fill": hearts_fill(screenshot, profile),
    }
