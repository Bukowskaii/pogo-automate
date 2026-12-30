"""Parses the friends list screen into per-row structured data: name,
whether they're a Lucky Friend (gold vs navy name), whether they're
currently online, whether they have a gift pending FROM them (gift
icon + activity text), and whether they have a gift pending from the
account owner that they haven't opened (grey arrow badge on their
avatar).

The same on-screen status text means two different things depending on
gift_from_them (per the game's own UI): gift-received time, or the
friend's last-online time. Split into separate gift_received_time /
last_online_time fields rather than one field whose meaning depends on
another column.

Rows are variable height -- the activity line wraps to 1 or 2 lines
depending on content -- and the list scrolls, so rows are located
dynamically via the thin grey divider lines between them rather than
assumed at fixed coordinates.

The row immediately below the sticky ME/FRIENDS/SOCIAL header has
different internal padding than a normal row -- confirmed live: the
name text sits noticeably lower there than in any other row -- and the
bottom row in a capture is often cut off mid-row. Both are handled by
the caller (src.friends_list_scanner) discarding the first and last
row of each capture and relying on scroll overlap to eventually see
that friend as an ordinary middle row instead.
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Every pytesseract call shells out to tesseract.exe -- a fresh process,
# temp files and all -- and each row needs two of them (the name's
# per-character boxes, and the status line's text). Measured at ~86ms
# each, they were ~80% of the ~215ms it took to parse one row, and the
# rows in a capture were parsed strictly one after another.
#
# They're independent processes doing no shared work, and subprocess.run
# releases the GIL while it waits, so running a capture's rows through a
# small thread pool overlaps them almost perfectly -- the wall time for a
# capture drops to roughly one row's worth. Capped rather than unbounded:
# a capture only ever holds a handful of rows, and spawning one process
# per row on top of that is enough to saturate any desktop CPU.
_OCR_POOL = ThreadPoolExecutor(
    max_workers=min(8, (os.cpu_count() or 4)),
    thread_name_prefix="ocr",
)

MIN_ROW_HEIGHT = 150  # filters out near-duplicate divider detections (e.g. header underline)
DIVIDER_X_BAND = (100, 800)  # avoids left icons and the right-edge event badge

# The sticky ME/FRIENDS/SOCIAL header sits on top of the scrollable list on
# every capture, at every scroll position -- confirmed live on a 1080x2400
# device: find_dividers matched a spurious "divider" at y=90 on 6/6 captures
# taken at different scroll offsets, identical every time, while the real
# content dividers below it moved around as expected. y=90 is the
# black-status-bar-to-white-content color transition, not a real row
# boundary -- it just happens to also read as a thin, low-variance, mid-grey
# band, the same signature a real divider has. No real friend row starts
# this close to the top of the screen on any device (there's always at
# least the status bar plus the ME/FRIENDS/SOCIAL tab row above the first
# one), so this is a safe universal floor, not a per-device calibration.
MIN_DIVIDER_Y = 150

# Row-relative regions, as offsets from the row's top divider (name/status
# text sits in a consistent band once past the header-adjacent row).
NAME_Y_OFFSET = (65, 135)
NAME_X_RANGE = (300, 760)
STATUS_X_RANGE = (760, 1060)
AVATAR_X_RANGE = (30, 260)

# A friend with a nickname gets a second text line (the nickname) directly
# under their username, which pushes the username itself UP into a band
# that's blank for a normal (no-nickname) row -- confirmed live: that band
# reads ~0.0 ink fraction on a normal row vs ~0.20 on a nicknamed one, a
# clean split. Status text's position is unaffected either way (confirmed
# live), so only the name crop needs to switch.
NICKNAME_DETECT_Y_OFFSET = (20, 60)
NICKNAME_DETECT_THRESHOLD = 0.05
NAME_Y_OFFSET_NICKNAME = (20, 90)


def find_dividers(screenshot):
    """Returns sorted y-coordinates of the thin grey lines separating
    rows, deduplicated and filtered to a minimum plausible row height."""
    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    x1, x2 = DIVIDER_X_BAND
    band = gray[:, x1:x2]
    row_std = band.std(axis=1)
    row_mean = band.mean(axis=1)
    candidate_rows = np.where((row_std < 3) & (row_mean > 200) & (row_mean < 245))[0]
    candidate_rows = candidate_rows[candidate_rows >= MIN_DIVIDER_Y]

    clusters = []
    for y in candidate_rows:
        if clusters and y - clusters[-1][-1] <= 5:
            clusters[-1].append(y)
        else:
            clusters.append([y])
    midpoints = [int(np.mean(c)) for c in clusters]

    dividers = []
    for y in midpoints:
        if not dividers or y - dividers[-1] >= MIN_ROW_HEIGHT:
            dividers.append(y)
    return dividers


def _ocr_line(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return pytesseract.image_to_string(thresh, config="--psm 7").strip()


ZERO_O_ASPECT_THRESHOLD = 0.85  # digit '0' measures ~0.70-0.74 (width/height), letter 'O' ~0.94


def _ocr_name(crop):
    """Same OCR as _ocr_line, except '0'/'O' characters are
    re-classified from their actual pixel shape rather than trusted
    from Tesseract's text output.

    Confirmed live against verified ground truth (usernames the user
    read directly off their friends list): Tesseract has a strong,
    unmovable bias toward reading digit '0' as letter 'O' -- neither
    upscaling, OCR engine mode, nor disabling its dictionary changed a
    single misread. But the two glyphs ARE reliably distinguishable in
    this font by aspect ratio (width/height): '0' measures ~0.70-0.74,
    'O' measures ~0.94, a wide clean margin holding across every
    confirmed example. Tesseract's own per-character bounding boxes
    (image_to_boxes) give the exact pixel geometry needed to
    re-classify just these two characters, without re-deriving glyph
    positions separately."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    boxes = pytesseract.image_to_boxes(thresh, config="--psm 7")

    chars = []
    for line in boxes.splitlines():
        parts = line.split()
        if len(parts) != 6:
            continue
        symbol, left, bottom, right, top, _page = parts
        if symbol in ("0", "O"):
            w, h = int(right) - int(left), int(top) - int(bottom)
            if h > 0:
                symbol = "0" if (w / h) < ZERO_O_ASPECT_THRESHOLD else "O"
        chars.append(symbol)
    return "".join(chars)


def _is_lucky(name_crop):
    """Lucky Friends render their name in gold/orange; everyone else
    in dark navy. Orange has R and G channels well above B; navy has B
    the highest (or all channels low/dark). Sampling the darkest 25%
    of pixels in the crop (the actual letter strokes, not the white
    background) makes this robust to how much background the crop
    includes."""
    pixels = name_crop.reshape(-1, 3).astype(float)
    brightness = pixels.sum(axis=1)
    dark_count = max(1, len(pixels) // 4)
    darkest = pixels[np.argsort(brightness)[:dark_count]]
    b, g, r = darkest.mean(axis=0)
    return bool(r > b + 20)  # orange/gold: red clearly exceeds blue. Navy: blue >= red.


LUCKY_ICON_TRIM_PX = 44  # measured live across 3 Lucky Friends: icon+gap consistently 44-45px


def _trim_lucky_icon(name_crop):
    """Crops out the decorative Lucky-Friend dot icon before OCR ever
    sees it, rather than trying to clean up what OCR hallucinates from
    it afterward -- a real, valid letter hallucinated from the icon's
    shape (confirmed live: a stray trailing 'e') can't be
    distinguished from genuine text by any character whitelist.

    The icon sits close enough to the last letter (~5px gap) that
    looking for a wide whitespace gap doesn't reliably separate them,
    but its rendered width is fixed (same game asset every time) --
    measured consistently at 44-45px including that gap, across three
    different Lucky Friends. Trimming a hair under that measured
    minimum errs toward leaving a harmless icon sliver rather than
    ever clipping a real letter."""
    gray = cv2.cvtColor(name_crop, cv2.COLOR_BGR2GRAY)
    ink_cols = np.where((gray < 240).any(axis=0))[0]
    if len(ink_cols) == 0:
        return name_crop
    cutoff = max(0, int(ink_cols.max()) - LUCKY_ICON_TRIM_PX)
    return name_crop[:, :cutoff]


def _has_nickname(screenshot, y1):
    x1, x2 = NAME_X_RANGE
    yo1, yo2 = NICKNAME_DETECT_Y_OFFSET
    band = screenshot[y1 + yo1:y1 + yo2, x1:x2]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    return bool((gray < 240).mean() > NICKNAME_DETECT_THRESHOLD)


def _clean_name(text):
    """Keeps only the characters a Pokemon GO username can actually
    contain -- 0-9, A-Z, a-z, and spaces -- stripping OCR noise from
    the decorative Lucky-Friend dot icon wherever it lands in the
    string (not just the trailing edge -- a trailing-only strip missed
    cases where the icon was glued directly onto the last letter with
    no separating space). Unlike the status-text OCR (meaningful
    punctuation), name text must never go through anything less strict
    than a hard character whitelist."""
    cleaned = re.sub(r"[^A-Za-z0-9 ]", "", text)
    return re.sub(r" +", " ", cleaned).strip()


def parse_row(screenshot, y1, y2):
    """Returns a dict of fields for the friend row spanning [y1, y2)."""
    from src import roster_icons  # local import: avoids a cycle at module load

    name_y_offset = NAME_Y_OFFSET_NICKNAME if _has_nickname(screenshot, y1) else NAME_Y_OFFSET
    name_crop = screenshot[y1 + name_y_offset[0]:y1 + name_y_offset[1], NAME_X_RANGE[0]:NAME_X_RANGE[1]]
    status_crop = screenshot[y1 + NAME_Y_OFFSET[0]:y1 + NAME_Y_OFFSET[1], STATUS_X_RANGE[0]:STATUS_X_RANGE[1]]
    row_crop = screenshot[y1:y2, :]

    is_lucky = _is_lucky(name_crop)
    name_ocr_crop = _trim_lucky_icon(name_crop) if is_lucky else name_crop

    gift_from_them = roster_icons.has_gift_icon(row_crop)
    # The same on-screen text means two different things depending on
    # gift_from_them (confirmed by the user): with a pending gift, it's
    # WHEN THAT GIFT ARRIVED; otherwise it's the friend's LAST-ONLINE time.
    # Split into two separate fields here rather than one ambiguous one --
    # only the applicable field is populated, the other stays empty.
    status_text = _ocr_line(status_crop)

    return {
        "name": _clean_name(_ocr_name(name_ocr_crop)),
        "lucky_friend": is_lucky,
        "gift_received_time": status_text if gift_from_them else "",
        "last_online_time": status_text if not gift_from_them else "",
        "online": roster_icons.has_online_dot(row_crop),
        "gift_from_them": gift_from_them,
        "gift_pending_from_me": roster_icons.has_pending_arrow(row_crop),
        "hearts_relative_fill": roster_icons.hearts_relative_fill(row_crop),
        # True means the activity line is showing a raid/battle invite
        # banner instead of this friend's real status -- confirmed live,
        # that banner REPLACES the gift icon, so gift_from_them (and the
        # two time fields above) can't be trusted while this is true.
        # Callers should wait for it to clear and re-parse rather than
        # record this row as-is (see tools/scan_friends.py).
        "active_invite": roster_icons.has_active_invite(row_crop),
    }


# Every field parse_row reads is at a fixed offset from the row's top
# divider, so a "row" that isn't really one row produces confident
# nonsense rather than an obvious failure -- a name OCR'd from whatever
# happens to sit 65-135px down, hearts read from empty background.
#
# Measured across 368 saved captures: genuine rows cluster hard at
# 340-350px (1442 of them) and spread to 270-410 depending on whether
# the activity line wraps to a second line. Nothing legitimate was
# observed between 420 and 600. The outliers above that -- 611, 651,
# 851 -- all came from captures where the list was covered by a modal or
# still loading.
#
# The upper bound matters as much as the lower one: a row sitting under a
# trade-request banner comes out at 447px instead of ~345px because the
# banner displaces its top edge. That's the neighbour-distortion the
# raid-invite handling was already written around, and a wrong height is
# precisely what it looks like -- so filtering on height catches it
# generically, without having to reason about which row is next to what.
PLAUSIBLE_ROW_HEIGHT = (250, 420)

# A real friends-list capture always shows several rows; the list never
# shrinks to one, even at the very end (it stops scrolling with a full
# screen still displayed). Too few detected rows means the dividers
# weren't found, not that the list is short -- and "no rows" must be
# treated as "couldn't read this", never as "no friends here", or the
# scan quietly counts it toward CONSECUTIVE_NO_NEW_STOP and reports the
# end of the list. Confirmed live: a capture of a completely different
# app (Discord, left in the foreground during an old debug run) yields
# zero dividers and would otherwise have passed a heights-only check.
MIN_PLAUSIBLE_ROWS = 2


# Three different things render as a pale-tinted row in this list, and they
# are indistinguishable by colour -- all measure a median blue of ~207
# against 255 for a normal row:
#
#   raid/battle invite      "Has joined a Dynamax Beldum battle"    lasts <= 120s
#   remote trade request    "... sent you a Lucky Remote Trade      lasts ~46 HOURS
#                            request."  (countdown 45:32:07)
#   friend requests banner  "6 people sent you Friend Requests."    until answered
#
# Telling them apart matters because the response is opposite. An invite
# is transient, so waiting it out and re-reading the row is right. A
# trade request is not going anywhere, so waiting is guaranteed to burn
# the full INVITE_WAIT_TIMEOUT and change nothing -- confirmed live, a
# scan sat through three consecutive 130s waits on the same pinned trade
# request and never got past the first capture.
#
# A remote trade request carries a circular icon on the right of its row
# -- a fixed game asset (Pikachu at a trade machine on a pale blue disc),
# the same artwork the friend_detail modal uses. A raid invite has no
# circular icon there at all, just the countdown. That makes the icon a
# clean binary discriminator, and a cheap one: measured 1.000 on the
# trade row against a maximum of 0.40 across all 391 saved captures.
#
# The row text says the same thing ("...Lucky Remote Trade request."
# vs "Has joined a Dynamax Beldum battle") and is kept as a fallback for
# a variant whose artwork differs, but the icon is checked first because
# a template match costs a fraction of an OCR call.
TINTED_ROW_MIN_HEIGHT = 150  # a real row is ~345px; this rejects the floating overlay strip (~62px)
TINTED_ROW_MAX_BLUE = 240
TINTED_TEXT_X_RANGE = (280, 820)


def tinted_bands(screenshot):
    """Y-ranges of specially-tinted rows, found directly from the tint
    rather than from row dividers -- confirmed live that a tinted row
    throws divider detection off (the same band that measures 348px here
    was split into a 211px and a 447px 'row')."""
    x1, x2 = TINTED_TEXT_X_RANGE[0], 1050
    median_blue = np.median(screenshot[:, x1:x2, 0], axis=1)
    bands, start = [], None
    for y, tinted in enumerate(median_blue < TINTED_ROW_MAX_BLUE):
        if tinted and start is None:
            start = y
        elif not tinted and start is not None:
            if y - start >= TINTED_ROW_MIN_HEIGHT:
                bands.append((start, y))
            start = None
    if start is not None and len(median_blue) - start >= TINTED_ROW_MIN_HEIGHT:
        bands.append((start, len(median_blue)))
    return bands


def classify_tinted_band(screenshot, band):
    """'trade_request', 'friend_requests', 'raid_invite', or 'unknown' for
    a tinted band."""
    from src.template_matcher import find  # local import: avoids a cycle at module load

    y1, y2 = band
    if find(screenshot[y1:y2, :], "remote_trade_request_icon") is not None:
        return "trade_request"
    crop = screenshot[y1:y2, TINTED_TEXT_X_RANGE[0]:TINTED_TEXT_X_RANGE[1]]
    if crop.size == 0:
        return "unknown"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # --psm 6: the line wraps, so this is a block of text, not one line.
    text = pytesseract.image_to_string(thresh, config="--psm 6").lower()
    if "trade" in text:
        return "trade_request"
    # The crop ends partway through "...sent you Friend Requests."
    if "sent you friend" in " ".join(text.split()):
        return "friend_requests"
    if "battle" in text or "joined" in text or "raid" in text:
        return "raid_invite"
    return "unknown"


def plausible_rows(bounds):
    """The subset of `bounds` that are actually row-shaped.

    Dropped individually rather than condemning the whole capture,
    because one distorted row next to a banner shouldn't cost the other
    four on screen -- see PLAUSIBLE_ROW_HEIGHT."""
    lo, hi = PLAUSIBLE_ROW_HEIGHT
    return [b for b in bounds if lo <= b[1] - b[0] <= hi]


def unreadable_reason(bounds):
    """Why a capture offering these usable row bounds can't be trusted,
    as a short human-readable string -- or None if it can.

    Checked before recording anything, because parse_row reads every
    field at a fixed offset from the row's top divider: given bounds
    that aren't really a row, it doesn't fail, it returns confident
    nonsense (a name OCR'd from whatever sits 65-135px down, hearts read
    off empty background)."""
    if len(bounds) < MIN_PLAUSIBLE_ROWS:
        return f"only {len(bounds)} usable row(s) on screen"
    return None


def parse_all_rows(screenshot):
    """Returns a row dict for every divider-bounded row in this
    capture, including the first (header-adjacent, different padding).
    Every row here is bounded by two CONFIRMED dividers -- content past
    the last detected divider, with no closing divider yet visible, is
    never turned into a row candidate at all, so there's no separate
    "truncated last row" case to guard against; only the first row has
    an actual known-bad offset. Callers that need names for
    overlap/gap detection across scroll steps should use this; callers
    recording data should use parse_visible_rows instead, which drops
    that one unreliable row.

    Rows are parsed concurrently -- see _OCR_POOL. Each row reads a
    disjoint slice of the same read-only screenshot and shares no state
    with the others, so this is a straight overlap of the per-row
    Tesseract waits, not a change in what gets computed. Results stay in
    top-to-bottom screen order regardless of which row finishes first."""
    return parse_rows(screenshot, row_bounds(screenshot))


def parse_rows(screenshot, bounds):
    """parse_all_rows for a caller-chosen subset of row bounds -- lets a
    caller drop rows it already knows are untrustworthy (see row_bounds)
    without paying to OCR them first."""
    if len(bounds) <= 1:
        return [parse_row(screenshot, y1, y2) for y1, y2 in bounds]
    return list(_OCR_POOL.map(lambda b: parse_row(screenshot, b[0], b[1]), bounds))


def row_bounds(screenshot):
    """The (y1, y2) pairs parse_all_rows will parse, in the same order --
    so a caller can decide a row is untrustworthy from WHERE it is (e.g.
    overlapping a trade-request banner) without re-deriving the dividers."""
    dividers = find_dividers(screenshot)
    return list(zip(dividers[:-1], dividers[1:]))


# The ADD FRIEND / SEARCH / INVITE strip at the very top of the list. Its
# position is NOT fixed: a "N people sent you Friend Requests" banner
# (confirmed live on S25 Marigoldii, 2026-12-08) is inserted above it,
# pushing the strip ~240px down -- right onto the calibrated
# first_friend_gift point, so a fixed tap opened ADD FRIEND instead of
# the first friend.
#
# Found from its three teal icons+labels, one per column. Measured live
# (teal pixels per column, strip row vs everything else):
#   strip row                    5422 / 2918 / 3309
#   friend rows (5 fixtures)     <= 192 in any column, never all three
# The only other rows lighting all three columns are the floating
# buttons at the bottom of the screen and a modal overlay, so the
# search is limited to the top half, where the strip always sits when
# the list is scrolled to the top.
ACTION_STRIP_TEAL_HSV = ((75, 100, 120), (95, 255, 255))
ACTION_STRIP_COLUMNS = ((330, 500), (560, 740), (830, 1000))
ACTION_STRIP_MIN_TEAL_PX = 1000
# The first friend row starts at the strip's bottom divider; tap half a
# normal row (~345px, see PLAUSIBLE_ROW_HEIGHT) below it.
FIRST_ROW_TAP_OFFSET = 170


def action_strip_bounds(screenshot):
    """(y1, y2) of the ADD FRIEND / SEARCH / INVITE strip, or None if it
    isn't on screen (e.g. the list is scrolled)."""
    hsv = cv2.cvtColor(screenshot, cv2.COLOR_BGR2HSV)
    lo, hi = ACTION_STRIP_TEAL_HSV
    teal = cv2.inRange(hsv, lo, hi) > 0
    max_y = screenshot.shape[0] // 2
    # The strip only has a divider above it when the Friend Requests banner
    # is showing. Without one it runs from the header to the first divider.
    edges = [MIN_DIVIDER_Y] + find_dividers(screenshot)
    for y1, y2 in zip(edges[:-1], edges[1:]):
        if y1 >= max_y:
            break
        if all(teal[y1:y2, a:b].sum() >= ACTION_STRIP_MIN_TEAL_PX for a, b in ACTION_STRIP_COLUMNS):
            return y1, y2
    return None


def first_friend_tap_y(screenshot):
    """Y to tap to open the first friend in the list, located from the
    action strip rather than a fixed point -- or None if the strip can't
    be found (caller should fall back to its calibrated point)."""
    strip = action_strip_bounds(screenshot)
    if strip is None:
        return None
    return strip[1] + FIRST_ROW_TAP_OFFSET


def parse_visible_rows(screenshot):
    """Returns a list of row dicts for every FULLY-trustworthy row in
    this capture -- i.e. excludes the first row (header-adjacent,
    different padding, confirmed live to misplace the name text)."""
    return parse_all_rows(screenshot)[1:]
