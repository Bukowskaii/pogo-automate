"""OCR-based extraction of a friend's on-screen username from the
friend_detail screen (the top-left name line, above the buddy Pokemon
name/hearts row).

Needs Tesseract OCR installed separately (not a pip package) --
pytesseract is just a thin wrapper that shells out to it. Confirmed
live: the raw crop OCRs poorly on its own (the game's font plus a busy
character-art background behind the text confuses default Tesseract
settings, e.g. "redkite1002" read as "rcdkitc1007"), but grayscale +
2x upscale + Otsu threshold + --psm 7 (treat as a single text line)
correctly read all 3 live test samples.

The crop box is genuinely device-specific, not just resolution-scaled
-- same reasoning as color_probe's SEND_GIFT_SAMPLE_BOXES: a status
bar is a fixed pixel offset, not a proportional one, so a pure
fraction-of-screen-height box can land squarely on blank decorative
background on a device with a taller status bar. Confirmed live: the
1080x2340 fraction box, converted verbatim to 1080x2400, read pure
background and hallucinated the same word ("We") for every friend
regardless of their actual name. So this is keyed by resolution
profile (same convention as src.coordinates and src.color_probe) --
a new device needs its box measured once against a real name line.

Friend names aren't a substitute for a stable ID -- there isn't one
visible in this UI -- so treat this as a best-effort proxy. Decorative
unicode characters some names include may not OCR cleanly. Confirmed
live: Tesseract also has a recurring bias toward misreading a digit
'7' as '/' in this font (distinct from the '0' vs 'O' confusion
friends_list_parser.py corrects for) -- since '/' can never be part of
a real username, it's unconditionally treated as a misread '7' rather
than silently dropped (dropping it, via the whitelist alone, merges
the two neighboring digits into a wrong number instead of just being
imprecise).
"""

import re

import cv2
import numpy as np
import pytesseract

# profile ("WIDTHxHEIGHT") -> (x1, y1, x2, y2), absolute pixels. Each
# measured live against a real friend name line on that device -- see
# module docstring. 1080x2340's box is the pixel-equivalent of the
# original screen-fraction box (0.046, 0.056, 0.787, 0.111), kept as
# literal pixels here so both profiles follow the same convention.
#
# 2026-11-06 game update: the card was re-laid out with smaller text, and
# now renders at the same pixel positions on both phones. The name is
# always the FIRST line (y ~145-200); the old 1080x2340 box (y 131-260)
# now spanned the name AND the "& Buddy" line, and the old 1080x2400 box
# (y 260-330) landed on the buddy/Lucky line -- garbage or '' for every
# friend. x2 stops at 620 because trainer avatars' heads now reach into
# the top-right of the old box (measured from x ~600).
NAME_REGION_BOXES = {
    "1080x2340": (50, 140, 620, 205),
    "1080x2400": (50, 140, 620, 205),
}

# Ink = "saturated OR dark". Measured live across all three teams: name
# text reads S >= ~150 (navy/dark red) or S ~250 (Instinct orange), while
# the team emblem drawn behind the name reads S <= ~100 at V >= 244. Plain
# grayscale Otsu (the old preprocessing) thresholded the Valor emblem's
# pink swoosh as solid ink ("Thistle" -> "Thistle Va N"). Values under the
# floor are zeroed so the emblem can't drag Otsu's split point down.
INK_FLOOR = 110

# Buddy photo backgrounds (e.g. a city skyline) flip the card header: the
# name is drawn WHITE on a dark translucent banner instead of dark/team
# colour on near-white, so the ink rule above sees nothing and OCR
# returned '' -- confirmed live 2026-11-22 on the S25 Ultra, and the
# source of the blank friend_name rows in gift_history.csv since
# ~2026-10-18. Told apart by the crop's median brightness: measured 151
# and 160 on two background cards vs 248-254 on plain ones. On that
# layout, ink is "bright and unsaturated" (white text; the photo behind
# the banner is coloured and dimmer). V min was 180 at first, but a
# brushed-metal banner texture (V ~180-200, unsaturated) then read as ink
# and OCR appended garbage ("TheTinkerefauaaaann"). Grid-checked on
# four live background frames: V min 200-215 x S max 40-70 read all four
# correctly; 210 sits in the middle of that band.
DARK_HEADER_MAX_MEDIAN_V = 200
LIGHT_TEXT_MAX_SAT = 70
LIGHT_TEXT_MIN_V = 210

# Adjust if Tesseract is installed somewhere else on this machine.
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _box_for(profile):
    box = NAME_REGION_BOXES.get(profile)
    if box is None:
        raise KeyError(
            f"No NAME_REGION_BOX calibrated for profile '{profile}'. Measure "
            "one live against a real friend name line and add it to "
            "NAME_REGION_BOXES."
        )
    return box


# A large buddy Pokemon's artwork can extend up into the name crop box
# far enough right to survive Otsu thresholding as a solid dark blob
# right after the name -- confirmed live: Zygarde's horns did exactly
# this, and Tesseract read the blob as trailing garbage letters
# ("PaperLantern" -> "PaperrLanterne"/"PaperLanternae", inconsistent
# between reads of the same friend). Real inter-letter gaps in this
# font measured 3-19px (at the 2x OCR scale); the art blob started 48px
# after the last real letter -- a wide, clean margin between the two,
# so trimming the thresholded image at the first gap wider than this
# drops the art before Tesseract ever sees it, without risking cutting
# a genuine (if unusually wide) letter gap.
NAME_TEXT_MAX_GAP_PX = 30


def _trim_to_name_text(thresh):
    """Cuts the thresholded (black-text-on-white) image off at the
    first gap between ink columns wider than NAME_TEXT_MAX_GAP_PX --
    see its comment. A no-op if no such gap exists."""
    ink_cols = np.where((thresh < 128).any(axis=0))[0]
    if len(ink_cols) == 0:
        return thresh
    cutoff = ink_cols[-1]
    for prev, cur in zip(ink_cols, ink_cols[1:]):
        if cur - prev > NAME_TEXT_MAX_GAP_PX:
            cutoff = prev
            break
    return thresh[:, :cutoff + 1]


def _clean_name(text):
    """Whitelists to the characters a Pokemon GO username can actually
    contain, same rule as friends_list_parser._clean_name -- name text
    must never go through anything less strict than a hard character
    whitelist."""
    cleaned = re.sub(r"[^A-Za-z0-9 ]", "", text.replace("/", "7"))
    return re.sub(r" +", " ", cleaned).strip()


def read_friend_name(screenshot, profile):
    x1, y1, x2, y2 = _box_for(profile)
    crop = screenshot[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    if np.median(val) < DARK_HEADER_MAX_MEDIAN_V:
        # White-on-photo header -- see DARK_HEADER_MAX_MEDIAN_V.
        ink = np.where((sat < LIGHT_TEXT_MAX_SAT) & (val >= LIGHT_TEXT_MIN_V), val, 0)
        ink = ink.astype(np.uint8)
    else:
        ink = np.maximum(sat, 255 - val)
        ink = np.where(ink < INK_FLOOR, 0, ink).astype(np.uint8)
    gray = cv2.resize(255 - ink, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = _trim_to_name_text(thresh)
    thresh = cv2.copyMakeBorder(thresh, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    raw = pytesseract.image_to_string(thresh, config="--psm 7").strip()
    return _clean_name(raw)
