"""OCR-based extraction of the logged-in account's own trainer name,
read from the overworld screen (the username directly below the
player's avatar, next to their Level number) -- no navigation needed,
it's on screen the moment a run reaches "overworld".

Exists because device and account aren't the same thing -- confirmed
by the user: they can (and do) log different Pokemon GO accounts into
the same physical device, so device serial (src.gift_history's
"device" column) can't be trusted as a stand-in for which account a
run's data belongs to. This reads the actual account name instead.

The username sits directly over the live map, not a plain background
-- confirmed live: a naive brightness threshold (isolate bright/white
pixels) also picks up map road/path textures bright enough to pass the
same cutoff, and unlike the friend_detail name crop's background art
(src.name_ocr), there's no reliable gap to trim it at -- the road
happened to run directly behind a letter with zero separation. What
does separate them: SATURATION. The name is rendered white/near-white
(low saturation); every sampled map terrain/road color nearby carried
real saturation (confirmed live: a tan road stripe bright enough to
match a brightness-only threshold still measured clearly higher
saturation than the letters). Masking on low-saturation + high-value
isolates the name cleanly.

Same imperfect-OCR caveats as src.name_ocr apply -- confirmed live,
one device read a stray digit wrong ("The3rd" -> "TheSrd") and the
other blurred two adjacent lowercase letters ("aii" -> "all"). Good
enough to distinguish which account a run belongs to; not a substitute
for a stable account ID.
"""

import re

import cv2
import numpy as np
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# (top, bottom) of the two places the name can be, as offsets from the
# bottom of the screen: straight under the level number, or one line lower
# when the account has an XP bar (max-level accounts have none). That goes
# with the ACCOUNT, not the phone -- the S20 FE's old fixed box read
# nothing at all for the account with a bar.
NAME_LINES = ((-118, -62), (-78, -22))
NAME_X = (0, 420)

WHITE_TEXT_HSV_RANGE = ((0, 0, 180), (180, 60, 255))
# Letter strokes are far thinner than this; roads and roofs are wider, so a
# top-hat keeps the letters even where a pale road runs behind them.
TOPHAT_KERNEL = np.ones((13, 13), np.uint8)
TOPHAT_MIN = 50


def _clean_name(text):
    """Same hard whitelist as src.name_ocr._clean_name -- account names
    follow the same character rules as friend names."""
    cleaned = re.sub(r"[^A-Za-z0-9 ]", "", text.replace("/", "7"))
    return re.sub(r" +", " ", cleaned).strip()


def _white(crop):
    return cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), *WHITE_TEXT_HSV_RANGE)


def _thin(crop):
    return cv2.inRange(cv2.morphologyEx(crop.min(axis=2), cv2.MORPH_TOPHAT, TOPHAT_KERNEL), TOPHAT_MIN, 255)


def _brighter_than_nearby(crop):
    """Holds up best where a pale road runs behind the name: over 13 such
    captures its worst reading still scored 0.80 against the real name."""
    low = crop.min(axis=2)
    local = cv2.adaptiveThreshold(low, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, -8)
    return cv2.bitwise_and(local, cv2.inRange(low, 185, 255))


def _ocr(mask):
    mask = cv2.resize(mask, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    # tesseract expects dark text on a light background, with a margin
    page = cv2.copyMakeBorder(cv2.bitwise_not(mask), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    return _clean_name(pytesseract.image_to_string(page, config="--psm 7").strip())


def read_name_candidates(screenshot):
    """What each filter reads at each place the name can be: one list per
    line in NAME_LINES. Most are map texture read as junk; see
    src.accounts.identify for picking the name out."""
    h = screenshot.shape[0]
    return [[_ocr(f(screenshot[h + top:h + bottom, NAME_X[0]:NAME_X[1]])) for f in (_thin, _brighter_than_nearby, _white)]
            for top, bottom in NAME_LINES]


def name_in(text):
    """The trainer name in one reading, or None. Names are at most 15
    letters/digits without spaces, so a second word is map (seen live: a
    pale road turned "...The3rd" into "...The ou"); keep the longest if
    it's long enough not to be map itself."""
    words = text.split()
    word = max(words, key=len, default="")
    return word if (4 if len(words) == 1 else 6) <= len(word) <= 15 else None


def name_picture(screenshot):
    """The corner of the overworld with the avatar, level and name."""
    return screenshot[-300:, :560]
