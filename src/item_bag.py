"""Reads the item bag (main menu -> ITEMS) in its grid view.

Every item that can be thrown away has a bin icon, and its count and name
sit at a fixed distance below that icon. Items without one (Master Balls,
incubators, the camera, ...) are never looked at.

A reading that isn't certain comes back as None rather than a guess:
these numbers decide what gets thrown away.
"""

import re
import unicodedata
from collections import namedtuple

import cv2
import numpy as np
import pytesseract

from src import name_ocr  # noqa: F401 -- sets where Tesseract is installed
from src.template_matcher import load_template

BIN = "item_bin"
# Real bins score 0.85-1.0; see tests/test_item_bag.py.
BIN_THRESHOLD = 0.8
# The bag's own X floats over the middle of the last row or so.
CLOSE_BUTTON_HALF_WIDTH = 75
CLOSE_BUTTON_FROM_BOTTOM = 215

# Boxes (x1, y1, x2, y2) around the centre of the bin icon.
COUNT_BOX = (-226, 134, -34, 187)
NAME_BOX = (-276, 232, 52, 330)

# name: as read, or None. count: a number, or None. bin: where its icon is.
Item = namedtuple("Item", "name count bin")


def key(name):
    """What two spellings of one item have in common: "Poke ball" is
    "Poké Ball"."""
    plain = unicodedata.normalize("NFKD", name)
    return re.sub(r"[^a-z]", "", plain.lower())


def find_bins(screenshot):
    """Centres of the bin icons on screen, top to bottom."""
    template = load_template(BIN)
    h, w = template.shape[:2]
    scores = cv2.matchTemplate(screenshot, template, cv2.TM_CCOEFF_NORMED)
    bins = []
    while True:
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < BIN_THRESHOLD:
            return sorted(bins, key=lambda p: (p[1] // 40, p[0]))
        bins.append((x + w // 2, y + h // 2))
        scores[max(0, y - h // 2):y + h // 2, max(0, x - w // 2):x + w // 2] = 0


def _crop(screenshot, centre, box):
    """The box around `centre`, or None unless all of it can be seen."""
    height, width = screenshot.shape[:2]
    x1, y1, x2, y2 = (centre[i % 2] + d for i, d in enumerate(box))
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        return None
    button_left, button_right = width // 2 - CLOSE_BUTTON_HALF_WIDTH, width // 2 + CLOSE_BUTTON_HALF_WIDTH
    if y2 > height - CLOSE_BUTTON_FROM_BOTTOM and x2 > button_left and x1 < button_right:
        return None
    return screenshot[y1:y2, x1:x2]


def _ocr(gray, config):
    page = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    page = cv2.copyMakeBorder(page, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    return pytesseract.image_to_string(page, config=config).strip()


# Measured over 45 counts on both phones: digits are 33-34px tall, all
# start on one line, and follow each other every 25-26px from a fixed
# place. The small x before them and the item's picture don't fit that.
DIGIT_HEIGHT = (32, 35)
DIGIT_WIDTH = (18, 28)
DIGIT_TOP = (8, 13)  # within COUNT_BOX, like the next one
X_ENDS = 41
FIRST_DIGIT_X = (39, 48)
DIGIT_STEP = (20, 31)
DIGIT_PITCH = 25


def _digit_shapes(crop):
    """Pictures of the count's digits, left to right. [] if anything about
    the row doesn't add up: part of a number is worse than none."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Ink that's darker than what surrounds it: the count is drawn over a
    # pale label that lets the item's picture through.
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((21, 21), np.uint8))
    _, mask = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask[:, :X_ENDS] = 0  # the x sometimes touches the first digit
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    row, expected = [], FIRST_DIGIT_X
    for i in sorted(range(1, len(stats)), key=lambda i: stats[i][0]):
        x, top, width, height, area = stats[i]
        if area < 15:
            continue  # a speck
        if not (DIGIT_HEIGHT[0] <= height <= DIGIT_HEIGHT[1] and DIGIT_TOP[0] <= top <= DIGIT_TOP[1]
                and width >= DIGIT_WIDTH[0]):
            if x <= expected[1] and top + height > DIGIT_TOP[1] + DIGIT_HEIGHT[0] // 2:
                return []  # where a digit would be: one that runs into the picture
            continue
        if not expected[0] <= x <= expected[1]:
            return []  # a digit is missing in between
        pieces = _split((labels[top:top + height, x:x + width] == i).astype(np.uint8) * 255)
        for left, shape in pieces:
            if not DIGIT_WIDTH[0] <= shape.shape[1] <= DIGIT_WIDTH[1]:
                return []
            shape = cv2.resize(shape, DIGIT_SIZE, interpolation=cv2.INTER_AREA)
            # Blurred, because the list can come to rest between two pixels.
            row.append(cv2.GaussianBlur(shape, (7, 7), 0))
            expected = (x + left + DIGIT_STEP[0], x + left + DIGIT_STEP[1])
    return row


def _split(shape):
    """[(x, picture)] of the digits in a shape. Two that touch (seen live:
    the 6 and 4 of 164) are cut where they're thinnest."""
    width = shape.shape[1]
    count = max(1, round(width / DIGIT_PITCH))
    cuts = [0]
    for n in range(1, count):
        middle = round(n * width / count)
        near = (shape[:, middle - 4:middle + 5] > 0).sum(axis=0)
        cuts.append(middle - 4 + int(near.argmin()))
    cuts.append(width)
    return [(a, shape[:, a:b]) for a, b in zip(cuts, cuts[1:])]


# templates/item_digits.png: 0 to 9 side by side, each this size.
DIGIT_SIZE = (24, 34)
# How alike (1 = identical) a shape and its digit must be, and how much
# more alike than the runner-up; see tests/test_item_bag.py.
DIGIT_MATCH = 0.8
DIGIT_MARGIN = 0.1


def _which_digit(shape):
    sheet = cv2.cvtColor(load_template("item_digits"), cv2.COLOR_BGR2GRAY)
    width = DIGIT_SIZE[0]
    scores = [float(cv2.matchTemplate(shape, sheet[:, d * width:(d + 1) * width], cv2.TM_CCOEFF_NORMED)[0, 0])
              for d in range(10)]
    second, best = sorted(scores)[-2:]
    return scores.index(best) if best >= DIGIT_MATCH and best - second >= DIGIT_MARGIN else None


def read_count(crop):
    digits = [_which_digit(shape) for shape in _digit_shapes(crop)]
    return None if not digits or None in digits else int("".join(map(str, digits)))


# Names are centred under their item. One that isn't has lost a piece, for
# example "Max" from "Max Potion", behind something lying over the bag.
NAME_OFF_CENTRE = 10


def read_name(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, page = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    columns = np.where((page == 0).any(axis=0))[0]
    if not len(columns) or abs(columns[0] + columns[-1] + 1 - page.shape[1]) / 2 > NAME_OFF_CENTRE:
        return None
    return re.sub(r"\s+", " ", _ocr(page, "--psm 6")) or None


def read_item(screenshot, centre):
    """The item whose bin icon is at `centre`, or None if part of it is
    off screen or behind the X."""
    count, name = _crop(screenshot, centre, COUNT_BOX), _crop(screenshot, centre, NAME_BOX)
    if count is None or name is None:
        return None
    return Item(read_name(name), read_count(count), centre)
