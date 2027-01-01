"""Reads one screen of the Pokedex's grid: which Pokemon are on it, and
whether each is caught.

Every cell shows a four-digit number. It's in the middle of the cell when
the Pokemon is missing, and lower down when there is a picture above it: the
Pokemon itself once it's caught, or a flat silhouette when it has only been
seen. That's the same in every type (Pokemon, shiny, lucky, ...), only the
colours differ.

A cell that can't be read for certain is None rather than a guess.
"""

import difflib
import re
from collections import namedtuple
from functools import lru_cache

import cv2
import numpy as np
import pytesseract

from src import name_ocr  # noqa: F401 -- sets where Tesseract is installed
from src.template_matcher import load_template

CAUGHT, SEEN, MISSING = "caught", "seen", "missing"

# Measured on both phones (both 1080 wide). x of each column's cell, and of
# its number's first digit.
COLUMNS = ((44, 283), (297, 532), (547, 782), (796, 1036))
DIGITS_X = (109, 361, 610, 862)
DIGIT_PITCH = 28
ROW_PITCH = 335
CELL_HEIGHT = 322
# From the top of a cell to the top of its number.
MISSING_Y, PICTURE_Y = 145, 255
# The bar with the region's name covers what is above this; the bar with
# the types starts this far from the bottom.
TOP = 300
BOTTOM = 385

# Real gaps between rows differ by 8 at most, pictures by 166 or more.
EVEN = 40

# The background's strongest local contrast is 4, a cell's border over 20.
BLANK = 10
# The next region's first row would start this far down.
END_HEIGHT = 400

# templates/pokedex_digits.png: 0 to 9 side by side, each this size.
DIGIT_SIZE = (28, 37)
DIGIT_SLACK = 4
DIGIT_MATCH = 0.85
DIGIT_MARGIN = 0.06

# A pixel belongs to the picture if it differs this much from the cell, and
# it's flat if nothing around it differs by more than FLAT. Silhouettes have
# no shading at all: over a scan of every normal and shiny one they scored
# 0.94 or more, and Pokemon 0.57 or less.
PICTURE_DIFFERS = 30
FLAT = 4
SILHOUETTE = 0.8
# Where the shadow and purified types have a small flat mark in each cell
# with a picture (x1, y1, x2, y2).
MARK = (8, 150, 82, 236)

Cell = namedtuple("Cell", "number state")


def _ink(image):
    """Thin dark strokes, whatever the page's colours."""
    kernel = np.ones((21, 21), np.uint8)
    return np.max([cv2.morphologyEx(image[:, :, c], cv2.MORPH_BLACKHAT, kernel) for c in range(3)], axis=0)


def _brightness(page, column):
    a, b = COLUMNS[column]
    return np.median(page[:, a + 25:b - 25].astype(int).sum(axis=2), axis=1)


def _starts_cell(line, y):
    """Out of the darker gap, over the pale border, into the cell."""
    return line[y] - line[y - 4] > 25 and line[y] > line[y + 9] + 8 and line[y + 9] > line[y - 5] + 8


def _gap_above(page, y):
    """Whether what's above is one even colour. A picture that fills its
    cell can otherwise look like the edge of one."""
    a, b = COLUMNS[0]
    gap = page[y - 8:y - 5, a:b].astype(int)
    return (gap.max(axis=(0, 1)) - gap.min(axis=(0, 1))).max() <= EVEN


def _ends_cell(line, y):
    return any(line[y + d] - line[y + d + 7] > 25 for d in range(-8, 6))


def find_rows(page):
    """y of the top of every row of cells that is on screen whole. The
    first column tells: every row has that one."""
    line = _brightness(page, 0)
    rows = []
    for y in range(TOP, page.shape[0] - BOTTOM - CELL_HEIGHT):
        if (_starts_cell(line, y) and _ends_cell(line, y + CELL_HEIGHT) and (not rows or y - rows[-1] > 20)
                and _gap_above(page, y)):
            rows.append(y)
    return rows


def _digit(ink, x, y):
    sheet = cv2.cvtColor(load_template("pokedex_digits"), cv2.COLOR_BGR2GRAY)
    width, height = DIGIT_SIZE
    area = ink[y - DIGIT_SLACK:y + height + DIGIT_SLACK, x - DIGIT_SLACK:x + width + DIGIT_SLACK]
    if area.max(initial=0) < 40:
        return None
    scores = [float(cv2.matchTemplate(area, sheet[:, d * width:(d + 1) * width], cv2.TM_CCOEFF_NORMED).max())
              for d in range(10)]
    second, best = sorted(scores)[-2:]
    return scores.index(best) if best >= DIGIT_MATCH and best - second >= DIGIT_MARGIN else None


def read_number(ink, column, y):
    digits = [_digit(ink, DIGITS_X[column] - 2 + n * DIGIT_PITCH, y - 1) for n in range(4)]
    return None if None in digits else int("".join(map(str, digits)))


def read_page(page, silhouettes=True):
    """[(y, [Cell, ...]), ...] for the rows on screen, top to bottom. None
    in place of a Cell that couldn't be read. The last row of a region can
    have fewer than four. silhouettes: whether this type has any."""
    ink = _ink(page)
    lines = [_brightness(page, column) for column in range(4)]
    rows = []
    for top in find_rows(page):
        there = [any(_starts_cell(line, top + d) for d in range(-3, 4)) for line in lines]
        # One that looks absent is only left off if its place is empty.
        # A bit of what's around it is looked at too, to see the edges of
        # something plain lying exactly over it.
        count = max(column + 1 for column in range(4) if there[column] or not is_blank(
            page, top - 8, top + CELL_HEIGHT + 8, COLUMNS[column][0] - 8, COLUMNS[column][1] + 8))
        rows.append((top, [_read_cell(page, ink, top, column, silhouettes) for column in range(count)]))
    return rows


def is_blank(page, y1, y2, x1, x2):
    """Whether there's nothing but the page's smooth background here."""
    around = np.ones((5, 5), np.uint8)
    area = page[y1:y2, x1:x2]
    return int((cv2.dilate(area, around).astype(int) - cv2.erode(area, around)).max()) <= BLANK


def ends_here(page, rows):
    """Whether the list ends with the last of these rows: below it is
    nothing at all, where the next row or region would be."""
    if not rows:
        return False
    below, bar = rows[-1][0] + CELL_HEIGHT + 5, page.shape[0] - TYPES_FROM_BOTTOM[0] - 5
    return bar - below >= END_HEIGHT and is_blank(page, below, bar, 2, COLUMNS[3][0] + 150)


def _read_cell(page, ink, top, column, silhouettes):
    low, middle = read_number(ink, column, top + PICTURE_Y), read_number(ink, column, top + MISSING_Y)
    if (low is None) == (middle is None):
        return None
    if low is None:
        return Cell(middle, MISSING)
    return Cell(low, SEEN if silhouettes and flatness(page, top, column) >= SILHOUETTE else CAUGHT)


def flatness(page, top, column):
    """How much of the picture, leaving out its edges, has no shading."""
    a, b = COLUMNS[column]
    cell = page[top + 12:top + PICTURE_Y - 8, a + 12:b - 12]
    # The cell is see-through over a gradient, so compare with its own edges.
    background = np.median(np.hstack([cell[:, :6], cell[:, -6:]]), axis=1, keepdims=True)
    picture = (np.abs(cell - background).max(axis=2) > PICTURE_DIFFERS).astype(np.uint8)
    x1, y1, x2, y2 = MARK
    picture[y1 - 12:y2 - 12, max(0, x1 - 12):x2 - 12] = 0
    inside = cv2.erode(picture, np.ones((9, 9), np.uint8), borderValue=0) > 0
    if not inside.any():
        return 0.0
    around = np.ones((5, 5), np.uint8)
    differs = (cv2.dilate(cell, around).astype(int) - cv2.erode(cell, around)).max(axis=2)
    return float((differs[inside] <= FLAT).mean())


# The chosen type's label, and the count beside a region's name, are white
# on one even colour that depends on the type. The other labels are nearly
# white.
COLOURED = 205  # its weakest channel is under this
SAME = 8
TYPES_FROM_BOTTOM = (392, 266)
HEADER_Y = (110, 300)
OCR_TIMEOUT_S = 20
# The digits on a region's label, over 184 of them: 39 or 40 high, and they
# matched 0.84 or more. The slash is 42 or 43 high, half as wide, and never
# got over 0.1.
COUNT_MIN_HEIGHT = 15
COUNT_MATCH = 0.75
SLASH_MATCH = 0.3

Type = namedtuple("Type", "name left right y")


def _even_stretches(line, widths):
    """(x1, x2) of the stretches of one colour in a line of pixels."""
    edges = np.flatnonzero(np.abs(np.diff(line.astype(int), axis=0)).max(axis=1) > 6) + 1
    ends = [0, *edges.tolist(), len(line)]
    return [(a, b) for a, b in zip(ends, ends[1:]) if widths[0] <= b - a <= widths[1]]


def _find_label(page, y1, y2, widths, heights, middle=False):
    """(x1, y1, x2, y2) of the coloured label between y1 and y2, or None.
    middle: whether it has to be in the middle of the page."""
    area = page[y1:y2]
    done = np.zeros(area.shape[:2], bool)
    found = []
    for y in range(5, y2 - y1, 10):
        for a, b in _even_stretches(area[y], (widths[0] // 2, widths[1])):
            x = (a + b) // 2
            if done[y, x] or area[y, x].min() >= COLOURED or middle and abs(a + b - page.shape[1]) > 30:
                continue
            # What's connected to this spot and has its colour.
            mask = np.zeros((area.shape[0] + 2, area.shape[1] + 2), np.uint8)
            size, _, _, (left, top, width, height) = cv2.floodFill(
                area.copy(), mask, (x, y), 0, (SAME,) * 3, (SAME,) * 3, 4 | cv2.FLOODFILL_FIXED_RANGE
                | cv2.FLOODFILL_MASK_ONLY | 255 << 8)
            done |= mask[1:-1, 1:-1] > 0
            if (widths[0] <= width <= widths[1] and heights[0] <= height <= heights[1]
                    and size > 0.55 * width * height):
                found.append((left, y1 + top, left + width, y1 + top + height))
    return found[0] if len(found) == 1 else None


def _read_text(gray, config):
    page = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    page = cv2.copyMakeBorder(page, 30, 30, 30, 30, cv2.BORDER_REPLICATE)
    try:
        return pytesseract.image_to_string(page, config=config, timeout=OCR_TIMEOUT_S).strip()
    except RuntimeError:  # took too long: not readable
        return ""


def _closest(text, names):
    plain = re.sub("[^A-Z0-9]", "", text.upper().replace("É", "E"))
    scores = {name: difflib.SequenceMatcher(None, plain, name.replace("É", "E")).ratio() for name in names}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 0.8 else None


def chosen_type(page, names):
    """The Type whose label is filled in, or None if this isn't the Pokedex."""
    height = page.shape[0]
    box = _find_label(page, height - TYPES_FROM_BOTTOM[0], height - TYPES_FROM_BOTTOM[1], (180, 480), (85, 120))
    if box is None:
        return None
    x1, y1, x2, y2 = box
    name = _closest(_read_text(255 - page[y1 + 12:y2 - 12, x1 + 35:x2 - 35].min(axis=2), "--psm 7"), names)
    return name and Type(name, x1, x2, (y1 + y2) // 2)


@lru_cache
def _digit_shapes():
    """0 to 9, each cut off at its edges."""
    sheet = cv2.cvtColor(load_template("pokedex_digits"), cv2.COLOR_BGR2GRAY)
    width = DIGIT_SIZE[0]
    shapes = []
    for d in range(10):
        digit = sheet[:, d * width:(d + 1) * width]
        x, y, w, h = cv2.boundingRect((digit > digit.max() * 0.5).astype(np.uint8))
        shapes.append(digit[y:y + h, x:x + w])
    return shapes


def read_count(label):
    """The number on a region's label (white on one colour), or None. Of
    "55/135" it's the 55. By shape, because Tesseract read a clear 55 as 35."""
    if not label.size:
        return None
    ink = label.min(axis=2).astype(float)
    ink = np.clip(ink - np.median(ink), 0, None)
    ink = (ink / max(ink.max(), 1) * 255).astype(np.uint8)
    _, _, parts, _ = cv2.connectedComponentsWithStats((ink > 127).astype(np.uint8), connectivity=8)
    text, tallest = "", 0
    for x, y, w, h, _ in sorted(parts[1:].tolist()):
        if h < COUNT_MIN_HEIGHT:
            continue
        scores = []
        for shape in _digit_shapes():
            height, width = shape.shape
            alike = 0.75 < (w / h) / (width / height) < 1.33
            part = cv2.resize(ink[y:y + h, x:x + w], (width, height), interpolation=cv2.INTER_AREA)
            scores.append(float(cv2.matchTemplate(part, shape, cv2.TM_CCOEFF_NORMED)[0, 0]) if alike else -1.0)
        second, best = sorted(scores)[-2:]
        if best >= COUNT_MATCH and best - second >= DIGIT_MARGIN:
            text += str(scores.index(best))
            tallest = max(tallest, h)
        elif best <= SLASH_MATCH and h > tallest and 0.4 < w / h < 0.6:
            text += "/"
        else:
            return None
    found = re.fullmatch(r"(\d{1,3})(?:/(\d{1,3}))?", text)
    return int(found[1]) if found and int(found[1]) <= int(found[2] or found[1]) else None


def read_region(page, names):
    """(region, how many of it are caught) from the bar over the grid, or
    None if it isn't there or can't be read."""
    box = _find_label(page, *HEADER_Y, (110, 420), (55, 90), middle=True)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    name = _closest(_read_text(page[y1:y2, 60:x1 - 10].min(axis=2), "--psm 7"), names)
    count = read_count(page[y1 + 6:y2 - 6, x1 + 20:x2 - 20])
    return (name, count) if name and count is not None else None


def read_total(page):
    """The "Caught: 960" over the list of regions, or None."""
    text = _read_text(page[HEADER_Y[0]:HEADER_Y[1] - 20, 600:1040].min(axis=2), "--psm 6")
    count = re.search(r"Caught:?\s*(\d+)\s*$", text, re.MULTILINE)
    return int(count[1]) if count else None
