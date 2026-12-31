"""Reads the "Discard ...?" window that an item's bin icon opens.

It's the same size on both phones, centred on the screen, so everything in
it is found from its minus button.
"""

from collections import namedtuple

import cv2
import numpy as np

from src import item_bag
from src.template_matcher import find, load_template

MINUS = "discard_minus"
REGION = (0.0, 0.3, 1.0, 0.65)

# From the centre of the minus button.
PLUS = (500, 0)
YES = (250, 230)
NO = (250, 395)
TITLE_BOX = (-230, -235, 730, -150)  # x1, y1, x2, y2
AMOUNT_BOX = (95, -75, 405, 80)

# templates/discard_digits.png: 0 to 9 side by side, each this size.
DIGIT_SIZE = (40, 48)
DIGIT_HEIGHT = (84, 108)
# The amount is centred between the buttons. If it isn't, or has a hole in
# it, something is hiding a digit.
OFF_CENTRE = 14
MAX_GAP = 34
DIGIT_MATCH = 0.8
DIGIT_MARGIN = 0.1

# item: the name in the title, or None. amount: a number, or None.
Window = namedtuple("Window", "item amount minus plus yes no")


def _box(img, centre, box):
    return img[centre[1] + box[1]:centre[1] + box[3], centre[0] + box[0]:centre[0] + box[2]]


def digit_shapes(crop):
    """Pictures of the amount's digits, left to right. [] if something
    else is there too."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if gray.max() - gray.min() < 60:
        return []
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    shapes, edges = [], []
    for i in sorted(range(1, len(stats)), key=lambda i: stats[i][0]):
        x, y, w, h, area = stats[i]
        if area < 20:
            continue  # a speck
        if not DIGIT_HEIGHT[0] <= h <= DIGIT_HEIGHT[1] or x == 0 or x + w == crop.shape[1]:
            return []
        if edges and x - edges[-1] > MAX_GAP:
            return []
        edges += [x, x + w]
        shape = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        width = min(DIGIT_SIZE[0], max(1, round(w * DIGIT_SIZE[1] / h)))
        cell = np.zeros(DIGIT_SIZE[::-1], np.uint8)
        left = (DIGIT_SIZE[0] - width) // 2
        cell[:, left:left + width] = cv2.resize(shape, (width, DIGIT_SIZE[1]), interpolation=cv2.INTER_AREA)
        # The strokes are thin; blurred, a pixel's shift doesn't matter.
        shapes.append(cv2.GaussianBlur(cell, (7, 7), 0))
    if not edges or abs((edges[0] + edges[-1]) / 2 - crop.shape[1] / 2) > OFF_CENTRE:
        return []
    return shapes


def _which_digit(shape):
    sheet = cv2.cvtColor(load_template("discard_digits"), cv2.COLOR_BGR2GRAY)
    width = DIGIT_SIZE[0]
    scores = [float(cv2.matchTemplate(shape, sheet[:, d * width:(d + 1) * width], cv2.TM_CCOEFF_NORMED)[0, 0])
              for d in range(10)]
    second, best = sorted(scores)[-2:]
    return scores.index(best) if best >= DIGIT_MATCH and best - second >= DIGIT_MARGIN else None


def read_amount(crop):
    digits = [_which_digit(shape) for shape in digit_shapes(crop)]
    return None if not digits or None in digits else int("".join(map(str, digits)))


def read_item(crop):
    """The item in "Discard Great Ball?", or None unless all of it reads."""
    title = item_bag.read_name(crop) or ""
    if title.startswith("Discard ") and title.endswith("?"):
        return title[len("Discard "):-1].strip() or None
    return None


def read(img, title=True):
    """The window, or None if it isn't open. title=False skips the title,
    which is the slow part."""
    minus = find(img, MINUS, region=REGION, threshold=0.9)
    if minus is None:
        return None
    x, y = centre = minus.center
    at = [(x + dx, y + dy) for dx, dy in (PLUS, YES, NO)]
    return Window(read_item(_box(img, centre, TITLE_BOX)) if title else None,
                  read_amount(_box(img, centre, AMOUNT_BOX)), centre, *at)
