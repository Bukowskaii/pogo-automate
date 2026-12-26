"""One-off helper to measure a SEND_GIFT_SAMPLE_BOX for src/color_probe.py.

Click two opposite corners of a box around the SEND GIFT icon (make it
generous -- the icon shifts vertically per-friend, see color_probe.py's
docstring), then press q/ESC. Prints the (x1, y1, x2, y2) tuple and the
profile key to paste into SEND_GIFT_SAMPLE_BOXES.

Usage:
    python -m tools.measure_box --serial R58N00000BB
"""

import argparse
import sys

import cv2

sys.path.insert(0, ".")
from src import coordinates
from src.adb_client import AdbClient
from src.phone_lock import phone_lock
from src.template_matcher import decode_png

WINDOW = "Click two opposite corners of the SEND GIFT icon box, q/ESC when done"


def measure(adb):
    profile = coordinates.profile_key_for(adb)

    base = decode_png(adb.screencap_png())
    corners = []

    def on_click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 2:
            corners.append((x, y))
            print(f"Corner {len(corners)}: ({x},{y})")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, base.shape[1] // 2, base.shape[0] // 2)
    cv2.setMouseCallback(WINDOW, on_click)

    print(f"Detected device profile: {profile}")
    print("Navigate to a friend with an ACTIVE (colored) send-gift icon before clicking.")
    print("Click top-left corner, then bottom-right corner of a generous box around it.\n")

    while True:
        display = base.copy()
        for (x, y) in corners:
            cv2.drawMarker(display, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        if len(corners) == 2:
            cv2.rectangle(display, corners[0], corners[1], (0, 255, 0), 2)
        cv2.imshow(WINDOW, display)
        key = cv2.waitKey(50) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            base = decode_png(adb.screencap_png())
            corners.clear()
            print("Refreshed screenshot.")

    cv2.destroyAllWindows()

    if len(corners) == 2:
        (x1, y1), (x2, y2) = corners
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        print(f'\nProfile "{profile}": ({x1}, {y1}, {x2}, {y2})')
        print(f'Paste into SEND_GIFT_SAMPLE_BOXES in src/color_probe.py:')
        print(f'    "{profile}": ({x1}, {y1}, {x2}, {y2}),')
    else:
        print("\nLess than 2 corners clicked -- nothing to report.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--adb-path", default="adb")
    args = parser.parse_args()

    adb = AdbClient(adb_path=args.adb_path, serial=args.serial)
    adb.require_device()
    # Held for the whole session: you may study one screen for minutes, which
    # the watchdog would otherwise read as a stall and close.
    with phone_lock(adb.serial, "measure_box"):
        measure(adb)


if __name__ == "__main__":
    main()
