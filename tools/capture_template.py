"""Interactive helper: screenshot the device, drag a box around a UI
element, save the crop as a named template for template_matcher.find().

Usage:
    python -m tools.capture_template gift_icon
    python -m tools.capture_template open_gift_button --serial ABC123
"""

import argparse
import sys

import cv2

sys.path.insert(0, ".")
from src import config
from src.adb_client import AdbClient
from src.template_matcher import decode_png

# Phone screenshots (e.g. 1080x2340) render at full pixel size in a cv2
# window with no DPI-aware scaling, so the picker can end up taller than
# the whole monitor. Shrink for display only and map the selected ROI
# back to full-resolution device pixels before cropping/saving, so the
# saved template still matches at the resolution find() will see later.
MAX_DISPLAY_HEIGHT = 900


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Template name to save as (no extension)")
    parser.add_argument("--serial", default=None, help="ADB device serial, if more than one")
    parser.add_argument("--adb-path", default="adb")
    args = parser.parse_args()

    adb = AdbClient(adb_path=args.adb_path, serial=args.serial)
    adb.require_device()

    png_bytes = adb.screencap_png()
    image = decode_png(png_bytes)

    h, w = image.shape[:2]
    scale = min(1.0, MAX_DISPLAY_HEIGHT / h)
    display = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1.0 else image

    window = f"Select region for '{args.name}' — drag a box, press ENTER/SPACE to confirm, ESC to cancel"
    roi = cv2.selectROI(window, display, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    x, y, w_roi, h_roi = roi
    if w_roi == 0 or h_roi == 0:
        print("No region selected, aborting.")
        return
    x, y, w_roi, h_roi = (int(v / scale) for v in (x, y, w_roi, h_roi))

    crop = image[y : y + h_roi, x : x + w_roi]
    out_path = config.TEMPLATES_DIR / f"{args.name}.png"
    cv2.imwrite(str(out_path), crop)
    print(f"Saved template: {out_path} ({w_roi}x{h_roi})")


if __name__ == "__main__":
    main()
