"""Interactive coordinate calibration tool.

Auto-detects the connected device's screen resolution and scopes all
points to that resolution profile (e.g. "1080x2340") in calibration.json,
so plugging in a different device/emulator never mixes up coordinates
from a different screen size.

Click a button/icon in the screenshot window, then switch to this
terminal and type a name for it. Repeat for every element you want to
automate later. Points are saved to calibration.json and can be reused
by name from any flow via src.coordinates.get(profile_key, name).

Controls:
    left click   mark a point, then enter its name in this terminal
    r            re-take the screenshot (e.g. after navigating in-game)
    q / ESC      quit and save

Usage:
    python -m tools.calibrate
    python -m tools.calibrate --serial 192.168.1.22:33601
"""

import argparse
import sys

import cv2

sys.path.insert(0, ".")
from src import coordinates, config
from src.adb_client import AdbClient
from src.phone_lock import phone_lock
from src.template_matcher import decode_png

WINDOW = "Calibrate - click a point, name it in the terminal, q/ESC when done"


def _redraw(base, points):
    display = base.copy()
    for name, (x, y) in points.items():
        cv2.drawMarker(display, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(display, name, (x + 12, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return display


def calibrate(adb):
    profile = coordinates.profile_key_for(adb)

    base = decode_png(adb.screencap_png())
    points = coordinates.load(profile)

    clicked = {}

    def on_click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked["xy"] = (x, y)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, base.shape[1] // 2, base.shape[0] // 2)
    cv2.setMouseCallback(WINDOW, on_click)

    print(f"Detected device profile: {profile}")
    print(f"{len(points)} existing calibrated point(s) loaded for this profile.")
    print("Click a point in the image window, then type its name here. Blank = skip.")
    print("Press 'r' in the window to refresh the screenshot, 'q'/ESC to finish.\n")

    display = _redraw(base, points)
    while True:
        cv2.imshow(WINDOW, display)
        key = cv2.waitKey(50) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            base = decode_png(adb.screencap_png())
            display = _redraw(base, points)
            print("Refreshed screenshot.")
            continue
        if "xy" in clicked:
            x, y = clicked.pop("xy")
            name = input(f"Point ({x},{y}) - name (blank to skip): ").strip()
            if name:
                points = coordinates.set_point(profile, name, x, y)
                display = _redraw(base, points)
                print(f"Saved '{name}' = ({x},{y})\n")

    cv2.destroyAllWindows()
    print(f"Done. {len(points)} calibrated point(s) saved to {config.CALIBRATION_FILE} under '{profile}'")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--adb-path", default="adb")
    args = parser.parse_args()

    adb = AdbClient(adb_path=args.adb_path, serial=args.serial)
    adb.require_device()
    # Held for the whole session: you may study one screen for minutes, which
    # the watchdog would otherwise read as a stall and close.
    with phone_lock(adb.serial, "calibrate"):
        calibrate(adb)


if __name__ == "__main__":
    main()
