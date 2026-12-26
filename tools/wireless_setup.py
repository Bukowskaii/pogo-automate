"""One-time setup so a phone can be driven over Wi-Fi instead of USB.

Run while the phone is PLUGGED IN over USB and on the same Wi-Fi as
this PC:

    python -m tools.wireless_setup --serial R58N00000AA

What it does:
  1. reads the phone's Wi-Fi IP (wlan0);
  2. `adb tcpip 5555` -- puts adbd in TCP mode on a FIXED port, so the
     address doesn't change every time like Android 11+ "Wireless
     debugging" pairing does (that mode also works with these scripts,
     via mDNS, but its port is random and it switches itself off when
     the phone changes networks);
  3. `adb connect <ip>:5555`, checks it really is the same phone, and
     records the address in data/wireless_devices.json so every script
     can find (and re-find, after a drop) the phone by its serial.

After that, unplug it (or leave it on a plain charger) and run the
usual launchers -- they keep passing the hardware serial and AdbClient
picks the Wi-Fi transport.

TCP mode lasts until the phone REBOOTS; after a reboot plug it in and
run this again -- or just plug it in while the GO Plus watchdog is
running, which re-enables it automatically (src.wireless). Give the phones a DHCP reservation on the router so
the remembered IP stays valid.
"""

import argparse
import sys

sys.path.insert(0, ".")
from src.adb_client import AdbClient, AdbError
from src.wireless import DEFAULT_PORT, enable_wireless


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", required=True, help="Hardware serial of the USB-connected phone")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--adb-path", default="adb")
    args = parser.parse_args()

    adb = AdbClient(adb_path=args.adb_path, serial=args.serial)
    online = [s for s, state in adb.list_devices() if state == "device"]
    if args.serial not in online:
        sys.exit(f"{args.serial} is not connected over USB (adb sees: {online}). Plug it in first.")

    # force_tcpip: run by hand, always redo the switch, even when adbd says
    # it's already on this port.
    address = enable_wireless(adb, args.serial, port=args.port, force_tcpip=True)
    print(f"OK: {args.serial} reachable at {address} (saved to data/wireless_devices.json).")
    print("You can unplug it now. (The GO Plus watchdog redoes this by itself whenever "
          "the phone is plugged in without wireless ADB, e.g. after a reboot.)")


if __name__ == "__main__":
    try:
        main()
    except AdbError as e:
        sys.exit(f"adb error: {e}")
