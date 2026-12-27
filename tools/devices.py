"""The watchdog's phones and accounts. Changes take effect by themselves
within a minute or so; no restart needed.

    python -m tools.devices                               list both
    python -m tools.devices phone SERIAL --name "Pixel"   name a phone
    python -m tools.devices phone SERIAL --watch off      leave a phone alone
    python -m tools.devices calibrate SERIAL              check the scripts work on its screen
    python -m tools.devices forget SERIAL                 drop it (re-added if it's on USB)
    python -m tools.devices account NAME --gifts on       add an account, or set its gift runs
"""

import argparse
import sys

sys.path.insert(0, ".")
from src import accounts, devices
from src.adb_client import AdbClient, AdbError
from src.app_focus import AppNotInFrontError
from src.phone_lock import PhoneBusyError, phone_lock


def show():
    print("Phones:")
    for serial, d in devices.load().items():
        print(f"  {serial}  {d.get('name', serial)}{'' if d.get('watch', True) else '  (not watched)'}")
        for size, result in d.get("sizes", {}).items():
            print(f"      {size}: " + (f"calibrated {result['date']}" if result["ok"]
                                       else f"failed {result['date']} -- {result['problem']}"))
    print("Accounts:")
    for name, a in accounts.load().items():
        print(f"  {name}  gifts {'on' if a.get('gifts') else 'off'}")


def calibrate(serial):
    from src.autocalibrate import calibrate as run  # local import: pulls in OpenCV and pytesseract

    adb = AdbClient(serial=serial)
    try:
        adb.require_device()
        with phone_lock(adb.serial, "calibration"):
            return run(adb, print)
    except AppNotInFrontError:
        sys.exit("Open Pokemon GO on the phone first, then run this again.")
    except (AdbError, PhoneBusyError) as e:
        sys.exit(f"Couldn't finish: {e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    phone = sub.add_parser("phone")
    phone.add_argument("serial")
    phone.add_argument("--name")
    phone.add_argument("--watch", choices=("on", "off"))
    sub.add_parser("calibrate").add_argument("serial")
    sub.add_parser("forget").add_argument("serial")
    account = sub.add_parser("account")
    account.add_argument("name")
    account.add_argument("--gifts", choices=("on", "off"), required=True)
    args = parser.parse_args()

    if args.command == "phone":
        fields = {}
        if args.name:
            fields["name"] = args.name
        if args.watch:
            fields["watch"] = args.watch == "on"
        devices.update(args.serial, **fields)
    elif args.command == "forget":
        if not devices.forget(args.serial):
            sys.exit(f"{args.serial} isn't on the list.")
    elif args.command == "calibrate":
        if not calibrate(args.serial):
            sys.exit(1)
    elif args.command == "account":
        accounts.save_account(args.name, args.gifts == "on")
    show()


if __name__ == "__main__":
    main()
