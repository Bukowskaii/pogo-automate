"""The watchdog's phones and accounts. Changes take effect by themselves
within a minute or so; no restart needed.

    python -m tools.devices                               list both
    python -m tools.devices phone SERIAL --name "Pixel"   name a phone
    python -m tools.devices phone SERIAL --watch off      leave a phone alone
    python -m tools.devices forget SERIAL                 drop it (re-added if it's on USB)
    python -m tools.devices account NAME --gifts on       add an account, or set its gift runs
"""

import argparse
import sys

sys.path.insert(0, ".")
from src import accounts, devices


def show():
    print("Phones:")
    for serial, d in devices.load().items():
        print(f"  {serial}  {d.get('name', serial)}{'' if d.get('watch', True) else '  (not watched)'}")
    print("Accounts:")
    for name, a in accounts.load().items():
        print(f"  {name}  gifts {'on' if a.get('gifts') else 'off'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    phone = sub.add_parser("phone")
    phone.add_argument("serial")
    phone.add_argument("--name")
    phone.add_argument("--watch", choices=("on", "off"))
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
    elif args.command == "account":
        accounts.save_account(args.name, args.gifts == "on")
    show()


if __name__ == "__main__":
    main()
