"""How many of each item to keep. Items you haven't set are never touched.

    python -m tools.items                                    list the limits
    python -m tools.items keep "Great Ball" 0                for every account
    python -m tools.items keep "Ultra Ball" 200 --account NAME   for one account
    python -m tools.items never "Great Ball"                 stop touching it
    python -m tools.items auto 3 --account NAME              let the watchdog throw away what's
                                                             over, at most every 3 days
    python -m tools.items auto off --account NAME
"""

import argparse
import sys

sys.path.insert(0, ".")
from src import accounts, cleanup_schedule, item_limits


def show():
    data = item_limits.load()
    groups = [("Every account", data["everyone"])] + [(f"Only {a}", v) for a, v in sorted(data["accounts"].items())]
    for title, limits in groups:
        if limits or title == "Every account":
            print(f"{title}:")
        for name, keep in sorted(limits.items()):
            print(f"  {name:<24}{'never touched' if keep is None else f'keep {keep}'}")
    if not any(limits for _, limits in groups):
        print("  no limits yet, so nothing would be thrown away")
    print("Cleaned out by the watchdog:")
    automatic = {a: entry for a, entry in sorted(cleanup_schedule.load().items()) if entry.get("days")}
    for account, entry in automatic.items():
        days = entry["days"]
        print(f"  {account}  every {'day' if days == 1 else f'{days} days'}, "
              + (f"last done {entry['last'].replace('T', ' ')}" if entry.get("last") else "not done yet"))
        if entry.get("stopped"):
            print(f"      STOPPED until you switch it on again or a cleanup by hand works: {entry['stopped']}")
    if not automatic:
        print("  no account")


def whole_number(text):
    if not text.isdigit():
        raise argparse.ArgumentTypeError(f"'{text}' isn't a whole number")
    return int(text)


def days(text):
    """Whole days, or None for off."""
    if text == "off":
        return None
    if not text.isdigit() or not 1 <= int(text) <= 365:
        raise argparse.ArgumentTypeError(f"'{text}' isn't a number of days (1 to 365) or off")
    return int(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    keep, never = sub.add_parser("keep"), sub.add_parser("never")
    for p in (keep, never):
        p.add_argument("item")
        p.add_argument("--account", help="Only for this account (default: every account)")
    keep.add_argument("number", type=whole_number)
    auto = sub.add_parser("auto")
    auto.add_argument("days", type=days)
    auto.add_argument("--account", required=True)
    args = parser.parse_args(argv)

    if args.command and args.account is not None and args.account not in accounts.load():
        sys.exit(f"'{args.account}' isn't one of your accounts: {', '.join(accounts.load())}")
    if args.command == "auto":
        cleanup_schedule.switch(args.account, args.days)
    elif args.command:
        name, guess = item_limits.known_name(args.item)
        if name is None:
            sys.exit(f"'{args.item}' isn't an item these scripts know."
                     + (f" Did you mean '{guess}'?" if guess else "")
                     + f"\nThey are: {', '.join(item_limits.KNOWN_ITEMS)}")
        item_limits.change(name, args.number if args.command == "keep" else None, args.account)
    show()


if __name__ == "__main__":
    main()
