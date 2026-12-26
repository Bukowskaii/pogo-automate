"""Runs a gift run or a friends scan on a phone picked from the list
(data/devices.json). What send-gifts.bat and scan-friends.bat start.

    python -m tools.launch gifts             asks which phone
    python -m tools.launch scan --phone 2    second on the list
    python -m tools.launch gifts --phone all every phone, a window each
"""

import argparse
import subprocess
import sys

sys.path.insert(0, ".")
from src import config, devices

JOBS = {
    "gifts": ("Send Gifts", lambda serial: ["run.py", "--serial", serial, "gifts"]),
    "scan": ("Scan Friends", lambda serial: ["-m", "tools.scan_friends", "--serial", serial]),
}


def pick(phones, choice):
    """The (serial, name) pairs `choice` means -- a number on the list, a
    serial, a name or 'all' -- or [] if it means none."""
    choice = choice.strip().lower()
    if choice in ("a", "all"):
        return phones
    if choice.isdigit() and 1 <= int(choice) <= len(phones):
        return [phones[int(choice) - 1]]
    return [p for p in phones if choice in (p[0].lower(), p[1].lower())]


def choose(phones, ask=input):
    if len(phones) == 1:
        return phones
    for i, (serial, name) in enumerate(phones, 1):
        print(f"  {i}. {name} ({serial})")
    print("  A. all of them")
    while True:
        chosen = pick(phones, ask("Which phone? "))
        if chosen:
            return chosen
        print("Type a number from the list, or A.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=JOBS)
    parser.add_argument("--phone", help="Number on the list, serial, name or 'all' (default: ask)")
    args = parser.parse_args()

    phones = [(serial, d.get("name") or serial) for serial, d in devices.load().items()]
    if not phones:
        sys.exit("No phones on the list yet. Start watchdog.bat and plug one in over USB.")
    chosen = pick(phones, args.phone) if args.phone else choose(phones)
    if not chosen:
        sys.exit(f"No phone '{args.phone}' on the list.")

    title, command = JOBS[args.job]
    if len(chosen) == 1:
        serial, name = chosen[0]
        print(f"{title} - {name}", flush=True)
        sys.exit(subprocess.run([sys.executable, *command(serial)], cwd=config.ROOT_DIR).returncode)
    for serial, _name in chosen:
        # Its own window, kept open at the end like the .bat's.
        subprocess.Popen(["conhost.exe", "cmd", "/c", sys.executable, "-m", "tools.launch", args.job,
                          "--phone", serial, "&", "pause"], cwd=config.ROOT_DIR)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
