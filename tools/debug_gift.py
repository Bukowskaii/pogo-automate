"""Step-by-step debug CLI for the send-gift state machine.

Each subcommand performs exactly ONE state-machine transition (or a
raw inspection) against the live device and prints the result, so a
session can be built up one verified step at a time instead of
running the whole flow and reverse-engineering a failure afterward.
Transitions refuse to run from the wrong screen and raise immediately
if they land somewhere unexpected -- see src/gift_state_machine.py.

Examples:
    python -m tools.debug_gift screen
    python -m tools.debug_gift score send_gift_icon_active
    python -m tools.debug_gift open-profile
    python -m tools.debug_gift open-friends
    python -m tools.debug_gift enter-first-friend
    python -m tools.debug_gift skip-preview
    python -m tools.debug_gift send-gift
    python -m tools.debug_gift pick-first-gift
    python -m tools.debug_gift confirm-send
    python -m tools.debug_gift next-friend
"""

import argparse
import sys

sys.path.insert(0, ".")
from src.adb_client import AdbClient
from src.gift_state_machine import GiftStateMachine, TransitionError
from src.phone_lock import phone_lock
from src.template_matcher import find


def build(args):
    adb = AdbClient(adb_path=args.adb_path, serial=args.serial)
    adb.require_device()
    return GiftStateMachine(adb, log=print)


def run_transition(args, fn_name):
    sm = build(args)
    try:
        with phone_lock(sm.adb.serial, "debug_gift"):
            result = getattr(sm, fn_name)()
        print(f"OK -> {result}")
    except TransitionError as e:
        print(f"TRANSITION ERROR: {e}")
        sys.exit(1)


def cmd_screen(args):
    sm = build(args)
    print(sm.state)


def cmd_score(args):
    sm = build(args)
    img = sm.nav.capture()
    m = find(img, args.template, threshold=0.0)
    hit = "MATCH" if m.score >= args.threshold else "no match"
    print(f"{args.template}: score={m.score:.4f} at ({m.x},{m.y}) size={m.width}x{m.height} threshold={args.threshold} -> {hit}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--serial", default=None)
    p.add_argument("--adb-path", default="adb")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("screen", help="Identify the current screen").set_defaults(func=cmd_screen)

    score = sub.add_parser("score", help="Show match score for a template against the current screen")
    score.add_argument("template")
    score.add_argument("--threshold", type=float, default=0.85)
    score.set_defaults(func=cmd_score)

    transitions = [
        ("ensure-overworld", "ensure_overworld"),
        ("open-profile", "open_profile"),
        ("open-friends", "open_friends"),
        ("enter-first-friend", "enter_first_friend"),
        ("skip-preview", "skip_preview"),
        ("send-gift", "send_gift"),
        ("pick-first-gift", "pick_first_gift"),
        ("confirm-send", "confirm_send"),
        ("verify-send", "verify_send_succeeded"),
        ("next-friend", "next_friend"),
    ]
    for cli_name, fn_name in transitions:
        sp = sub.add_parser(cli_name, help=f"Run GiftStateMachine.{fn_name}()")
        sp.set_defaults(func=lambda args, fn_name=fn_name: run_transition(args, fn_name))

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
