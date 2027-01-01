"""CLI entry point for pogo_automate.

Examples:
    python run.py devices
    python run.py screenshot
    python run.py gifts --max-friends 10 --dry-run
    python run.py gifts --max-friends 10
    python run.py gifts    # unbounded: runs until out of gifts
    python run.py items    # what tools/items.py's limits would throw away
    python run.py pokedex --type shiny
"""

import argparse
import sys
from datetime import datetime

from src import cleanup_schedule, config, coordinates, devices, gift_history, item_limits, pokedex
from src.accounts import AccountNotConfirmed
from src.adb_client import (AdbClient, AdbConnectionError, AdbError, AdbTimeoutError, AppNotInFrontError,
                            is_network_transport)
from src.phone_lock import PhoneBusyError, phone_lock
from src.run_logger import logged_failures, make_run_logger
from flows.gifts import SendGiftFlow
from flows.items import ItemCleanup, ItemPreview
from flows.pokedex import PokedexReader


def cmd_devices(args, adb):
    devices = adb.list_devices()
    if not devices:
        print("No devices found. Check `adb devices` / USB debugging / cable, "
              "or run `python -m tools.wireless_setup` for Wi-Fi.")
        return
    for serial, state in devices:
        line = f"{serial}\t{state}"
        if is_network_transport(serial) and state == "device":
            try:
                line += f"\t(network -> {adb.hardware_serial(serial)})"
            except AdbError:
                pass
        print(line)


def cmd_screenshot(args, adb):
    adb.require_device()
    size = adb.screen_size()
    print(f"Device screen: {size.width}x{size.height}")
    png_bytes = adb.screencap_png()
    out_path = config.SCREENSHOTS_DIR / f"screen_{datetime.now():%Y%m%d_%H%M%S}.png"
    out_path.write_bytes(png_bytes)
    print(f"Saved: {out_path}")


def cmd_tap(args, adb):
    adb.require_device()
    profile = coordinates.profile_key_for(adb)
    x, y = coordinates.get(profile, args.name)
    adb.tap(x, y)
    print(f"[{profile}] Tapped '{args.name}' at ({x},{y})")


def cmd_points(args, adb):
    adb.require_device()
    profile = coordinates.profile_key_for(adb)
    points = coordinates.load(profile)
    if not points:
        print(f"No calibrated points yet for profile '{profile}'. Run `python -m tools.calibrate`.")
        return
    print(f"Profile: {profile}")
    for name, (x, y) in sorted(points.items()):
        print(f"{name}\t({x},{y})")


def cmd_gifts(args, adb):
    if args.resume and not args.account and not args.dry_run:
        # A resumed run never passes the overworld, where the name is.
        sys.exit("--resume needs --account NAME, so its history isn't saved without one.")
    log = make_run_logger(prefix="gifts")
    adb.log = log  # reconnect notices belong in the run log too
    adb.require_device()
    log(f"Device {adb.serial} via {adb.transport}")
    if problem := devices.not_ready(adb):
        sys.exit(problem)
    flow = SendGiftFlow(
        adb,
        dry_run=args.dry_run,
        max_friends=args.max_friends,
        log=log,
        account=args.account,
    )
    stopped = None
    with logged_failures(log):
        with phone_lock(adb.serial, "a gift run", log=log):
            try:
                flow.run(resume=args.resume)
            except AccountNotConfirmed as e:
                stopped = e
            except Exception:
                flow.save_failure_shot()
                raise
    if stopped:
        log(f"Stopped: {stopped}.")
        sys.exit(3)


def cmd_items(args, adb):
    only = []
    for text in args.only or []:
        name, _ = item_limits.known_name(text)
        if name is None:
            sys.exit(f"'{text}' isn't one of: {', '.join(item_limits.KNOWN_ITEMS)}")
        only.append(name)
    if only and not args.throw_away:
        sys.exit("--only goes with --throw-away.")
    if args.unattended and not args.account:
        sys.exit("--unattended needs --account NAME.")
    log = make_run_logger(prefix="items")
    adb.log = log
    try:
        adb.require_device()
    except AdbError as e:
        log(f"Stopped: {e}.")
        sys.exit(3)
    log(f"Device {adb.serial} via {adb.transport}")
    if problem := devices.not_ready(adb):
        sys.exit(problem)
    job = (ItemCleanup(adb, account=args.account, log=log, only=only or None, unattended=args.unattended)
           if args.throw_away
           else ItemPreview(adb, account=args.account, log=log))
    stopped = None
    with logged_failures(log):
        try:
            with phone_lock(adb.serial, "an item cleanup" if args.throw_away else "an item bag check", log=log):
                try:
                    job.run()
                # Nothing wrong with the cleanup itself: somebody stepped
                # in, or the link dropped. The watchdog tries those again.
                except (AccountNotConfirmed, AppNotInFrontError, AdbConnectionError, AdbTimeoutError) as e:
                    if args.throw_away and job.unchecked:
                        log(f"Interrupted before it could check what is left of {job.unchecked}")
                        raise
                    stopped = e
                except Exception:
                    job.save_failure_shot()
                    raise
            if args.throw_away and not only and not stopped:
                cleanup_schedule.finished(job.account)
        except PhoneBusyError as e:
            stopped = e
    if stopped:
        log(f"Stopped: {stopped}.")
        sys.exit(3)


def cmd_pokedex(args, adb):
    try:
        types = [pokedex.type_called(text) for text in args.type or ("pokemon", "shiny", "lucky")]
    except ValueError as e:
        sys.exit(str(e))
    log = make_run_logger(prefix="pokedex")
    adb.log = log
    adb.require_device()
    log(f"Device {adb.serial} via {adb.transport}")
    if problem := devices.not_ready(adb):
        sys.exit(problem)
    reader = PokedexReader(adb, types, account=args.account, log=log)
    stopped = None
    with logged_failures(log):
        try:
            with phone_lock(adb.serial, "a Pokedex reading", log=log):
                try:
                    reader.run()
                except (AccountNotConfirmed, AppNotInFrontError, AdbConnectionError, AdbTimeoutError) as e:
                    stopped = e
                except Exception:
                    reader.save_failure_shot()
                    raise
        except PhoneBusyError as e:
            stopped = e
    if stopped:
        log(f"Stopped: {stopped}.")
        sys.exit(3)
    if reader.problems:
        sys.exit(1)


def cmd_gift_report(args, adb):
    stats = gift_history.summarize()
    if not stats:
        print("No gift history recorded yet -- run `python run.py gifts` first.")
        return
    order = "sent" if args.sort == "most" else "skipped"
    rows = sorted(stats.items(), key=lambda kv: (-kv[1][order], kv[0]))
    print(f"{'account':<17}{'friend':<30}{'sent':>6}{'skipped':>9}  last_seen")
    for (account, name), s in rows:
        print(f"{account or '(unknown)':<17}{name or '(unreadable)':<30}{s['sent']:>6}{s['skipped']:>9}  {s['last_seen']}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", default=None, help="Phone hardware serial -- reached over USB or Wi-Fi "
                             "(see tools/wireless_setup.py) -- or an ip:port")
    parser.add_argument("--adb-path", default="adb")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="List connected ADB devices")
    sub.add_parser("screenshot", help="Save a screenshot from the device")
    sub.add_parser("points", help="List calibrated named coordinates")

    tap = sub.add_parser("tap", help="Tap a calibrated named point (see tools/calibrate.py)")
    tap.add_argument("name")

    gifts = sub.add_parser("gifts", help="Send gifts to friends (never opens received gifts)")
    gifts.add_argument("--max-friends", type=int, default=None,
                        help="Stop after this many friends; omit to run unbounded until out of gifts")
    gifts.add_argument("--dry-run", action="store_true", help="Log the planned taps/swipes but do not perform them")
    gifts.add_argument("--resume", action="store_true",
                        help="Skip navigation to the first friend; process whoever is currently on screen "
                             "(use after a crash/interruption mid-run, so already-gifted friends aren't re-walked)")
    gifts.add_argument("--account", default=None,
                        help="Account name to record in gift_history.csv/the Sheet, skipping the OCR read "
                             "off the overworld screen (faster, and exact -- OCR is best-effort)")

    items = sub.add_parser("items", help="Show what is in the item bag and what the limits set with "
                                         "tools/items.py would throw away; with --throw-away, do it")
    items.add_argument("--throw-away", action="store_true",
                       help="Really throw away what is over the limits. This can't be undone")
    items.add_argument("--only", action="append", metavar="ITEM",
                       help="With --throw-away: only this item (can be given more than once)")
    items.add_argument("--account", default=None, help="Account name, instead of reading it off the map")
    items.add_argument("--unattended", action="store_true",
                       help="For the watchdog: the name on the map has to read exactly as --account")

    dex = sub.add_parser("pokedex", help="Save which Pokemon are caught to data/pokedex. Only looks")
    dex.add_argument("--type", action="append", metavar="TYPE",
                     help="pokemon, shiny, lucky, xxl, xxs, shadow, purified or 100 (can be given more than once; "
                          "default: the first three)")
    dex.add_argument("--account", default=None, help="Account name, instead of reading it off the map")

    report = sub.add_parser("gift-report", help="Show per-friend gift history (who never receives vs who receives most)")
    report.add_argument("--sort", choices=["skipped", "most"], default="skipped",
                         help="'skipped' (default) surfaces friends most often skipped first -- removal candidates. "
                              "'most' surfaces friends who receive the most gifts first.")

    return parser


def main():
    args = build_parser().parse_args()
    adb = AdbClient(adb_path=args.adb_path, serial=args.serial)

    handlers = {
        "devices": cmd_devices,
        "screenshot": cmd_screenshot,
        "points": cmd_points,
        "tap": cmd_tap,
        "gifts": cmd_gifts,
        "items": cmd_items,
        "pokedex": cmd_pokedex,
        "gift-report": cmd_gift_report,
    }
    handlers[args.command](args, adb)


if __name__ == "__main__":
    sys.exit(main())
