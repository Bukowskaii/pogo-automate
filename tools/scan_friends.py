"""Read-only scan of the entire friends list, recording each friend's
Lucky Friend / online / pending-gift state for time-series tracking
(src.roster_history, mirrored to the "Friendship Logging" Sheet).

Observational: it records, it never changes anything about a friend or a
gift. The only taps it makes are the scroll swipe and dismissing a modal
that is covering the list (see GiftStateMachine.dismiss_blocking_overlay
-- a pending Remote Trade Request greys the whole list out, and it has
to be closed rather than waited out before anything can be read).
Scrolls with overlap so nothing is skipped between captures, and
dedupes by name within the pass so that overlap doesn't double-count.
Each capture's first row is dropped (header-adjacent, different
internal padding -- see src.friends_list_parser) EXCEPT on the very
first capture of the run: that row is the first friend in the whole
list, and there's no earlier capture that already caught them in a
trustworthy position -- confirmed live, always excluding it meant the
first friend in the list was silently dropped on every run.

Saves every capture's screenshot to config.SCREENSHOTS_DIR under a
per-run subfolder, named by scroll index, so a scan can be debugged
after the fact (e.g. checking exactly what a given scroll step saw)
without needing to reproduce it live.

If any row on screen shows an active raid/battle invite (a distinct
yellow-highlighted row), the whole capture is re-taken after waiting
for it to clear rather than just re-parsing that one row -- confirmed
live, the invite row's unusual height shifted the divider detected for
the row right after it too, garbling that neighbor's name even though
it had no invite of its own.

If another app comes to the front the scan waits for the game to be back
(src.app_focus) and re-scrolls from the top; friends already recorded
aren't recorded again.

Usage:
    python -m tools.scan_friends
    python -m tools.scan_friends --max-scrolls 5   # bounded test run
"""

import argparse
import sys
import time
from datetime import datetime

import cv2

sys.path.insert(0, ".")
from src.adb_client import AdbClient, AppNotInFrontError
from src.app_focus import AppWaiter
from src.gift_state_machine import GiftStateMachine
from src.phone_lock import phone_lock
from src.run_logger import logged_failures, make_run_logger
from src import account_ocr, accounts, config, devices, friends_list_parser, questions, roster_history, sheets_log

SCROLL_SWIPE = (540, 1700, 540, 700, 5000)  # slow (speed, not distance, is what
# avoids fling -- confirmed live: a 1400px/400ms swipe (3.5 px/ms) produced ZERO
# overlap between captures, silently skipping an unknown number of friends. Kept
# at the same ~0.2 px/ms speed as every validated-safe distance below it. Pushed
# as far as tested is safe: 1000px gave a consistent 1-2 row overlap across
# repeated tests (never zero); 1200px at the SAME speed DID hit zero overlap once
# in testing, so it's deliberately not used despite fewer total scrolls being
# preferable -- the risk of silently skipped friends outweighs the speed gain.
# An earlier, shorter swipe (400px) was reliable but wastefully redundant --
# confirmed live, it left 3-4 already-seen rows on screen per scroll, tripling
# OCR work and producing duplicate entries when the same row got OCR'd slightly
# differently across repeat passes.
CONSECUTIVE_NO_NEW_STOP = 3

# How many scrolls back a capture's content can legitimately match before
# it counts as a scroll-position REGRESSION rather than normal overlap.
# Confirmed live on a 595-friend account: a ~20-minute scan (long enough to
# accumulate real background changes -- new gifts, invites, online-status
# flips -- while scrolled) had the friends list's RecyclerView silently
# snap back to content last seen ~40 scrolls earlier, mid-run, with no
# error and no state-screen change (sm.state stayed 'friends_list'
# throughout, so the existing "did we leave friends_list" recovery check
# never fired). Corroborating evidence caught in the same run: a row whose
# name label and activity text belonged to two different friends -- a
# stale RecyclerView view-holder render, consistent with the list's
# adapter being invalidated/refreshed mid-scroll. Once regressed, every
# subsequent scroll re-showed already-`seen` friends and silently tripped
# CONSECUTIVE_NO_NEW_STOP, falsely reporting "reached the end" at 143 of
# 595 friends. Normal overlap between consecutive captures is always 1-2
# scrolls back (never more, given SCROLL_SWIPE's calibrated distance) --
# REGRESSION_GAP is set well above that so it only fires on a genuine jump.
REGRESSION_GAP = 8

# Extra scrolls allowed, past how far down we were, to get back to new
# friends after an interruption.
CATCH_UP_MARGIN = 3


class ScanRegressionError(RuntimeError):
    pass


class ScanUnreadableError(RuntimeError):
    pass


# Captures in a row that don't parse into row-shaped rows before the scan
# gives up. A couple is normal -- the list can be mid-load, or a modal can
# take a beat to clear -- but this must be bounded, or a list that stays
# covered spins here forever instead of reporting a problem.
MAX_CONSECUTIVE_BAD_CAPTURES = 5

# Raid/battle invites cap at 120s in-game; wait a little past that before
# giving up. While active, the invite banner REPLACES the gift icon in a
# friend's activity line, so gift_from_them (and the two time fields) read
# as unreliable/wrong, not just missing -- confirmed live, a friend showed
# gift_from_them=False during an active invite and a real pending gift
# moments after it cleared. Worth the wait since this is a rare event and
# getting it wrong actively misleads the one signal this tool exists for.
#
# The wait has to happen for the WHOLE capture, before any row in it is
# parsed for recording -- not just for the affected friend's own row.
# Confirmed live: the invite row's unusual height shifted the divider
# detected for the NEXT row too, garbling that neighbor's name even though
# it had no invite of its own. Re-parsing only the one affected friend
# after their invite cleared didn't fix the neighbor, since its row bounds
# were already computed from the stale, invite-distorted capture.
INVITE_WAIT_TIMEOUT = 130
INVITE_POLL_INTERVAL = 8


def _rows_overlapping(bounds, bands):
    """Indices of rows that intersect one of `bands` -- i.e. rows that
    are really part of a banner rather than a friend.

    The banner's distorting effect on the row BELOW it is handled by
    friends_list_parser.plausible_rows instead of a neighbour rule here:
    the distortion always shows up as a wrong row height, and filtering
    on that keeps the perfectly good rows further down which a
    "everything within a row-height of a banner" rule would have thrown
    away."""
    return {i for i, (y1, y2) in enumerate(bounds)
            if any(y1 < b2 and y2 > b1 for b1, b2 in bands)}


def _rows_to_record(rows, usable, bounds, at_list_top):
    """`rows` (one per bound in `usable`) minus the row next to the header.

    Only the very first capture (of the whole run, or after a recovery
    re-navigation) keeps it -- in every later one it's cut off by the
    header, and was already caught whole in the previous (overlapping)
    capture. If it has been dropped as unusable already, the next row is a
    whole one and must stay: the friend-requests banner sits still while
    the list scrolls under it, so this used to lose a friend per scroll."""
    if at_list_top or usable[0] != bounds[0]:
        return rows
    return rows[1:]


def _classify_tinted_rows(img, log):
    """Splits the capture's tinted rows into (trade_bands, wait_bands).

    trade_bands also takes the "N people sent you Friend Requests" banner:
    it stays until it's answered, so waiting on it is just as pointless
    (seen live 2026-12-26: a full 130s wasted at the top of the list).
    Anything not positively identified as one of those goes in
    wait_bands, so an unrecognised tinted row still gets the original
    wait-and-re-read treatment rather than being silently ignored."""
    trade, wait = [], []
    for band in friends_list_parser.tinted_bands(img):
        kind = friends_list_parser.classify_tinted_band(img, band)
        if kind in ("trade_request", "friend_requests"):
            trade.append(band)
        else:
            wait.append(band)
        log(f"  tinted row at y={band[0]}-{band[1]} classified as '{kind}'")
    return trade, wait


def _wait_for_invites_to_clear(nav, log):
    """Polls the whole screen until no row shows an active invite, or the
    timeout elapses. Doesn't return anything -- the caller re-captures
    and re-parses from scratch afterward regardless of how this ends, so
    even a timeout just means proceeding with whatever's on screen."""
    deadline = time.time() + INVITE_WAIT_TIMEOUT
    logged = False
    while time.time() < deadline:
        # Classify rather than just checking for a tint: a trade request
        # is tinted identically and never clears, so a tint-only check
        # here would wait out the full timeout every single poll cycle.
        # Also cheaper than parsing -- this loop only needs the yes/no,
        # and a full parse would OCR every row's name and status text and
        # throw it away, every 8 seconds for up to two minutes.
        _, still_waiting = _classify_tinted_rows(nav.capture(), lambda _m: None)
        if not still_waiting:
            if logged:
                log("  invite(s) cleared")
            return
        if not logged:
            log(f"  active invite detected on screen, waiting for it to clear (up to {INVITE_WAIT_TIMEOUT}s)...")
            logged = True
        time.sleep(INVITE_POLL_INTERVAL)
    log(f"  invite still active after {INVITE_WAIT_TIMEOUT}s -- proceeding anyway "
        f"(affected row(s) may have wrong gift_from_them/time fields)")


def scan(adb, log, max_scrolls=None, debug_dir=None, account=None):
    sm = GiftStateMachine(adb, log=log)
    # Same opening line the send-gift flow writes, for the same reason:
    # every recorded row is stamped with device AND account (they aren't
    # 1:1 -- see src.roster_history), so a log has to say which pair it
    # was scanning or its rows can't be matched back to it later.
    log(f"Starting friends-list scan (device={adb.serial!r}, account={account!r}, "
        f"max_scrolls={max_scrolls})")
    waiter = AppWaiter(adb, log)
    waiter.run(sm.ensure_overworld)
    account_name = account
    if account_name is None:
        # Device serial alone can't stand in for account -- see
        # src.account_ocr's docstring -- so read the account's own
        # username here, once per scan, while still on overworld.
        # An explicit account name skips this.
        account_name = accounts.account_for_run(
            lambda: waiter.run(sm.nav.capture), log=log,
            ask=lambda text, img: questions.ask_now(adb.serial, text, account_ocr.name_picture(img)))
    log(f"Account: {account_name}")

    def enter_list():
        sm.ensure_overworld()
        sm.open_profile()
        sm.open_friends()

    waiter.run(enter_list)

    if debug_dir is None:
        debug_dir = config.SCREENSHOTS_DIR / f"scan_{datetime.now():%Y%m%d_%H%M%S}_{adb.serial}"
    debug_dir.mkdir(parents=True, exist_ok=True)
    log(f"Debug screenshots: {debug_dir}")

    seen = set()
    first_seen_scroll = {}  # name -> scroll_count when first recorded, for regression detection
    no_new_streak = 0
    bad_captures = 0
    scroll_count = 0
    total_recorded = 0
    prev_raw_names = None
    at_list_top = True  # separate from scroll_count -- a recovery re-navigation
    # can put us back at the top of the list without scroll_count itself resetting
    # (scroll_count also numbers debug screenshots and bounds --max-scrolls, so it
    # must stay monotonic; this flag alone controls the "keep the first row" rule)

    lost_place = False  # another app took over; re-enter the list first
    top_scroll = 0  # scroll_count when we were last at the top of the list
    deepest = 0  # the furthest from the top we've been, in scrolls
    catch_up_until = -1

    def restart_from_top():
        nonlocal at_list_top, prev_raw_names, catch_up_until, top_scroll, no_new_streak, deepest
        # Off the list long enough for somebody to have switched accounts.
        sm.ensure_overworld()
        accounts.check_still_on(account_name, sm.nav.capture, log=log)
        enter_list()
        at_list_top = True
        prev_raw_names = None
        no_new_streak = 0
        # Nothing on the way back down is new; that isn't the end
        # of the list, nor the list jumping backwards.
        deepest = max(deepest, scroll_count - top_scroll)
        catch_up_until = scroll_count + deepest + CATCH_UP_MARGIN
        top_scroll = scroll_count

    while max_scrolls is None or scroll_count < max_scrolls:
        try:
            if lost_place:
                restart_from_top()
                lost_place = False
            # A pending Remote Trade Request drops a modal over the list: the
            # list greys out behind it (often still showing its loading
            # spinner), row dividers stop making sense, and the whole capture
            # parses into a couple of enormous bogus "rows". Confirmed live --
            # one such capture produced rows 851px and 611px tall against a
            # normal 345px, and the grey tint read as a raid invite, so the
            # scan sat waiting out INVITE_WAIT_TIMEOUT for something that was
            # never going to clear. It has to be dismissed, not waited out.
            if sm.dismiss_blocking_overlay("friends_list"):
                log("  dismissed a modal covering the friends list; re-capturing")
                time.sleep(1.0)
            img = sm.nav.capture()
            # Both a raid invite and a remote trade request render as a
            # pale-tinted row and are indistinguishable by colour, but only
            # ONE of them is worth waiting out (see
            # friends_list_parser.classify_tinted_band). Waiting on a trade
            # request is guaranteed to be wasted -- confirmed live, a scan sat
            # through three consecutive 130s waits on the same pinned request,
            # which has a ~46 hour countdown, and never got past its first
            # capture.
            trade_bands, wait_bands = _classify_tinted_rows(img, log)
            if wait_bands:
                _wait_for_invites_to_clear(sm.nav, log)
                # The wait can run up to 130s with zero taps from this code, which
                # is enough time for something else -- a manual interaction with
                # the device, the game's own idle behavior, anything -- to move
                # the app off friends_list. If that happened, we've lost our
                # scroll position and have to re-enter the list from the top --
                # `seen` already covers everyone recorded so far, so this just
                # costs time re-scrolling past them, not duplicate/wrong data.
                if sm.state != "friends_list":
                    log("  left friends_list during the wait -- "
                        "re-navigating, will re-scroll from the top of the list")
                    restart_from_top()
                img = sm.nav.capture()
                trade_bands, _ = _classify_tinted_rows(img, log)
            cv2.imwrite(str(debug_dir / f"scroll_{scroll_count:04d}.png"), img)

            # A trade-request banner distorts the dividers around it -- the
            # same banner that measures 348px as a tinted band got split into
            # a 211px and a 447px "row" -- so the banner's own rows AND the
            # row immediately below it are dropped rather than recorded. The
            # friends they displace are picked up from a later, overlapping
            # capture once the banner has scrolled away.
            bounds = friends_list_parser.row_bounds(img)
            overlapping = _rows_overlapping(bounds, trade_bands)
            usable = friends_list_parser.plausible_rows(
                [b for i, b in enumerate(bounds) if i not in overlapping])
            if len(usable) < len(bounds):
                log(f"  ignoring {len(bounds) - len(usable)} of {len(bounds)} row(s): "
                    "part of a banner, or distorted by one")

            # Belt and braces behind the overlay dismissal above: whatever the
            # cause, a capture whose rows aren't row-shaped can't be parsed
            # into anything trustworthy, and parse_row would happily return
            # confident nonsense for it (see PLAUSIBLE_ROW_HEIGHT). Skip the
            # capture rather than record that.
            unreadable = friends_list_parser.unreadable_reason(usable)
            if unreadable:
                bad_captures += 1
                if bad_captures > MAX_CONSECUTIVE_BAD_CAPTURES:
                    raise ScanUnreadableError(
                        f"scroll {scroll_count}: the friends list has been unreadable for "
                        f"{bad_captures} captures in a row ({unreadable}). Something is covering "
                        "it that dismissing didn't clear, it never finished loading, or the app "
                        f"isn't on the friends list at all. Recorded {total_recorded} friends "
                        "before stopping; that data is valid, just incomplete."
                    )
                log(f"  skipping this capture ({bad_captures}/{MAX_CONSECUTIVE_BAD_CAPTURES}): "
                    f"{unreadable}")
                time.sleep(1.5)
                continue
            bad_captures = 0

            all_rows = friends_list_parser.parse_rows(img, usable)
            raw_names = {r["name"] for r in all_rows}

            if prev_raw_names is not None and not (prev_raw_names & raw_names):
                log("  WARNING: zero overlap with the previous capture -- some friends were "
                    "likely skipped by this scroll (scrolled too far). Data recorded so far is "
                    "still correct, but there's a gap between the last friend before this "
                    "scroll and the first one after it.")
            prev_raw_names = raw_names

            rows_to_record = _rows_to_record(all_rows, usable, bounds, at_list_top)
            at_list_top = False

            new_this_capture = 0
            for row in rows_to_record:
                if row["name"] in seen:
                    continue
                seen.add(row["name"])
                first_seen_scroll[row["name"]] = scroll_count
                new_this_capture += 1
                total_recorded += 1
                log(f"  {row['name']}: lucky={row['lucky_friend']} online={row['online']} "
                    f"gift_from_them={row['gift_from_them']} gift_pending_from_me={row['gift_pending_from_me']} "
                    f"hearts={row['hearts_relative_fill']}")
                roster_history.record_row(row, device=adb.serial, account=account_name, log=log)

            log(f"scroll {scroll_count}: {len(rows_to_record)} rows seen, {new_this_capture} new (total {total_recorded})")

            if new_this_capture == 0 and scroll_count <= catch_up_until:
                first_seen_scroll.update({n: scroll_count for n in raw_names if n in first_seen_scroll})
            elif new_this_capture == 0:
                matched_scrolls = [first_seen_scroll[n] for n in raw_names if n in first_seen_scroll]
                if matched_scrolls and scroll_count - max(matched_scrolls) >= REGRESSION_GAP:
                    raise ScanRegressionError(
                        f"scroll {scroll_count}: this capture's content matches what was first "
                        f"seen back at scroll {max(matched_scrolls)} ({scroll_count - max(matched_scrolls)} "
                        "scrolls ago) -- the friends list's scroll position appears to have jumped "
                        "backward mid-run (see REGRESSION_GAP comment), not genuinely reached the "
                        f"end. Recorded {total_recorded} friends before stopping; that data is "
                        "still valid, just incomplete -- re-run to pick up the rest."
                    )
                no_new_streak += 1
                if no_new_streak >= CONSECUTIVE_NO_NEW_STOP:
                    log(f"Stopping: no new friends across {no_new_streak} scrolls -- reached the end.")
                    break
            else:
                no_new_streak = 0

            x1, y1, x2, y2, ms = SCROLL_SWIPE
            # Start above the round close button on short screens.
            adb.swipe(x1, min(y1, adb.screen_size().height - 300), x2, y2, ms)
            time.sleep(1.2)
            scroll_count += 1
        except AppNotInFrontError as exc:
            waiter.wait(exc)
            lost_place = True

    log(f"Done. Recorded {total_recorded} friends across {scroll_count} scrolls.")
    # Sheets rows post in the background now (src.sheets_log); wait for
    # the tail of them here so the wait is visible in this run's log
    # rather than happening silently at interpreter exit.
    sheets_log.flush(log=log)
    return total_recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--adb-path", default="adb")
    parser.add_argument("--max-scrolls", type=int, default=None,
                         help="Stop after this many scroll steps; omit to run until the end of the list")
    parser.add_argument("--account", default=None,
                         help="Account name to record in roster_history.csv/the Sheet, skipping the OCR read "
                              "off the overworld screen (faster, and exact -- OCR is best-effort)")
    args = parser.parse_args()

    log = make_run_logger(prefix="scan_friends")
    adb = AdbClient(adb_path=args.adb_path, serial=args.serial, log=log)
    adb.require_device()
    if problem := devices.not_ready(adb):
        sys.exit(problem)
    stopped = None
    with logged_failures(log):
        with phone_lock(adb.serial, "a friends scan", log=log):
            try:
                scan(adb, log, max_scrolls=args.max_scrolls, account=args.account)
            except accounts.AccountNotConfirmed as e:
                stopped = e
    if stopped:
        log(f"Stopped: {stopped}.")
        sys.exit(3)


if __name__ == "__main__":
    main()
