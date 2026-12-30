"""Send-gift run policy, layered on top of src.gift_state_machine.

The state machine (src/gift_state_machine.py) owns navigation: it
knows what screen each action requires and verifies where it actually
lands, raising immediately on anything unexpected. This module only
owns the higher-level policy of *how many* friends to walk and *when
to give up*:
    - stop after max_friends (or run unbounded if None)
    - a friend with SEND GIFT disabled is skipped, not fatal
    - the run stops when the sorted friends list shows a gift from us on
      everyone at the top (GiftStateMachine.everyone_has_a_gift). If that
      can't be told, config.CONSECUTIVE_SKIP_STOP_THRESHOLD skips in a row means
      we're out of gifts to send (see reasoning below), so stop
    - another app in front, or somebody touching the game, pauses the run
      until the phone is free, then it starts again from the first friend
      (src.app_focus)
    - a hard actions-per-run safety cap independent of the above
      (config.max_actions_for_elapsed: grows with run time)

Deliberately does NOT open received gifts (the green OPEN button) --
that's a real, irreversible action the user asked to keep out of
automated runs. skip_preview() only ever uses the X, never OPEN.

The friends list is put into "Can Receive a Gift" order (descending)
automatically before the first friend is entered -- see
GiftStateMachine.ensure_gift_sort -- so the friends walked here are
ones actually able to receive one. SEND GIFT being disabled looks
identical whether it's because (a) this particular friend already has
a pending gift, or (b) you're simply out of gifts to send -- there's
no way to tell those apart from a single occurrence, hence the
skip-streak threshold rather than stopping on the first one.
"""

import random
import time
from datetime import datetime

import cv2

from src import account_ocr, accounts, color_probe, config, friend_detail_icons, gift_history, name_ocr, questions, sheets_log
from src.adb_client import AppNotInFrontError
from src.app_focus import AppWaiter
from src.gift_state_machine import GiftStateMachine, TransitionError
from src.navigator import NavigatorError

SendGiftFlowError = TransitionError


class SendGiftFlow:
    def __init__(self, adb, dry_run=False, max_friends=None, log=print, track_history=True, account=None,
                 max_recoveries=config.MAX_TRANSIENT_RECOVERIES_PER_RUN):
        self.adb = adb
        self.dry_run = dry_run
        self.max_friends = max_friends
        self.log = log
        self.track_history = track_history and not dry_run
        self.actions_taken = 0
        self.started_at = time.monotonic()  # reset at the top of run()
        self.max_recoveries = max_recoveries
        self.recoveries_used = 0
        self.app_waiter = AppWaiter(adb, log)
        self.sm = None if dry_run else GiftStateMachine(adb, log=log)
        # account=None falls back to OCR (see run()) once overworld is
        # reached; passing it explicitly skips that read entirely --
        # faster, and exact where OCR is only best-effort (see
        # src.account_ocr's docstring).
        self.account_name = account
        self.recheck_account = False  # set once the run has been interrupted
        self.confirming = None  # (friend_name, status) once a send has been confirmed

    def _delay(self):
        time.sleep(random.uniform(*config.ACTION_DELAY_RANGE))

    def _guard_action_budget(self):
        cap = config.max_actions_for_elapsed(time.monotonic() - self.started_at)
        if self.actions_taken >= cap:
            raise SendGiftFlowError(f"Hit the actions-per-run safety cap ({cap} after "
                                    f"{(time.monotonic() - self.started_at) / 60:.0f} min), stopping.")
        self.actions_taken += 1

    def _step(self, description, fn):
        self._guard_action_budget()
        if self.dry_run:
            self.log(f"{description} [dry-run]")
            return None
        result = fn()
        self._delay()
        return result

    def _record_history(self, friend_name, sent, status):
        if not self.track_history or friend_name is None:
            return
        self.log(f"  history: '{friend_name}' sent={sent} {status}")
        gift_history.record_event(friend_name, sent, log=self.log, **status)

    def save_failure_shot(self):
        """Screenshots whatever a failure happened on, and logs which
        window had focus. Taken before any recovery taps, because those
        clear the evidence: identify() still names the game screen when
        something small is covering it, so "landed on
        'gift_send_confirm'" alone can't say what ate the tap.
        Best-effort -- must never mask the failure itself."""
        if self.sm is None:
            return
        try:
            path = config.SCREENSHOTS_DIR / f"gift_failure_{self.adb.serial}_{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imwrite(str(path), self.sm.nav.capture())
            self.log(f"  failure screenshot: {path} (focus: {self.adb.focused_window()})")
        except Exception as exc:  # noqa: BLE001
            self.log(f"  couldn't take a failure screenshot ({type(exc).__name__}: {exc})")

    def process_current_friend_with_retry(self):
        """process_current_friend, but a transient mid-send failure
        retries this one friend instead of ending the run.

        Every abrupt end in logs/ is a TransitionError on a step that
        succeeded dozens of times either side of it -- a swallowed tap, a
        screen read a beat too early. The state machine now re-issues
        swallowed taps itself, so what reaches here is the residue: a
        step that failed even after that. Backing out to friend_detail
        and starting the friend over is the cheapest correct response,
        because it keeps our place in the friend card stack -- the
        alternative (re-navigating from the top of the list) re-walks
        everyone already gifted, who now read as disabled, and trips
        CONSECUTIVE_SKIP_STOP_THRESHOLD on that stale streak.

        Retrying a send is safe even if the failed attempt had in fact
        gone through: the retry re-reads the SEND GIFT icon first, sees
        it disabled, and records that gift as sent (see self.confirming).
        It cannot double-send.

        Bounded per run (not per friend) so a genuine, persistent
        breakage still stops the run promptly instead of grinding
        through the whole friends list retrying everyone."""
        self.confirming = None
        try:
            return self.process_current_friend()
        except SendGiftFlowError as exc:
            self.adb.check_untouched()  # raises if somebody's tap caused it
            if self.recoveries_used >= self.max_recoveries:
                self.log(f"Transient failure, but {self.recoveries_used} recoveries already used "
                         "this run -- treating this as a real failure and stopping.")
                raise
            self.recoveries_used += 1
            self.log(f"Transient failure ({self.recoveries_used}/{self.max_recoveries}): {exc}")
            self.save_failure_shot()
            if not self.sm.back_to_friend_detail():
                self.log("Could not get back to a friend's detail screen -- stopping.")
                raise
            self.log("Recovered to friend_detail; retrying this friend once.")
            return self.process_current_friend()

    def process_current_friend(self):
        """Returns True if a gift was sent, False if SEND GIFT was
        disabled for this friend.

        If self.confirming is set, an earlier attempt at this same friend
        got as far as confirming a send. SEND GIFT was active then, so if
        it's disabled now, that attempt's gift did go out."""
        earlier, self.confirming = self.confirming, None
        self._step("skip_preview", self.sm.skip_preview if self.sm else None)
        if self.dry_run:
            self._step("send_gift", None)
            self._step("pick_first_gift", None)
            self._step("confirm_send", None)
            return True

        friend_name = None
        status = {}
        if self.track_history:
            # skip_preview guarantees friend_detail, so the name line
            # and lucky/hearts icons are on screen here regardless of
            # whether this friend gets a gift or is skipped -- read
            # them once off one capture and reuse below.
            img = color_probe.align_card(self.sm.nav.capture())
            friend_name = name_ocr.read_friend_name(img, self.sm.profile)
            status = friend_detail_icons.read_status(img, self.sm.profile)
            status["gift_from_them"] = self.sm.had_gift_preview
            status["device"] = self.adb.serial
            status["account"] = self.account_name
            self.log(f"  friend name (OCR): '{friend_name}', status: {status}")

        result = self._step("send_gift", self.sm.send_gift)
        if result == "friend_detail":
            # Don't believe "disabled" if somebody moved the screen on.
            self.adb.check_untouched()
        if result == "friend_detail" and earlier:
            self.log("  the first attempt's gift did go through")
            self._record_history(earlier[0], sent=True, status=earlier[1])
            return True
        if result == "friend_detail":
            self._record_history(friend_name, sent=False, status=status)
            return False  # disabled -- SEND GIFT had no effect

        self._step("pick_first_gift", self.sm.pick_first_gift)
        self.confirming = (friend_name, status)
        self._step("confirm_send", self.sm.confirm_send)

        # Landing back on friend_detail after confirm_send is NOT proof
        # the gift actually sent -- a live run logged a success here
        # that didn't actually happen. This is a read-only recheck of
        # the same friend already about to be counted, so it doesn't
        # go through _step (no action-budget cost, no loop iteration,
        # doesn't touch the skip streak).
        if not self.sm.verify_send_succeeded():
            raise SendGiftFlowError(
                "confirm_send landed on friend_detail but the SEND GIFT icon "
                "is still active -- the send did not actually go through."
            )
        self._record_history(friend_name, sent=True, status=status)
        return True

    # How long the game gets to show a screen we know once it's back in
    # front; it may be starting from cold.
    RELOAD_TIMEOUT_S = 90

    def _wait_for_app(self, exc):
        """Somebody else has the phone: wait until it's free."""
        while True:
            # Time spent waiting mustn't raise the actions-per-run cap.
            self.started_at += self.app_waiter.wait(exc)
            deadline = time.monotonic() + self.RELOAD_TIMEOUT_S
            try:
                self.adb.watch_touches()
                while self.sm._settled_state() is None and time.monotonic() < deadline:
                    if self.sm.nav.map_is_dimmed(self.sm.nav.capture()):
                        break  # a card over the map; ensure_overworld closes it
                    time.sleep(2)
                return
            except AppNotInFrontError as again:
                exc = again

    def _go_to_first_friend(self):
        """Opens the first friend on a freshly sorted list. False if the
        list shows that nobody on it can be sent a gift."""
        self._step("ensure_overworld", self.sm.ensure_overworld if self.sm else None)
        if self.track_history and self.sm and self.account_name is None:
            # The account's own username is visible on overworld
            # without any extra navigation -- device serial alone
            # can't stand in for account (see src.account_ocr's
            # docstring). An explicit --account skips this.
            self.account_name = accounts.account_for_run(
                self.sm.nav.capture, log=self.log,
                ask=lambda text, img: questions.ask_now(self.adb.serial, text, account_ocr.name_picture(img)))
            self.log(f"  account: {self.account_name}")
        elif self.recheck_account and self.track_history and self.sm:
            accounts.check_still_on(self.account_name, self.sm.nav.capture, log=self.log)
        self.recheck_account = False
        self._step("open_profile", self.sm.open_profile if self.sm else None)
        self._step("open_friends", self.sm.open_friends if self.sm else None)
        self._clear_list()
        self._step("ensure_gift_sort", self.sm.ensure_gift_sort if self.sm else None)
        if self.sm and self.sm.everyone_has_a_gift():
            self.adb.check_untouched()
            self.log("Stopping: everyone on the friends list already has a gift from us.")
            return False
        self._clear_list()
        self._step("enter_first_friend", self.sm.enter_first_friend if self.sm else None)
        return True

    def _clear_list(self):
        """Closes a trade request lying over the friends list, which would
        swallow every tap on it."""
        if self.sm:
            self.sm.dismiss_blocking_overlay("friends_list")

    def _walk_friends(self):
        skipped_in_a_row = 0
        while self.max_friends is None or self.walked < self.max_friends:
            if self.process_current_friend_with_retry():
                self.sent += 1
                skipped_in_a_row = 0
                self.log(f"Sent gift {self.sent} (friend {self.walked + 1})")
            else:
                skipped_in_a_row += 1
                self.log(f"Skipped friend {self.walked + 1} ({skipped_in_a_row} in a row)")
                if skipped_in_a_row >= config.CONSECUTIVE_SKIP_STOP_THRESHOLD:
                    self.log(f"Stopping: {skipped_in_a_row} skips in a row -- out of gifts to send.")
                    break

            self.walked += 1
            is_last = self.max_friends is not None and self.walked >= self.max_friends
            if skipped_in_a_row == 1 and not is_last and self.list_checks_left:
                # Either a one-off or the end of the friends who can receive
                # a gift. Reopening the list re-sorts it, and shows which.
                self.list_checks_left -= 1
                self.log("Checking the friends list for anyone left to send to")
                if self._go_to_first_friend() is False:
                    break
            elif not is_last:
                self._step("next_friend", self.sm.next_friend if self.sm else None)

    def _work_through_list(self, navigate):
        try:
            if navigate and self._go_to_first_friend() is False:
                return
            self._walk_friends()
        except (SendGiftFlowError, NavigatorError, accounts.AccountNotConfirmed):
            self.adb.check_untouched()  # raises if somebody's tap caused it
            raise

    def run(self, resume=False):
        """resume=True skips navigation back to the first friend and
        starts processing from whatever friend is currently on screen.
        Needed after a crash/interruption mid-run -- restarting from
        friend 1 would re-walk everyone already gifted this run (now
        showing SEND GIFT disabled) and trip the consecutive-skip
        threshold on THAT stale streak, stopping before ever reaching
        the friends that hadn't been processed yet."""
        self.started_at = time.monotonic()
        self.log(f"Starting send-gift flow (max_friends={self.max_friends}, dry_run={self.dry_run}, "
                 f"resume={resume}, account={self.account_name!r})")
        if resume:
            self.log("resume=True: skipping navigation to first friend, using current screen as-is")
            if self.account_name is None:
                self.log("resume=True: account name unavailable (didn't pass through overworld this run, "
                         "and none was given via --account)")
        self.sent = self.walked = 0
        self.list_checks_left = config.MAX_LIST_CHECKS_PER_RUN
        navigate = not resume
        if self.sm:
            self.adb.watch_touches()
        while True:
            try:
                self._work_through_list(navigate)
                break
            except AppNotInFrontError as exc:
                self._wait_for_app(exc)
                # Back to the top rather than guessing where the game
                # left us (it may even have restarted). The list is sorted
                # by who can still receive a gift, so this doesn't re-walk
                # the friends already done.
                navigate = self.recheck_account = True
        sent = self.sent

        self.log(f"Done. Sent {sent}, {self.actions_taken} action(s) taken, "
                 f"{self.recoveries_used} transient failure(s) recovered.")
        self._return_to_overworld()
        # Sheets rows post in the background now (src.sheets_log); wait
        # for the tail of them here so the wait is visible in this run's
        # log rather than happening silently at interpreter exit.
        sheets_log.flush(log=self.log)
        return sent

    def _return_to_overworld(self):
        """Leaves the app on the overworld after a completed run rather
        than parked on whichever friend it stopped at.

        Matters beyond tidiness: tools/goplus_watchdog.py does nothing at
        all unless it can confirm it's looking at the overworld, so a run
        that ends on a friend card leaves the watchdog inert until
        something else navigates away. It also means the next run starts
        from a known screen instead of spending its first steps backing
        out of a stale one.

        Best-effort by design -- a run that sent its gifts is not a
        failed run just because the walk back out hit something, so this
        logs and swallows. Note this deliberately runs only on normal
        completion: a run that DIED is left exactly where it broke, so
        the screen can still be inspected, and ensure_overworld at the
        start of the next run cleans it up."""
        if self.sm is None:
            return
        try:
            self.sm.ensure_overworld()
        except Exception as exc:  # noqa: BLE001 -- cleanup must not fail a successful run
            self.log(f"Could not return to overworld after the run (non-fatal): "
                     f"{type(exc).__name__}: {exc}")
