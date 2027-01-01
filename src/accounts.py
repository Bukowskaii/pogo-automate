"""Which Pokemon GO account is on a phone right now.

Accounts move between phones here, so a phone can't stand in for an
account. The trainer name is read off the overworld (src.account_ocr),
which gets the odd letter wrong, and matched against the accounts the
user has confirmed (data/accounts.json). A name that matches none of
them becomes a question for the user (src.questions) -- it's never
guessed, because everything a gift run records is filed under it.
"""

import difflib
import time
from collections import Counter

from src import account_ocr, config, jsonfile

ACCOUNTS_FILE = config.DATA_DIR / "accounts.json"

# Across 26 saved overworld captures the right account's best reading
# scored 0.8-1.0 and the wrong one's stayed well under this.
MATCH_RATIO = 0.8
# How much better the best account must be than the runner-up.
MATCH_MARGIN = 0.1
# Below a match but near enough to suggest in the confirmation window.
HINT_RATIO = 0.5
# Checks in a row that must agree before acting on a change.
KNOWN_CHECKS = 2
NEW_CHECKS = 3


def load(path=None):
    """{name: {"gifts": bool, "aliases": [misreadings the user has
    said mean this account]}}"""
    return jsonfile.load(path or ACCOUNTS_FILE)


def save_account(name, gifts, alias=None, path=None):
    def change(accounts):
        entry = accounts.setdefault(name, {"gifts": bool(gifts), "aliases": []})
        entry["gifts"] = bool(gifts)
        if alias and alias != name and alias not in entry["aliases"]:
            entry["aliases"].append(alias)
    jsonfile.update(path or ACCOUNTS_FILE, change)


def similarity(a, b):
    a, b = a.lower().replace(" ", ""), b.lower().replace(" ", "")
    return difflib.SequenceMatcher(None, a, b).ratio()


# A name cut short by the map behind it still has to show this much.
MIN_PREFIX = 8


def likeness(text, name):
    """similarity(), but a reading that lost the end of the name (seen
    live: "SirFbbleThe" for SirPebbleThe3rd) is compared with as much of
    the name as it has. Never quite 1, so a whole name beats a part."""
    n = len(text)
    if not MIN_PREFIX <= n < len(name):
        return similarity(text, name)
    # Up to two letters longer: some in the middle may be missing too.
    return max(similarity(text, name), *(0.95 * similarity(text, name[:n + extra]) for extra in range(3)))


def match(text, accounts):
    """The confirmed account `text` is a reading of, or None."""
    scores = sorted(((max(likeness(text, n) for n in [name, *entry.get("aliases", [])]), name)
                     for name, entry in accounts.items()), reverse=True)
    if not scores or scores[0][0] < MATCH_RATIO:
        return None
    if len(scores) > 1 and scores[0][0] < 1 and scores[0][0] - scores[1][0] < MATCH_MARGIN:
        return None
    return scores[0][1]


def identify(screenshot, accounts):
    """("known", account), ("new", text read) or (None, None) when the
    name can't be read or could be more than one account."""
    by_line = account_ocr.read_name_candidates(screenshot)
    found = {m for texts in by_line for m in (match(t, accounts) for t in texts) if m}
    if found:
        return ("known", found.pop()) if len(found) == 1 else (None, None)
    # Map texture reads as different junk through each filter; a real
    # name reads (nearly) the same through at least two.
    for texts in by_line:
        names = [n for n in map(account_ocr.name_in, texts) if n]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if similarity(a, b) >= MATCH_RATIO:
                    if any(likeness(a, n) >= MATCH_RATIO for n in accounts):
                        return None, None  # too close to call between accounts
                    return "new", a
    return None, None


class AccountTracker:
    """Follows the account on one phone, one overworld capture per check."""

    def __init__(self, log, ask, answered, identify=identify, load=load):
        self.log = log
        self.ask = ask            # ask(text, screenshot): question for the user
        self.answered = answered  # answered(): drop any open question
        self.identify = identify
        self.load = load
        self.current = None
        self.read = False  # whether the latest check read `current` off the screen
        self.pending = None  # (kind, name) differing from current
        self.count = 0

    def see(self, screenshot):
        self.read = False
        kind, name = self.identify(screenshot, self.load())
        if kind is None:
            return
        if kind == "known" and name == self.current:
            self.read = True
            self.pending, self.count = None, 0
            return
        same = self.pending is not None and self.pending[0] == kind and (
            self.pending[1] == name or (kind == "new" and similarity(self.pending[1], name) >= MATCH_RATIO))
        self.count = self.count + 1 if same else 1
        self.pending = (kind, name)
        if kind == "known" and self.count >= KNOWN_CHECKS:
            self.log(f"  account: {name}" + (f" (was {self.current})" if self.current else ""))
            self.current, self.read = name, True
            self.pending, self.count = None, 0
            self.answered()
        elif kind == "new" and self.count == NEW_CHECKS:
            self.log(f"  account: '{name}' isn't one I know -- asking on the PC; no gift runs until it's confirmed")
            self.current = None
            self.ask(name, screenshot)

    def confirmed(self):
        """(account on the phone right now, None), or (None, why not)."""
        if self.current is None:
            return None, "the account on this phone isn't confirmed yet"
        if self.pending:
            return None, "the account on this phone may just have changed"
        if not self.read:
            # Somebody may have switched accounts since it was last readable.
            return None, "couldn't read the account name just now"
        return self.current, None

    def for_gifts(self):
        """(account to run gifts as, None), or (None, why not)."""
        account, why_not = self.confirmed()
        if why_not:
            return None, why_not
        if not self.load().get(self.current, {}).get("gifts"):
            return None, f"gifts are off for {self.current}"
        return self.current, None


class AccountNotConfirmed(RuntimeError):
    """Nobody said which account this is, so the run must not start."""


def closest(text, accounts):
    """The confirmed account `text` looks most like, if it's anywhere
    near one -- a hint for the user, not a match."""
    score, name = max(((similarity(text, n), n) for n in accounts), default=(0, None))
    return name if score >= HINT_RATIO else None


def account_for_run(capture, ask, log=print, tries=4, wait_s=3, sleep=time.sleep):
    """The confirmed account on the overworld that capture() shows, for a
    run started by hand. Looks a few times, since the map behind the name
    moves; if it still isn't one we know, ask(text, screenshot) puts it to
    the user and returns their answer. Raises AccountNotConfirmed if they
    don't give one: nothing runs or is saved under a guessed name."""
    accounts, read = load(), ""
    for attempt in range(tries):
        if attempt:
            sleep(wait_s)
        screenshot = capture()
        kind, name = identify(screenshot, accounts)
        if kind == "known":
            return name
        read = name or read
    log(f"  account: {f'{read!r} is not one I know' if read else 'could not read the name'} "
        "-- waiting for you to confirm it in the window that just opened")
    name = ask(read, screenshot)
    if not name:
        raise AccountNotConfirmed("the account wasn't confirmed, so nothing was run or saved")
    return name


def check_still_on(expected, capture, log=print, tries=4, wait_s=3, sleep=time.sleep):
    """Raises AccountNotConfirmed unless the overworld that capture()
    shows still has `expected` on it. For a run that was interrupted:
    somebody may have switched accounts meanwhile."""
    known = load()
    known.setdefault(expected, {})  # --account takes names that aren't on the list
    read = None
    for attempt in range(tries):
        if attempt:
            sleep(wait_s)
        kind, name = identify(capture(), known)
        if name == expected:
            log(f"  account: still {expected}")
            return
        read = name or read
        if kind == "known":
            break
    raise AccountNotConfirmed(f"this run was for {expected}, but after the interruption the phone shows "
                              f"{read or 'a name that could not be read'}")


def check_exactly(expected, capture, tries=12, wait_s=3, sleep=time.sleep):
    """Raises AccountNotConfirmed unless the overworld that capture() shows
    reads as exactly `expected` (or a misreading the user confirmed), on three
    captures and more often than as anything like it. match() also takes names
    a letter or two off, so an account that isn't on the list can pass for
    one that is; that's not good enough for what can't be undone."""
    names = [expected, *load().get(expected, {}).get("aliases", [])]
    captures, exact, similar = 0, 0, Counter()
    for attempt in range(tries):
        if attempt:
            sleep(wait_s)
        before = exact
        for text in (t for texts in account_ocr.read_name_candidates(capture()) for t in texts):
            word = (account_ocr.name_in(text) or "").lower()
            if word in {n.lower() for n in names}:
                exact += 1
            elif any(likeness(word, n) >= MATCH_RATIO for n in names):
                similar[word] += 1
        captures += exact > before
        if captures >= 3 and exact > max(similar.values(), default=0):
            return
    raise AccountNotConfirmed(f"the name on the map didn't clearly read as {expected} "
                              f"({exact} times exactly; also {dict(similar.most_common(3))})")
