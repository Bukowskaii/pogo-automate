import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from src import accounts

FIXTURES = Path(__file__).parent / "fixtures"
MAR, PEB = "Marigoldii", "SirPebbleThe3rd"
KNOWN = {MAR: {"gifts": True, "aliases": []}, PEB: {"gifts": True, "aliases": []}}


def load(name):
    return cv2.imread(str(FIXTURES / name))


class Reading(unittest.TestCase):
    """Real captures: one account without an XP bar, one with (its name
    sits a line lower, over a pale road)."""

    def setUp(self):
        self.no_bar = load("overworld_1080x2340.png")
        self.bar = load("overworld_name_xp_bar_1080x2400.png")

    def test_both_layouts(self):
        self.assertEqual(accounts.identify(self.no_bar, KNOWN), ("known", MAR))
        self.assertEqual(accounts.identify(self.bar, KNOWN), ("known", PEB))

    def test_accounts_swapped_between_phones(self):
        # The same line sits ~12px further from the bottom on the S20 FE.
        taller = cv2.copyMakeBorder(self.no_bar, 0, 12, 0, 0, cv2.BORDER_REPLICATE)
        self.assertEqual(accounts.identify(taller, KNOWN), ("known", MAR))
        self.assertEqual(accounts.identify(self.bar[:-12], KNOWN), ("known", PEB))

    def test_unconfirmed_account_is_new_not_the_other_one(self):
        kind, text = accounts.identify(self.no_bar, {PEB: KNOWN[PEB]})
        self.assertEqual(kind, "new")
        self.assertEqual(accounts.closest(text, KNOWN), MAR)
        kind, text = accounts.identify(self.bar, {MAR: KNOWN[MAR]})
        self.assertEqual(kind, "new")
        self.assertEqual(accounts.closest(text, KNOWN), PEB)

    def test_no_name_reads_as_nothing(self):
        self.assertEqual(accounts.identify(np.zeros((2340, 1080, 3), np.uint8), {}), (None, None))


class Matching(unittest.TestCase):
    def test_misreadings(self):
        self.assertEqual(accounts.match("Marigoldli", KNOWN), MAR)
        self.assertEqual(accounts.match("SirPebbleTheSrd", KNOWN), PEB)
        self.assertEqual(accounts.match("SirFbbleThe", KNOWN), PEB)  # end lost over a road
        self.assertIsNone(accounts.match("SomeoneElse", KNOWN))
        self.assertIsNone(accounts.match("Sir", KNOWN))
        self.assertIsNone(accounts.match("", KNOWN))

    def test_too_close_to_call(self):
        twins = {"TrainerAnn1": {}, "TrainerAnn2": {}}
        self.assertIsNone(accounts.match("TrainerAnn", twins))
        self.assertEqual(accounts.match("TrainerAnn2", twins), "TrainerAnn2")

    def test_alias(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "accounts.json"
            accounts.save_account(MAR, True, path=path)
            accounts.save_account(MAR, True, alias="Mrnqgxldii", path=path)
            self.assertEqual(accounts.match("Mrnqgxldii", accounts.load(path)), MAR)


class AccountForARun(unittest.TestCase):
    def run_it(self, *seen, answer=None):
        seen, asked = list(seen), []
        with mock.patch.object(accounts, "identify", lambda s, known: s), \
                mock.patch.object(accounts, "load", lambda: KNOWN):
            try:
                name = accounts.account_for_run(lambda: seen.pop(0), ask=lambda t, i: asked.append(t) or answer,
                                                log=lambda m: None, sleep=lambda s: None)
            except accounts.AccountNotConfirmed:
                name = "STOPPED"
        return name, asked

    def test_known_never_asks(self):
        self.assertEqual(self.run_it((None, None), ("new", "Mrgldi"), ("known", MAR)), (MAR, []))

    def test_new_name_runs_only_once_confirmed(self):
        reads = [("new", "NewAcc0unt")] * 4
        self.assertEqual(self.run_it(*reads, answer="NewAccount"), ("NewAccount", ["NewAcc0unt"]))
        self.assertEqual(self.run_it(*reads), ("STOPPED", ["NewAcc0unt"]))

    def test_unreadable_asks_too(self):
        self.assertEqual(self.run_it(*[(None, None)] * 4), ("STOPPED", [""]))

    def test_hint(self):
        self.assertEqual(accounts.closest("Marxxldqi", KNOWN), MAR)
        self.assertIsNone(accounts.closest("", KNOWN))
        self.assertIsNone(accounts.closest("", {}))


class Tracking(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.known = {n: dict(e) for n, e in KNOWN.items()}
        self.asked, self.cleared = [], []
        self.tracker = accounts.AccountTracker(
            lambda m: None, ask=lambda t, i: self.asked.append(t), answered=lambda: self.cleared.append(1),
            identify=lambda seen, known: seen, load=lambda: self.known)

    def see(self, *reads):
        for r in reads:
            self.now += 60
            self.tracker.see(r)

    def account(self):
        return self.tracker.for_gifts()[0]

    def test_needs_agreement_before_first_run(self):
        self.see(("known", MAR))
        self.assertIsNone(self.account())
        self.see(("known", MAR))
        self.assertEqual(self.account(), MAR)

    def test_swap(self):
        self.see(*[("known", MAR)] * 2, ("known", PEB))
        self.assertIsNone(self.account())  # not as either, until it's settled
        self.see(("known", PEB))
        self.assertEqual(self.account(), PEB)

    def test_one_bad_read_changes_nothing(self):
        self.see(*[("known", MAR)] * 2, ("new", "Junk1"), ("known", MAR))
        self.assertEqual(self.account(), MAR)
        self.assertEqual(self.asked, [])

    def test_new_account_asks_once_and_holds_gifts(self):
        self.see(*[("known", MAR)] * 2, *[("new", "NewAccount")] * 6)
        self.assertEqual(self.asked, ["NewAccount"])
        self.assertIsNone(self.account())
        self.known["NewAccount"] = {"gifts": True}
        self.see(*[("known", "NewAccount")] * 2)
        self.assertEqual(self.account(), "NewAccount")
        self.assertTrue(self.cleared)

    def test_unreadable_right_now_and_gifts_off(self):
        self.see(*[("known", MAR)] * 2)
        self.see((None, None))  # somebody may just have switched
        self.assertIsNone(self.account())
        self.see(("known", MAR))
        self.assertEqual(self.account(), MAR)
        self.known[MAR]["gifts"] = False
        self.assertIsNone(self.account())


class StillOn(unittest.TestCase):
    def check(self, *reads):
        looks = iter(reads)
        with mock.patch.object(accounts, "load", lambda: dict(KNOWN)), \
                mock.patch.object(accounts, "identify", lambda shot, known: next(looks)):
            accounts.check_still_on(MAR, lambda: None, log=lambda m: None, sleep=lambda s: None)

    def test_same_account_even_if_it_takes_a_few_looks(self):
        self.check((None, None), ("new", "Junk1"), ("known", MAR))

    def test_switched_or_unreadable_stops_the_run(self):
        for reads in ([("known", PEB)], [("new", "Stranger")] * 4, [(None, None)] * 4):
            with self.subTest(reads), self.assertRaises(accounts.AccountNotConfirmed):
                self.check(*reads)


if __name__ == "__main__":
    unittest.main()
