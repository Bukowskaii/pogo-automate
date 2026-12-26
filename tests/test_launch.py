import unittest

from tools import launch

PHONES = [("AAA1", "S20 FE"), ("BBB2", "S25 Ultra")]


class Picking(unittest.TestCase):
    def test_choices(self):
        for choice, want in (("1", PHONES[:1]), ("2 ", PHONES[1:]), ("a", PHONES), ("ALL", PHONES),
                             ("bbb2", PHONES[1:]), ("s20 fe", PHONES[:1]), ("3", []), ("0", []), ("", [])):
            self.assertEqual(launch.pick(PHONES, choice), want, choice)

    def test_asks_again_and_skips_asking_for_one_phone(self):
        answers = iter(["", "9", "2"])
        self.assertEqual(launch.choose(PHONES, ask=lambda _: next(answers)), PHONES[1:])
        self.assertEqual(launch.choose(PHONES[:1], ask=None), PHONES[:1])

    def test_commands_never_name_an_account(self):
        for _title, command in launch.JOBS.values():
            self.assertIn("AAA1", command("AAA1"))
            self.assertNotIn("--account", command("AAA1"))


if __name__ == "__main__":
    unittest.main()
