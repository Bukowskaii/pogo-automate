import io
import json
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from src import config, pokedex
from src.pokedex_page import CAUGHT, MISSING
from tools import pokedex_sheet as tool

STATES = dict.fromkeys(pokedex.LIST_ORDER, MISSING) | {1: CAUGHT}
URL = "https://example.invalid/secret/exec"


class Sending(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for target, name, value in ((pokedex, "FOLDER", Path(folder.name)), (config, "SHEETS_WEBHOOK_URL", URL),
                                    (tool.accounts, "load", lambda: {"Someone": {}}),
                                    (tool.urllib.request, "urlopen", self.urlopen)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        pokedex.save("Someone", "SHINY", STATES, log=lambda m: None)
        self.posts = []
        self.knows = {"status": "ok", "pokedex": list(pokedex.TYPES)}
        self.reply = {"status": "ok", "tab": "Pokedex Shiny", "rows": 1025}

    def urlopen(self, request, timeout):
        if request.data is None:
            answer = self.knows
        else:
            self.posts.append(json.loads(request.data))
            answer = self.reply
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer if isinstance(answer, bytes) else json.dumps(answer).encode())

    def run_tool(self, *args):
        """(what it printed, why it stopped or None)"""
        out = io.StringIO()
        with redirect_stdout(out):
            try:
                tool.main(["--account", "Someone", *args])
            except SystemExit as e:
                return out.getvalue(), e.code
        return out.getvalue(), None

    def test_sends_what_was_read(self):
        out, stopped = self.run_tool()
        self.assertIsNone(stopped)
        self.assertIn("SHINY: saved", out)
        self.assertEqual([p["type"] for p in self.posts], ["SHINY"])
        self.assertEqual(self.posts[0]["rows"][0], [1, "Bulbasaur", "KANTO", "caught"])
        self.assertEqual((len(self.posts[0]["rows"]), self.posts[0]["account"]), (1025, "Someone"))

    def test_sends_nothing_to_an_older_script(self):
        for answer in (b"<html>Script function not found: doGet</html>", {"status": "ok"}, {"pokedex": ["LUCKY"]}):
            self.knows = answer
            self.assertIn("deploy it as a new version", self.run_tool()[1])
        self.assertEqual(self.posts, [])

    def test_refusal_is_not_taken_for_success(self):
        for answer in ({"status": "error", "message": "the tab belongs to Other"}, {"status": "ok"}, b"<html>"):
            self.reply = answer
            self.assertIn("wasn't saved", self.run_tool()[1])

    def test_address_is_not_shown(self):
        self.knows = urllib.error.URLError(f"no route to {URL}")
        self.assertNotIn("secret", self.run_tool()[1])
        self.knows, self.reply = {"pokedex": list(pokedex.TYPES)}, {"status": "error", "message": f"no: {URL}"}
        self.assertNotIn("secret", self.run_tool()[1])
        with mock.patch.object(config, "SHEETS_WEBHOOK_URL", "example.invalid/secret/exec"):
            self.assertIn("isn't a web address", self.run_tool()[1])

    def test_type_that_was_not_read(self):
        self.assertIn("Nothing read yet", self.run_tool("--type", "lucky")[1])
        self.assertIn("isn't one of", self.run_tool("--type", "main")[1])
        self.assertEqual(self.posts, [])


if __name__ == "__main__":
    unittest.main()
