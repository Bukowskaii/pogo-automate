"""Copies saved Pokedex readings (run.py pokedex) to the Google Sheet, one
tab per type: "Pokedex Normal", "Pokedex Shiny", "Pokedex Lucky", ...

    python -m tools.pokedex_sheet --account NAME
    python -m tools.pokedex_sheet --account NAME --type shiny

No other tab is written to. Needs the current tools/sheets_webhook.gs
deployed; it says so, and sends nothing, if the deployed one is older.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime

from src import accounts, config, pokedex

TIMEOUT_S = 60


class SheetError(Exception):
    pass


def _ask(data=None):
    try:
        request = urllib.request.Request(
            config.SHEETS_WEBHOOK_URL, data=data and json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"} if data else {})
    except ValueError:
        raise SheetError("SHEETS_WEBHOOK_URL in .env isn't a web address") from None
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            reply = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise SheetError(f"the sheet can't be reached ({type(e).__name__})") from None  # the text can hold the address
    except ValueError:
        reply = None
    return reply if isinstance(reply, dict) else {}


def check_script(types):
    known = _ask().get("pokedex") or []
    if missing := [kind for kind in types if kind not in known]:
        raise SheetError(f"the script in the sheet doesn't know {', '.join(missing)} yet. Paste in "
                         "tools/sheets_webhook.gs again and deploy it as a new version (see its first lines)")


def send(account, kind, states):
    read = datetime.fromtimestamp(pokedex.path(account, kind).stat().st_mtime)
    reply = _ask({"kind": "pokedex", "type": kind, "account": account, "read": f"{read:%Y-%m-%d %H:%M}",
                  "rows": pokedex.rows(states)})
    if reply.get("status") != "ok" or reply.get("rows") != len(states):
        why = str(reply.get("message", "no clear answer from the sheet"))
        raise SheetError(f"{kind} wasn't saved: {why.replace(config.SHEETS_WEBHOOK_URL, '(its address)')}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--account", required=True)
    parser.add_argument("--type", action="append", metavar="TYPE", help="default: every one that was read")
    args = parser.parse_args(argv)
    if not config.SHEETS_WEBHOOK_URL:
        sys.exit("SHEETS_WEBHOOK_URL isn't set in .env; see tools/sheets_webhook.gs.")
    if args.account not in accounts.load():
        sys.exit(f"'{args.account}' isn't one of your accounts.")
    try:
        types = [pokedex.type_called(text) for text in args.type or pokedex.TYPES]
    except ValueError as e:
        sys.exit(str(e))
    readings = {kind: states for kind in types if (states := pokedex.load(args.account, kind))}
    missing = [kind for kind in types if kind not in readings]
    if not readings or (args.type and missing):
        sys.exit(f"Nothing read yet for {args.account}: {', '.join(missing)}. Run `run.py pokedex` first.")
    try:
        check_script(readings)
        for kind, states in readings.items():
            send(args.account, kind, states)
            print(f"{kind}: saved to its tab in the sheet ({pokedex.summary(states)})")
    except SheetError as e:
        sys.exit(f"Stopped: {e}.")


if __name__ == "__main__":
    main()
