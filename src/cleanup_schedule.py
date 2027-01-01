"""Which accounts have their item bag cleaned out by the watchdog, and how
often (data/item_cleanups.json). Off unless switched on with tools/items.py.

    {"NAME": {"days": 3, "last": "2026-01-31T16:45:00", "stopped": "why"}}

"last" is the latest finished cleanup, started by hand or not. "stopped"
means the last one failed, or never said how it ended, and there are no
more automatic ones until a cleanup by hand works or it's switched on again.
"""

from datetime import datetime, timedelta

from src import config, jsonfile

SCHEDULE_FILE = config.DATA_DIR / "item_cleanups.json"


def load():
    return jsonfile.load(SCHEDULE_FILE)


def _change(account, **fields):
    """Sets these fields; None removes one."""
    def edit(data):
        entry = data.setdefault(account, {})
        entry.update(fields)
        for name in [n for n, value in entry.items() if value is None]:
            del entry[name]
    jsonfile.update(SCHEDULE_FILE, edit)


def switch(account, days):
    """A cleanup at most every `days` days, or none with None."""
    _change(account, days=days, stopped=None)


def finished(account, now=None):
    _change(account, last=(now or datetime.now()).isoformat(timespec="seconds"), stopped=None)


def stop(account, why):
    """No more automatic ones. None: carry on."""
    _change(account, stopped=why)


def due(account, now=None):
    entry = load().get(account, {})
    days = entry.get("days")
    if not days or entry.get("stopped"):
        return False
    last, wait = entry.get("last"), timedelta(days=days)
    return last is None or (now or datetime.now()) - datetime.fromisoformat(last) >= wait
