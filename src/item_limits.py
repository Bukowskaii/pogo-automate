"""How many of each item to keep (data/item_limits.json), set with
tools/items.py.

    {"everyone": {"Great Ball": 0}, "accounts": {"NAME": {"Great Ball": 50}}}

An account's own number wins over everyone's; None there means "never
touch this one on this account". An item with no number is never touched.
"""

import difflib

from src import config, jsonfile
from src.item_bag import key

LIMITS_FILE = config.DATA_DIR / "item_limits.json"

# Everything seen with a bin icon, by section, in the order of the bag. Any
# of it can have a limit; whether it should is up to whoever sets them. Other
# names are refused, so a typing mistake or a misreading can't become one.
SECTIONS = (
    ("Potion", "Super Potion", "Hyper Potion", "Max Potion", "Revive", "Max Revive"),
    ("Poké Ball", "Great Ball", "Ultra Ball"),
    ("Razz Berry", "Nanab Berry", "Pinap Berry", "Golden Razz Berry", "Silver Pinap Berry"),
    ("Incense", "Max Mushroom", "Star Piece", "Lucky Egg"),
    ("Rare Candy", "Rare Candy XL", "Mysterious Component", "Rocket Radar", "Shadow Shard", "Purified Gem",
     "Max Particle Pack", "Poffin"),
    ("Remote Raid Pass", "Premium Battle Pass"),
    ("Lure Module", "Glacial Lure Module", "Mossy Lure Module", "Magnetic Lure Module", "Rainy Lure Module",
     "Golden Lure Module"),
    ("Fast TM", "Charged TM", "Elite Fast TM", "Elite Charged TM"),
    ("Sun Stone", "King's Rock", "Metal Coat", "Dragon Scale", "Upgrade", "Sinnoh Stone", "Unova Stone"),
)
KNOWN_ITEMS = tuple(name for section in SECTIONS for name in section)
_KNOWN = {key(n): n for n in KNOWN_ITEMS}
_SECTION = {key(n): i for i, section in enumerate(SECTIONS) for n in section}


def known(name):
    return key(name or "") in _KNOWN


def section(name):
    """How far down the bag an item's section is, or None if it isn't known."""
    return _SECTION.get(key(name or ""))


def load(path=None):
    data = jsonfile.load(path or LIMITS_FILE)
    return {"everyone": data.get("everyone", {}), "accounts": data.get("accounts", {})}


def known_name(text):
    """(the item `text` means, None), or (None, the likeliest item or
    None). "pokeballs" is close enough to be sure of; "Pinap" isn't."""
    typed = key(text)
    for spelling in (typed, typed.removesuffix("s")):
        if spelling in _KNOWN:
            return _KNOWN[spelling], None
    close = difflib.get_close_matches(typed, _KNOWN, n=1, cutoff=0.6)
    return None, _KNOWN[close[0]] if close else None


def change(name, keep, account=None, path=None):
    """Keep `keep` of an item (None: never touch it), for everyone or
    one account."""
    def edit(data):
        limits = data.setdefault("everyone", {})
        if account is not None:
            limits = data.setdefault("accounts", {}).setdefault(account, {})
        for old in [n for n in limits if key(n) == key(name)]:
            del limits[old]
        if keep is not None or account is not None:
            limits[name] = keep
    jsonfile.update(path or LIMITS_FILE, edit)


def for_account(account, path=None):
    """{key(item): how many to keep} for one account."""
    data = load(path)
    limits = {**{key(n): v for n, v in data["everyone"].items()},
              **{key(n): v for n, v in data["accounts"].get(account, {}).items()}}
    return {n: v for n, v in limits.items() if v is not None and n in _KNOWN}
