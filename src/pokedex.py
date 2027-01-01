"""What's known about the Pokedex itself, and the saved results:
data/pokedex/<ACCOUNT>_<type>.csv, one row per Pokemon."""

import csv
import os
from datetime import datetime
from functools import lru_cache

from src import config
from src.pokedex_page import CAUGHT, MISSING, SEEN

FOLDER = config.DATA_DIR / "pokedex"
FIELDS = ("number", "name", "region", "state")
NOT_LISTED = "not listed"  # the game leaves it out of the list

# As the game writes them, in its order.
ALL_TYPES = ("POKÉMON", "SHINY", "LUCKY", "XXL", "XXS", "G-MAX", "MEGA", "SHADOW", "PURIFIED", "100%")
# These two list only some Pokemon, and Mega some of them twice; G-Max has a
# layout of its own.
CANNOT_READ = ("G-MAX", "MEGA")
TYPES = tuple(kind for kind in ALL_TYPES if kind not in CANNOT_READ)
# Lucky ones are only ever shown once caught, on a pattern that is as flat as
# a silhouette.
NO_SILHOUETTES = ("LUCKY",)
# In the order of the list, which isn't the order of the numbers.
REGIONS = {
    "KANTO": range(1, 152), "JOHTO": range(152, 252), "HOENN": range(252, 387), "SINNOH": range(387, 494),
    "UNOVA": range(494, 650), "KALOS": range(650, 722), "ALOLA": range(722, 808), "GALAR": range(810, 899),
    "HISUI": range(899, 906), "PALDEA": range(906, 1026), "UNIDENTIFIED": range(808, 810),
}
LIST_ORDER = tuple(number for numbers in REGIONS.values() for number in numbers)
_PLACE = {number: place for place, number in enumerate(LIST_ORDER)}


@lru_cache
def names():
    lines = (config.ROOT_DIR / "src" / "pokedex_names.txt").read_text(encoding="utf-8").split("\n")
    return dict(enumerate(lines[:len(LIST_ORDER)], start=1))


def type_called(text):
    """"pokemon" or "Shiny" -> as in TYPES."""
    plain = text.upper().replace("É", "E")
    for kind in TYPES:
        if plain in (kind.replace("É", "E"), kind.removesuffix("%").replace("É", "E")):
            return kind
    raise ValueError(f"'{text}' isn't one of: {', '.join(TYPES)}")


def region_of(number):
    return next(region for region, numbers in REGIONS.items() if number in numbers)


def left_out(before, after):
    """The numbers the game leaves out if `after` directly follows `before`
    in its list. None: that can't be, so something was misread."""
    if before not in _PLACE or after not in _PLACE or _PLACE[after] <= _PLACE[before]:
        return None
    return LIST_ORDER[_PLACE[before] + 1:_PLACE[after]]


def after_last(number):
    return LIST_ORDER[_PLACE[number] + 1:]


def check(states, total, by_region):
    """What's wrong with one type's results, or None. total and by_region
    are what the game says is caught; by_region can have several counts for
    a region, {region: {count, ...}}."""
    unread = [n for n in LIST_ORDER if n not in states]
    if unread:
        return f"{len(unread)} couldn't be read: {', '.join(map(str, unread[:20]))}"
    caught = [n for n in LIST_ORDER if states[n] == CAUGHT]
    for region, counts in by_region.items():
        if len(counts) > 1:
            return f"the game's count for {region} was read as {' and '.join(map(str, sorted(counts)))}"
        count, = counts
        found = sum(n in REGIONS[region] for n in caught)
        if found != count:
            return f"the game says {count} in {region}, but {found} were found"
    # The total makes up for one region without a count, but between two of
    # them mistakes could cancel out.
    uncounted = [region for region, numbers in REGIONS.items()
                 if region not in by_region and any(states[n] != NOT_LISTED for n in numbers)]
    if len(uncounted) > 1:
        return f"the game's counts for {' and '.join(uncounted)} couldn't be read"
    if len(caught) != total:
        return f"the game says {total} caught, but {len(caught)} were found"
    return None


def summary(states):
    found = list(states.values())
    return ", ".join(f"{found.count(state)} {state}" for state in (CAUGHT, SEEN, MISSING, NOT_LISTED))


def path(account, kind):
    return FOLDER / f"{account}_{kind.replace('É', 'E').replace('%', '').lower()}.csv"


def rows(states):
    return [(n, names()[n], region_of(n), states[n]) for n in sorted(states)]


def load(account, kind):
    """{number: state}; {} if there's none yet."""
    try:
        with open(path(account, kind), encoding="utf-8-sig", newline="") as f:
            return {int(row["number"]): row["state"] for row in csv.DictReader(f)}
    except FileNotFoundError:
        return {}


def save(account, kind, states, log=print):
    before = load(account, kind)
    target = path(account, kind)
    target.parent.mkdir(parents=True, exist_ok=True)
    new = target.with_suffix(f".{os.getpid()}.tmp")  # another phone may be saving too
    try:
        with open(new, "w", encoding="utf-8-sig", newline="") as f:  # Excel needs the -sig
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows(rows(states))
        os.replace(new, target)
    finally:
        new.unlink(missing_ok=True)
    log(f"  saved {target} ({datetime.now():%Y-%m-%d %H:%M})")
    for n in sorted(states):
        if before and before.get(n) != states[n]:
            log(f"    {n} {names()[n]}: {before.get(n)} -> {states[n]}")
