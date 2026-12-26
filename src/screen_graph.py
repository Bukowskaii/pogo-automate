"""Directed graph of known screens and the taps/swipes that connect
them -- the map GraphNavigator (src/graph_navigator.py) walks to get
from wherever the device currently is to any other known screen.

Built up incrementally, live, against the real device: an edge only
belongs here once it's been confirmed to actually land where it
claims to, never guessed from a screenshot alone.

EDGES: from_screen -> list of edge dicts:
    action  human-readable label, for logging
    tap     ("point", name) | ("template", name) |
            ("swipe", (x1,y1,x2,y2,duration_ms)) |
            ("swipe", {profile: (x1,y1,x2,y2,duration_ms)})
            A plain tuple is device-agnostic (rare for swipes -- most
            swipe geometry shifts with screen offsets). A dict keyed by
            coordinates.profile_key_for() is how a device-specific
            swipe like next_friend is expressed here; GraphNavigator
            resolves it against self.profile at execution time.
    to      frozenset of screen names this tap can land on (usually
            one, but some taps are state-dependent -- e.g. tapping the
            profile icon from overworld lands on player_profile_me OR
            straight on friends_list depending on what was last open)
"""

from src.gift_state_machine import SWIPE_NEXT_FRIEND_BY_PROFILE

EDGES = {
    "overworld": [
        {"action": "open_profile", "tap": ("point", "player_profile"),
         "to": frozenset({"player_profile_me", "friends_list"})},
    ],
    "player_profile_me": [
        {"action": "open_friends", "tap": ("point", "friends_tab"),
         "to": frozenset({"friends_list"})},
        {"action": "close_profile_modal", "tap": ("template", "close_x_icon_solid"),
         "to": frozenset({"overworld"})},
    ],
    "friends_list": [
        {"action": "enter_first_friend", "tap": ("point", "first_friend_gift"),
         "to": frozenset({"gift_preview", "friend_detail"})},
        {"action": "close_profile_modal", "tap": ("template", "close_x_icon_solid"),
         "to": frozenset({"overworld"})},
    ],
    "friends_sort_menu": [
        {"action": "close_sort_menu", "tap": ("template", "close_x_icon_solid"),
         "to": frozenset({"friends_list"})},
    ],
    "friend_detail": [
        {"action": "close_friend_detail", "tap": ("template", "close_x_icon_solid"),
         "to": frozenset({"friends_list"})},
        {"action": "next_friend", "tap": ("swipe", SWIPE_NEXT_FRIEND_BY_PROFILE),
         "to": frozenset({"gift_preview", "friend_detail"})},
    ],
    "gift_preview": [
        {"action": "skip_preview", "tap": ("template", "close_x_icon_outline"),
         "to": frozenset({"friend_detail"})},
    ],
}
