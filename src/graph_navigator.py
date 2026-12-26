"""Generic shortest-path walker over src.screen_graph.EDGES.

Where src.gift_state_machine.GiftStateMachine encodes the specific,
business-logic-heavy send-gift flow (no-op skips, color-probed dynamic
tap points, irreversible-action guards), this is the general-purpose
counterpart: given any current screen and any target screen both
present in the graph, find the shortest known sequence of taps between
them and walk it -- verifying and logging every hop the same way the
state machine does (start state, the tap itself, landed state).
"""

import time
from collections import deque

from src.navigator import Navigator
from src.template_matcher import find
from src import config, coordinates
from src.screen_graph import EDGES


class NavigationError(RuntimeError):
    pass


class GraphNavigator:
    def __init__(self, adb, log=print, verify_timeout=6):
        self.adb = adb
        self.nav = Navigator(adb, log=log)
        self.log = log
        self.verify_timeout = verify_timeout
        self.profile = coordinates.profile_key_for(adb)

    @property
    def state(self):
        return self.nav.identify()

    # -- tap/swipe execution, logged the same way as GiftStateMachine ----

    def _tap_point(self, name):
        x, y = coordinates.get(self.profile, name)
        self.log(f"  tap point '{name}' @ ({x},{y})")
        self.adb.tap(x, y)

    def _tap_template(self, name, threshold=config.DEFAULT_MATCH_THRESHOLD):
        match = find(self.nav.capture(), name, threshold=threshold)
        if not match:
            self.log(f"  tap template '{name}' -- no match, not tapped")
            return False
        self.log(f"  tap template '{name}' @ {match.center} (score={match.score:.3f})")
        self.adb.tap(*match.center)
        return True

    def _swipe(self, coords):
        x1, y1, x2, y2, duration_ms = coords
        self.log(f"  swipe ({x1},{y1}) -> ({x2},{y2})")
        self.adb.swipe(x1, y1, x2, y2, duration_ms)

    def _execute(self, edge):
        kind, spec = edge["tap"]
        if kind == "point":
            self._tap_point(spec)
        elif kind == "template":
            self._tap_template(spec)
        elif kind == "swipe":
            if isinstance(spec, dict):
                coords = spec.get(self.profile)
                if coords is None:
                    raise NavigationError(
                        f"No swipe calibrated for profile '{self.profile}' on "
                        f"edge '{edge['action']}'"
                    )
                self._swipe(coords)
            else:
                self._swipe(spec)
        else:
            raise NavigationError(f"Unknown tap kind '{kind}' on edge '{edge['action']}'")

    def _wait_for_one_of(self, action, allowed_to):
        deadline = time.time() + self.verify_timeout
        last = None
        while time.time() < deadline:
            last = self.state
            if last in allowed_to:
                self.log(f"{action} -> {last}")
                return last
            time.sleep(0.4)
        raise NavigationError(f"After '{action}', landed on '{last}' (expected one of {sorted(allowed_to)})")

    # -- pathfinding -------------------------------------------------------

    def shortest_path(self, start, target):
        """BFS over EDGES; returns a list of edge dicts to walk, or
        None if target isn't reachable from start in the known graph."""
        if start == target:
            return []
        visited = {start}
        queue = deque([(start, [])])
        while queue:
            screen, path = queue.popleft()
            for edge in EDGES.get(screen, []):
                for landing in edge["to"]:
                    if landing in visited:
                        continue
                    new_path = path + [edge]
                    if landing == target:
                        return new_path
                    visited.add(landing)
                    queue.append((landing, new_path))
        return None

    # -- public entry point -------------------------------------------------

    def navigate_to(self, target, max_hops=10):
        """Replans from the ACTUAL landing screen after every single hop,
        rather than trusting a path computed once up front. Necessary
        because some edges are state-dependent and can land on more
        than one screen (e.g. entering a friend can land on
        gift_preview OR friend_detail depending on whether they have a
        pending gift) -- confirmed live: a precomputed path silently
        assumed the 'nicer' landing and raised when the tap legitimately
        landed on the other one instead of continuing to route from
        there. Re-searching after each hop makes an unexpected-but-known
        landing just another waypoint instead of a failure."""
        current = self.state
        self.log(f"navigate_to('{target}'): start='{current}'")
        if current == target:
            self.log(f"navigate_to('{target}'): already there")
            return current
        for _ in range(max_hops):
            if current is None:
                raise NavigationError(f"navigate_to('{target}'): current screen is unrecognized, nothing to route from")
            path = self.shortest_path(current, target)
            if path is None:
                raise NavigationError(f"navigate_to('{target}'): no known path from '{current}'")
            edge = path[0]
            self._execute(edge)
            current = self._wait_for_one_of(edge["action"], edge["to"])
            if current == target:
                return current
        raise NavigationError(f"navigate_to('{target}'): did not reach it within {max_hops} hops (last='{current}')")
