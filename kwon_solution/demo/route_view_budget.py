"""Select useful camera views along a frontier route without changing safety filters."""
import math


def choose(views, from_robot, to_frontier, direct, max_detour=2.5):
    """Return best view, or None when every known route exceeds the detour budget.

    A non-finite route is not a reachable detour. The inputs have already passed
    the existing visibility, room, blocked-zone and raised-obstacle filters.
    """
    if not math.isfinite(direct):
        return None
    options = []
    for view in views:
        _, xy, _, gain = view
        a, b = from_robot(xy), to_frontier(xy)
        if not math.isfinite(a) or not math.isfinite(b):
            continue
        extra = max(0.0, a + b - direct)
        if extra <= max_detour:
            options.append((gain / (1.0 + extra), view))
    return max(options, key=lambda pair: pair[0])[1] if options else None
