import math
from route_view_budget import choose


def test_route_eligibility_and_ranking():
    views = [(1, 'near', 1, 8), (3, 'detour', 1, 10), (2, 'blocked', 1, 99)]
    outbound = {'near': 2, 'detour': 3, 'blocked': math.inf}
    onward = {'near': 3, 'detour': 5, 'blocked': 1}
    assert choose(views, outbound.get, onward.get, 5, max_detour=2) == views[0]
    assert choose(views[1:], outbound.get, onward.get, 5, max_detour=2) is None
    assert choose(views, outbound.get, onward.get, math.inf) is None


def test_gain_tie_breaks_and_small_negative_error():
    views = [(0, 'a', 0, 3), (0, 'b', 0, 5)]
    assert choose(views, lambda _: 1, lambda _: 1, 2.001) == views[1]
