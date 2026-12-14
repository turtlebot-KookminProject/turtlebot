"""Outgoing Nav2 boundary tests. All messages and action clients are offline doubles."""
from collections import deque
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from demo_autopilot import Autopilot
from osp_tb4.core import world_to_cell
from test_far_unexplored_guard import compare, planner


def proposal(monkeypatch, retry):
    node = planner()
    node.visited = deque([(1., 1.), (1., 3.)], maxlen=2)
    if retry:
        node._region_guard.failed((3.6, 2.), 60., .85)
    xy = compare(node, [] if retry else [(1., 1.)])[-1]
    assert tuple(xy) == node._region_guard.proposed
    node.visited.append(xy)
    node._idle_pairs, node.sweep_queue = [(98., 99.)], []
    node._strike_at = node.perimeter_choice = node.surface_route = node.pull_choice = None
    node.furniture_choice = node.global_choice = node.local_choice = node.furniture_goal = None
    node.fast_escape = node.face_coverage = node.face_views = node.transit_tree = False
    node.frontier_streak, node.local_streak, node.plan = 3, 2, {"goal": None}
    node._goal_seq, node.last_nav, node.goal_xy = 41, 90., None
    node.near_sector = node.spin = node.action_kind = None
    node.marker_reacquire = node.adaptive = node.pending = False
    node.get_clock = Mock()
    node._publish_plan = Mock()
    client = Mock()
    node.nav = NS(send_goal_async=client)
    node._wrap_send(node.nav)
    del node.event
    monkeypatch.setattr(Autopilot, "event", lambda n, e, **kw: n.events.append(dict(event=e, **kw)))
    return node, xy, client


def withdrawn(node, client):
    client.assert_not_called()
    assert list(node.visited) == [(1., 1.), (1., 3.)]
    assert node._region_guard.proposed is None
    assert not node.pending and node.action_kind is None and node._goal_seq == 41
    assert (node.frontier_streak, node.local_streak, node._gv_consecutive) == (3, 2, 2)
    assert node.goal_xy is None and node.last_nav == 90. and node.plan == {"goal": None}
    assert node._idle_pairs == [(98., 99.)]
    assert not any(e["event"] == "navigate" for e in node.events)
    assert node.events[-1]["event"] == "unexplored_region_skipped"


@pytest.mark.parametrize("retry", [False, True], ids=["probe", "retry"])
@pytest.mark.parametrize(("layer", "ttl"), [("map_msg", 3.), ("sweep_cost", 2.), ("local_costmap", 1.5)])
@pytest.mark.parametrize("fault", ["expire", "occupy", "replace"])
def test_u2_withdraw_between_plan_and_send(monkeypatch, retry, layer, ttl, fault):
    node, xy, client = proposal(monkeypatch, retry)
    msg = getattr(node, layer)
    if fault == "expire":
        sec, nano = divmod(round((100. - ttl + .001) * 1e9), 10**9)
        msg.header.stamp = NS(sec=sec, nanosec=nano)

    def update():
        if node.plan["goal"] is None:
            return
        if fault == "expire":
            node.now = lambda: 100.002
        else:
            target = deepcopy(msg) if fault == "replace" else msg
            target.data[world_to_cell(xy, .05, (0., 0., 0.))] = 100
            if fault == "replace":
                target.header.stamp.sec, target.header.stamp.nanosec = 100, 0
                setattr(node, layer, target)
                if layer == "map_msg":
                    node.map_version += 1

    node._publish_plan.side_effect = update
    node.navigate(xy, .1, "explore")
    withdrawn(node, client)
    assert node._publish_plan.call_count == 2  # proposed, then restored
    assert len(node._region_guard.spent) == int(retry)


def test_u2_expired_on_entry_restores_eviction(monkeypatch):
    node, xy, client = proposal(monkeypatch, False)
    node.local_costmap.header.stamp.sec -= 2
    node.navigate(xy, .1, "explore")
    withdrawn(node, client)


@pytest.mark.parametrize("retry", [False, True])
def test_u2_clear_replacement_keeps_ownership_until_client_call(monkeypatch, retry):
    node, xy, client = proposal(monkeypatch, retry)

    def update():
        node.map_version += 1
        node.map_msg = deepcopy(node.map_msg)
        node.local_costmap = deepcopy(node.local_costmap)
        node.local_costmap.header.stamp = NS(sec=100, nanosec=0)

    owned = []
    node._publish_plan.side_effect = update
    client.side_effect = lambda goal: owned.append(node._region_guard.proposed) or Mock()
    node.navigate(xy, .1, "explore")
    client.assert_called_once()
    assert owned == [tuple(xy)]
    assert node.pending and node._goal_seq == 42 and node.action_kind == "explore"
    assert node._region_guard.proposed is None and node.visited[-1] is xy
    assert sum(e["event"] == "navigate" for e in node.events) == 1


@pytest.mark.parametrize("fault", ["expire", "version", "in_place"])
def test_u2_change_during_last_path_check_withdraws(monkeypatch, fault):
    node, xy, client = proposal(monkeypatch, False)
    safe = node._region_guard._safe

    def intervening_change(*args):
        clear = safe(*args)
        if node.pending:
            if fault == "expire":
                node.now = lambda: 101.001
            elif fault == "version":
                node.map_version += 1
            else:
                node.local_costmap.data[world_to_cell(xy, .05, (0., 0., 0.))] = 100
        return clear

    monkeypatch.setattr(node._region_guard, "_safe", intervening_change)
    node.navigate(xy, .1, "explore")
    withdrawn(node, client)


def test_u2_withdraw_copied_visited_coordinates(monkeypatch):
    node, xy, client = proposal(monkeypatch, True)
    node.visited[-1] = tuple(xy)
    node.map_msg.header.stamp.sec -= 4
    node.navigate(xy, .1, "explore")
    withdrawn(node, client)
