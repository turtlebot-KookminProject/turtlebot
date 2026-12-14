"""Exercise the unified, opt-in arm with offline transport and real policy hooks."""
import json
import os
import subprocess
from pathlib import Path

import pytest
import test_arrival_relook as arrival
import test_nflb_yaw_guard as yaw
from arrival_relook import ArrivalRelook
from far_unexplored_guard import PassiveBearings, RegionGuard
from test_far_unexplored_fix_f import feed_817, timed_camera
from test_far_unexplored_fix_r2 import nflb_scene
from test_far_unexplored_fix_send import proposal, withdrawn
from test_field_v46_run4_fixes import hub

DEMO = Path(__file__).resolve().parent
APPROVED = (
    "timeout_promote_skip_on_abort", "run_meta_diagnostics_enabled", "tier1_hop_summary_log",
    "arrival_marker_relook_once", "relook_reapproach_once", "nflb_turn_cost_and_skip_guard",
    "far_bearing_passive_bias", "unexplored_region_unblock_retry_once",
)
DISABLED = "nflb_unseen_face_yaw_bias"


def params(arm="v46_all", **extra):
    env = {"PATH": os.environ["PATH"], "TB4_RESEARCH_PROFILE": "R720ShortLocalNearPublishedGuard",
           "TB4_RGB_RES": "720", **extra}
    script = 'source ./improved_profile.bash; source "$1"; printf %s "$TB4_AUTOPILOT_PARAMS"'
    return json.loads(subprocess.check_output(
        ["bash", "-ec", script, "_", f"./field_arm_{arm}.bash"], cwd=DEMO, env=env))


def enable(node, values):
    """Attach the production opt-in objects without overwriting the scene's measurements."""
    for name in (*APPROVED, DISABLED):
        setattr(node, name, values[name])
        assert getattr(node, name) is (name != DISABLED)
    node.field_arm = "v46_all"
    node.timeout_promote_candidates = values["timeout_promote_candidates"]
    if not hasattr(node, "_arrival_relook"):
        node._arrival_relook = ArrivalRelook()
    if not hasattr(node, "_region_guard"):
        node._region_guard = RegionGuard()
    if not hasattr(node, "_far_bearings"):
        node._far_bearings = PassiveBearings()
    return node


def test_only_the_approved_delta_is_enabled():
    old = params("v45_all")
    assert not set(old).intersection((*APPROVED, DISABLED))
    active = params(TB4_V46_NFLB_UNSEEN_FACE_YAW_BIAS="1")
    assert active == {**old, **dict.fromkeys(APPROVED, True), DISABLED: False}
    assert active["marker_hints"] is False and active["report_depth_inv_bias_k"] == .0573
    assert active["timeout_promote_candidates"] is True


@pytest.mark.parametrize("name", APPROVED)
def test_single_switch_ablation(name):
    assert params(**{"TB4_V46_" + name.upper(): "0"}) == {**params(), name: False}


def test_tier1_summary_with_all_guards():
    arm = params()
    raw, old = hub(False, count=770)
    merged, new = hub(True, count=770, configure=lambda n: enable(n, arm))
    assert raw == merged and len(old) == 770
    assert new == [{"checked": 771, "rejected": 770, "kept": 1, "probed_accepted": 0}]


def test_provisional_ray_does_not_arm_a_relook(tmp_path):
    n = enable(timed_camera(tmp_path), params())
    feed_817(n, None)
    assert list(n._far_bearings.rays) == [817]
    assert n._arrival_relook.current is None and not n._region_guard.pending


def test_relook_and_single_reapproach_with_passive_guards():
    n = enable(arrival.scene(), params())
    arrival.arrival(n)
    assert arrival.sector(n) == pytest.approx([.81])
    assert not n._far_bearings.rays and n._region_guard.proposed is None
    arrival.finish_turn(n)
    assert arrival.retry(n) and not arrival.retry(n)


@pytest.mark.parametrize("retry", [False, True])
def test_region_veto_precedes_both_client_and_relook_notification(monkeypatch, retry):
    n, xy, client = proposal(monkeypatch, retry)
    enable(n, params())
    n._publish_plan.side_effect = lambda: setattr(n, "now", lambda: 102.)
    n.navigate(xy, .1, "explore")
    withdrawn(n, client)
    assert n._arrival_relook.current is None


def test_turn_guard_does_not_restore_reserved_stop():
    n, grid = nflb_scene()
    enable(n, params())
    n.max_w = .4
    n._pose = lambda: (*grid[-1], 0.)
    first = n._nflb_pick_pose(*grid)
    assert first is not None
    n._region_guard.failed(first.xy, 390., .75)
    second = n._nflb_pick_pose(*grid)
    assert second is None or not n._region_guard.reserved(second.xy)
    owner = enable(yaw.owner(), params())
    a, b = yaw.stop(1.5), yaw.stop(3.25)
    assert yaw.plan(owner, [a, b])[0].xy == b.xy
