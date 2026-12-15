"""Replay M3b against either bundle with the filesystem reader and loopback HTTP."""
import json
import shlex
import time

import pytest
import test_console as rig

live, record = rig.live, rig.record
MISSING = {"id": 817}
YES = dict(MISSING, confirmed=True)
NO = dict(MISSING, confirmed=False)
PROMOTED = dict(NO, timeout_promoted=True, submission_source="timeout_fallback_candidate")


@pytest.fixture
def conflict(live, record):
    web, _, fake = live
    mission = json.loads((record / "mission.json").read_text())
    photo = f"/_ctl/photo/{record.name}/817.png"
    key = (record.name, "817")
    calls = []

    def read_files(cmd, timeout):
        args = shlex.split(cmd)
        assert args[3] == rig.READ
        if len(args) == 6:
            calls.append(args[4:])
        return rig.read_remote(record, *args[4:])

    def inputs(rows, targets, *, natural=False):
        def dashboard(path):
            assert path == "/state.json"
            if targets is None:
                raise OSError("dashboard offline")
            return json.dumps({"run_name": record.name, "mission": {"targets": targets}}).encode()

        web.reader = dashboard
        if rows is None:
            return
        points = [dict(row, x=1, y=2) for row in rows]
        (record / "mission.json").write_text(json.dumps(dict(mission, targets=points)))
        (record / "markers.json").write_text(json.dumps(points))
        if natural:
            time.sleep(.82)
        else:
            # Expire only the short file read cache. Keep identity and command generation.
            web.session.cached = (-1, 0, {})

    def observe():
        code, _, raw = rig.request(web, "/_ctl/state")
        right = json.loads(raw)
        assert code == 200 and right["online"] and right["run"] == record.name
        left_rc, _, raw = rig.request(web, "/dash/state.json")
        ids = [m["id"] for m in right["markers"] if m["confirmed"] is True]
        if left_rc == 200:
            assert json.loads(raw)["confirmed_photos"] == ids
        else:
            assert left_rc == 503
        status, _, body = rig.request(web, photo)
        assert body == (rig.PNG if status == 200 else b"")
        return right["marker_conflicts"], ids, status, key in web.session.photos, len(calls)

    fake.run = read_files
    inputs([YES], [YES])
    assert observe() == ([], [817], 200, True, 1)
    inputs(None, [PROMOTED])
    assert observe() == ([817], [], 404, False, 1)
    return inputs, observe


@pytest.mark.parametrize("files,targets,natural", [
    pytest.param([MISSING], [MISSING], True, id="missing-both"),
    pytest.param([PROMOTED], [MISSING], True, id="missing-live"),
    pytest.param([PROMOTED], [dict(MISSING, confirmed="false")], True, id="string-live"),
    pytest.param([MISSING], [PROMOTED], True, id="missing-file"),
    pytest.param([NO], [dict(MISSING, confirmed=None)], False, id="null-live"),
    pytest.param([dict(MISSING, confirmed=0)], [NO], False, id="zero-file"),
    pytest.param([NO], [dict(MISSING, confirmed=1)], False, id="one-live"),
    pytest.param([dict(MISSING, confirmed="true")], [NO], False, id="string-file"),
    pytest.param([PROMOTED, MISSING], [NO], False, id="mixed-file"),
    pytest.param([NO], [MISSING, PROMOTED], False, id="mixed-live"),
])
def test_m3b_incomplete_evidence_never_clears_veto(conflict, files, targets, natural):
    inputs, observe = conflict
    inputs(files, targets, natural=natural)
    incomplete = observe()
    inputs([YES], None, natural=natural)
    disconnected = observe()
    inputs(None, [])
    omitted = observe()
    inputs(None, [YES])
    restored = observe()
    assert incomplete == disconnected == omitted == ([817], [], 404, False, 1)
    assert restored == ([], [817], 200, True, 2)


@pytest.mark.parametrize("agreed", [True, False])
def test_m3b_explicit_agreement_can_resolve_veto(conflict, agreed):
    inputs, observe = conflict
    inputs([YES] if agreed else [NO], [YES] if agreed else [PROMOTED])
    if agreed:
        assert observe() == ([], [817], 200, True, 2)
    else:
        # Explicit False resolves disagreement without granting photo rights.
        assert observe() == ([], [], 404, False, 1)
        inputs([YES], [YES])
        assert observe() == ([], [817], 200, True, 2)
