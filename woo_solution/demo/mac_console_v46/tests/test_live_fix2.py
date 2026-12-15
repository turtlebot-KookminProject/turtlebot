"""M3a probes for both 14b33bb9 and its replacement. Only loopback and fixture records."""
import json
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import test_console as rig

browser, live, record = rig.browser, rig.live, rig.record
YES = {"id": 817, "confirmed": True}
NO = {"id": 817, "confirmed": False}
PROMOTED = dict(NO, timeout_promoted=True, submission_source="timeout_fallback_candidate")
OTHER = "20261215_141422"


def image(run=rig.RUN):
    return f"/_ctl/photo/{run}/817.png"


def read(web, path):
    code, _, data = rig.request(web, path)
    assert code == 200
    return json.loads(data)


def streams(dash, fake):
    fake.data["markers"] = [YES]
    dash.sample = {**fake.data, "markers": [PROMOTED]}


@pytest.mark.parametrize("live_rows", [[PROMOTED], [YES, PROMOTED], [NO], [YES, NO]],
                         ids=["promoted", "mixed", "observation", "mixed-observation"])
def test_m3a_real_snapshot_crosscheck(live, record, live_rows):
    web, dash, fake = live
    calls = []

    def invoke(cmd, timeout):
        args = shlex.split(cmd)
        assert args[3] == rig.READ
        if len(args) == 6:
            calls.append(args[4:])
        return rig.read_remote(record, *args[4:])

    fake.run = invoke
    dash.sample = {**fake.data, "run": record.name, "markers": live_rows}
    left = read(web, "/dash/state.json")
    right = read(web, "/_ctl/state")
    status = rig.request(web, image(record.name))[0]
    assert left["confirmed_photos"] == [15, 27]
    assert [m["id"] for m in right["markers"]] == [15, 27]
    assert right["rows"][0]["confirmed"] == 2
    assert status == 404 and not calls
    dash.sample["markers"] = [YES]
    assert read(web, "/dash/state.json")["confirmed_photos"] == [817, 15, 27]
    assert rig.request(web, image(record.name))[2] == rig.PNG
    assert calls == [[record.name, "817"]]


def test_m3a_photo_first_and_offline_recovery(live):
    web, dash, fake = live
    streams(dash, fake)
    key = (rig.RUN, "817")
    # Do not depend on an iframe request or right-panel poll for authorization.
    assert rig.request(web, image())[0] == 404 and not fake.captures
    dash.sample["markers"] = [YES]
    assert rig.request(web, image())[2] == rig.PNG and web.session.photos[key] == rig.PNG
    dash.sample["markers"] = [PROMOTED]
    assert read(web, "/_ctl/state")["markers"] == []
    assert key not in web.session.photos
    for rows, run in (([], rig.RUN), ([YES], OTHER)):
        dash.sample.update(markers=rows, run=run)
        assert not read(web, "/_ctl/state")["markers"]
        assert rig.request(web, image())[0] == 404
    dash.ready = False
    fake.data.update(closed=True, review=True)
    web.session.epoch += 1
    state = read(web, "/_ctl/state")
    assert state["submission"]["verified"] and state["closed"] and not state["markers"]
    assert rig.request(web, image())[0] == 404
    dash.ready = True
    dash.sample.update(markers=[YES], run=rig.RUN)
    assert rig.request(web, image())[2] == rig.PNG and len(fake.captures) == 2
    assert read(web, "/_ctl/state")["markers"] == [YES]


def test_m3a_veto_expires_only_with_run_change(live):
    web, dash, fake = live
    streams(dash, fake)
    assert read(web, "/dash/state.json")["confirmed_photos"] == []
    dash.ready = False
    assert not read(web, "/_ctl/state")["markers"]
    fake.data["run"] = OTHER
    web.session.epoch += 1
    assert read(web, "/_ctl/state")["markers"] == [YES]
    assert rig.request(web, image(OTHER))[2] == rig.PNG
    assert rig.request(web, image())[0] == 404


@pytest.mark.parametrize("change", ["live", "resolved", "file", "run", "identity"])
def test_m3a_inflight_photo_cannot_repopulate_evicted_cache(live, change):
    web, dash, fake = live
    streams(dash, fake)
    dash.sample["markers"] = [YES]
    fake.data["run_identity"] = "a" * 64
    received, finish = threading.Event(), threading.Event()

    def pending(mid):
        received.set()
        assert finish.wait(6)
        return rig.PNG

    fake.image = pending
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(rig.request, web, image())
        try:
            assert received.wait(3)
            if change in ("live", "resolved"):
                dash.sample["markers"] = [PROMOTED]
            elif change == "file":
                fake.data["markers"] = [YES, PROMOTED]
            elif change == "run":
                fake.data["run"] = OTHER
            else:
                fake.data["run_identity"] = "b" * 64
            # Expire only the file read cache; the command epoch must stay unchanged.
            time.sleep(.82)
            read(web, "/_ctl/state")
            read(web, "/dash/state.json")
            if change == "resolved":
                dash.sample["markers"] = [YES]
                read(web, "/dash/state.json")
        finally:
            finish.set()
        rc, _, data = first.result(3)
    assert rc == 404 and not data
    assert (rig.RUN, "817") not in web.session.photos
    if change in ("resolved", "identity"):
        assert rig.request(web, image())[2] == rig.PNG
        assert len(fake.captures) == 2


def test_m3a_browser_agrees_on_denial_and_restoration(live, browser):
    web, dash, fake = live
    streams(dash, fake)
    browser.call("Page.navigate", url=f"http://localhost:{web.server_port}/")
    browser.wait("document.querySelector('#link')?.textContent==='Gram 연결'")
    browser.wait("performance.getEntriesByType('resource').some(e=>e.name.includes('/dash/state.json'))")
    frame = browser.call("Page.getFrameTree")["frameTree"]["childFrames"][0]["frame"]["id"]
    context = browser.call("Page.createIsolatedWorld", frameId=frame, worldName="live-snapshot")["executionContextId"]

    def left():
        script = """[document.querySelector('#shotCount').textContent,
                     [...document.querySelectorAll('.shot img')].filter(i=>i.complete && i.naturalWidth>0).length]"""
        result = browser.call("Runtime.evaluate", expression=script, contextId=context, returnByValue=True)
        return result["result"]["value"]

    right = "document.querySelector('#count').textContent"
    time.sleep(.9)
    assert left() == ["0/3", 0]
    assert browser.js(right) == "0 / 3" and "817" not in browser.js("document.querySelector('#ids').textContent")
    assert rig.request(web, image())[0] == 404 and not fake.captures
    dash.sample["markers"] = [YES]
    browser.wait(right + "==='1 / 3'")
    deadline = time.monotonic() + 4
    while left() != ["1/3", 1]:
        assert time.monotonic() < deadline
        time.sleep(.1)
    assert len(fake.captures) == 1 and not browser.errors
    dash.sample["markers"] = [PROMOTED]
    browser.wait(right + "==='0 / 3'")
    deadline = time.monotonic() + 4
    while left() != ["0/3", 0]:
        assert time.monotonic() < deadline
        time.sleep(.1)
    assert rig.request(web, image())[0] == 404 and not web.session.photos
