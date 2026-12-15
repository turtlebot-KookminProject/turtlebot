"""S3 and S4. A real Chromium connection pool, but no live SSH, robot or Docker."""
import json
import os
import threading
import time
from pathlib import Path

import test_console as rig
from console import View

browser = rig.browser
live = rig.live


def navigate(page, web):
    page.call("Page.navigate", url="about:blank")
    page.wait("location.href==='about:blank'")
    page.call("Page.navigate", url=f"http://localhost:{web.server_port}/")
    page.wait("document.querySelector('#saved')?.textContent==='제출 파일 저장 완료'")


def click(page, name):
    page.js(f"document.querySelector('[data-action={name}]').click()")


def confirm(page, name):
    click(page, name)
    assert page.js("!document.querySelector('#prompt').hidden")
    time.sleep(.47)
    click(page, name)


def saturated_trial(page, web, patch):
    # Inject *independent* readers to test an already saturated origin even when
    # the UI is enforcing a smaller read budget. The two POSTs use real buttons.
    reads = ["/dash/map.png?v=3", f"/_ctl/photo/{rig.RUN}/817.png", "/_ctl/state", "/dash/state.json"]
    held = {path: threading.Event() for path in reads + ["/_ctl/abort", "/_ctl/stop"]}
    done = {path: threading.Event() for path in held}
    release, received = threading.Event(), threading.Event()
    arrival = []

    def instrument(method):
        def delay(handler):
            path = handler.path
            if path == "/_ctl/estop" and handler.command == "POST":
                arrival.append(time.monotonic_ns())
                received.set()
            if path not in held or (handler.command == "GET" and "X-T52-Reader" not in handler.headers):
                return method(handler)
            held[path].set()
            try:
                if release.wait(8):
                    return method(handler)
            finally:
                done[path].set()

        return delay

    patch.setattr(View, "do_GET", instrument(View.do_GET))
    patch.setattr(View, "do_POST", instrument(View.do_POST))
    navigate(page, web)
    try:
        confirm(page, "abort")
        assert held["/_ctl/abort"].wait(2)
        confirm(page, "stop")
        assert held["/_ctl/stop"].wait(2)
        page.js(json.dumps(reads) + """.forEach(path => {
          fetch(path,{cache:"no-store",headers:{"X-T52-Reader":"1"}}).then(r=>r.arrayBuffer()).catch(()=>{});
        })""")
        assert all(event.wait(2) for event in held.values())
        assert not any(event.is_set() for event in done.values())
        assert page.js("!document.querySelector('[data-action=estop]').disabled")
        before = time.monotonic_ns()
        click(page, "estop")
        arrived_while_held = received.wait(.65)
        release.set()
        assert received.wait(2)
        assert all(event.wait(2) for event in done.values())
        page.wait("document.querySelector('#emergency').textContent.includes('발행')")
        assert len(arrival) == 1 and not page.errors
        return arrived_while_held, round((arrival[0] - before) / 1_000_000, 3)
    finally:
        release.set()


def test_s3_six_occupied_connections(live, browser, monkeypatch):
    web, dash, fake = live
    dash.ready = False
    rows = []
    for _ in range(3):
        with monkeypatch.context() as patch:
            rows.append(saturated_trial(browser, web, patch))
    Path(os.environ.get("BENCH_FILE", "bench.json")).write_text(json.dumps([ms for _, ms in rows]) + "\n")
    assert fake.actions.count("estop") == 3
    assert all(early and 0 < ms < 50 for early, ms in rows), rows


def test_s3_monitor_read_limit_and_cancellation(live, browser, monkeypatch):
    web, dash, fake = live
    dash.ready = False
    entered = []
    gate = threading.Event()
    original = View.do_GET

    def slow_map(handler):
        if handler.path.startswith("/dash/map.png?v=55"):
            entered.append(handler.path)
            gate.wait(5)
        return original(handler)

    monkeypatch.setattr(View, "do_GET", slow_map)
    navigate(browser, web)
    browser.wait("document.querySelector('iframe')?.contentWindow!==undefined")
    # Exercise the same origin-isolated MessagePort reader used by the monitor.
    browser.js("""(() => {
      const frame = document.querySelector('iframe');
      window.readResults = [];
      window.readerPorts = Array.from({length:6}, (_,i) => {
        const channel = new MessageChannel();
        channel.port1.onmessage = e => window.readResults.push(e.data===null);
        window.dispatchEvent(new MessageEvent('message',{
          data:'/dash/map.png?v=55'+i, origin:'null', source:frame.contentWindow, ports:[channel.port2]
        }));
        return channel.port1;
      });
    })()""")
    try:
        time.sleep(.25)
        assert 1 <= len(entered) <= 3
        click(browser, "estop")
        browser.wait("window.readResults.length===6 && window.readResults.every(Boolean)", 2)
        browser.wait("document.querySelector('#emergency').textContent.includes('발행')")
        assert len(entered) <= 3 and fake.actions == ["estop"]
        assert not browser.errors
    finally:
        gate.set()


def test_s1_stale_release_response_never_clears_stop(live, browser, monkeypatch):
    web, dash, fake = live
    dash.ready = False
    waiting, release, done = threading.Event(), threading.Event(), threading.Event()
    original = View.reply

    def slow_ack(handler, *args, **kwargs):
        if handler.path != "/_ctl/release":
            return original(handler, *args, **kwargs)
        waiting.set()
        release.wait(6)
        try:
            return original(handler, *args, **kwargs)
        finally:
            done.set()

    monkeypatch.setattr(View, "reply", slow_ack)
    navigate(browser, web)
    published = "document.querySelector('#emergency').textContent.includes('발행')"
    try:
        click(browser, "estop")
        browser.wait(published)
        confirm(browser, "release")
        assert waiting.wait(2)
        click(browser, "estop")
        browser.wait(published, 2)
        assert fake.actions == ["estop", "release", "estop"]
    finally:
        release.set()
    assert done.wait(2)
    browser.wait("!document.querySelector('[data-action=stop]').disabled")
    time.sleep(.2)
    assert browser.js(published)
    assert browser.js("!document.querySelector('#notice').textContent.includes('해제')")
    assert not browser.errors


def warning(page):
    click(page, "stop")
    flags = page.js("""[
        document.querySelector('#saved').textContent.includes('저장 미확인'),
        !document.querySelector('#prompt').hidden && document.querySelector('#prompt').classList.contains('danger'),
        document.querySelector('#promptText').textContent.includes('제출 파일 저장 미확인')
    ]""")
    page.js("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'}))")
    return flags


def test_s4_prepare_invalidates_proof_and_late_reads(live, browser, monkeypatch):
    web, dash, fake = live
    dash.ready = False
    fake.data["run_identity"] = "a" * 64
    old = dict(web.session.state())
    new = {**old, "run": "20261215_132423", "run_identity": "b" * 64, "prepare_gen": 1}
    not_saved = {**new, "submission": {"verified": False, "missing": ["map.pgm"], "invalid": []}}
    stale, send_stale = threading.Event(), threading.Event()
    preparing, ack = threading.Event(), threading.Event()
    resume, arm = threading.Event(), threading.Event()
    reply = View.reply
    sample = old, threading.Event()

    def delayed_reply(handler, status, data=b"", *args, **kwargs):
        if handler.path == "/_ctl/start-real":
            preparing.set()
            ack.wait(10)
        if handler.path == "/_ctl/state" and arm.is_set():
            if not stale.is_set():
                stale.set()
                send_stale.wait(10)
                data = old
            else:
                # Give the browser stale, crossed and incomplete identities
                # even if the server itself would already have rejected them.
                resume.wait(10)
                data, written = sample
                reply(handler, status, data, *args, **kwargs)
                written.set()
                return
        return reply(handler, status, data, *args, **kwargs)

    monkeypatch.setattr(View, "reply", delayed_reply)
    navigate(browser, web)
    observed = {}
    try:
        arm.set()
        assert stale.wait(3)
        click(browser, "stop")
        assert browser.js("!document.querySelector('#prompt').classList.contains('danger')")
        confirm(browser, "start-real")
        assert preparing.wait(2)
        assert browser.js("document.querySelector('#prompt').hidden")
        observed["before_ack"] = warning(browser)
        ack.set()
        browser.wait("!document.querySelector('[data-action=start-real]').disabled")
        observed["after_ack"] = warning(browser)
        send_stale.set()
        resume.set()
        for stage, payload in [
            ("old", old), ("wrong_identity", {**new, "run_identity": old["run_identity"]}),
            ("no_identity", {**new, "run_identity": ""}), ("new_unsaved", not_saved),
            ("new_verified", new),
        ]:
            written = threading.Event()
            sample = payload, written
            assert written.wait(3), stage
            if stage == "new_verified":
                browser.wait("document.querySelector('#saved').textContent==='제출 파일 저장 완료'")
                assert browser.js("document.querySelector('#folder').textContent") == new["run"]
                break
            time.sleep(.1)
            observed[stage] = warning(browser)
        assert fake.actions == ["start-real"] and not browser.errors
        assert all(all(flags) for flags in observed.values()), observed
    finally:
        send_stale.set()
        ack.set()
        resume.set()
