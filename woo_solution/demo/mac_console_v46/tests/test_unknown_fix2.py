"""S1b. Inject lost SSH/HTTP acknowledgements after a confirmed operator stop."""
import json
import shlex
import subprocess
import time

import pytest
import test_console as rig
from console import View
from test_browser_fix import click, confirm, navigate

live = rig.live
browser = rig.browser
ALERT = "document.querySelector('#emergency').textContent"
BLOCKED = "document.querySelector('[data-action=release]').disabled"
IDLE = "!document.querySelector('[data-action=go]').disabled"
UNKNOWN = "비상정지 상태 미확인"


def latch(page, web):
    navigate(page, web)
    click(page, "estop")
    page.wait(f"{ALERT}.includes('비상정지 발행') && !{BLOCKED}")


def status(web):
    return json.loads(rig.request(web, "/_ctl/state")[2])


def assert_unknown(page):
    assert page.js(f"{BLOCKED} && {ALERT}.includes('{UNKNOWN}') && !{ALERT}.includes('발행')")
    click(page, "release")
    assert page.js("document.querySelector('#prompt').hidden")


def lose_reply(fake, mode):
    # Only affect the first release, leaving operator recovery and the next
    # explicitly confirmed release on the regular transport path.
    run = fake.run

    def wrapped(cmd, timeout):
        result = run(cmd, timeout)
        if rig.READ not in shlex.split(cmd) and fake.actions == ["estop", "release"]:
            if mode == "ack-lost":
                raise OSError("reply lost")
            if mode == "timeout":
                raise subprocess.TimeoutExpired("mock", timeout)
            result.returncode = mode
        return result

    fake.run = wrapped


@pytest.mark.parametrize("mode", ["ack-lost", "timeout", 1, 255])
def test_s1b_release_unknown_blocks_until_new_stop(live, browser, mode):
    web, dash, fake = live
    dash.ready = False
    lose_reply(fake, mode)
    latch(browser, web)
    confirm(browser, "release")
    browser.wait(IDLE)
    assert fake.actions == ["estop", "release"]
    assert_unknown(browser)
    state = status(web)
    assert state["estop_latched"] is None and state["estop_unknown"] is True
    # A direct repeat must fail before entering the transport as well.
    repeat = json.loads(rig.request(web, "/_ctl/release", True)[2])
    assert not repeat["ok"] and fake.actions == ["estop", "release"]
    time.sleep(1.1)
    assert_unknown(browser)
    click(browser, "estop")
    browser.wait(f"{ALERT}.includes('비상정지 발행') && !{BLOCKED}")
    assert status(web)["estop_gen"] > state["estop_gen"]
    confirm(browser, "release")
    browser.wait(IDLE)
    assert not browser.js(ALERT) and not browser.errors
    assert fake.actions == ["estop", "release", "estop", "release"]
    assert status(web)["estop_latched"] is False


@pytest.mark.parametrize("issue", ["body-lost", 429, 500, "malformed"])
def test_s1b_http_reply_loss_outlives_old_poll_and_reload(live, browser, monkeypatch, issue):
    web, dash, fake = live
    dash.ready = False
    latch(browser, web)
    old = status(web)
    reply = View.reply
    polls = []

    def inject(handler, code, data=b"", *args, **kwargs):
        if handler.path == "/_ctl/release":
            if issue == "body-lost":
                handler.close_connection = True
                return
            if issue == "malformed":
                return reply(handler, 200, b"{")
            return reply(handler, issue)
        if handler.path == "/_ctl/state" and fake.actions == ["estop", "release"]:
            polls.append(1)
            if len(polls) == 1:
                data = old
        return reply(handler, code, data, *args, **kwargs)

    monkeypatch.setattr(View, "reply", inject)
    confirm(browser, "release")
    browser.wait(IDLE)
    assert fake.actions == ["estop", "release"]
    assert_unknown(browser)
    time.sleep(1.2)
    assert len(polls) >= 2
    assert_unknown(browser)
    navigate(browser, web)
    assert_unknown(browser)
    click(browser, "estop")
    browser.wait(f"{ALERT}.includes('비상정지 발행') && !{BLOCKED}")
    assert fake.actions == ["estop", "release", "estop"] and not browser.errors


@pytest.mark.parametrize("code", [400, 403, 5])
def test_s1b_proven_preflight_rejection_preserves_stop(live, browser, monkeypatch, code):
    web, dash, fake = live
    dash.ready = False
    if code == 5:
        lose_reply(fake, code)
    else:
        post = View.do_POST

        def reject(handler):
            if handler.path != "/_ctl/release":
                return post(handler)
            handler.rfile.read(2)
            return handler.reply(code)

        monkeypatch.setattr(View, "do_POST", reject)
    latch(browser, web)
    confirm(browser, "release")
    browser.wait(IDLE)
    assert fake.actions == (["estop", "release"] if code == 5 else ["estop"])
    assert browser.js(f"{ALERT}.includes('비상정지 발행') && !{BLOCKED}")
    assert status(web)["estop_latched"] is True and not browser.errors
