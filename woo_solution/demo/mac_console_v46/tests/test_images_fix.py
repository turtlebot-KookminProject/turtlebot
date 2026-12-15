"""T52-R M1–M3, D1. The same black-box checks apply to both packaged revisions."""
import json
import os
import struct
import time
import zlib

import pytest
import test_console as rig
from monitor import patch_dash
from test_console import PAGE, PNG, RUN, chunk, read_remote, request

browser, live, record = rig.browser, rig.live, rig.record

URL = "/_ctl/photo/" + RUN + "/817.png"
START = PNG[:8] + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
END = chunk(b"IEND", b"")
RAW = b"\0\x13\x40\x72"
DATA = zlib.compress(RAW)
BAD = START + chunk(b"IDAT", b"not-compressed") + END


@pytest.mark.parametrize("damaged", [
    START + END, BAD, START + chunk(b"IDAT", zlib.compress(RAW[:-1])) + END,
    START + chunk(b"IDAT", zlib.compress(RAW * 2)) + END,
    START + chunk(b"IDAT", zlib.compress(b"\x05abc")) + END,
    START + chunk(b"IDAT", DATA + DATA) + END, START + chunk(b"IDAT", DATA[:-1]) + END,
    START + chunk(b"IDAT", DATA)[:-4] + bytes(4) + END,
    START + chunk(b"IDAT", DATA) + END + END,
], ids=["missing-idat-45", "invalid-zlib-71", "short", "overrun", "filter", "extra-stream",
        "truncated", "crc", "trailing"])
def test_m1_recover_within_same_run(live, damaged):
    web, _, fake = live
    fake.image = damaged
    assert request(web, URL)[0] == 404
    fake.image = START + chunk(b"IDAT", DATA[:2]) + chunk(b"IDAT", DATA[2:]) + END
    assert request(web, URL)[2] == fake.image
    assert request(web, URL)[2] == fake.image and len(fake.captures) == 2


def test_m1_reader_rejects_before_transfer(record):
    target = record / "detection_817.png"
    for damaged in (START + END, BAD):
        target.write_bytes(damaged)
        response = read_remote(record, record.name, "817")
        assert response.returncode != 0 and not response.stdout
    target.write_bytes(PNG)
    assert read_remote(record, record.name, "817").stdout == PNG


def test_m1_refresh_after_decoder_rejection(live):
    web, _, fake = live
    assert request(web, URL)[2] == PNG
    fake.image = START + chunk(b"IDAT", DATA) + END
    assert request(web, URL, change={"X-TB4-Refresh": "1"})[2] == fake.image
    assert request(web, URL)[2] == fake.image and len(fake.captures) == 2


@pytest.mark.parametrize("attack", ["symlink", "hardlink", "other", "oversize", "parent"])
def test_m2_ignores_replaced_disk_cache(live, tmp_path, attack):
    web, _, fake = live
    assert request(web, URL)[2] == PNG
    folder = tmp_path / "photos"
    injected = tmp_path / "replacement"
    injected.write_bytes(b"not a still")
    target = folder / f"{RUN}-817.png"
    target.unlink(missing_ok=True)
    if attack == "parent":
        if folder.exists():
            folder.rmdir()
        (tmp_path / "alternate").mkdir()
        folder.symlink_to(tmp_path / "alternate")
    folder.mkdir(exist_ok=True)
    if attack == "symlink":
        target.symlink_to(injected)
    elif attack == "hardlink":
        os.link(injected, target)
    elif attack == "oversize":
        with target.open("wb") as writer:
            writer.truncate((8 << 20) + 1)
    else:
        target.write_bytes(injected.read_bytes())
    assert request(web, URL)[2] == PNG and len(fake.captures) == 1


def test_m2_cache_is_finite_and_memory_only(live, tmp_path):
    web, _, fake = live
    for i in range(10):
        mid = str(100 + i)
        fake.data["markers"] = [{"id": int(mid), "confirmed": True}]
        web.session.epoch += 1
        assert request(web, URL.replace("817", mid))[2] == PNG
    assert not (tmp_path / "photos").exists()
    assert len(web.session.photos) <= 3
    assert sum(map(len, web.session.photos.values())) <= 24 << 20


def rows(*ids):
    return [{"id": mid, "confirmed": True, "x": 1, "y": 2} for mid in ids]


def test_m3_same_order_on_monitor_panel_and_host(live, record):
    web, _, fake = live
    markers = rows(817, 817, 1, 723)
    fake.data["markers"] = markers
    dash = json.loads(request(web, "/dash/state.json")[2])
    assert dash["confirmed_photos"] == [817, 1, 723]
    assert [m["id"] for m in dash["mission"]["targets"]] == [817, 1, 723]
    assert request(web, URL.replace("817", "723"))[2] == PNG
    for marker, stamp in zip(markers, [50, 32, 15, 24]):
        marker["confirmed_at"] = stamp
    web.session.epoch += 1
    assert [m["id"] for m in json.loads(request(web, "/_ctl/state")[2])["markers"]] == [1, 723, 817]
    (record / "mission.json").write_text(json.dumps({"state": "running", "targets": markers}))
    (record / "markers.json").write_text(json.dumps(markers))
    result = json.loads(read_remote(record, "-").stdout)
    assert [m["id"] for m in result["markers"]] == [1, 723, 817]
    assert result["rows"][0]["confirmed"] == 3


@pytest.mark.parametrize("split", [True, False], ids=["across-files", "same-file"])
def test_m3_rejects_original_mixed_evidence(record, split):
    positive = rows(817)
    fallback = [{"id": 817, "confirmed": False, "timeout_promoted": True,
                 "submission_source": "timeout_fallback_candidate"}]
    targets = positive if split else positive + fallback
    (record / "mission.json").write_text(json.dumps({"state": "running", "targets": targets}))
    (record / "markers.json").write_text(json.dumps(fallback if split else targets))
    reply = read_remote(record, record.name, "817")
    assert reply.returncode != 0 and not reply.stdout
    state = json.loads(read_remote(record, "-").stdout)
    assert not state["markers"] and not state["rows"][0]["confirmed"] and not state["rows"][0]["promoted"]


def test_m3_rejects_cached_id_after_conflict(live):
    web, _, fake = live
    assert request(web, URL)[2] == PNG
    fake.data["markers"].append({"id": 817, "confirmed": False, "timeout_promoted": True})
    web.session.epoch += 1
    assert request(web, URL)[0] == 404 and len(fake.captures) == 1
    assert json.loads(request(web, "/dash/state.json")[2])["confirmed_photos"] == [27]


def test_d1_delete_controls_preserve_toggles():
    page = patch_dash(PAGE)
    assert '<div class="actions">' not in page and "<button" not in page
    assert not any(f'id="{key}"' in page for key in ("go", "abort", "estop", "release"))
    for key in ("global", "local", "show_scan", "show_plan", "show_explore"):
        assert f'type="checkbox" id="{key}" checked' in page
    assert all(title in page for title in ("마커 기록", "이벤트 로그", 'id="sensors"', "TB4·OPS"))


def test_m1_browser_three_stills_recover(live, browser):
    web, _, fake = live
    fake.data["markers"] = rows(817, 1, 723)
    fake.image = BAD
    browser.call("Page.navigate", url=f"http://localhost:{web.server_port}/")
    browser.wait("performance.getEntriesByType('resource').filter(e=>e.name.includes('/_ctl/photo/')).length>=3")
    assert len(fake.captures) == 3
    fake.image = PNG
    browser.wait("performance.getEntriesByType('resource').filter(e=>e.name.includes('/_ctl/photo/')).length>=6", 10)
    frame = browser.call("Page.getFrameTree")["frameTree"]["childFrames"][0]["frame"]["id"]
    context = browser.call("Page.createIsolatedWorld", frameId=frame, worldName="stills")["executionContextId"]
    for _ in range(20):
        result = browser.call("Runtime.evaluate", expression=(
            "document.querySelectorAll('.shot img').length === 3 && "
            "[...document.querySelectorAll('.shot img')].every(x => x.complete && x.naturalWidth === 1)"),
            contextId=context, returnByValue=True)
        if result["result"]["value"]:
            break
        time.sleep(.05)
    assert result["result"]["value"] and len(fake.captures) == 6 and not fake.actions
