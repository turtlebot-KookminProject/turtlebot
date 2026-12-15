"""Check both XML reports on the isolated host and retain only non-sensitive failure metadata."""
import collections
import hashlib
import json
import re
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


baseline = Path("baseline.tar.gz")
assert digest(baseline) == "63ef93173c6cc0000153580852e4f7b33f7d7338ba334de058e005795fe6bdca"
old, new = ET.parse("red.xml"), ET.parse("tests.xml")
groups = collections.Counter()
green = set()
for case in new.iter("testcase"):
    assert not any(case.find(k) is not None for k in ("failure", "error", "skipped"))
    groups[case.get("classname").split(".")[-1]] += 1
    green.add(case.get("name"))
assert sum(groups[n] for n in ("test_console", "test_control", "test_transport")) == 69
probes = collections.Counter()
for case in old.iter("testcase"):
    name = case.get("name")
    assert name in green and not any(case.find(k) is not None for k in ("error", "skipped"))
    fail = case.find("failure")
    if fail is None:
        assert name.startswith("test_m3b_explicit_agreement_can_resolve_veto[")
        continue
    key = re.match("test_(s1c|m3b)_", name)[1]
    probes[key[0].upper() + key[1:]] += 1
    # Do not archive HTML / request data / tracebacks from the intentionally
    # failing revision. The name, verdict and assertion category are enough.
    fail.clear()
    fail.set("message", "Regression reproduced on the baseline")
assert probes == {"S1c": 7, "M3b": 10}
assert len(list(old.iter("testcase"))) == 19
assert len(list(new.iter("testcase"))) == 199
assert groups["test_ui_review"] == 3
assert groups["test_lineage_identity"] == 2
old.write("red.xml", encoding="utf-8", xml_declaration=True)
before, fixed = load("lineage_before.json"), load("lineage.json")
expected = {f"leader-{i}" for i in range(1, 6)} | {"timeout-stop", "timeout-no-stop"}
assert set(before) == set(fixed) == expected
for name, row in fixed.items():
    prev = before[name]
    assert prev["late_false"] == 1 and prev["owned_at_failure"] > 0
    assert prev["initial_final_mps"] == [0., .1]
    assert row["late_false"] == 0 and row["initial_final_mps"] == [0., 0.]
    assert row["unrelated_alive"] and not row["release_ack"]
    assert row["owned_at_failure"] == row["owned_before_resume"] == row["owned_after"] == 0
    assert not any(row["nav_forwarded"]) and not any(row["output_mps"])
    if name.startswith("timeout"):
        assert min(prev["held_s"], row["held_s"]) >= 16
    if name != "timeout-no-stop":
        assert row["stop_ack"] and row["latched"] and not row["unknown"]
        assert row["states"] == [True, True]
    else:
        assert row["unknown"] and row["latched"] is None and row["states"] == [True]
after = load("inline.json")
for n in range(1, 6):
    name = f"publish-{n}"
    assert not after[name]["publisher_alive_at_ack"] and after[name]["stop_ack"]
    assert after[name]["output_mps"] == [0., 0.] and not any(after[name]["nav_forwarded"])
lost = "lost-publish-failed-compensation"
assert after[lost]["states"] == [True, True] and after[lost]["latched"] and after[lost]["late_true_on_screen"]
assert after["normal"]["release_ack"] and after["normal"]["states"] == [True, False, True]
bench = load("bench.json")
assert len(bench) == 3 and all(0 < ms < 50 for ms in bench)
data = {
    "baseline_sha256": digest(baseline),
    "regressions_old_failed_new_passed": dict(probes),
    "control_old_passed_new_passed": 2,
    "current_passed_by_module": dict(groups),
    "current_passed": sum(groups.values()),
    "browser_ms": {"samples": bench, "median": statistics.median(bench), "early_arrivals": 3, "limit": 50},
    "lineage_before": before, "lineage_after": fixed, "inline_after": after,
    "fixture_sha256": {f.name: digest(f) for f in sorted(Path("reference").iterdir()) if f.is_file()},
    "preview_sha256": {name: digest(Path(name)) for name in (
        "preview.png", "preview_1440.png", "preview_wait.png", "preview_zoom.png",
        "preview_prompt.png", "preview_estop.png")},
    "archive": load("audit.json"),
}
Path("evidence.json").write_text(json.dumps(data, indent=2) + "\n")
print("Both revisions verified. Two findings reproduced with two passing controls.")
