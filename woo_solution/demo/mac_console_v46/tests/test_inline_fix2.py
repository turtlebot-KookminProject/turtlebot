"""T52-R2 S1a: observe every publication, including those between two stop acknowledgements."""
import ast
import hashlib
import json
import os
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_browser_fix as ui
import test_console as rig
import test_fence_fix as fence

host, gram, live, browser = fence.host, fence.gram, rig.live, rig.browser
LOST = "lost-publish-failed-compensation"
CASES = [f"publish-{i}" for i in range(1, 6)] + [LOST, "normal"]
RESULTS = {}


def twist(speed=0.0):
    return SimpleNamespace(header=SimpleNamespace(frame_id="base_link"),
                           twist=SimpleNamespace(linear=SimpleNamespace(x=speed), angular=SimpleNamespace(z=0.0)))


def reference_node():
    src = (rig.REF / "demo_relay.py").read_bytes()
    assert hashlib.sha256(src).hexdigest() == "1a730afaa8367fa8fa48b5b38c86b70cab3704047c34a55b89c718fdcbdd3c49"
    tree = ast.parse(src)
    methods = [m for m in ast.walk(tree) if isinstance(m, ast.FunctionDef)
               and m.name in {"on_estop", "forward", "reverse_reason", "stop"}]
    assert len(methods) == 4
    hold = next(n for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "RECOVERY_HOLD_S")
    scope = {"TwistStamped": twist, "time": time}
    exec(compile(ast.Module([hold, *methods], type_ignores=[]), "demo_relay.py", "exec"), scope)  # noqa: S102
    node = type("Relay", (), {m.name: scope[m.name] for m in methods})()
    node.estop, node.last_recovery, node.forwarded = True, -100, 0
    node.source, node.command, node.reverse_blocked = None, [0.0, 0.0], ""
    node.reverse_scan_guard = node.recovery_swept_handoff = True
    for name in ("get_logger", "get_clock", "log_event", "publish_state", "out"):
        setattr(node, name, Mock())
    return node


def observe(path, done, samples):
    """Run the real callback and one Nav2 input for every wire record in order."""
    node = reference_node()
    with path.open() as wire:
        while True:
            end = done.is_set()
            line = wire.readline()
            if not line:
                if end:
                    return
                time.sleep(.0005)
                continue
            assert "/demo/estop std_msgs/msg/Bool" in line
            assert line.strip().endswith(("{data: true}", "{data: false}"))
            node.on_estop(SimpleNamespace(data=line.strip().endswith("{data: true}")))
            previous = node.forwarded
            node.forward(twist(.1), "nav2")
            assert node.out.publish.call_count == len(samples) + 1
            samples.append((node.estop, node.forwarded != previous,
                            node.out.publish.call_args.args[0].twist.linear.x, time.monotonic_ns()))


def wait_for(condition):
    deadline = time.monotonic() + 4
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(.003)


def instrument_gram(g):
    # Add observation only to this test's temporary ROS stub, never to field.sh.
    script = g.root / "tb4_demo" / "demo" / "ros2"
    code = script.read_text()
    assert "$HOME/inside" in code
    additions = """if [[ "${!#}" = '{data: false}' ]]; then
    echo "$$" > "$HOME/release_pid"
elif [[ "${!#}" = '{data: true}' && -e $HOME/fail_next_stop ]]; then
    mv "$HOME/fail_next_stop" "$HOME/failed_once"
    exit 1
fi
"""
    script.write_text(code.replace("set -eu\n", "set -eu\n" + additions, 1))


def publisher_alive(root):
    pid = int((root / "release_pid").read_text())
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state not in ("Z", "X")


def lost_release(g, pool, page):
    """Cut only the requesting Mac channel, leaving the host side alive."""
    run = g.fake.run
    pending = []

    def transport(cmd, timeout):
        args = shlex.split(cmd)
        if rig.READ in args:
            return type(g.fake).run(g.fake, cmd, timeout)
        if args[4] == "release":
            pending.append(pool.submit(run, cmd, timeout))
            wait_for((g.root / "inside").exists)
            raise OSError("lost SSH return")
        return run(cmd, timeout)

    g.fake.run = transport
    ui.navigate(page, g.web)
    ui.click(page, "estop")
    page.wait("emergencies.size===0 && byId('emergency').textContent.includes('발행')")
    ui.confirm(page, "release")
    wait_for((g.root / "inside").exists)
    page.wait("pending.size===0")
    assert len(pending) == 1
    ui.click(page, "estop")
    page.wait("emergencies.size===0 && estopGen===2")
    (g.root / "fail_next_stop").touch()
    return pending[0]


def run_trial(g, page, normal, pool, samples):
    hold = g.root / "hold"
    if not normal:
        hold.touch()
    try:
        if page is not None:
            pending = lost_release(g, pool, page)
            ack = g.web.session.stamp()["estop_latched"] is True
        else:
            assert fence.post(g.web, "estop")
            pending = pool.submit(fence.post, g.web, "release")
            if normal:
                assert pending.result(4)
            else:
                wait_for((g.root / "inside").exists)
            ack = pool.submit(fence.post, g.web, "estop").result(4)
        ack_at = time.monotonic_ns()
        alive = publisher_alive(g.root)
        wait_for(lambda: len(samples) >= (3 if normal else 2))
    finally:
        hold.unlink(missing_ok=True)
    result = pending.result(5)
    # In the lost-return case, the bool is the Mac's view of the command.
    status = g.web.session.stamp()
    screen = None
    if page:
        time.sleep(1.3)
        screen = page.js("byId('emergency').textContent.includes('발행')")
        assert not page.errors
    time.sleep(.08)  # Also observe detached publishers after removing the barrier.
    return {"stop_ack": ack, "publisher_alive_at_ack": alive, "release_ack": result is True,
            "late_true_on_screen": screen, "latched": status["estop_latched"],
            "failed_compensation": (g.root / "failed_once").exists(),
            "after_stop_ack": [ts > ack_at for _, _, _, ts in samples]}


@pytest.mark.parametrize("case", CASES)
def test_s1a_inline_relay(gram, case, request):
    instrument_gram(gram)
    page = request.getfixturevalue("browser") if case == LOST else None
    done, samples = threading.Event(), []
    with ThreadPoolExecutor(4) as pool:
        receiver = pool.submit(observe, gram.log, done, samples)
        try:
            row = run_trial(gram, page, case == "normal", pool, samples)
        finally:
            done.set()
        receiver.result(2)
    row.update(states=[x[0] for x in samples], nav_forwarded=[x[1] for x in samples],
               output_mps=[x[2] for x in samples])
    RESULTS[case] = row
    Path(os.environ.get("INLINE_FILE", "inline.json")).write_text(json.dumps(RESULTS, indent=2) + "\n")
    if case == "normal":
        assert row["release_ack"] and row["states"] == [True, False, True]
        assert row["output_mps"] == [0.0, .1, 0.0]
    else:
        assert not row["release_ack"]
        assert not (not row["states"][-1] and (row["latched"] or row["late_true_on_screen"])), row
        assert row["states"] == [True, True] and row["output_mps"] == [0.0, 0.0], row
        assert not any(row["nav_forwarded"]) and not row["publisher_alive_at_ack"]
        assert not row["failed_compensation"]
    assert row["stop_ack"] and row["latched"] is True
    if page:
        assert row["late_true_on_screen"]
