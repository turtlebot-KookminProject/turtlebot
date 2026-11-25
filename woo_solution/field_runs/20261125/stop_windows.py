"""Summarize stationary odometry windows in one or more field runs (ROS 2 Jazzy)."""
import bisect
import collections
import json
import sys
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def summarize(run):
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    start = next(e["time"] for e in events if e["event"] == "started")
    end = next(e["time"] for e in events if e["event"] == "finished")
    selected = {"started", "navigate", "scan", "scan_skipped", "arrival_face", "action_result",
                "outline_dwell_start", "outline_dwell_end", "recovery_start", "recovery_end",
                "recovery_swept_handoff", "furniture_end_dwell", "scan_reposition", "inspection",
                "target_confirmed", "tiered_switch"}
    transitions = sorted((e["time"], e["event"], e.get("kind", ""), e.get("status", 0))
                         for e in events if e["event"] in selected)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(run / "bag"), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    topics = {"/odom", "/cmd_vel", "/demo/nav_cmd", "/demo/guard_state", "/wheel_status"}
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in topics}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(types)))
    samples = collections.defaultdict(list)
    while reader.has_next():
        name, raw, receipt = reader.read_next()
        t = receipt / 1e9
        if not start <= t <= end:
            continue
        msg = deserialize_message(raw, types[name])
        if name == "/demo/guard_state":
            g = json.loads(msg.data)
            value = (bool(g.get("estop")), bool(g.get("blocked")))
        elif name == "/wheel_status":
            value = (msg.wheels_enabled, msg.pwm_left == 0 and msg.pwm_right == 0)
        else:
            twist = msg.twist.twist if name == "/odom" else getattr(msg, "twist", msg)
            value = (twist.linear.x, twist.angular.z)
        samples[name].append((t, value))

    times = {k: [t for t, _ in series] for k, series in samples.items()}

    def between(topic, a, b):
        stamps = times.get(topic, [])
        return [v for _, v in samples[topic][bisect.bisect_left(stamps, a):bisect.bisect_right(stamps, b)]]

    def moving(v):
        return abs(v[0]) >= .02 or abs(v[1]) >= .05

    windows = []

    def record(a, b):
        if a is None or b - a < .5:
            return
        events_in = [e for e in transitions if a < e[0] <= b]
        preceding = next((e for e in reversed(transitions) if e[0] <= a), None)
        guard = between("/demo/guard_state", a, b)
        wheel = between("/wheel_status", a, b)
        row = dict(start_s=round(a-start, 3), end_s=round(b-start, 3), seconds=round(b-a, 3),
                   guard_samples=len(guard), estop=sum(v[0] for v in guard), blocked=sum(v[1] for v in guard),
                   wheel_samples=len(wheel), wheels_enabled=sum(v[0] for v in wheel),
                   zero_pwm=sum(v[1] for v in wheel),
                   events=[[round(t-start, 3), name, kind, status] for t, name, kind, status in
                           ([preceding] if preceding else []) + events_in])
        for topic, key in (("/cmd_vel", "cmd"), ("/demo/nav_cmd", "nav")):
            values = between(topic, a, b)
            row[key+"_samples"] = len(values)
            row[key+"_moving"] = sum(moving(v) for v in values)
        windows.append(row)

    a = prev = None
    for t, v in samples["/odom"]:
        if a is not None and (t - prev > .25 or moving(v)):
            record(a, prev)
            a = None
        if not moving(v) and a is None:
            a = t
        prev = t
    record(a, prev)
    return dict(run=run.name, elapsed_s=round(end-start, 3), odom_samples=len(samples["/odom"]),
                max_odom_gap_s=round(max((y-x for x, y in zip(times["/odom"], times["/odom"][1:])), default=0), 3),
                observed_stops=len(windows), stationary_s=round(sum(w["seconds"] for w in windows),2),
                windows=windows)


if __name__ == "__main__":
    print(json.dumps([summarize(Path(arg)) for arg in sys.argv[1:]], indent=2))
