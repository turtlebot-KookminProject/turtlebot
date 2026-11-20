#!/usr/bin/env python3
"""Compare runtime coverage, travel and captures across recorded rollouts."""
import argparse
import json
import math
from pathlib import Path


def summarize(run):
    events = [json.loads(line) for line in (run / "planning_decisions.jsonl").read_text().splitlines()]
    selected = [event["goal"] for event in events if event["event"] == "selected"]
    plans = [event["goal"] for event in events if event["event"] == "coverage_route"]
    transits = [event["goal"] for event in events if event["event"] == "transit_camera_result"]
    coverage_reasons = {"surface_coverage", "surface_transit"}
    completed_positions = []
    repeated_coverage_goals = 0
    for event in events:
        goal = event["goal"]
        if goal.get("reason") not in coverage_reasons:
            continue
        if event["event"] == "result" and goal.get("succeeded"):
            completed_positions.append((goal["x"], goal["y"]))
        elif event["event"] == "selected" and any(
            math.hypot(goal["x"] - x, goal["y"] - y) < .45 for x, y in completed_positions
        ):
            repeated_coverage_goals += 1
    search_transition = next(
        (event["goal"] for event in events if event["event"] == "camera_search_started"),
        {},
    )
    mission = json.loads((run / "mission.json").read_text())
    observer_file = run / "full_drive_summary.json"
    observer = json.loads(observer_file.read_text()) if observer_file.exists() else {}
    tracked = next((event for event in reversed(events) if 'tracked_travel_m' in event), {})
    traveled = tracked.get('tracked_travel_m')
    revisited = tracked.get('tracked_revisited_m')
    camera_log = run / "camera_observations.jsonl"
    observed_bins = None
    observed_by_phase = {}
    if camera_log.exists():
        with camera_log.open() as frames:
            for line in frames:
                frame = json.loads(line)
                phase = frame["phase"]
                observed_by_phase[phase] = (
                    observed_by_phase.get(phase, 0) + frame["new_surface_bins"]
                )
                observed_bins = frame["total_surface_bins"]
    return {
        "run": run.name, "state": mission["state"], "reason": mission["reason"],
        "elapsed_s": mission["elapsed_seconds"], "found": mission["found"],
        "camera_search_started_s": search_transition.get("mission_elapsed_s"),
        "camera_search_start_reason": search_transition.get("reason"),
        "captured": mission["captured"],
        "capture_ids": sorted(int(p.stem.split("_")[1]) for p in (run / "captures").glob("*_rgb.png")),
        "distance_m": observer.get("odometry_distance_m"),
        "tracked_travel_m": traveled,
        "tracked_revisited_m": revisited,
        "tracked_revisit_fraction": revisited / traveled if traveled and revisited is not None else None,
        "directed_view_goals": sum(goal.get("reason") == "surface_coverage" for goal in selected),
        "transit_goals": sum(goal.get("reason") == "surface_transit" for goal in selected),
        "repeated_coverage_goals": repeated_coverage_goals,
        "transit_results": len(transits),
        "transits_fully_observed": sum(item["remaining_bins"] == 0 for item in transits),
        "transit_observed_bins": sum(item["observed_bins"] for item in transits),
        "transit_remaining_bins": sum(item["remaining_bins"] for item in transits),
        "observed_surface_bins": observed_bins,
        "new_surface_bins_by_phase": observed_by_phase,
        "route_plans": len(plans),
        "route_compute_s": round(sum(item["wall_seconds"] for item in plans), 2),
    }


def compare_pair(weighted, control):
    """Check the experiment pairing before computing weighted-minus-control deltas."""
    def manifest(run):
        return json.loads(next((run / 'scenario').glob('random_studio*.json')).read_text())

    if manifest(weighted) != manifest(control):
        raise ValueError(f'Scenario mismatch: {weighted.name} and {control.name}')
    for source in ('core.py', 'explorer.py', 'search_views.py', 'marker_detector.py',
                   'sim.launch.py', 'stack.launch.py'):
        if (weighted/'policy_snapshot'/source).read_bytes() != (control/'policy_snapshot'/source).read_bytes():
            raise ValueError(f'Policy snapshot mismatch: {source}')
    high, low = summarize(weighted), summarize(control)
    if high['state'] != 'FINISHED' or low['state'] != 'FINISHED':
        raise ValueError('Both runs must finish before comparison')
    keys = ('captured', 'elapsed_s', 'camera_search_started_s', 'distance_m', 'tracked_revisited_m',
            'tracked_revisit_fraction', 'directed_view_goals', 'repeated_coverage_goals', 'observed_surface_bins',
            'route_compute_s')
    delta = {key: high[key]-low[key] for key in keys
             if high[key] is not None and low[key] is not None}
    return {'weighted': high, 'control': low, 'weighted_minus_control': delta,
            'note': ('Same manifest and policy source. One run per setting. Gazebo timing and SLAM trajectories '
                     'can differ. Surface bins are camera evidence in each run’s SLAM frame.')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument('--pairwise', action='store_true',
                        help='Read adjacent runs as weighted/control pairs')
    args = parser.parse_args()
    if args.pairwise:
        if len(args.runs) % 2:
            parser.error('--pairwise requires two directories per pair')
        results = [compare_pair(a,b) for a,b in zip(args.runs[::2], args.runs[1::2])]
    else:
        results = [summarize(run) for run in args.runs]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
