#!/usr/bin/env python3
"""Estimate target readability at logged camera poses, for offline evaluation only."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def audit(run):
    scene = json.loads(next((run / 'scenario').glob('random_studio*.json')).read_text())
    prior = json.loads((run / 'prior_application/first_application.json').read_text())
    transform = prior['registration']
    rotation, translation = np.asarray(transform['R']), np.asarray(transform['t'])
    observations = [json.loads(line) for line in (run / 'camera_observations.jsonl').read_text().splitlines()]
    targets = {}
    for marker in scene['targets']:
        position = rotation.T @ (np.asarray(marker['position_xyz'][:2]) - translation)
        normal = rotation.T @ np.asarray(marker['normal_xy'])
        best = None
        in_view = readable = 0
        for frame in observations:
            x, y, yaw = frame['pose']
            delta = position - [x, y]
            forward = np.array([math.cos(yaw), math.sin(yaw)])
            depth = float(delta @ forward)
            if depth <= .15:
                continue
            angle = math.atan2(delta[1], delta[0]) - yaw
            if abs(math.atan2(math.sin(angle), math.cos(angle))) > frame['fov']/2:
                continue
            distance = float(np.linalg.norm(delta))
            incidence = float(-delta @ normal) / distance
            if incidence <= 0:
                continue
            width = frame['focal_px'] * marker['marker_size_m'] * incidence / depth
            in_view += 1
            readable += width >= 14
            if best is None or width > best['width_px']:
                best = {'width_px': width, 'distance_m': distance,
                        'mission_elapsed_s': frame['mission_elapsed_s'],
                        'goal_id': frame.get('goal_id'), 'image_stamp': frame['stamp'],
                        'incidence_deg': math.degrees(math.acos(min(1., incidence)))}
        targets[str(marker['id'])] = {'front_facing_fov_samples': in_view,
                                      'samples_at_least_14px': readable, 'best_sample': best}
    return {'run': run.name, 'samples': len(observations), 'targets': targets,
            'limits': 'Uses the first locked registration and a horizontal projection. Pose drift, vertical framing and occlusion are not modeled. Compare to actual decoded RGB and capture records.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    run = parser.parse_args().run
    report = audit(run)
    content = json.dumps(report, indent=2) + '\n'
    output = run / 'camera_coverage_audit.json'
    temp = output.with_suffix('.json.tmp')
    temp.write_text(content)
    temp.replace(output)
    print(content, end='')


if __name__ == '__main__':
    main()
