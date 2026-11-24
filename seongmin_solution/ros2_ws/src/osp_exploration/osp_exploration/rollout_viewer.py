#!/usr/bin/env python3
"""Render an evaluation-only rollout map. Optionally serve live updates on localhost."""
import argparse
import base64
import json
import math
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml


def document(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def records(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):
                    yield json.loads(line)


def load_run(run, *, live_map=None):
    mission = document(run / 'mission.json')
    display_map = live_map or (document(run / 'live_map.json') if mission.get('state') != 'FINISHED' else {})
    if not display_map:
        grid = yaml.safe_load((run / 'map.yaml').read_text())
        raster = cv2.imread(str(run / grid['image']), cv2.IMREAD_GRAYSCALE)
        if raster is None:
            raise FileNotFoundError('SLAM map raster is not ready')
        ok, encoded = cv2.imencode('.png', raster)
        if not ok:
            raise ValueError('SLAM map could not be encoded')
        display_map = {'map': grid, 'width': raster.shape[1], 'height': raster.shape[0],
                       'image': base64.b64encode(encoded).decode()}
    targets = []
    prior = document(run / 'prior_application' / 'first_application.json').get('registration')
    manifests = sorted((run / 'scenario').glob('*.json'))
    scene = document(manifests[0]) if manifests else {}
    spawn = scene.get('spawn_world_xy_yaw')
    target_reference = '미정합'
    if prior:
        rotation, translation = np.asarray(prior['R']), np.asarray(prior['t'])
        target_reference = '최초 벽 정합'
    elif spawn:
        x, y, angle = spawn
        c, s = math.cos(angle), math.sin(angle)
        rotation, translation = np.asarray([[c, -s], [s, c]]), np.asarray([x, y])
        target_reference = '출발 자세 기준 추정'
    if prior or spawn:
        for target in scene.get('targets', []):
            point = rotation.T @ (np.asarray(target['position_xyz'][:2]) - translation)
            normal = rotation.T @ np.asarray(target['normal_xy'])
            targets.append({'id': target['id'], 'xy': point.tolist(), 'normal': normal.tolist(),
                            'size': target['marker_size_m']})
    track = []
    for frame in records(run / 'camera_observations.jsonl'):
        x, y, angle = frame['pose']
        angle -= frame.get('camera_yaw_offset', 0.)
        dx, dy = frame.get('camera_offset_xy', (0., 0.))
        c, s = math.cos(angle), math.sin(angle)
        track.append([frame['mission_elapsed_s'], x-c*dx+s*dy, y-s*dx-c*dy, angle])
    goals = []
    outcomes = []
    confirmation_times = {}
    for event in records(run / 'planning_decisions.jsonl'):
        goal = event['goal']
        if event['event'] == 'selected':
            goals.append({'time': event['elapsed_wall'], **goal})
        elif event['event'] == 'result':
            outcomes.append({'time': event['elapsed_wall'], 'id': goal['goal_id'],
                             'success': goal['succeeded']})
        elif event['event'] == 'capture_cost_updated':
            for marker_id in goal['marker_ids']:
                confirmation_times.setdefault(marker_id, event['elapsed_wall'])
    confirmed_markers = [
        {'id': marker['id'], 'xy': [marker['x'], marker['y']],
         'time': confirmation_times.get(marker['id'], mission.get('elapsed_seconds', 0.))}
        for marker in document(run / 'markers.json').get('markers', [])
    ]
    weights = list(records(run / 'travel_weights.jsonl'))
    if not weights:
        weight = document(run / 'runtime_parameters_verified.json').get('explorer', {}).get('revisit_weight')
        if weight is not None:
            # Older runs saved only the camera-derived base poses.
            counts, spacing, previous = Counter(), .25, None
            samples = iter(track)
            sample = next(samples, None)
            for goal in goals:
                while sample is not None and sample[0] <= goal['time']:
                    _, x, y, _ = sample
                    point = (x, y)
                    key = tuple(math.floor(v / spacing) for v in point)
                    distance = math.dist(previous[0], point) if previous else math.inf
                    if distance >= .035:
                        if distance > 1.:
                            counts[key] = max(1, counts[key])
                        elif key != previous[1]:
                            counts[key] += 1
                        previous = (point, key)
                    sample = next(samples, None)
                weights.append({'time': goal['time'], 'estimated': True, 'weight': weight,
                                'cell_m': spacing,
                                'visits': [[x, y, min(count, 3)] for (x, y), count in counts.items()]})
    odom_track = list(records(run / 'rollout_odom.jsonl'))
    if odom_track:
        track = odom_track
    return {'run': run.name, **display_map, 'mission': mission,
            'track': track, 'goals': goals, 'outcomes': outcomes, 'targets': targets,
            'target_reference': target_reference, 'confirmed_markers': confirmed_markers,
            'weights': weights,
            'paths': list(records(run / 'navigation_paths.jsonl'))}


def latest_run(root):
    runs = [p for p in root.glob('ex[0-9]*_r')
            if (p / 'live_map.json').is_file() or (p / 'map.yaml').is_file()]
    if not runs:
        raise FileNotFoundError('No rollout map saved')
    return max(runs, key=lambda p: int(p.name[2:-2]))


def page(data, live=False, *, template_path=None, data_url='/data.json'):
    if template_path is None:
        template_path = Path(__file__).resolve().parent.parent / 'web' / 'rollout_viewer.html'
    template = template_path.read_text()
    payload = json.dumps(data, separators=(',', ':')).replace('<', r'\u003c')
    return template.replace('__ROLLOUT_DATA__', payload).replace('__LIVE__', str(live).lower()).replace('__DATA_URL__', json.dumps(data_url))


def export_rollout(run, *, template_path=None):
    output = run / 'rollout_map.html'
    temp = output.with_suffix('.html.tmp')
    temp.write_text(page(load_run(run), template_path=template_path), encoding='utf-8')
    temp.replace(output)
    return output


def serve(resolve_run, port):
    class Viewer(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ('/', '/data.json'):
                self.send_error(404)
                return
            try:
                data = load_run(resolve_run())
            except (FileNotFoundError, yaml.YAMLError, TypeError, KeyError):
                self.send_error(503, 'Waiting for the map')
                return
            if self.path == '/':
                body, media = page(data, live=True), 'text/html; charset=utf-8'
            else:
                body, media = json.dumps(data, separators=(',', ':')), 'application/json'
            raw = body.encode()
            self.send_response(200)
            self.send_header('Content-Type', media)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', port), Viewer) as server:
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Rollout folder, or results folder with --latest')
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--latest', action='store_true')
    parser.add_argument('--port', type=int, default=8776)
    args = parser.parse_args()

    def resolve_run():
        if not args.latest:
            return args.run
        return latest_run(args.run)

    if args.serve:
        serve(resolve_run, args.port)
    else:
        export_rollout(resolve_run())


if __name__ == '__main__':
    main()
