#!/usr/bin/env python3
"""Serve the local TurtleBot4 run archive with seekable media."""
import argparse
import json
import mimetypes
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, quote, unquote, urlsplit

SITE = Path(__file__).resolve().parent
DEFAULT_RESULTS = SITE.parents[1] / 'results'


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def file_info(root, path):
    relative = path.relative_to(root).as_posix()
    return {'name': relative, 'bytes': path.stat().st_size, 'url': '/files/' + quote(relative)}


def files(root, folder):
    return [file_info(root, path) for path in sorted(folder.rglob('*'))
            if path.is_file() and path.suffix != '.part' and not path.is_symlink()]


def run_info(folder):
    exp = read_json(folder / 'experiment.json')
    mission = read_json(folder / 'mission.json')
    return {
        'id': folder.name, 'created': exp.get('created_at') or
        datetime.fromtimestamp(folder.stat().st_mtime, timezone.utc).isoformat(),
        'state': mission.get('state'), 'reason': mission.get('reason'),
        'duration': mission.get('elapsed_seconds'), 'found': mission.get('found'),
        'captured': mission.get('captured'), 'target': mission.get('target_count'),
        'hasVideo': any((folder / name).is_file() for name in ('robot_rgb.avi', 'rviz.webm')),
    }


def events_for(folder):
    events = []
    for name in ('planning_decisions.jsonl', 'prior_alignment_events.jsonl'):
        try:
            with (folder / name).open(encoding='utf-8') as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                        elapsed = float(event.get('elapsed_wall', event.get('mission_elapsed_s')))
                        if elapsed >= 0 and elapsed < float('inf'):
                            events.append({'time': elapsed, 'name': event.get('event', name),
                                           'data': event})
                    except (ValueError, TypeError, AttributeError):
                        continue
        except FileNotFoundError:
            pass
    return sorted(events, key=lambda event: event['time'])


def convert_rgb(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix('.part')
    try:
        result = subprocess.run([
            'gst-launch-1.0', '-q', 'filesrc', f'location={source}', '!',
            'avidemux', '!', 'jpegdec', '!', 'videoconvert', '!',
            'vp8enc', 'deadline=1', 'cpu-used=8', 'threads=2', '!', 'webmmux',
            '!', 'filesink', f'location={partial}',
        ], capture_output=True, text=True, timeout=240)
        if result.returncode or not partial.is_file() or not partial.stat().st_size:
            raise RuntimeError(result.stderr.strip() or 'Empty WebM output')
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def convert_depth(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix('.part')
    try:
        result = subprocess.run([
            'bash', '-c', 'source /opt/ros/jazzy/setup.bash && exec /usr/bin/python3 "$@"',
            '_', str(SITE / 'render_depth.py'), str(source.parent), str(partial),
        ], capture_output=True, text=True, timeout=240)
        if result.returncode or not partial.is_file() or not partial.stat().st_size:
            raise RuntimeError(result.stderr.strip() or 'Empty depth WebM output')
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def make_handler(root):
    conversions = {}
    lock = Lock()
    encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix='archive-video')

    def preview_for(folder, source, target, convert):
        target = root / '.archive-video' / target
        if target.is_file() and target.stat().st_size:
            return file_info(root, target)['url'], 'ready'
        if not source.is_file():
            if source.name == 'metadata.yaml' and source.parent.is_dir():
                return None, 'recording'
            return None, 'missing'
        if read_json(folder / 'mission.json').get('state') != 'FINISHED':
            return None, 'recording'
        stat = source.stat()
        if time.time() - stat.st_mtime < 2:
            return None, 'recording'
        fingerprint = (stat.st_mtime_ns, stat.st_size)
        with lock:
            previous, job = conversions.get(target, (None, None))
            if job is None or (job.done() and previous != fingerprint):
                job = encoder.submit(convert, source, target)
                conversions[target] = (fingerprint, job)
            if not job.done():
                return None, 'converting'
            if error := job.exception():
                if not getattr(job, 'error_reported', False):
                    print(f'{target.name} conversion: {error}', flush=True)
                    job.error_reported = True
                return None, 'failed'
        return file_info(root, target)['url'], 'ready'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send_data(self, content, kind, status=200):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(content)

        def send_json(self, data):
            self.send_data(json.dumps(data, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

        def send_file(self, path, download=False):
            size = path.stat().st_size
            start, end = 0, size - 1
            status = 200
            if self.headers.get('Range'):
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers['Range'])
                if match:
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(end, int(last)) if last else end
                    elif last:
                        start = max(0, size - int(last))
                    else:
                        match = None
                if not match or start > end:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                status = 206
            self.send_response(status)
            self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            if download:
                self.send_header('Content-Disposition', "attachment; filename*=UTF-8''" + quote(path.name))
            self.end_headers()
            if self.command == 'HEAD':
                return
            with path.open('rb') as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(remaining, 256 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path == '/':
                    return self.send_data((SITE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
                if url.path == '/api/runs':
                    runs = [run_info(folder) for folder in root.glob('ex*_r')
                            if folder.is_dir() and re.fullmatch(r'ex\d+_r', folder.name)]
                    shared = [file_info(root, path) for path in sorted(root.iterdir())
                              if path.is_file() and not path.is_symlink()]
                    if (root / 'web_recordings').is_dir():
                        shared.extend(files(root, root / 'web_recordings'))
                    return self.send_json({'runs': sorted(runs, key=lambda run: run['created']),
                                           'shared': shared})
                if url.path.startswith('/api/run/'):
                    run_id = url.path.rsplit('/', 1)[-1]
                    folder = root / run_id
                    if re.fullmatch(r'ex\d+_r', run_id) and folder.is_dir() and not folder.is_symlink():
                        rgb, rgb_status = preview_for(folder, folder / 'robot_rgb.avi',
                                                      run_id + '.webm', convert_rgb)
                        depth, depth_status = preview_for(folder, folder / 'depth_bag' / 'metadata.yaml',
                                                          run_id + '-depth.webm', convert_depth)
                        rviz = root / '.archive-video' / (run_id + '-rviz.webm')
                        return self.send_json({'files': files(root, folder),
                                               'events': events_for(folder),
                                               'rgb': rgb, 'rgbStatus': rgb_status,
                                               'depth': depth, 'depthStatus': depth_status,
                                               'rviz': file_info(root, rviz)['url'] if rviz.is_file() else None})
                if url.path.startswith('/files/'):
                    path = (root / unquote(url.path[len('/files/'):])).resolve()
                    if path.is_relative_to(root) and path.is_file() and path.suffix != '.part':
                        return self.send_file(path, 'download' in parse_qs(url.query, keep_blank_values=True))
                self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except FileNotFoundError:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8772)
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    root = args.results.resolve(strict=True)
    with ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(root)) as server:
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
