"""Collect Pi receipts over the robot cable for the lifetime of a recorded field launch."""
import gzip
import json
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from pi_motion_trace import (
    LIMIT_REACHED,
    completion_marker,
    session_deadline,
    trace_limits,
)

SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=3',
       '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=2', '-o', 'HostName=192.168.185.3', 'tb4']


FETCH = [*SSH, 'curl --noproxy "*" -fsS --max-time 5 --max-filesize 4194304 http://192.168.186.2/logs-raw']


def save_snapshot(run, tmp):
    path = run / ('create3_messages_'+str(time.time_ns())+'.log.gz')
    partial = path.with_suffix('.tmp')
    partial.write_bytes(gzip.compress(tmp.read_bytes()))
    partial.replace(path)


def main(run, session):
    if not re.fullmatch('[a-f0-9]{32}', session):
        raise ValueError('invalid session')
    source = Path(__file__).with_name('pi_motion_trace.py').read_text()
    seconds, max_bytes = trace_limits()
    marker = completion_marker(run)
    command = ('source /etc/turtlebot4/setup.bash && '
               'export ROS_STATIC_PEERS="192.168.186.2;192.168.185.5" && '
               'exec python3 -u -c ' + shlex.quote(source) + ' ' + session +
               f' --leased --seconds {seconds} --max-bytes {max_bytes}')
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    deadline = session_deadline(run / ('.motion_' + session + '.deadline'), seconds)

    def ending():
        return stopping or (marker is not None and marker.exists()) or time.monotonic() >= deadline

    next_snapshot = next_connect = next_ping = 0.
    probe = fetch = None
    tmp = run / 'create3_messages.partial'
    with (run/'pi_motion_trace.jsonl').open('ab') as trace, (run/'pi_motion_capture.log').open('ab', buffering=0) as log:
        def event(kind, **data):
            log.write((json.dumps(dict(time=time.time(), event=kind, **data))+'\n').encode())
        event('start', pi_file='~/tb4_demo_wireless/sessions/motion_'+session+'.jsonl')
        try:
            while not ending():
                now = time.monotonic()
                if probe is not None and probe.poll() is not None:
                    event('probe_exit', code=probe.returncode)
                    probe.stdin.close()
                    if probe.returncode in (0, LIMIT_REACHED):
                        break
                    probe, next_connect = None, now+3.
                if probe is None and now >= next_connect and not ending():
                    probe = subprocess.Popen([*SSH, command], stdin=subprocess.PIPE, stdout=trace, stderr=log,
                                             bufsize=0)
                    next_ping = now
                if probe is not None and now >= next_ping and not ending():
                    try:
                        probe.stdin.write(b'.')
                    except (BrokenPipeError, OSError):
                        pass  # poll() collects the exit and schedules reconnection
                    next_ping = now+2.
                if fetch is not None and fetch.poll() is not None:
                    if fetch.returncode == 0 and tmp.exists() and tmp.stat().st_size:
                        save_snapshot(run, tmp)
                    else:
                        event('create3_snapshot_failed', code=fetch.returncode)
                    tmp.unlink(missing_ok=True)
                    fetch = None
                if fetch is None and now >= next_snapshot and not ending():
                    with tmp.open('wb') as out:
                        fetch = subprocess.Popen(FETCH,
                                                 stdin=subprocess.DEVNULL, stdout=out, stderr=log)
                    next_snapshot = now + 60.
                time.sleep(.25)
        finally:
            if probe is not None:
                try:
                    probe.stdin.close()
                except OSError:
                    pass
            try:
                if fetch is not None:
                    if fetch.wait(timeout=7) == 0 and tmp.exists() and tmp.stat().st_size:
                        save_snapshot(run, tmp)
                    else:
                        event('create3_final_snapshot_failed', code=fetch.returncode)
            except subprocess.TimeoutExpired:
                event('create3_final_snapshot_timeout')
            for proc in (probe, fetch):
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            tmp.unlink(missing_ok=True)
            event('stop', session=session)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
