"""Record VM resource and detector counters alongside a ROS bag."""
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

run = Path(sys.argv[1])
interface = os.environ.get('TB4_TELEMETRY_INTERFACE', 'enp0s5')
running = True

def stop(_signal, _frame):
    global running
    running = False

signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)

def snapshot():
    result = {'unix_time_ns': time.time_ns(), 'monotonic_ns': time.monotonic_ns(),
              'load_average': os.getloadavg(), 'disk_free_bytes': shutil.disk_usage(run).free}
    for name, path in [('cpu', '/proc/stat'), ('memory', '/proc/meminfo'),
                       ('network', '/proc/net/dev'), ('ip_udp', '/proc/net/snmp')]:
        try:
            lines = Path(path).read_text().splitlines()
            if name == 'cpu': lines = lines[:1]
            if name == 'memory': lines = [x for x in lines if x.startswith(('MemAvailable:', 'SwapFree:'))]
            if name == 'network': lines = [x for x in lines if x.strip().startswith(interface + ':')]
            if name == 'ip_udp': lines = [x for x in lines if x.startswith(('Ip:', 'Udp:'))]
            result[name] = lines
        except OSError as exc:
            result[name + '_error'] = str(exc)
    try:
        result['perception'] = json.loads((run / 'perception_metrics.json').read_text())
    except (OSError, ValueError):
        result['perception'] = None
    return result

with (run / 'vm_telemetry.jsonl').open('a', buffering=1) as output:
    while running:
        output.write(json.dumps(snapshot(), separators=(',', ':')) + '\n')
        time.sleep(2)
