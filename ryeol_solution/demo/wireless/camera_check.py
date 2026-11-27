#!/usr/bin/env python3
"""Stationary RGB-D transport check. Subscriptions only; no command-path probe."""
import argparse
import json
import math
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

# Run via python3 - on the Pi, without ROS or writes. stat fields after comm start at 3.
SNAPSHOT = r"""
from pathlib import Path
import json, os, time, shutil, subprocess
cores = {}
for line in Path('/proc/stat').read_text().splitlines():
    key, *v = line.split()
    if key.startswith('cpu') and key[3:].isdigit():
        a = list(map(int, v[:8])); cores[key] = [sum(a), sum(a[3:5])]
procs = {}
for p in Path('/proc').glob('[0-9]*'):
    try:
        argv = (p/'cmdline').read_bytes().split(b'\0')
        if any(a.split(b':=')[-1] == b'oakd_container' for a in argv):
            fields = (p/'stat').read_text().rsplit(')',1)[1].split()
            procs[p.name + ':' + fields[19]] = int(fields[11]) + int(fields[12])
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
fw = {}
if shutil.which('vcgencmd'):
    for cmd in ['measure_temp', 'get_throttled']:
        r = subprocess.run(['vcgencmd',cmd],capture_output=True,text=True,timeout=2)
        if r.returncode == 0: fw[cmd] = r.stdout.strip()
print(json.dumps(dict(t=time.monotonic(), hz=os.sysconf('SC_CLK_TCK'), cores=cores, procs=procs,
                      load=os.getloadavg(), fw=fw)))
"""


def snapshot():
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=4']
    if os.environ.get('TB4_ROBOT_ADDR'):
        cmd += ['-o', 'HostName=' + os.environ['TB4_ROBOT_ADDR']]
    try:
        result = subprocess.run(cmd + ['tb4', 'python3 -'], input=SNAPSHOT, capture_output=True,
                                text=True, timeout=10, check=True)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {'error': str(exc)}


def pi_metrics(a, b, errors):
    pi = {'start': a, 'end': b}
    try:
        dt = b['t'] - a['t']
        cores = {}
        for key, (total, idle) in b['cores'].items():
            old, old_idle = a['cores'][key]
            cores[key] = 100 * (1 - (idle-old_idle)/(total-old))
        pi.update(core_pct=cores, load=b['load'], temperature=b['fw'].get('measure_temp'))
        pid, = b['procs']; assert_pid = set(a['procs']) == {pid}
        if not assert_pid: raise ValueError('oakd container restarted')
        pi['oakd_pct'] = (b['procs'][pid]-a['procs'][pid])*100/(b['hz']*dt)
        if pi['oakd_pct'] >= 85: errors.add('oakd CPU >= 85% of one core')
        pi['throttled'] = int(b['fw']['get_throttled'].split('=')[1], 0)
        if pi['throttled']: errors.add('Pi throttled flag nonzero')
    except (KeyError, ValueError, IndexError, ZeroDivisionError) as exc:
        errors.add(f'Pi telemetry unavailable: {exc}')
    return pi


class DepthQuality:
    """Accumulate quality metrics for decoded 16-bit depth in millimetres."""

    def __init__(self):
        import numpy as np

        self.frames = 0
        self.pixels = [0, 0, 0]
        self.valid = [0, 0, 0]
        self.in_range = 0
        self.previous = None
        # A fixed-size histogram holds the exact median over all pixel pairs.
        self.differences = np.zeros(65536, dtype=np.int64)

    def add(self, depth):
        import numpy as np

        height, width = depth.shape
        y, x = height // 4, width // 4
        # Zero is invalid. Use the central half of each axis for the center box.
        valid = depth != 0
        regions = (valid, valid[2 * height // 3:], valid[y:height - y, x:width - x])
        for i, region in enumerate(regions):
            self.pixels[i] += region.size
            self.valid[i] += np.count_nonzero(region)
        self.in_range += np.count_nonzero((depth >= 300) & (depth <= 4000))
        self.frames += 1

        prev = self.previous
        if prev is not None and prev.shape == depth.shape:
            overlap = valid & (prev != 0)
            delta = depth[overlap].astype(np.int32) - prev[overlap]
            counts = np.bincount(np.abs(delta))
            self.differences[:counts.size] += counts
        self.previous = depth

    def summary(self):
        import numpy as np

        ratios = [valid / total if total else None for valid, total in zip(self.valid, self.pixels)]
        pairs = int(self.differences.sum())
        noise_mm = None
        if pairs:
            ranks = [(pairs + 1) // 2, pairs // 2 + 1]
            middle = np.searchsorted(self.differences.cumsum(), ranks)
            noise_mm = float(middle.mean())
        return dict(frames=self.frames, valid_ratio=ratios[0], lower_third_valid_ratio=ratios[1],
                    center_valid_ratio=ratios[2],
                    in_range_ratio_of_valid=self.in_range / self.valid[0] if self.valid[0] else None,
                    noise_pixel_pairs=pairs, median_abs_diff_mm=noise_mm)


def decode_raw_depth(msg):
    """Read an aligned 16UC1 Image as millimetres, honoring row padding and byte order."""
    import numpy as np

    dtype = np.dtype('>u2' if msg.is_bigendian else '<u2')
    if (msg.encoding != '16UC1' or msg.width <= 0 or msg.height <= 0
            or msg.step < msg.width * dtype.itemsize or len(msg.data) != msg.height * msg.step):
        raise ValueError('invalid raw depth encoding, dimensions or row step')
    return np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data,
                      strides=(msg.step, dtype.itemsize))


def measure(seconds, sil, depth_transport='compressedDepth'):
    import cv2
    import numpy as np
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan
    from nav_msgs.msg import Odometry

    raw_depth = depth_transport == 'raw'
    depth = (Image, '/oakd/stereo/image_raw') if raw_depth else (
        CompressedImage, '/oakd/stereo/image_raw/compressedDepth')
    topics = {'scan': (LaserScan, '/scan'), 'odom': (Odometry, '/odom'),
              'info': (CameraInfo, '/oakd/rgb/camera_info'),
              'rgb': (CompressedImage, '/oakd/rgb/image_raw/compressed'),
              'depth': depth}
    rclpy.init(); node = rclpy.create_node('tb4_cam_check', enable_rosout=False, start_parameter_services=False)
    rows = {k: [] for k in topics}; stamps = {'rgb': set(), 'depth': set()}
    sizes = {}; K = None; errors = set(); start = end = 0
    depth_quality = DepthQuality()

    def callback(key, msg):
        nonlocal K
        now = time.monotonic()
        if not start <= now < end: return
        h = msg.header.stamp
        rows[key].append((now, (time.time_ns() - (h.sec*10**9+h.nanosec))/1e9))
        if key in stamps:
            stamps[key].add((h.sec, h.nanosec, msg.header.frame_id))
            try:
                if key == 'depth' and raw_depth:
                    img = decode_raw_depth(msg)
                else:
                    data = bytes(msg.data)
                    if key == 'depth':
                        pos = data.find(b'\x89PNG\r\n\x1a\n', 0, 32)
                        data = data[pos:] if pos >= 0 else b''
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data else None
            except (cv2.error, ValueError):
                img = None
            if img is None or (key == 'depth' and (img.ndim != 2 or img.dtype.type != np.uint16)):
                errors.add(f'{key} decode/encoding invalid'); return
            size = list(img.shape[1::-1])
            if key == 'depth':
                depth_quality.add(img)
        elif key == 'info':
            size = [msg.width, msg.height]; K = list(msg.k)
            if not (all(map(math.isfinite,K)) and K[0]>0 and K[4]>0 and K[8]==1 and
                    0 <= K[2] < size[0] and 0 <= K[5] < size[1]): errors.add('invalid K')
        else: return
        if sizes.setdefault(key, size) != size: errors.add(f'{key} resolution changed')

    try:
        for k,(typ,topic) in topics.items():
            node.create_subscription(typ, topic, lambda m,k=k: callback(k,m), qos_profile_sensor_data)
        first = None if sil else snapshot()
        warm = time.monotonic()+2
        while time.monotonic()<warm: rclpy.spin_once(node,timeout_sec=.04)
        start = time.monotonic(); end = start+seconds
        while time.monotonic()<end: rclpy.spin_once(node,timeout_sec=.04)
        pi = {'status':'SIL: not measured'} if sil else pi_metrics(first,snapshot(),errors)
    finally:
        node.destroy_node(); rclpy.try_shutdown()
    sensors = {}
    for k,r in rows.items():
        times = [start, *(t for t,_ in r), end]; gaps = np.diff(times)
        ages = [age for _,age in r]; hz=len(r)/seconds
        p50,p95 = map(float,np.percentile(ages,[50,95])) if ages else (None,None)
        sensors[k] = dict(count=len(r),hz=hz,gap_max_s=float(max(gaps)),gaps_gt_05=int(sum(gaps>.5)),age_p50_s=p50,age_p95_s=p95)
        floor={'rgb':5,'depth':5,'scan':5,'odom':15}.get(k,0)
        if hz < floor: errors.add(f'{k} rate {hz:.2f} < {floor} Hz')
        if max(gaps)>1 or not r: errors.add(f'{k} missing or gap > 1 s')
        ceiling={'rgb':.35,'scan':.25,'odom':.25}.get(k)
        if ceiling and (p95 is None or p95>ceiling): errors.add(f'{k} p95 age > {ceiling} s or missing')
        if ages and min(ages)<-.05: errors.add(f'{k} future stamp: check clocks')
    matches=len(stamps['rgb'] & stamps['depth']); paired=matches/seconds
    if paired<4.5: errors.add(f'paired rate {paired:.2f} < 4.5/s')
    size=sizes.get('rgb',[])
    ds=sizes.get('depth',[])
    known=([640,360],[1280,720],[1920,1080])
    if (size not in known or ds not in known or sizes.get('info')!=size or
            ds[0]>size[0] or ds[0]*size[1]!=size[0]*ds[1]):
        errors.add('RGB/depth/info sizes missing, unsupported or not aligned in aspect')
    return dict(mode='SIL' if sil else 'field', seconds=seconds, resolution='x'.join(map(str,size)) or 'unknown',
                sensors=sensors,sizes=sizes,K=K,exact_pairs=matches,paired_hz=paired,pi=pi,
                depth_quality=depth_quality.summary(),
                verdict='FAIL' if errors else 'PASS', reasons=sorted(errors))


def compare(paths):
    def flatten(report):
        def walk(prefix,item):
            if isinstance(item,dict):
                for k,v in item.items():
                    if prefix=='pi' and k in ('start','end'): continue
                    yield from walk((prefix+'.'+k).strip('.'),v)
            else: yield prefix, (f'{item:.4f}' if isinstance(item,float) else str(item))
        return dict(walk('',report))
    off, on = [json.loads(Path(p).read_text()) for p in paths]
    a, b = flatten(off), flatten(on)
    print(f'metric | A: {Path(paths[0]).name} | B: {Path(paths[1]).name}')
    for k in dict.fromkeys([*a,*b]): print(f'{k} | {a.get(k,"—")} | {b.get(k,"—")}')

    # Positional OFF/ON works without labels. Honor labels when provided, including SIL hole modes.
    if off.get('ir_dot_ma') not in (None, 0) or on.get('ir_dot_ma') == 0:
        return
    if off.get('sil_mode') not in (None, 'passive') or on.get('sil_mode') not in (None, 'active'):
        return
    before = (off.get('depth_quality') or {}).get('valid_ratio')
    after = (on.get('depth_quality') or {}).get('valid_ratio')
    if before is not None and after is not None and after < before:
        label = 'SIL active' if on.get('sil_mode') == 'active' else 'IR on'
        drop = 100 * (before - after)
        print(f'WARN {label} valid-pixel ratio dropped from {before:.2%} to {after:.2%} '
              f'({drop:.4g} percentage points)')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('seconds',type=int,nargs='?',default=30)
    p.add_argument('--depth-transport', choices=('raw', 'compressedDepth'), default='compressedDepth',
                   help='use raw aligned 16UC1 depth on wired DDS or compressedDepth on the bridge (default)')
    p.add_argument('--compare', nargs=2, metavar=('OFF', 'ON'),
                   help='compare two saved reports in A/B order (IR off then on for the drop warning)')
    p.add_argument('--ir-dot', type=int, metavar='MA',
                   help='label the capture with the configured IR dot current (0 to 1200 mA, 0 means off)')
    p.add_argument('--sil-mode', '--depth-holes', choices=('none', 'passive', 'active'),
                   help='label the capture with the depth-hole mode when TB4_CAM_SIL=1')
    a = p.parse_args()
    if a.compare: compare(a.compare); return 0
    if a.seconds<1: p.error('seconds must be positive')
    sil=os.environ.get('TB4_CAM_SIL')=='1'
    if a.ir_dot is not None and not 0 <= a.ir_dot <= 1200:
        p.error('--ir-dot must be between 0 and 1200 mA')
    if a.sil_mode is not None and not sil:
        p.error('--sil-mode requires TB4_CAM_SIL=1')
    if sil and (os.getenv('ROS_DOMAIN_ID') not in ('42', '43', '44') or os.getenv('ROS_AUTOMATIC_DISCOVERY_RANGE') != 'LOCALHOST'):
        p.error('SIL requires isolated domain 42 or 43/LOCALHOST')
    report = measure(a.seconds, sil, a.depth_transport)
    if a.ir_dot is not None:
        report['ir_dot_ma'] = a.ir_dot
    if a.sil_mode is not None:
        report['sil_mode'] = a.sil_mode
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=Path(__file__).resolve().parent/'logs'/f'cam_check_{report["resolution"]}_{stamp}.json'
    out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['mode'],report['resolution'],report['verdict'], '; '.join(report['reasons'])); print(out)
    return 0 if report['verdict']=='PASS' else 2


if __name__=='__main__': raise SystemExit(main())
