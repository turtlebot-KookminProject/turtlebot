#!/usr/bin/env python3
"""Offline checks of the field-replica LiDAR model (no ROS): mirror bounce, glass, raised lockers."""
import json, math, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render import Scene  # noqa: E402

out = HERE / "world_field_test.json"
subprocess.run([sys.executable, str(HERE / "make_field_world.py"), "--out", str(out)], check=True, capture_output=True)
base, field = Scene(json.loads((HERE / "world.json").read_text())), Scene(json.loads(out.read_text()))
Z = 0.19
res = []
def check(name, cond):
    res.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name)
def scan(scene, x, y):
    ang = np.linspace(-np.pi, np.pi, 720)
    d = np.stack((np.cos(ang), np.sin(ang), np.zeros(720)), 1)
    o = np.array([x, y, Z]); mask = (scene.lo[:, 2] <= Z) & (scene.hi[:, 2] >= Z)
    r = scene.lidar(o, d, mask) if hasattr(scene, "lidar") else scene.ranges(o, d, mask)
    r[r > 12] = np.inf
    return ang, r, o[:2][None] + np.where(np.isfinite(r), r, 0)[:, None] * d[:, :2]
# 1 m from the west wall, looking west: base sees the wall at ~0.77 m, field sees the reflected room
ang, rb, _ = scan(base, 1.0, 5.0)
ang, rf, end = scan(field, 1.0, 5.0)
i = np.argmin(abs(ang - math.pi))
check(f"west ray: base {rb[i]:.2f} m (wall), field {rf[i]:.2f} m (phantom > 5 m)", abs(rb[i] - 0.77) < 0.05 and rf[i] > 5)
# mirror geometry: ray to the west mirror at 45 deg up the wall -> phantom endpoint x < 0.23, mirrored distance
j = np.argmin(abs(ang - 3 * math.pi / 4))
check(f"45 deg ray endpoint behind the mirror: x={end[j,0]:.2f}", end[j, 0] < 0.2)
# glass: from (3, 2) looking south, base hits the sill, field reaches the outside wall at y=-9.4
ang, rb, _ = scan(base, 3.0, 2.0); ang, rf, _ = scan(field, 3.0, 2.0)
k = np.argmin(abs(ang + math.pi / 2))
check(f"south ray: base {rb[k]:.2f} m (sill), field {rf[k]:.2f} m (outside wall)", rb[k] < 2.2 and 11 < rf[k] < 11.6)
# east glass x>8.5 stays solid
ang, rf2, _ = scan(field, 12.0, 2.0)
check(f"south ray at x=12 still stops at the sill: {rf2[k]:.2f} m", rf2[k] < 3.0)
# raised lockers: LiDAR passes under, robot collides
ang, rf, _ = scan(field, 18.0, 4.0)
e = np.argmin(abs(ang))
check(f"east ray under lockers: {rf[e]:.2f} m reaches the east wall (> 1.8)", rf[e] > 1.8)
check("robot body hits the raised locker", field.collision(np.array([19.2, 4.07, 0.0])) is not None)
check("robot still collides with the glass", field.collision(np.array([3.0, 0.1, -1.57])) is not None)
check("robot still collides with the mirror wall", field.collision(np.array([0.3, 5.0, 3.14])) is not None)
out.unlink()
# demo condition (--people-wall): mirror and glass are LiDAR-opaque, lockers stay raised
demo = HERE / "world_demo_test.json"
subprocess.run([sys.executable, str(HERE / "make_field_world.py"), "--people-wall", "--out", str(demo)], check=True, capture_output=True)
dw = Scene(json.loads(demo.read_text()))
ang, rd, _ = scan(dw, 1.0, 5.0)
check(f"demo: west ray stops at the wall {rd[i]:.2f} m", abs(rd[i] - 0.77) < 0.05)
ang, rd, _ = scan(dw, 3.0, 2.0)
check(f"demo: south ray stops at the sill {rd[k]:.2f} m", rd[k] < 2.2)
ang, rd, _ = scan(dw, 18.0, 4.0)
check(f"demo: lockers still raised, east ray {rd[e]:.2f} m", rd[e] > 1.8)
demo.unlink()
print(f"{sum(res)}/{len(res)} passed"); sys.exit(0 if all(res) else 1)
