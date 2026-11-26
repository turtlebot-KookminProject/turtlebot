#!/usr/bin/env python3
"""Offline checks of prior_room.py on the 2026-11-16 wireless run maps (no ROS)."""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prior_room import PriorRoom, RoomLock, cells_to_points, load_map  # noqa: E402

EV = HERE / "wireless"
RUNS = {f"run{i}": EV / f"evidence_20261116_run{i}/map.yaml" for i in (1, 2, 3, 4)}
SIL = HERE / "prior/test_maps/sil/map.yaml"
results = []


def check(name, cond):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name)


def live_points(path):
    img, res, origin = load_map(path)
    return cells_to_points(img <= 10, res, origin)


pr = PriorRoom(HERE / "prior")
full = {}
for name, path in RUNS.items():
    if not path.exists():
        continue
    pts = live_points(path)
    t0 = time.time()
    reg = pr.register(pts)
    dt = time.time() - t0
    full[name] = (reg, pts)
    print(f"{name}: inlier {reg['inlier']:.2f} median {reg['median_m']:.3f} m yaw {reg['yaw_deg']:.1f} "
          f"amb {reg['ambiguity']:.2f} cells {reg['live_cells']} good {PriorRoom.good(reg)} ({dt:.1f} s)")
    check(f"{name} full map registers (good)", PriorRoom.good(reg))
    check(f"{name} registration < 15 s", dt < 15)

# run1 against the earlier independent alignment (mirror_constraint/run1_to_studio.json)
ref = json.loads((EV / "evidence_20261116_run1/mirror_constraint/run1_to_studio.json").read_text())
r1 = full["run1"][0]
probe = np.array([[0, 0], [5, 5], [-10, 3]], float)
a = probe @ np.asarray(ref["R"]).T + np.asarray(ref["t"])
b = probe @ np.asarray(r1["R"]).T + np.asarray(r1["t"])
err = float(np.max(np.linalg.norm(a - b, axis=1)))
check(f"run1 matches the earlier independent alignment (max {err:.3f} m)", err < 0.15)

# early-run partial maps: only walls within R of the start pose
print("partial maps (walls within R m of the start):")
false_locks = 0
for name, (reg_full, pts) in full.items():
    for R in (3, 5, 8):
        part = pts[np.linalg.norm(pts, axis=1) <= R]
        reg = pr.register(part)
        good = PriorRoom.good(reg)
        agrees = good and PriorRoom.agree(reg, reg_full, 0.3, 3.0)
        false_locks += good and not agrees
        print(f"  {name} R={R}: cells {reg.get('live_cells')} inlier {reg.get('inlier', 0):.2f} "
              f"amb {reg.get('ambiguity', 0):.2f} good {good} agrees_with_full {agrees}")
check("no partial map passes the gate with a wrong answer", false_locks == 0)

# Model an early fit with a higher historical score but a poorer fit to the full map.
lock = RoomLock(pr)
reg, pts = full["run1"]
early = dict(reg, t=(np.asarray(reg["t"]) + [0.18, 0.0]).tolist(), inlier=0.99)
check("one good registration does not lock", lock.update(early, 0, pts) is None)
check("second agreeing registration locks", lock.update(early, 1, pts) is early)
check("one better registration keeps the locked transform", lock.update(reg, 2, pts) is early)
check("a rejected registration retains the lock", lock.update({"ok": False}, 3, pts) is early)
check("agreement starts over after a rejected registration", lock.update(reg, 4, pts) is early)
check("repeated better fit to the current map replaces the early lock", lock.update(reg, 5, pts) is reg)

worse = dict(early, **pr.score(pts, early["R"], early["t"]))  # Scores of the displaced fit on the current map.
lock.update(worse, 6, pts)
check("the poorer fit cannot reclaim the lock", lock.update(worse, 7, pts) is reg)

# allowed(): run1 mirror goals outside, room goals inside
ev = [json.loads(line) for line in (EV / "evidence_20261116_run1/events.jsonl").read_text().splitlines()]
goals = np.array([[e["x"], e["y"]] for e in ev if e["event"] == "navigate"])
outside = {4, 5, 6, 7, 13, 14, 15, 16, 17, 18}
inside_flags = pr.allowed(goals, r1)
wrong = [i for i, f in enumerate(inside_flags) if f == (i in outside)]
check(f"run1 goals classified (wrong: {wrong})", len(wrong) <= 1)
check("run1 start pose is inside the room", bool(pr.allowed([[0, 0]], r1)[0]))

# development glass guard (scope="glass"): only the see-through walls restrict
gl = PriorRoom(HERE / "prior", inner_margin=0.45, scope="glass")
flags = gl.allowed(goals, r1)
wrong = [i for i, f in enumerate(flags) if f == (i in outside)]
check(f"glass scope: run1 phantom goals still excluded (wrong: {wrong})", len(wrong) <= 1)
check("glass scope: run1 start pose allowed", bool(gl.allowed([[0, 0]], r1)[0]))
out_room = ~gl.room_img
free_behind = float((gl.allowed_img & out_room).sum()) / float(out_room.sum())
check(f"glass scope: space behind solid walls stays allowed ({free_behind:.0%} of outside)", free_behind > 0.2)
from prior_room import room_boundary  # noqa: E402
share = float(gl.walls_img.sum()) / float(room_boundary(gl.room_img).sum())
check(f"glass walls are part of the outline ({share:.0%})", 0.25 <= share <= 0.6)

# practice zone (prior/make_zone.py): north band, 3.4 m from the north wall face (world y 11.14)
ident = dict(R=[[1, 0], [0, 1]], t=[0, 0])
zs = PriorRoom(HERE / "sil/prior_sil", inner_margin=0.45, scope="zone")
f = zs.allowed([[5, 10], [10, 8.5], [10, 8.2], [5, 6], [19.6, 6.0], [-1, 10]], ident).tolist()
check(f"zone (SIL prior): corridor allowed, band edge margin, room centre/lockers/outside not ({f})",
      f == [True, True, False, False, False, False])
wy = zs.wall_points(0.1)[:, 1]
wx = zs.wall_points(0.1)[:, 0]
north = int(((wy > 10.5) & (wx > 1.5) & (wx < 18.5)).sum())
inner = int(((wy < 8.1) & (wx > 1.5) & (wx < 18.5)).sum())
west = int((wx < 0.8).sum())
check(f"zone walls: inner edge {inner} pts (y {wy.min():.2f}), mirror end {west}, none along the solid north wall ({north})",
      7.85 <= wy.min() <= 8.05 and inner > 100 and west > 10 and north == 0)
zr = PriorRoom(HERE / "prior", inner_margin=0.45, scope="zone")
share = float(zr.allowed_img.sum()) / float(pr.allowed_img.sum())
check(f"zone (real prior): same grid, {share:.0%} of the room allowed", 0.15 <= share <= 0.35)
for name, zz in (("SIL", zs), ("real", zr)):
    vw = zz._wall_mask()
    dmin = float(ndimage.distance_transform_edt(~vw)[zz.allowed_img].min() * zz.a_res)
    check(f"zone ({name} prior): allowed cells keep {dmin:.2f} m (>= 0.40) from the emulated walls", dmin >= 0.40)

if SIL.exists():
    reg = pr.register(live_points(SIL))
    print(f"SIL venue: inlier {reg['inlier']:.2f} median {reg['median_m']:.3f} amb {reg['ambiguity']:.2f}")
    check("different venue (SIL world) does not pass the gate", not PriorRoom.good(reg))

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
