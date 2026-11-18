#!/usr/bin/env python3
"""Field-replica SIL world: world.json + what the 2026-11-16 real runs showed.

Measured on the real robot (analysis/leaks_to_sil_world.py, field_points_to_world.py):
  * west wall: mirror. LiDAR saw a phantom room up to 6 m behind it in every run.
  * south windows x 0..8 m: glass to the floor. LiDAR saw up to ~9 m outside.
  * east lockers: raised from the floor; LiDAR maps free space under them
    (11-06 note) and run 3 got stuck there. Modelled as an overhang: bottom at
    `--locker-bottom` (above the LiDAR plane, below the robot top), so the scan
    sees free floor but the robot hits the cabinet.
  * marker 42 was seen on the north wall at x ~ 6.9 m (run 3, 6.6 m range).
Robot collision is unchanged: mirror and glass still stop the robot.

--people-wall (demo condition, 2026-11-16): at the demo, people stand in front
of the mirror and the glass, so the LiDAR sees a wall there. The mirror and the
glass are then ordinary LiDAR-opaque walls; the raised lockers, the marker
size and the camera/command model stay as in the field replica.
"""

import argparse
import copy
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default=str(HERE / "world.json"))
    p.add_argument("--out", default=str(HERE / "world_field.json"))
    p.add_argument("--marker-size", type=float, default=0.19, help="A4 print measured on the robot camera")
    p.add_argument("--locker-bottom", type=float, default=0.26)
    p.add_argument("--start", nargs=3, type=float, default=None, help="x y yaw (world); default: run 2 start")
    p.add_argument("--add-marker-42", action="store_true", help="replace the first target by ID 42 on the north wall")
    p.add_argument("--people-wall", action="store_true",
                   help="demo condition: mirror and glass are LiDAR-opaque (people stand in front of them)")
    a = p.parse_args()
    w = copy.deepcopy(json.loads(Path(a.base).read_text()))
    g = w["geometry"]
    names = {b["name"]: b for b in g}
    west = names["west_wall"]
    face = west["center"][0] + west["size"][0] / 2
    w["lidar_mirrors"] = [] if a.people_wall else [dict(name="west_mirror", axis=0, value=face, side=-1,
                                                        span=[0.3, 11.0], z=[0.0, 2.0])]
    transparent = [n for n in names if n.startswith(("south_sill_", "south_glass_")) and names[n]["center"][0] < 8.5]
    w["lidar_transparent"] = [] if a.people_wall else sorted(transparent)
    g.append(dict(name="outside_far_south", center=[3.0, -9.5, 1.0], size=[18.0, 0.2, 2.0],
                  color=[0.6, 0.6, 0.6], collision=False))
    g.append(dict(name="outside_far_west_of_glass", center=[-6.5, -4.5, 1.0], size=[0.2, 10.0, 2.0],
                  color=[0.6, 0.6, 0.6], collision=False))
    raised = 0
    for b in g:
        if b["name"].startswith("locker_") and b["name"].endswith("_0") and "handle" not in b["name"]:
            top = b["center"][2] + b["size"][2] / 2
            b["center"][2] = (a.locker_bottom + top) / 2
            b["size"][2] = top - a.locker_bottom
            raised += 1
    for t in w["targets"]:
        t["size"] = a.marker_size
    if a.add_marker_42:
        north = names["north_wall"]
        y = north["center"][1] - north["size"][1] / 2 - 0.01
        w["targets"][0] = dict(id=42, position=[6.9, y, 0.5], normal_yaw=-math.pi / 2, size=a.marker_size)
    if a.start:
        w["start"] = a.start
    else:
        w["start"] = [3.231, 9.363, -1.102]
    w["description"] += (" | demo condition 2026-11-16 (people wall at mirror and glass = LiDAR-opaque, raised lockers)"
                         if a.people_wall else
                         " | field replica 2026-11-16 (mirror west wall, glass south x<8.5, raised lockers)")
    w["field_replica"] = dict(transparent=len(w["lidar_transparent"]), raised_lockers=raised, marker_size=a.marker_size,
                              locker_bottom=a.locker_bottom, mirror_face_x=face, people_wall=a.people_wall)
    Path(a.out).write_text(json.dumps(w, indent=1))
    print(a.out, w["field_replica"], "start", w["start"])


if __name__ == "__main__":
    main()
