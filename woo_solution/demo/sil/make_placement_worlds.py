#!/usr/bin/env python3
"""SIL worlds with markers in every placement class the user may use (2026-11-17: "anywhere on the
map, even on walls"), for both run conditions:

  python3 make_placement_worlds.py            # writes world_place_{p1..p4}_{demo,field}.json

  demo  = world_demo.json  (mirror/glass blocked by people: LiDAR sees a wall)
  field = world_field.json (field replica: mirror bounce, LiDAR-transparent glass; practice runs
          use the dev glass guard on it)

Placements (marker 0.19 m, centres <= 0.70 m, below the confirmable 0.77 m, marker_height_limit.py):
  p1 walls     7 north wall low 0.15 m | 42 north wall high 0.70 m under a window | 103 south sill 0.25 m
  p2 columns   7 column front face     | 42 column side face (faces along the wall) | 103 NW column east face
  p3 furniture 7 desk west end (hung)  | 42 raised locker front 0.50 m           | 103 desk east end (hung)
  p4 nooks     7 north wall 0.25 m beside a column | 42 locker front 0.65 m near the north end | 103 east sill 0.25 m
  p5 floor     7 box (0.45 m) in the west open area | 42 box in the north-east area | 103 south column north face
  p6 desks     7 / 42 / 103 on the three other outward desk ends (hung, 0.64 m)
  p7 corners   7 north wall 0.45 m in the NW corner | 42 east wall 0.30 m in the NE corner | 103 locker bank south side
  p8 south     7 SW column north face 0.30 m | 42 SE column north face 0.55 m | 103 east wall 0.20 m south of the lockers

Wall/column/locker/sill faces come from the world geometry (face + 2 mm); desk-edge markers and their
backing boards are copied from world_desk_edge_demo.json (make_desk_world.py) or built the same way
(desk_edge below). Floor boxes are added as solid geometry (LiDAR sees them). The old wall boards of
world_demo/world_field are removed.
"""

import copy
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIZE = 0.19
N, S, E, W = math.pi / 2, -math.pi / 2, 0.0, math.pi       # normal yaw pointing into the room


def face(geom, name, side, along, z):
    """Point on a box face. side: '+x' '-x' '+y' '-y' (outward normal of the face)."""
    g = next(b for b in geom if b["name"] == name)
    c, s = g["center"], g["size"]
    if side in ("+x", "-x"):
        x = c[0] + (s[0] / 2 if side == "+x" else -s[0] / 2)
        return [round(x, 4), round(along, 4), z], (E if side == "+x" else W)
    y = c[1] + (s[1] / 2 if side == "+y" else -s[1] / 2)
    return [round(along, 4), round(y, 4), z], (N if side == "+y" else S)


def desk_edge(geom, mid, desk, yaw, offset):
    """make_desk_world.py --mode edge for one desk end: (target, backing board)."""
    top = next(b for b in geom if b["name"] == f"{desk}_top")
    surface = top["center"][2] + top["size"][2] / 2
    half_paper = 0.75 * SIZE
    n = (round(math.cos(yaw), 6), round(math.sin(yaw), 6))
    axis = 0 if abs(n[0]) > 0.5 else 1
    edge = top["center"][axis] + (top["size"][axis] / 2) * (n[0] if axis == 0 else n[1])
    tang = top["center"][1 - axis] + offset
    sgn = n[0] if axis == 0 else n[1]
    board_front = edge + 0.022 * sgn
    bz0, bz1 = surface - 2 * half_paper - 0.01, surface
    bc, bs = [0.0, 0.0, (bz0 + bz1) / 2], [0.0, 0.0, bz1 - bz0]
    bc[axis], bc[1 - axis] = board_front - 0.01 * sgn, tang
    bs[axis], bs[1 - axis] = 0.02, 2 * half_paper + 0.015
    pos = [0.0, 0.0, round(surface - half_paper, 4)]
    pos[axis], pos[1 - axis] = round(board_front + 0.008 * sgn, 4), round(tang, 4)
    return (dict(id=mid, position=pos, normal_yaw=yaw, size=SIZE, mount="desk_edge", desk=desk),
            dict(name=f"target_{mid}_board", center=bc, size=bs, color=[0.83, 0.83, 0.8], collision=True))


BOXES = {"p5": [dict(name="floor_box_west", center=[1.4, 3.6, 0.225], size=[0.45, 0.45, 0.45],
                     color=[0.55, 0.45, 0.35], collision=True),
                dict(name="floor_box_ne", center=[17.2, 9.8, 0.225], size=[0.45, 0.45, 0.45],
                     color=[0.55, 0.45, 0.35], collision=True)]}


def placements(geom, desk_targets):
    d = {t["id"]: t for t in desk_targets}

    def at(mid, name, side, along, z, mount):
        pos, yaw = face(geom, name, side, along, z)
        return dict(id=mid, position=pos, normal_yaw=yaw, size=SIZE, mount=mount)

    def desk(mid):
        return dict(d[mid], mount="desk_edge")

    return {
        "p1": [at(7, "north_wall", "-y", 3.5, 0.15, "wall_low"),
               at(42, "north_wall", "-y", 12.0, 0.70, "wall_high"),
               at(103, "south_sill_2", "+y", 12.5, 0.25, "sill_low")],
        "p2": [at(7, "column_1", "-y", 8.17, 0.35, "column_front"),
               at(42, "column_2", "-x", 10.86, 0.35, "column_side"),
               at(103, "column_0", "+x", 10.80, 0.35, "column_side")],
        "p3": [desk(7),
               at(42, "locker_1_0", "-x", 3.90, 0.50, "locker_front"),
               desk(103)],
        "p4": [at(7, "north_wall", "-y", 8.75, 0.25, "wall_nook"),
               at(42, "locker_10_0", "-x", 8.45, 0.65, "locker_front"),
               at(103, "south_sill_3", "+y", 17.5, 0.25, "sill_low")],
        "p5": [at(7, "floor_box_west", "+x", 3.6, 0.25, "floor_box"),
               at(42, "floor_box_ne", "-y", 17.2, 0.25, "floor_box"),
               at(103, "column_4", "+y", 8.14, 0.30, "column_front")],
        "p6": [desk_edge(geom, 7, "table_0_0", W, -0.3675)[0],
               desk_edge(geom, 42, "table_2_0", W, 0.3675)[0],
               desk_edge(geom, 103, "table_1_3", E, -0.3675)[0]],
        "p7": [at(7, "north_wall", "-y", 1.25, 0.45, "wall_corner"),
               at(42, "east_wall", "-x", 10.5, 0.30, "wall_corner"),
               at(103, "locker_0_0", "-y", 19.48, 0.50, "locker_side")],
        "p8": [at(7, "column_3", "+y", 0.39, 0.30, "column_front"),
               at(42, "column_5", "+y", 15.98, 0.55, "column_front"),
               at(103, "east_wall", "-x", 1.5, 0.20, "wall_corner")],
    }


def main():
    desk_world = json.loads((HERE / "world_desk_edge_demo.json").read_text())
    desk_boards = {g["name"]: g for g in desk_world["geometry"] if g["name"].startswith("target_")}
    for cond, base in (("demo", "world_demo.json"), ("field", "world_field.json")):
        w0 = json.loads((HERE / base).read_text())
        geom0 = [g for g in w0["geometry"] if not (g["name"].startswith("target_") and g["name"].endswith("_board"))]
        geom_all = geom0 + [b for bs in BOXES.values() for b in bs]
        for tag, targets in placements(geom_all, desk_world["targets"]).items():
            w = copy.deepcopy(w0)
            w["geometry"] = copy.deepcopy(geom0) + copy.deepcopy(BOXES.get(tag, []))
            for t in targets:
                if t["mount"] == "desk_edge":
                    board = desk_boards.get(f"target_{t['id']}_board")
                    if tag == "p6" or board is None:
                        board = desk_edge(geom0, t["id"], t["desk"], t["normal_yaw"],
                                          t["position"][1 if abs(math.cos(t["normal_yaw"])) > 0.5 else 0]
                                          - next(b for b in geom0 if b["name"] == f"{t['desk']}_top")["center"][
                                              1 if abs(math.cos(t["normal_yaw"])) > 0.5 else 0])[1]
                    w["geometry"].append(copy.deepcopy(board))
            w["targets"] = targets
            w["description"] = (w0.get("description", "") + f" | placement set {tag}: "
                                + ", ".join(f"{t['id']} {t['mount']} z {t['position'][2]:.2f}" for t in targets))
            out = HERE / f"world_place_{tag}_{cond}.json"
            out.write_text(json.dumps(w, indent=1))
            print(out.name, [(t["id"], t["mount"], t["position"], round(t["normal_yaw"], 2)) for t in targets])


if __name__ == "__main__":
    main()
