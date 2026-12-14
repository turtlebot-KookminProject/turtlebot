"""Optional 1 Hz projection of the already received SLAM grid, never a grading file."""
import json
from queue import Full, Queue
from threading import Thread


def replace(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class Preview:
    """At most one outstanding update. Drop samples instead of waiting for a slow disk."""

    def __init__(self):
        self.updates = Queue(maxsize=1)
        self.seen = 0
        self.confirmed = {}
        self.version = None
        self.last_map = self.last_pose = None
        Thread(target=self._write, daemon=True, name="mac-preview").start()

    def tick(self, node):
        try:
            for event in node.events[self.seen:]:
                if event.get("event") == "target_confirmed":
                    self.confirmed[str(event["id"])] = event["time"]
            self.seen = len(node.events)
            grid = None
            version = node.map_version
            if node.map_msg is not None and version != self.version:
                grid = node.grid_info()  # separate array, no ROS objects passed to the writer
            x, y, yaw = node._pose()
            pose = {"x": x, "y": y, "yaw": yaw, "confirmed_at": self.confirmed.copy()}
            self.updates.put_nowait((node.out, pose, version, grid))
        except Full:
            return
        except Exception:  # noqa: BLE001 - Missing TF and preview errors must never affect navigation.
            return

    def _write(self):
        while True:
            try:
                self.save(*self.updates.get())
            except Exception:  # noqa: BLE001, S112 - Retry next tick, leaving the last atomic snapshots intact.
                continue

    def save(self, folder, pose, version, grid_info):
        if pose != self.last_pose:
            replace(folder / "mac_pose.json", json.dumps(pose, allow_nan=False).encode())
            self.last_pose = pose
        if grid_info is not None:
            from osp_tb4.core import occupancy_to_pgm
            grid, resolution, (x, y, yaw) = grid_info
            h, w = grid.shape
            header = f"P5\n# geometry {resolution} {x} {y} {yaw}\n{w} {h}\n255\n"
            data = header.encode("ascii") + occupancy_to_pgm(grid).tobytes()
            if data != self.last_map:
                replace(folder / "mac_map.pgm", data)
                self.last_map = data
            self.version = version
