"""Offline checks. Run cpp_visibility/build.sh first to exercise the kernel."""
import ast
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import cpp_visibility as cpp
import numpy as np
from local_views import local_camera_views
from osp_tb4.core import VisibilityPlanner, cells_to_world
from raised_surfaces import RaisedLayer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "71fcc77e857c6e8acaab0e14e98615ae8fca3c78"
GATE = "if os.environ.get(\"TB4_CPP_VIS\") == \"1\":\n    import cpp_visibility\n    cpp_visibility.install()\n\n"
CALLERS = ("woo_solution/demo/local_views.py", "woo_solution/demo/tiered_seen.py",
           "woo_solution/demo/view_incidence.py", "woo_solution/ws_src/osp_tb4/osp_tb4/core.py")
python = cpp._python
ERRORS = (ArithmeticError, AttributeError, LookupError, TypeError, ValueError)  # what a bad argument raises


def exact(a, b):
    if isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            exact(x, y)
    else:
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def fresh():
    """What a new process is to the package. Nothing but a test can undo a rejection."""
    cpp.uninstall()
    cpp._load.cache_clear()
    vars(python).pop("tb4_cpp_vis_rejected", None)


@contextmanager
def installed(library=None):
    """The kernel for this block only, whatever the process started with."""
    was = cpp.active()
    fresh()
    try:
        with patch.object(cpp, "_LIBRARY", library or cpp._LIBRARY):
            yield cpp.install()
    finally:
        fresh()
        if was:
            cpp.install()


@contextmanager
def counted(replace=None):
    """Count kernel calls. `replace(kernel, *args)` may stand in for the library."""
    calls = []
    real = dict(cpp._kernels)
    assert real

    def proxy(kernel):
        def call(*args):
            calls.append(args[7:9])
            return kernel(*args) if replace is None else replace(kernel, *args)
        return call

    cpp._kernels.update({k: proxy(v) for k, v in real.items()})
    try:
        yield calls
    finally:
        if cpp._kernels:
            cpp._kernels.update(real)


def state(obj):
    """Everything a planner holds, by value."""
    def freeze(v):
        if isinstance(v, np.ndarray):
            return v.dtype.str, v.shape, v.tobytes()
        if isinstance(v, (set, frozenset)):
            return sorted(map(repr, v))
        if isinstance(v, (list, tuple)):
            return [freeze(x) for x in v]
        return repr(v) if not callable(v) else None
    return {k: freeze(v) for k, v in vars(obj).items()}


def room(shape=(128, 128)):
    grid = np.zeros(shape, np.int16)
    grid[[0, -1]] = grid[:, [0, -1]] = 100
    return grid


def differential(seed=20261214, turns=6, reference=VisibilityPlanner):
    """Same poses as the first T19 fuzz. `reference` may be a parent revision's class."""
    rng = np.random.default_rng(seed)
    total = rays = masked = 0
    plain = python if reference is VisibilityPlanner else reference.surfaces
    yaws = [0., .18, *rng.uniform(-np.pi, np.pi, turns)]
    with counted() as calls:
        for j, yaw in enumerate(yaws):
            res = [.05, .05000000074505806, .08, .125][j % 4]
            origin = (-1.3, .4, float(yaw))
            grid = rng.choice([-1, 0, 25, 64, 65, 100], size=(73, 111),
                              p=[.04, .82, .02, .03, .03, .06]).astype(np.int16)
            if j % 2:
                grid = grid.astype(np.int8)[:, ::-1]
            xy = rng.uniform([-3, -3], [114, 76], (137, 2))
            edge = rng.integers([0, 0], [112, 74], (64, 2))
            edge[:4] = [[0, 0], [111, 0], [0, 73], [111, 73]]
            xy = np.vstack([xy, edge, edge - .5])
            pts = cells_to_world(xy[:, 1] - .5, xy[:, 0] - .5, res, origin)
            points = np.vstack([pts, np.nextafter(pts[137:201], -np.inf),
                                np.nextafter(pts[137:201], np.inf)])
            raised = RaisedLayer()
            cloud = np.column_stack([pts[:48], np.full(48, .55)])
            raised.add(cloud)
            assert raised.add(cloud) > 0
            for layer in (None, raised):
                scene = grid if layer is None else layer.augment(grid, res, origin, key=1)
                for seen in (False, True):
                    a, b = reference(max_range=2. if j % 2 else 3.), VisibilityPlanner(max_range=2. if j % 2 else 3.)
                    for planner in (a, b):
                        if j % 3 == 2:
                            planner.angles = np.r_[0., np.pi, .7, .7, np.arange(27) * .13]
                        if seen:
                            planner.observe_points(pts[:93])
                    python(b, scene, res, origin, points[0])  # the Python method owns the ray table
                    baseline = [plain(a, scene, res, origin, p) for p in points]
                    native = [b.surfaces(scene, res, origin, p) for p in points]
                    exact(baseline, native)
                    for (_, p), (_, q) in zip(baseline, native, strict=True):
                        m = a.novel_mask(p)
                        exact(m, b.novel_mask(q))
                        masked += int((~m).sum())
                    total += len(points)
                    rays += len(points) * len(a.angles)
    assert masked > 0 and total >= 1000 and len(calls) == total
    return {"seed": seed, "yaws": yaws, "poses": total, "rays": rays, "masked_hits": masked,
            "combinations": len(yaws) * 4, "differing_poses": 0, "native_poses": len(calls)}


def build(code, name, folder):
    path = Path(folder, name + ".so")
    subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-x", "c++", "-", "-o", str(path)],
                   input=code, text=True, check=True)
    return path


KERNEL = r"""
#include <cstddef>
#include <cstdint>
using sz = std::size_t;
#if ABI
extern "C" std::uint32_t tb4_visibility_abi_version() { return ABI; }
#endif
#define K(name) extern "C" std::uint32_t name(const void*, std::ptrdiff_t, std::ptrdiff_t, sz, sz, \
    const double*, const double*, sz rays, sz samples, double, double, std::uint32_t* hits) { BODY }
K(FIRST)
K(tb4_first_hits_i16_v2)
"""


def fake(folder, name, body, abi=2, first="tb4_first_hits_i8_v2"):
    code = KERNEL.replace("BODY", body).replace("ABI", str(abi)).replace("FIRST", first)
    return build(code, name, folder)


# The shipped kernel, counting its calls. From tb4_test_arm(kind) on it goes wrong:
# 1 on every call, 2 on the next call only, 3 on the next call and blind after it.
PROBE = """#include <cstdint>
static std::uint32_t calls = 0, since = 0;
static int fault = 0;
extern "C" std::uint32_t tb4_test_calls() noexcept { return calls; }
extern "C" void tb4_test_arm(int kind) noexcept { fault = kind; }
"""
WRONG = """++calls;
    if (fault && (++since == 1 || fault == 1)) { hits[0] = static_cast<std::uint32_t>(rays * samples); return 1; }
    if (fault == 3) return 0;
    return count;"""
FAULTS = {"ok": 0, "repeat": 1, "once": 2, "blind": 3}
STAGES = ("start", "cold", "fault", "after", "arrival", "next", "again")
# demo_autopilot.py as demo.launch.py starts it, up to the node's first explore arrival. No ROS graph:
# the node is not constructed, and what the arrival reads is set on it.
ARRIVAL = r"""
import ctypes, importlib, json, logging, runpy, sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS
try:
    import offline  # the ROS stand-ins of the offline harness
except ImportError:
    pass
script, library, fault, dtype, raised, *package = sys.argv[1:]
sys.path[:0] = package  # another revision's cpp_visibility, when one is asked for
import cpp_visibility as cpp
import numpy as np
import rclpy
from osp_tb4.core import VisibilityPlanner
from raised_surfaces import RaisedLayer

probe = ctypes.PyDLL(library)  # the handle the package gets as well
probe.tb4_test_calls.restype = ctypes.c_uint32
warnings, installs, trace = [], [], []
handler = logging.Handler()
handler.emit = lambda record: warnings.append(record.getMessage()) if record.name.startswith("cpp_visibility") else None
logging.getLogger().addHandler(handler)
first = cpp.install
cpp.install = lambda: installs.append(first()) or installs[-1]
grid = np.zeros((100, 100), dtype)
grid[[25, 75]] = 100
grid[:, [25, 75]] = 100
pose = (0., 0., 0.)
cast = grid, .05, (-2.5, -2.5, 0.), pose[:2]
expected = cpp._python(VisibilityPlanner(max_range=3.), *cast)


def anew(module):
    module._LIBRARY = Path(library)
    return module.install()


def step(stage, planner=None, times=1):
    same = None
    for _ in range(times if planner else 0):
        got = planner.surfaces(*cast)
        same = same is not False and all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                                         for a, b in zip(got, expected, strict=True))
    trace.append({"stage": stage, "active": cpp.active(), "calls": probe.tb4_test_calls(), "warnings": len(warnings),
                  "installs": list(installs), "named": "demo_autopilot" in sys.modules, "same": same})


def init():
    main = sys.modules["__main__"]
    main.DemoAutopilot.__init__ = lambda self: None
    main.DemoAutopilot.destroy_node = lambda self: None
    main.Autopilot.send = lambda *args, **kwargs: None  # the turn an arrival may ask for


def spin(node):
    planner = VisibilityPlanner(max_range=3.)
    step("start")
    step("cold", planner)  # the Python method builds the ray table
    probe.tb4_test_arm(int(fault))
    step("fault", planner)
    step("after", planner, 64)
    vars(node).update(
        drive_by_mode="adaptive", drive_by_explore_scan=True, drive_by_scan_min_rays=4, explore_drive_by_min_rays=8,
        arrival_enabled=True, scan_fov_param=0., novel_min_distance=.85, goal=None, pending=False, map_msg=True,
        camera_k=np.diag([1018., 1018., 1.]), spin=NS(server_is_ready=lambda: True), now=lambda: 100., started=0.,
        finished=False, limit=600., rec=None, force_scan=False, tracks={}, target_count=3, arrival_budget=5.,
        arrival_range=1.9, scan_dwell=.75, scan_w=.4, raised=RaisedLayer() if raised == "1" else None,
        _pose=lambda: pose, grid_info=lambda: cast[:3], visibility=planner, tiers=None, seen_size_m=.092,
        size_min=.1, incidence=NS(min_edge_px=24, size=.1), event=lambda *args, **kwargs: None)
    node._handle_drive_by_arrival("explore")  # arrival_face.select() imports demo_autopilot by name
    step("arrival")
    step("next", planner, 64)
    again = [cpp.install(), cpp.uninstall() or cpp.install(), cpp._load.cache_clear() or cpp.install()]
    spec = spec_from_file_location("cpp_visibility_again", cpp.__file__)
    other = module_from_spec(spec)
    spec.loader.exec_module(other)
    again += [anew(other), anew(importlib.reload(cpp))]
    step("again", planner, 64)
    print(json.dumps({"trace": trace, "again": again, "hits": len(expected[1]), "messages": warnings,
                      "package": first.__code__.co_filename}))


cpp._LIBRARY = Path(library)
rclpy.init, rclpy.spin, rclpy.try_shutdown = init, spin, lambda: None
runpy.run_path(script, run_name="__main__")
"""


def arrivals(*package):
    """One process per fault, grid dtype and raised layer. None without ROS or its stand-ins.
    `package` is the folder holding another revision's cpp_visibility, to run that one instead."""
    source = (HERE / "cpp_visibility/visibility.cpp").read_text()
    code = PROBE + source.replace("return count;", WRONG)
    assert code.count("++calls") == 1
    env = {**os.environ, "TB4_CPP_VIS": "1", "PYTHONPATH": os.pathsep.join(sys.path)}
    cases = [(name, dtype, raised) for name in FAULTS for dtype in ("int8", "int16") for raised in ("1", "0")]
    with tempfile.TemporaryDirectory() as temp:
        library = build(code, "arrival", temp)

        def run(case):
            done = subprocess.run([sys.executable, "-c", ARRIVAL, str(HERE / "demo_autopilot.py"), str(library),
                                   str(FAULTS[case[0]]), *case[1:], *map(str, package)],
                                  env=env, capture_output=True, text=True, check=False)
            if done.returncode and "No module named 'rclpy'" in done.stderr:
                return None
            assert done.returncode == 0, done.stderr[-3000:]
            return json.loads(done.stdout.splitlines()[-1])

        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            runs = dict(zip(cases, pool.map(run, cases), strict=True))
    return None if None in runs.values() else runs


def settled(fault, run):
    """The release condition of T19-R3 P2-1 for one process of arrivals()."""
    start, cold, hit, after, arrival, later, again = ({s["stage"]: s for s in run["trace"]}[k] for k in STAGES)
    loaded = start["calls"]  # the self-test
    assert run["hits"] == 72 and loaded > 0
    assert (start["active"], start["installs"], start["warnings"]) == (True, [True], 0)
    assert (cold["calls"], cold["same"]) == (loaded, True)
    assert hit["calls"] == loaded + 1  # the kernel was in use
    # The arrival is where the script is first imported by name, and that ran install() again.
    assert not after["named"] and arrival["named"] and len(arrival["installs"]) == 2
    if fault == "ok":
        assert all(s["active"] and not s["warnings"] and s["same"] is not False for s in run["trace"])
        assert after["calls"] == loaded + 65 and later["calls"] == arrival["calls"] + 64
        assert arrival["installs"] == [True, True] and run["again"] == [True] * 5
        return
    # Rejected once, and nothing after it calls the library or warns: not the second install() of the
    # arrival, not one asked for directly, after uninstall() or with an emptied loader, not a second
    # copy of the package and not a reloaded one.
    for s in (hit, after, arrival, later, again):
        assert (s["active"], s["calls"], s["warnings"]) == (False, loaded + 1, 1), s
        assert s["same"] is not False, s
    assert arrival["installs"] == [True, False] and run["again"] == [False] * 5
    assert len(run["messages"]) == 1 and "rejected" in run["messages"][0]


class Structure(unittest.TestCase):
    """What the findings of both reviews needed is not in the tree."""

    def test_package_keeps_no_planning_state(self):
        folder = HERE / "cpp_visibility"
        self.assertEqual(sorted(p.name for p in folder.glob("*.py")), ["__init__.py"])
        tree = ast.parse((folder / "__init__.py").read_text())
        stores = {ast.unparse(n) for n in ast.walk(tree)
                  if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del))}
        self.assertEqual(stores, {"surfaces.__wrapped__", "surfaces.__doc__", "version.argtypes", "version.restype",
                                  "kernel.argtypes", "kernel.restype", "VisibilityPlanner.surfaces",
                                  "_python.tb4_cpp_vis_rejected"})
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
            n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(names & {"setattr", "delattr", "vars", "__dict__", "ContextVar", "map_version", "raised",
                                  "seen", "heartbeat", "visited", "tiers", "_mask_dirty", "CDLL"})
        self.assertFalse([n for n in ast.walk(tree) if isinstance(n, (ast.Raise, ast.ClassDef))
                          and "Stale" in ast.unparse(n)])

    def test_callers_are_the_parent_sources(self):
        from test_teardown_auto import AutoStopOff
        from v45_off import V45Off

        def parent(path, revision=BASE):
            try:
                return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path}"],
                                               stderr=subprocess.DEVNULL)
            except (OSError, subprocess.CalledProcessError):
                self.skipTest("parent revision not available")

        for path in CALLERS:
            candidate = (ROOT / path).read_bytes()
            if path.endswith("tiered_seen.py"):
                self.assertEqual(ast.dump(V45Off().visit(ast.parse(candidate))), ast.dump(ast.parse(parent(path))))
            elif path.endswith("core.py"):
                # T26 adds preview helpers, but cannot change the planner the kernel replaces.
                self.assertEqual(candidate, parent(path, "e2d9b1f"), path)

                def planner(src):
                    cls, = [n for n in ast.parse(src).body if isinstance(n, ast.ClassDef)
                            and n.name == "VisibilityPlanner"]
                    return ast.dump(cls)

                self.assertEqual(planner(candidate), planner(parent(path)))
            else:
                self.assertEqual(candidate, parent(path), path)
        path = "woo_solution/demo/demo_autopilot.py"
        current = (ROOT / path).read_text()
        self.assertEqual(current.count("TB4_CPP_VIS"), 1)
        self.assertEqual(current.count("cpp_visibility"), 2)
        self.assertEqual(current.count(GATE), 1)
        projected = AutoStopOff().visit(V45Off().visit(ast.parse(current.replace(GATE, "", 1))))
        self.assertEqual(ast.dump(projected), ast.dump(ast.parse(parent(path))))
        gate = [n for n in ast.parse(current).body if "TB4_CPP_VIS" in ast.unparse(n)]
        self.assertEqual([type(n) for n in gate], [ast.If])  # read once, at import

    def test_switch_is_read_at_import(self):
        code = ("try:\n    import offline\nexcept ImportError:\n    pass\n"
                "import demo_autopilot, cpp_visibility\nfrom osp_tb4.core import VisibilityPlanner as V\n"
                "print(cpp_visibility.active(), V.surfaces is cpp_visibility.surfaces, V.surfaces is cpp_visibility._python)")
        expected = {None: "False False True", "0": "False False True", "true": "False False True",
                    "1": "True True False" if cpp._LIBRARY.is_file() else "False False True"}
        for value, line in expected.items():
            env = {k: v for k, v in os.environ.items() if k != "TB4_CPP_VIS"}
            env.update(PYTHONPATH=os.pathsep.join(sys.path), **({} if value is None else {"TB4_CPP_VIS": value}))
            done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
            if done.returncode and "No module named 'rclpy'" in done.stderr:
                self.skipTest("no ROS and no offline shims")
            self.assertEqual((done.returncode, done.stdout.strip()), (0, line), done.stderr[-2000:])


@unittest.skipUnless(shutil.which("g++"), "g++ for a library that goes wrong after loading")
class Arrival(unittest.TestCase):
    """T19-R3 P2-1. Started as a script, demo_autopilot is imported again by name at the first
    arrival, and its switch runs install() a second time. A rejection outlasts that."""

    def test_rejected_kernels_stay_off_after_the_second_install(self):
        runs = arrivals()
        if runs is None:
            self.skipTest("no ROS and no offline shims")
        self.assertEqual(len(runs), 16)
        for (fault, dtype, raised), run in runs.items():
            with self.subTest(fault=fault, dtype=dtype, raised=raised):
                settled(fault, run)


class Fallback(unittest.TestCase):
    """T19-R P1-A, P2-D. A library that cannot be used leaves the Python class as it was."""

    def refused(self, library):
        with self.assertLogs(cpp.__name__, "WARNING") as log, installed(library) as ok:
            self.assertFalse(ok)
            self.assertFalse(cpp.install() or cpp.active())
            self.assertIs(vars(VisibilityPlanner)["surfaces"], python)
            self.assertFalse(cpp._kernels)
        self.assertEqual(len(log.records), 1)
        return log.records[0].getMessage()

    def test_missing_and_damaged(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "libvisibility.so")
            self.assertIn("unavailable", self.refused(path))
            path.write_bytes(b"truncated")
            self.assertIn("unavailable", self.refused(path))

    @unittest.skipUnless(shutil.which("g++"), "g++ for incompatible libraries")
    def test_other_abi_symbols_and_wrong_results(self):
        with tempfile.TemporaryDirectory() as temp:
            nothing = "return 0;"
            self.assertIn("ABI 1", self.refused(fake(temp, "abi", nothing, abi=1)))
            self.assertIn("ABI 3", self.refused(fake(temp, "newer", nothing, abi=3)))
            self.refused(fake(temp, "no_abi", nothing, abi=0))
            self.refused(fake(temp, "symbol", nothing, first="tb4_first_hits_v1"))
            self.assertIn("self-test", self.refused(fake(temp, "blind", nothing)))
            self.assertIn("self-test", self.refused(fake(temp, "many", "return rays + 1;")))
            self.assertIn("self-test", self.refused(fake(temp, "range", "hits[0] = rays * samples; return 1;")))
            self.assertIn("self-test", self.refused(fake(temp, "unwritten", "return 1;")))


@unittest.skipUnless(cpp._LIBRARY.is_file(), "build libvisibility.so for native checks")
class Native(unittest.TestCase):
    def setUp(self):
        scope = installed()
        self.assertTrue(scope.__enter__())
        self.addCleanup(scope.__exit__, None, None, None)
        self.planner = VisibilityPlanner(max_range=3.)
        self.planner.observe_points([[1., 1.]])
        self.grid = room()
        self.args = self.grid, .05, (0., 0., .18)

    def score(self, heartbeat, planner=None, grid=None):
        return local_camera_views(planner or self.planner, self.grid if grid is None else grid, .05, (0., 0., 0.),
                                  [3., 3.], max_path=None, limit=None, min_gain=1, heartbeat=heartbeat,
                                  return_surfaces=True, dist_weight=0.)

    def both(self, run):
        """`run()` on the Python class, then with the kernel. Returns the two outcomes."""
        cpp.uninstall()
        try:
            off = run()
        finally:
            self.assertTrue(cpp.install())
        with counted() as calls:
            on = run()
        self.assertTrue(calls)
        return off, on

    def test_random_and_boundary(self):
        self.assertEqual(differential()["poses"], 12576)

    def test_thresholds_unknown_and_floor(self):
        p = self.planner
        p.angles = [0.]
        grid = np.zeros((5, 11), np.int16)
        grid[:, 5:7] = [64, 65]
        res, origin = .05, (0., 0., 0.)
        for v in (0, -1, 65, 100):
            grid[:, 4] = v
            pts = np.array([[0., .1], [-.20000000000000004, .1], [-.20, .1], [0., -.00001]])
            ref = [python(p, grid, res, origin, xy) for xy in pts]
            with counted() as calls:
                actual = [p.surfaces(grid, res, origin, xy) for xy in pts]
            exact(ref, actual)
            self.assertEqual(len(calls), len(pts))
            self.assertEqual(len(actual[0][1]), int(v != -1))
            self.assertEqual(len(actual[1][1]), 0)

    def test_layouts_and_types_the_kernel_reads_or_declines(self):
        p = self.planner
        rng = np.random.default_rng(5)
        base = rng.choice([-1, 0, 64, 65, 100], size=(96, 120), p=[.05, .85, .03, .03, .04]).astype(np.int16)
        pts = rng.uniform(-.3, 6.3, (40, 2))
        raw = bytearray(base.nbytes + 1)
        unaligned = np.frombuffer(raw, np.int16, base.size, 1).reshape(base.shape)
        unaligned[:] = base
        frozen = base.copy()
        frozen.setflags(write=False)
        wide = np.lib.stride_tricks.as_strided(base, (96, 2 ** 40), (base.strides[0], 0))
        read = {"reversed": base[::-1, ::-1], "strided": np.repeat(base, 2, 1)[:, ::2], "fortran": np.asfortranarray(base),
                "unaligned": unaligned, "read only": frozen, "int8": base.astype(np.int8), "empty": base[:0],
                "no columns": base[:, :0], "one cell": base[40:41, 50:51], "wider than int32": wide}
        declined = {"int32": base.astype(np.int32), "uint8": base.astype(np.uint8), "float": base.astype(np.float32),
                    "bool": base > 0, "swapped": base.astype(">i2"), "int64": base.astype(np.int64),
                    "masked": np.ma.masked_less(base, 0), "subclass": base.view(type("Grid", (np.ndarray,), {}))}
        self.assertFalse(unaligned.flags.aligned or read["strided"].flags.c_contiguous)
        for expected, grids in ((len(pts), read), (0, declined)):
            for name, grid in grids.items():
                python(p, grid, .05, (0., 0., -.3), pts[0])
                before = grid.tobytes() if grid.size < 10 ** 6 else None
                ref = [python(p, grid, .05, (0., 0., -.3), xy) for xy in pts]
                with counted() as calls:
                    exact(ref, [p.surfaces(grid, .05, (0., 0., -.3), xy) for xy in pts])
                self.assertEqual(len(calls), expected, name)
                self.assertEqual(before, grid.tobytes() if before is not None else None)
        self.assertTrue(any(len(a) for a, _ in ref))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            matrix = np.asmatrix(base)  # the Python method cannot index it: the same error, no kernel call
        with counted() as calls:
            for call in (python, cpp.surfaces):
                with self.assertRaisesRegex(TypeError, "boolean array indexing assignment"):
                    call(p, matrix, .05, (0., 0., -.3), pts[0])
        self.assertFalse(calls)

    def test_inputs_only_python_reproduces(self):
        p, (grid, res, origin) = self.planner, self.args
        python(p, *self.args, (1., 1.))
        far = float(2 ** 31) * res
        with np.errstate(invalid="ignore"), counted() as calls:
            for robot in ((np.nan, 1.), (1., np.inf), (-np.inf, 1.), (far, 1.), (1., -far), (1e300, 1.)):
                exact(python(p, grid, res, origin, robot), p.surfaces(grid, res, origin, robot))
            self.assertFalse(calls)
            for robot in ((1., 2.), [1., 2.], np.array([1., 2., .3]), np.array([1, 2]), np.float32([1.5, 2.5]),
                          (2 ** 29 * res, 1.), (1., -(2 ** 29) * res)):
                for where in (origin, list(origin), np.array(origin), (np.float32(.1), 0., .18)):
                    for scale in (res, np.float32(res), np.float64(res)):
                        python(p, grid, scale, where, robot)
                        exact(python(p, grid, scale, where, robot), p.surfaces(grid, scale, where, robot))
            self.assertEqual(len(calls), 7 * 4 * 3)
        for bad in ({"robot": (1.,)}, {"robot": np.ones((1, 2))}, {"origin": (0., 0.)}, {"grid": [[0, 100]]},
                    {"grid": np.zeros(5, np.int16)}, {"grid": np.zeros((2, 3, 4), np.int16)}, {"resolution": "x"}):
            call = {"grid": grid, "resolution": res, "origin": origin, "robot": (1., 1.)} | bad
            with self.assertRaises(Exception) as expected:
                python(p, **call)
            with self.assertRaises(type(expected.exception)) as actual:
                p.surfaces(**call)
            self.assertEqual(str(actual.exception), str(expected.exception))
        p.angles = []
        exact(python(p, *self.args, (1., 1.)), p.surfaces(*self.args, (1., 1.)))
        short = VisibilityPlanner(max_range=.2)  # no samples: the Python method raises
        for call in (python, cpp.surfaces):
            with self.assertRaisesRegex(ValueError, "empty sequence"):
                call(short, *self.args, (1., 1.))
        for angles in (np.arange(72.).reshape(-1, 1), list(np.arange(5.))):
            odd = VisibilityPlanner()
            odd._angles = angles
            for call in (python, cpp.surfaces):
                try:
                    result = call(odd, *self.args, (1., 1.))
                except ERRORS as exc:
                    result = type(exc), str(exc)
                if call is python:
                    ref = result
            exact(ref, result) if isinstance(ref[0], np.ndarray) else self.assertEqual(ref, result)

    def test_planner_states_only_python_reproduces(self):
        """A table that does not belong to the live angles, and objects that are not planners."""
        (grid, res, origin), at = self.args, (1., 1.)

        def same(planner, *args):
            outcome = []
            for call in (python, cpp.surfaces):
                try:
                    outcome.append(call(planner, *args))
                except ERRORS as exc:
                    outcome.append((type(exc), str(exc)))
            ref, actual = outcome
            exact(ref, actual) if isinstance(ref[0], np.ndarray) else self.assertEqual(ref, actual)
            return ref

        with counted() as calls:
            for count in (60, 80):  # the key matches, the table has 72 rays
                p = VisibilityPlanner()
                python(p, grid, res, origin, at)
                key, *table = p._ray_cache
                p._angles = np.linspace(p._angles[0], p._angles[-1], count)
                p._ray_cache = ((*key[:3], count, *key[4:]), *table)
                self.assertIs(same(p, grid, res, origin, at)[0], IndexError)
            for value in (np.nan, np.inf, -np.inf, 2. ** 30, -2. ** 31, 1e300):  # a sample beyond exact int32
                for name in (4, 5):
                    p = VisibilityPlanner()
                    python(p, grid, res, origin, at)
                    p._ray_cache[name][3, 5] = value
                    with np.errstate(invalid="ignore"):
                        for xy in (at, (3., 3.), (-1., 9.)):
                            self.assertIsInstance(same(p, grid, res, origin, xy)[0], np.ndarray)
            for forged in ((None,) * 6, ("key",), 7):
                p = VisibilityPlanner()
                python(p, grid, res, origin, at)
                p._ray_cache = forged if forged == 7 else (p._ray_cache[0], *forged[1:])
                self.assertIsInstance(same(p, grid, res, origin, at)[0], type)
            bare = NS(_angles=np.arange(3.), max_range=3.)
            self.assertEqual(same(bare, grid, res, origin, at)[0], AttributeError)
            self.assertIn("_ray_cache", same(bare, grid, res, origin, at)[1])
            self.assertEqual(same(bare, grid, "x", origin, at)[0], ValueError)
            self.assertEqual(same(bare, grid, res, (0., 0.), at)[0], IndexError)
            self.assertEqual(same(NS(), grid, res, origin, at)[0], AttributeError)
            self.assertEqual(len(same(NS(_angles=np.empty(0)), grid, res, origin, at)[0]), 0)
        self.assertFalse(calls)

    def test_tables_follow_the_python_cache(self):
        p, (grid, res, _) = self.planner, self.args
        pts = np.random.default_rng(1).uniform(.3, 6., (24, 2))
        with counted() as calls:
            self.assertIsNone(p._ray_cache)
            for step in range(3):
                for change in (lambda: None, lambda: setattr(p, "max_range", 2.5), lambda: setattr(p, "max_range", 3.),
                               lambda: setattr(p, "angles", np.arange(40) * .1),
                               lambda: p._angles.__setitem__(slice(1, 3), [.01, .02]),  # stale table, live angles
                               lambda: setattr(p, "_angles", p._angles[::-1].copy()[::-1] + 0.)):
                    change()
                    before, table = len(calls), p._ray_cache
                    for xy in pts:
                        yaw = .18 + .1 * step
                        exact(python(p, grid, res, (0., 0., yaw), xy), p.surfaces(grid, res, (0., 0., yaw), xy))
                    self.assertIsNot(p._ray_cache, None)
                    self.assertIn(len(calls) - before, (len(pts), len(pts) - 1 + (p._ray_cache is table)))
        self.assertLessEqual(len(cpp._tables), 8)
        for entry in cpp._tables.values():
            self.assertIs(cpp._tables[id(entry[0])], entry)

    def test_yields_and_ties_are_python_s(self):
        """One kernel call inside each pose's own surfaces(): nothing is cast ahead of a yield."""
        trace = []
        (ref, beats), (actual, _) = self.both(lambda: (self.score(lambda: trace.append("beat")), trace.count("beat")))
        exact(ref, actual)
        assert beats >= 3 and len({v[0] for v in ref}) < len(ref)
        del trace[:]
        with counted(lambda kernel, *args: (trace.append("cast"), kernel(*args))[1]):
            exact(ref, self.score(lambda: trace.append("beat")))
        self.assertEqual(trace.count("beat"), beats)
        runs = "".join("b" if t == "beat" else "c" for t in trace).split("b")
        self.assertEqual(runs[0], "")
        self.assertTrue(all(len(r) == 32 for r in runs[1:-1]) and 1 <= len(runs[-1]) <= 32, [len(r) for r in runs])

        def cancel():
            raise RuntimeError("cancel")

        with self.assertRaisesRegex(RuntimeError, "cancel"):
            self.score(cancel)
        exact(ref, self.score(None))

    def test_a_change_at_a_yield_is_read_as_python_reads_it(self):
        """T19-R P1-B, T19-R2 P2-5. No copy of the range, the map, the layer or the seen cells exists."""
        def late(change):
            def run():
                p, grid = VisibilityPlanner(max_range=3.), room()
                p.observe_points([[1., 1.]])
                beats = []

                def heartbeat():
                    beats.append(1)
                    if len(beats) == 2:
                        change(p, grid)
                return self.score(heartbeat, p, grid), state(p), grid.tobytes(), len(beats)
            return run

        def wall(p, grid):
            grid[40:90, 64] = 100

        def unknown(p, grid):
            grid[:, 80:] = -1

        changes = {"range": lambda p, g: setattr(p, "max_range", 4.243966666666667), "wall": wall, "unknown": unknown,
                   "angles": lambda p, g: setattr(p, "angles", np.arange(36) * .17),
                   "seen": lambda p, g: p.observe_points([[2., 2.], [3., 1.]]),
                   "replaced": lambda p, g: setattr(p, "seen", {(13, 13)}),
                   "cleared": lambda p, g: p.seen.clear()}
        unchanged = self.score(None)
        for name, change in changes.items():
            off, on = self.both(late(change))
            exact(off[0], on[0])
            self.assertEqual(off[1:], on[1:], name)
            self.assertGreaterEqual(on[3], 3)
            if name in ("range", "wall", "unknown", "angles"):
                self.assertNotEqual([v[3] for v in on[0]], [v[3] for v in unchanged], name)
        # The reviewer's calibration case: the new range applies from the first pose on.
        fresh = VisibilityPlanner(max_range=4.243966666666667)
        fresh.observe_points([[1., 1.]])
        beats = []
        self.planner.max_range = 2.5

        def calibrate():
            if not beats:
                self.planner.max_range = fresh.max_range
            beats.append(1)

        exact(self.score(calibrate), self.score(None, fresh))

    def test_seen_cells_replaced_on_two_planners(self):
        """T19-R2 P2-3. Nothing here compares or marks seen memory, on one planner or on two."""
        def run():
            wide, close = VisibilityPlanner(max_range=3.), VisibilityPlanner(max_range=2.)
            probe = np.array([[.31, .31], [1.81, 1.81]])
            for p in (wide, close):
                p.seen = {(2, 2)}
                self.assertEqual(p.novel_mask(probe).tolist(), [False, True])
            beats = []

            def heartbeat():
                if not beats:
                    wide.seen, close.seen = {(12, 12)}, {(12, 12)}
                beats.append(1)
            views = self.score(heartbeat, wide), self.score(None, close)
            return views, [state(wide), state(close)], [p.novel_mask(probe).tolist() for p in (wide, close)]

        off, on = self.both(run)
        exact(off[0], on[0])
        self.assertEqual(off[1:], on[1:])
        self.assertEqual(on[2][0], on[2][1])  # both planners alike, as on the Python class

    def test_writes_nothing(self):
        p, (grid, res, origin) = self.planner, self.args
        frozen = grid.copy()
        frozen.setflags(write=False)
        pts = np.random.default_rng(3).uniform(.3, 6., (300, 2))
        pts.setflags(write=False)
        python(p, frozen, res, origin, pts[0])
        table = p._ray_cache
        before = state(p), [a.tobytes() for a in table[1:] if isinstance(a, np.ndarray)], set(vars(p))
        with counted() as calls:
            for xy in pts:
                angles, points = p.surfaces(frozen, res, origin, xy)
                self.assertTrue(angles.flags.c_contiguous and points.flags.c_contiguous and points.flags.writeable)
                self.assertFalse(np.shares_memory(points, table[1]) or np.shares_memory(angles, p._angles))
        self.assertEqual(len(calls), len(pts))
        self.assertIs(p._ray_cache, table)
        self.assertEqual(before, (state(p), [a.tobytes() for a in table[1:] if isinstance(a, np.ndarray)], set(vars(p))))
        exact(frozen, grid)

    def test_same_planner_from_two_threads(self):
        """T19-R P2-C. A enters, B enters, A leaves, B leaves, on one planner and different map yaws."""
        entered_a, entered_b, left_a = (threading.Event() for _ in range(3))
        p = self.planner

        def worker(is_a):
            if not is_a:
                self.assertTrue(entered_a.wait(10))
            origin = (0., 0., .18 if is_a else -.45)
            pts = np.random.default_rng(int(is_a)).uniform(.2, 5.9, (128, 2))
            (entered_a if is_a else entered_b).set()
            if is_a:
                self.assertTrue(entered_b.wait(10))
            out = []
            for i, row in enumerate(pts):
                if i == 64 and not is_a:
                    self.assertTrue(left_a.wait(10))
                out.append(p.surfaces(self.grid, .05, origin, row))
            if is_a:
                left_a.set()
            ref = VisibilityPlanner(max_range=p.max_range)
            exact(out, [python(ref, self.grid, .05, origin, row) for row in pts])

        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(worker, [True, False]))
        self.assertEqual(set(vars(p)), set(vars(VisibilityPlanner())))

    def test_threads_share_one_table_and_no_buffer(self):
        p, (grid, res, origin) = self.planner, self.args
        pts = np.random.default_rng(9).uniform(.3, 6., (8, 400, 2))
        python(p, grid, res, origin, pts[0, 0])
        ref = [[python(p, grid, res, origin, xy) for xy in rows] for rows in pts]
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            with counted() as calls, ThreadPoolExecutor(max_workers=8) as executor:
                got = list(executor.map(lambda rows: [p.surfaces(grid, res, origin, xy) for xy in rows], pts))
        finally:
            sys.setswitchinterval(interval)
        exact(ref, got)
        self.assertEqual(len(calls), pts.shape[0] * pts.shape[1])

    def stays_off(self, cast):
        """T19-R3 P2-1. After a rejection neither install(), the loader nor uninstall() brings the kernels back."""
        with self.assertNoLogs(cpp.__name__, "WARNING"):
            for again in (cpp.install, lambda: cpp.uninstall() or cpp.install(),
                          lambda: cpp._load.cache_clear() or cpp.install()):
                self.assertFalse(again())
                self.assertIsNone(cpp._load())
                self.assertFalse(cpp.active() or cpp._kernels)
                cast()
        self.assertIsNotNone(cpp._given_up())

    def test_results_outside_the_contract(self):
        """T19-R P2-D. Count, range and unwritten slots: one warning, the Python result, no further kernel call."""
        p, (grid, res, origin) = self.planner, self.args
        pts = np.random.default_rng(753).uniform(.3, 3., (67, 2))
        python(p, grid, res, origin, pts[0])
        ref = [python(p, grid, res, origin, xy) for xy in pts]
        self.assertTrue(all(len(points) > 2 for _, points in ref))

        def write(index, value):
            def bad(kernel, *args):
                count = kernel(*args)
                args[-1][index % count] = value(*args[7:9])
                return count
            return bad

        cases = {"count": lambda kernel, *args: args[7] + 1,
                 "count max": lambda kernel, *args: 2 ** 32 - 1,
                 "unwritten": lambda kernel, *args: 3,
                 "partly unwritten": lambda kernel, *args: kernel(*args) + 1,
                 "limit": write(-1, lambda rays, samples: rays * samples),
                 "int32 max": write(1, lambda rays, samples: 2 ** 31 - 1),
                 "int32 min": write(0, lambda rays, samples: 2 ** 31),
                 "minus three": write(2, lambda rays, samples: 2 ** 32 - 3)}
        for name, replace in cases.items():
            with self.subTest(name), installed() as ok, counted(replace) as calls:
                self.assertTrue(ok)
                with self.assertLogs(cpp.__name__, "WARNING") as log:
                    exact(ref, [p.surfaces(grid, res, origin, xy) for xy in pts])
                self.assertEqual((len(log.records), len(calls)), (1, 1))
                self.assertIn("rejected", log.records[0].getMessage())
                self.assertFalse(cpp.active() or cpp._kernels)
                self.stays_off(lambda: exact(ref[:9], [p.surfaces(grid, res, origin, xy) for xy in pts[:9]]))
                self.assertEqual(len(calls), 1)

    def test_install_on_other_threads_at_a_rejection(self):
        """T19-R3 P2-1. install() and the rejection share one lock: whichever is first, nothing is registered after it."""
        p, (grid, res, origin) = self.planner, self.args
        python(p, grid, res, origin, (1., 1.))
        ref = python(p, grid, res, origin, (1., 1.))
        stop = threading.Event()

        def again():
            while not stop.is_set():
                cpp.install()

        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-5)
        try:
            for _ in range(25):
                stop.clear()
                with installed() as ok, ThreadPoolExecutor(4) as pool:
                    self.assertTrue(ok)
                    try:
                        with self.assertLogs(cpp.__name__, "WARNING") as log:
                            jobs = [pool.submit(again) for _ in range(4)]
                            with patch.object(cpp, "_native", side_effect=cpp._Rejected("injected")):
                                exact(ref, p.surfaces(grid, res, origin, (1., 1.)))
                            stop.set()
                            self.assertEqual([job.result() for job in jobs], [None] * 4)
                    finally:
                        stop.set()
                    self.assertEqual(len(log.records), 1)
                    self.assertFalse(cpp.active() or cpp._kernels or cpp.install())
        finally:
            sys.setswitchinterval(interval)

    @unittest.skipUnless(shutil.which("g++"), "g++ for a library that fails after its self-test")
    def test_library_that_degrades_after_loading(self):
        p, (grid, res, origin) = self.planner, self.args
        pts = np.random.default_rng(753).uniform(.3, 3., (67, 2))
        python(p, grid, res, origin, pts[0])
        ref = [python(p, grid, res, origin, xy) for xy in pts]
        source = (HERE / "cpp_visibility/visibility.cpp").read_text()
        with tempfile.TemporaryDirectory() as temp:
            for name, damage in (("many", "return rays + 1;"), ("limit", "hits[n - 1] = rays * samples;"),
                                 ("min", "hits[0] = 0x80000000u;"), ("minus", "hits[n / 2] = -3;"),
                                 ("partial", "hits[n - 1] = 0xFFFFFFFFu; ")):
                code = source.replace("return count;", "static int calls = 0; std::uint32_t n = count;\n"
                                      f"    if (++calls > 60 && n) {{ {damage} }}\n    return n;")
                self.assertNotEqual(code, source)
                with self.subTest(name), installed(build(code, name, temp)) as ok:
                    self.assertTrue(ok)
                    with self.assertLogs(cpp.__name__, "WARNING") as log:
                        exact(ref, [p.surfaces(grid, res, origin, xy) for xy in pts])
                    self.assertEqual(len(log.records), 1)
                    self.assertFalse(cpp.active())
                    self.stays_off(lambda: exact(ref, [p.surfaces(grid, res, origin, xy) for xy in pts]))

    def test_buffer_is_private_and_sized_by_the_table(self):
        p, (grid, res, origin) = self.planner, self.args
        python(p, grid, res, origin, (1., 1.))
        seen = []

        def keep(kernel, *args):
            seen.append(args[-1])
            self.assertEqual((ctypes.sizeof(args[-1]), bytes(args[-1])), (4 * args[7], b"\xff" * 4 * args[7]))
            return kernel(*args)

        with counted(keep):
            for xy in ((1., 1.), (1., 1.), (2., 3.)):
                p.surfaces(grid, res, origin, xy)
        self.assertEqual(len({id(b) for b in seen}), 3)


if __name__ == "__main__":
    unittest.main()
