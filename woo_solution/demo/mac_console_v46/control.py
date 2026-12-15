"""Only closed commands and bounded generations enter a fresh remote interpreter."""
import shlex
from pathlib import Path

ACTIONS = ("undock", "start-real", "go", "abort", "stop", "estop", "release")
PROFILES = {"p0": ("v46_all", "0"), "full": ("v46_all", "1"), "c": ("v45_all", "0")}


def embedded(filename):
    # Only fixed, locally bundled source is embedded. No remote imports or installation.
    shared = Path(__file__).with_name("lineage.py").read_text(encoding="utf-8")
    source = Path(__file__).with_name(filename).read_text(encoding="utf-8")
    return source.replace("import lineage", "import types\nlineage = types.ModuleType('lineage')\n"
                         f"exec({shared!r}, lineage.__dict__)")


WORKER = embedded("release_worker.py")
HOST = embedded("host_fence.py").replace('"__EMBED_RELEASE_WORKER__"', repr(WORKER))


def command(action, profile, owner, stop_epoch, estop_gen):
    if action not in ACTIONS or profile not in PROFILES:
        raise ValueError("unknown console action or profile")
    counters = owner, stop_epoch, estop_gen
    if not owner or any(type(v) is not int or not 0 <= v < 2**64 for v in counters):
        raise ValueError("bad sequence")
    return shlex.join(["python3", "-IB", "-c", HOST, action, *PROFILES[profile], *map(str, counters)])
