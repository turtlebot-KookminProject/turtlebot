"""Run on the isolated test machine after extraction. No sensitive values are printed."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

base = Path("mac_console_v46")
restored = Path(sys.argv[1]) / base
allowed = {"bridge.js", "console.py", "control.py", "frame.js", "index.html", "mac_console.sh", "monitor.py",
           "stills.py", "lineage.py", "host_fence.py", "release_worker.py", "reader.py", "session.py", "transport.py"}
archive = base.with_suffix(".tar.gz")
with tarfile.open(archive, "r:gz") as tgz:
    names = tgz.getmembers()
    assert all(t.isfile() or t.isdir() for t in names)
    assert len(names) == 1 + len(allowed)
    assert {t.name for t in names} == {str(base)} | {str(base / f) for f in allowed}
assert {p.name for p in restored.iterdir()} == {p.name for p in base.iterdir()} == allowed
patterns = [
    rb"(?<![0-9])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9])",
    rb"(?:[a-f0-9]{1,4}:){5,}[a-f0-9:]+|(?<!:):{2}1\b",
    rb"-----BEGIN [A-Z ]*PRIVATE KEY|ssh-(?:rsa|dss|ed25519)\s+[A-Za-z0-9+/]{20,}",
    rb"(?:password|passwd|secret|csrf|token|authorization)\s*[:=]\s*[\x22\x27]?[a-z0-9_+/=-]{15,}",
    rb"bearer\s+[a-z0-9_-]{8,}|gh[pousr]_[0-9a-z]{16,}|github[_]pat_|sk-[a-z0-9_-]{20,}|AKIA[A-Z0-9]{16}",
]
digests = {}
for f in sorted(restored.iterdir()):
    b = f.read_bytes()
    assert not f.is_symlink() and b == (base / f.name).read_bytes()
    assert not any(re.search(p, b, re.IGNORECASE) for p in patterns), f.name
    if f.suffix == ".py":
        ast.parse(b, filename=f.name, feature_version=(3, 9))
    digests[f.name] = hashlib.sha256(b).hexdigest()
assert os.access(restored / "mac_console.sh", os.X_OK)
scripts = re.findall(rb"<script[^>]*>(.*?)</script>", (restored / "index.html").read_bytes(), re.DOTALL)
assert len(scripts) == 1
subprocess.run(["node", "--check"], input=scripts[0], check=True)
report = {"sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "bytes": archive.stat().st_size,
          "files": digests, "restored_equal": True, "secret_or_address_hits": 0, "executable": True}
Path("audit.json").write_text(json.dumps(report, indent=2)+"\n")
print("Archive names, extracted files, launcher mode and privacy scan passed.")
