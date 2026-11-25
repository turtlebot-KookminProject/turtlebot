"""Verify the combined field manifest in a bundle, a checkout, or a sourced field installation."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch for {path}')


def verify(root, installed, workspace):
    manifest = root / 'demo/R720ShortLocalNearPublishedGuard-field.sha256'
    count = imports = 0
    bundle_only = []
    for line in manifest.read_text().splitlines():
        expected, key = line.split('  ', 1)
        path = root / key
        if installed:
            if key in ('install_laptop.sh', 'install_mac.sh') or (
                installed == 'ubuntu' and ((key.startswith('macos/') and not key.startswith('macos/jepa_view/'))
                                           or key == 'sim_mac.sh')
            ):
                bundle_only.append(key)
                continue
            if key.startswith('ws_src/'):
                rel = Path(key).relative_to('ws_src')
                path = workspace / 'src' / rel
                if len(rel.parts) == 3 and rel.parts[0] == rel.parts[1] and rel.suffix == '.py':
                    pkg = rel.parts[0]
                    module = pkg if rel.stem == '__init__' else f'{pkg}.{rel.stem}'
                    spec = importlib.util.find_spec(module)
                    if spec is None or not spec.origin:
                        raise ValueError(f'Missing installed module {module}')
                    origin = Path(spec.origin).resolve()
                    if not origin.is_relative_to(workspace):
                        raise ValueError(f'{module} resolves outside the selected workspace at {origin}')
                    check(origin, expected)
                    imports += 1
            elif key.startswith('demo/raised_snapshot_layer/'):
                check(workspace / 'src/raised_snapshot_layer' / path.name, expected)
        check(path, expected)
        count += 1
    print(f'Verified {count} manifest entries at {root}.')
    if installed:
        print(f'Verified {imports} active workspace Python files. Bundle-only entries: {", ".join(bundle_only)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--installed', choices=['ubuntu', 'macos'],
                        help='check the split installer layout after sourcing demo_env.bash')
    parser.add_argument('--workspace', type=Path,
                        default=Path(os.environ.get('TB4_WS') or Path.home() / 'tb4_demo_ws'))
    args = parser.parse_args()
    verify(Path(__file__).resolve().parents[1], args.installed, args.workspace.resolve())
