#!/usr/bin/env python3
"""Create a new, verified R720OpticalAlignment field tree from an E2 release."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE / 'payload'
BOUNDED = 'demo/R720OutlineBounded-field.sha256'
OPTICAL = 'demo/R720OpticalAlignment-field.sha256'
OLD_OUTLINE = 'demo/R720Outline.sha256'
HISTORICAL = {
    BOUNDED: '5c24ab27d94996c57f4742f07bdc73ac7c3c411b16f492fbf93ccd7c7b4ff643',
    OLD_OUTLINE: 'db365ebdd9dd9275ab1415193280174c3dea6800b4eb1b9fa7267fa64906bc49',
}
FROZEN_LIST_SHA = '9928550f963aece4da5f29b52999c677c84675e7fc1ddecce81408cfd909f767'
INSTALL = ('demo/demo.launch.py', 'demo/demo_autopilot.py', 'demo/optical_alignment.py')
E2_VERIFY = 'demo/verify_bounded_field.py'
E6_VERIFY = 'demo/verify_optical_field.py'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root, entries):
    for key, expected in entries.items():
        path = root / key
        if path.resolve() != path or not path.is_file() or digest(path) != expected:
            raise ValueError(f'File missing, linked, or SHA-256 mismatch: {path}')


def bounded_entries(root):
    check(root, HISTORICAL)
    entries = {}
    for line in (root / BOUNDED).read_text().splitlines():
        expected, key = line.split('  ', 1)
        entries[key] = expected
    check(root, entries)
    return entries


def field_path(key):
    if key.startswith('ws/'):
        _, package, filename = key.split('/')
        return f'ws_src/{package}/{package}/{filename}'
    return key


def replace_once(path, original, new):
    content = path.read_bytes()
    if content.count(original.encode()) != 1:
        raise ValueError(f'Unexpected preimage: {path}')
    path.write_bytes(content.replace(original.encode(), new.encode()))


def stage(source, dest):
    source = source.resolve(strict=True)
    dest = dest.parent.resolve(strict=True) / dest.name
    if dest == source or dest.is_relative_to(source) or dest.is_relative_to(PAYLOAD):
        raise ValueError('Choose a fresh destination outside the source and payload trees.')
    bounded_entries(source)
    check(PAYLOAD, {'files.json': FROZEN_LIST_SHA})
    frozen = json.loads((PAYLOAD / 'files.json').read_bytes())
    check(PAYLOAD, {Path(key).name: frozen[key] for key in INSTALL})
    # Arena is exclusively owned by this invocation. Never merge into an existing tree.
    dest.mkdir()
    try:
        shutil.copytree(source, dest, symlinks=True, dirs_exist_ok=True)
        entries = bounded_entries(dest)
        for key in (OPTICAL, E6_VERIFY, INSTALL[2]):
            if (dest/key).exists() or (dest/key).is_symlink():
                raise ValueError(f'Optical addition already present: {key}')
        for key in INSTALL:
            shutil.copyfile(PAYLOAD / Path(key).name, dest / key)
        solver = {field_path(key): value for key, value in frozen.items()}
        check(dest, solver)  # All 15 frozen files including the 12 shared with E2.
        profile = 'demo/improved_profile.bash'
        bounded_arm = next(line for line in (dest/profile).read_text().splitlines()
                           if line.lstrip().startswith('R720OutlineBounded)'))
        optical_arm = bounded_arm.replace('R720OutlineBounded)', 'R720OpticalAlignment)').replace(
            '"structure_pair_retire":true', '"structure_pair_retire":true,"optical_structure_alignment":true')
        replace_once(dest/profile, bounded_arm, bounded_arm + '\n' + optical_arm)
        guard = '${TB4_RESEARCH_PROFILE:-} == R720OutlineBounded'
        replace_once(dest/'field.sh', guard, guard+' || ${TB4_RESEARCH_PROFILE:-} == R720OpticalAlignment')
        # Use the pinned E2 verifier's existing split-install and active-import checks.
        shutil.copyfile(dest/E2_VERIFY, dest/E6_VERIFY)
        replace_once(dest/E6_VERIFY, BOUNDED, OPTICAL)
        entries.update(HISTORICAL)
        entries.update(solver)
        for key in (profile, 'field.sh', E6_VERIFY):
            entries[key] = digest(dest/key)
        check(dest, entries)
        (dest/OPTICAL).write_text(''.join(f'{value}  {key}\n' for key,value in sorted(entries.items())))
        return len(entries), digest(dest/OPTICAL)
    except BaseException:
        shutil.rmtree(dest)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='verified woo_solution field source')
    parser.add_argument('destination', type=Path, help='new directory under an existing parent')
    args = parser.parse_args()
    try:
        count, sha = stage(args.source, args.destination)
    except (ValueError, OSError) as error:
        sys.exit(str(error))
    print(f'Staged {count} verified entries. SHA-256 {sha}  {OPTICAL}')
