"""Allocate human-readable experiment folders without changing ROS run IDs."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def allocate_experiment_directory(base, run_id):
    base = Path(base).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    numbers = [int(m[1]) for p in base.iterdir()
               if (m := re.fullmatch(r'ex(\d{3,})(?:_r)?', p.name)) and p.is_dir()]
    number = max(numbers, default=0) + 1
    while True:
        output = base / f'ex{number:03d}_r'
        try:
            output.mkdir()
            break
        except FileExistsError:
            number += 1
    (output / 'experiment.json').write_text(json.dumps({
        'experiment': output.name, 'run_id': run_id,
        'created_at': datetime.now(timezone.utc).isoformat(),
    }, indent=2) + '\n')
    return output
