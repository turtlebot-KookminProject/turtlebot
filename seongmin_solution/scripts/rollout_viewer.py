#!/usr/bin/env python3
"""Run the rollout map viewer directly from the repository."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ros2_ws/src/osp_exploration'))

from osp_exploration.rollout_viewer import main

if __name__ == '__main__':
    main()
