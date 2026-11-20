#!/usr/bin/env python3
"""Turn the optional launch start string into fake_tb4 CLI arguments."""
import os,sys,shlex
from fake_tb4 import main
# Field-replica options (camera blur/JPEG, command delay/drop) without touching the launch file.
sys.argv.extend(shlex.split(os.environ.get('TB4_SIL_ARGS','')))
if '--start-text' in sys.argv:
    i=sys.argv.index('--start-text');value=sys.argv[i+1];del sys.argv[i:i+2]
    if value.strip():sys.argv.extend(['--start',*shlex.split(value)])
main()
