#!/usr/bin/env python3
import argparse,json
from pathlib import Path
from random_scenarios import generate
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--profile',default='mixed');p.add_argument('--out',required=True);p.add_argument('--marker-sizes',nargs=3,type=float);p.add_argument('--base',default=str(Path(__file__).with_name('world.json')));a=p.parse_args()
w=generate(json.loads(Path(a.base).read_text()),a.seed,profile=a.profile,marker_sizes=a.marker_sizes)
Path(a.out).write_text(json.dumps(w,indent=2));print(a.out)
