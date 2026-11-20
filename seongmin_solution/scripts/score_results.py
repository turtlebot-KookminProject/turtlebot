#!/usr/bin/env python3
"""Offline scoring only: never imported by navigation or perception nodes."""
import argparse,json,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('truth',type=Path);p.add_argument('--output',type=Path)
a=p.parse_args();truth=json.loads(a.truth.read_text());found=json.loads((a.results/'markers.json').read_text())['markers'];spawn=truth['spawn'];expected={}
for m in truth['targets']:
 dx=m['x']-spawn['x'];dy=m['y']-spawn['y'];yaw=spawn['yaw']
 expected[m['id']]=(math.cos(yaw)*dx+math.sin(yaw)*dy,-math.sin(yaw)*dx+math.cos(yaw)*dy)
errors=[]
for m in found:
 if m['id'] in expected:
  x,y=expected[m['id']];errors.append({'id':m['id'],'expected_map_xy':[x,y],'estimated_map_xy':[m['x'],m['y']],'error_m':math.hypot(m['x']-x,m['y']-y)})
report={'matched':len(errors),'missing_ids':sorted(set(expected)-{m['id'] for m in found}),
        'unexpected_ids':sorted({m['id'] for m in found}-set(expected)),'position_errors':errors,
        'rmse_m':math.sqrt(sum(m['error_m']**2 for m in errors)/len(errors)) if errors else None,
        'mission':json.loads((a.results/'mission.json').read_text()),
        'note':'Offline training score. Not the instructor\'s grading or ground truth for the real venue.'}
s=json.dumps(report,indent=2);print(s)
if a.output:a.output.write_text(s+'\n')
