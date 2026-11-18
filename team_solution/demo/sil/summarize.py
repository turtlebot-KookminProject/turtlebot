#!/usr/bin/env python3
import json,math
from pathlib import Path
import numpy as np
root=Path(__file__).parent;result={}
for label,x in [('near',1.7),('far',2.88)]:
    d=root/f'det_{label}_final';metrics=json.loads((d/'perception_metrics.json').read_text());p=d/'observation_samples.jsonl';samples=[json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []
    truth=np.array([x-.38,0.,.5]);sample=samples[0] if samples else None
    result[label]=dict(metrics=metrics,first_sample=sample,truth_odom_xyz=truth.tolist(),truth_error_m=float(np.linalg.norm(np.array(sample['odom_xyz'])-truth)) if sample else None,base_distance_m=x-.38,passed=metrics['paired']>0 and metrics['tf_failed']==0 and metrics['observations']>0 and any(s['quiet_sides']>=3 for s in samples))
    (root/'evidence'/f'perception_{label}.json').write_text(json.dumps(result[label],indent=2))
    if samples:(root/'evidence'/f'observation_samples_{label}.jsonl').write_text(p.read_text())
print(json.dumps(result,indent=2))
