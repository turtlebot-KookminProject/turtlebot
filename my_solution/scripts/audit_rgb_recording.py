#!/usr/bin/env python3
"""Post-run RGB audit, never a source of navigation goals or online detections."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
cv2.setNumThreads(1)
a=argparse.ArgumentParser();a.add_argument('run',type=Path);args=a.parse_args();p=args.run
for _ in range(180):
    if (p/'rgb_recording_summary.json').exists():break
    time.sleep(5)
else:raise SystemExit('RGB recorder not finished')
scene=next(json.loads(f.read_text()) for f in (p/'scenario').glob('*.json') if 'targets' in json.loads(f.read_text()));expected={t['id'] for t in scene['targets']}
rows=[json.loads(s) for s in (p/'rgb_frames.jsonl').read_text().splitlines()];events=[json.loads(s) for s in (p/'planning_decisions.jsonl').read_text().splitlines()]
windows=[{'goal_id':e['goal']['goal_id'],'arrival_mission_s':e['elapsed_wall'],'samples':{}} for e in events if e['event']=='result' and e['goal'].get('reason')=='marker_front' and e['goal'].get('succeeded')]
stats={str(mid):{'candidate_frames':0,'frames_at_least_14px':0,'centered_frames_at_least_14px':0,'max_short_edge_px':0.} for mid in expected};d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL);params=cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco,'DetectorParameters_create') else cv2.aruco.DetectorParameters();params.errorCorrectionRate=0.
v=cv2.VideoCapture(str(p/'robot_rgb.avi'));i=0
while True:
    ok,im=v.read()
    if not ok:break
    corners,ids,_=cv2.aruco.detectMarkers(im,d,parameters=params)
    elapsed=rows[i]['mission'].get('elapsed',0.) if i<len(rows) else 0.
    if ids is not None:
        for c,mid in zip(corners,ids.ravel()):
            if int(mid) not in expected:continue
            poly=c.reshape(4,2);edge=float(min(np.linalg.norm(poly-np.roll(poly,1,axis=0),axis=1)));center=float(poly.mean(0)[0]/im.shape[1]);s=stats[str(mid)];s['candidate_frames']+=1;s['frames_at_least_14px']+=int(edge>=14);s['centered_frames_at_least_14px']+=int(edge>=14 and abs(center-.5)<=.1)
            if edge>s['max_short_edge_px']:
                s['max_short_edge_px']=edge;cv2.imwrite(str(p/f'audit_best_marker_{mid}.png'),im)
            for w in windows:
                if w['arrival_mission_s']<=elapsed<=w['arrival_mission_s']+5:
                    t=w['samples'].setdefault(str(mid),{'detected_frames':0,'min_center_x':1.,'max_center_x':0.,'frames_at_least_14px':0,'centered_frames_at_least_14px':0});t['detected_frames']+=1;t['min_center_x']=min(t['min_center_x'],center);t['max_center_x']=max(t['max_center_x'],center);t['frames_at_least_14px']+=int(edge>=14);t['centered_frames_at_least_14px']+=int(edge>=14 and abs(center-.5)<=.1)
    i+=1
v.release();out={'frames_examined':i,'targets':stats,'approximate_arrival_windows':windows,'note':'Offline audit of recorded RGB only. Sub-14px ID candidates are untrusted. Arrival windows are approximate (mission-status sampling); depth, angle, and stationary conditions cannot be established from RGB alone. Ground truth IDs select report rows only; no navigation input.'};(p/'rgb_detection_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
