#!/usr/bin/env python3
"""Read-only evaluation of completed runs; never used by the driving policy."""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np
cv2.setNumThreads(1)
def inspect(p):
    mission=json.loads((p/'mission.json').read_text());observer=json.loads((p/'full_drive_summary.json').read_text())
    scene=next(json.loads(f.read_text()) for f in (p/'scenario').glob('*.json') if 'targets' in json.loads(f.read_text()))
    expected={t['id'] for t in scene['targets']};captures=[]
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    params=cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco,'DetectorParameters_create') else cv2.aruco.DetectorParameters();params.errorCorrectionRate=0.
    for f in sorted((p/'captures').glob('marker_*.json')):
        meta=json.loads(f.read_text());image=p/'captures'/f'marker_{meta["id"]}_rgb.png';im=cv2.imread(str(image));assert im is not None
        corners,ids,_=cv2.aruco.detectMarkers(im,dictionary,parameters=params)
        matches=[] if ids is None else [c.reshape(4,2) for c,i in zip(corners,ids.ravel()) if i==meta['id']]
        assert matches,f'{p.name}: captured ID not independently decodable: {meta["id"]}'
        poly=matches[0];h,w=im.shape[:2];q=meta['quality'];edge=float(min(np.linalg.norm(poly-np.roll(poly,1,axis=0),axis=1)))
        valid=(meta['run_id']==mission['run_id'] and meta['id'] in expected and edge>=14 and abs(poly.mean(0)[0]/w-.5)<=.1
               and np.all(poly>4) and np.all(poly[:,0]<w-4) and np.all(poly[:,1]<h-4)
               and .55<q['distance_m']<1.6 and q['frontal_angle_deg']<=15 and q['linear_speed_mps']<.015
               and abs(q['angular_speed_radps'])<.03 and q['stationary_seconds']>=.75)
        assert valid,f'Invalid capture: {image}'
        captures.append({'id':meta['id'],'image':str(image),'short_edge_px':edge,'quality':q})
    prior=json.loads((p/'prior_application/first_application.json').read_text()) if (p/'prior_application/first_application.json').exists() else None
    events=[json.loads(s) for s in (p/'planning_decisions.jsonl').read_text().splitlines()]
    return {'scenario_summary':{'seed':scene['seed'],'marker_seed':scene.get('marker_seed'),'spawn_seed':scene.get('spawn_seed'),'spawn_world_xy_yaw':scene['spawn_world_xy_yaw'],'marker_sizes_cm':{str(t['id']):t['marker_size_m']*100 for t in scene['targets']}},'run':p.name,'scene':scene,'elapsed_s':mission['elapsed_seconds'],'reason':mission['reason'],'found':mission['found'],'captured':mission['captured'],'distance_m':observer['odometry_distance_m'],'expected_ids':sorted(expected),'verified_captures':captures,'all_expected_captured':{c['id'] for c in captures}==expected,'prior_applied_s':prior['mission_elapsed_s'] if prior else None,'camera_search_transition':[e for e in events if e['event']=='camera_search_started'],'deferred_view_completions':sum(e['event']=='view_observed_after_arrival' for e in events),'view_observation_timeouts':sum(e['event']=='view_observation_timeout' for e in events),'successful_search_view_arrivals':sum(e['event']=='result' and bool(e['goal'].get('search_view')) and e['goal'].get('succeeded',False) for e in events)}
p=argparse.ArgumentParser();p.add_argument('runs',type=Path,nargs='+');a=p.parse_args();reports=[inspect(x.resolve()) for x in a.runs];first=reports[0]['scene'];same=all(r.pop('scene')==first for r in reports)
out={'same_scene_manifest':same,'runs':reports,'note':'Read-only post-run validation. Actual capture PNGs independently decoded with errorCorrectionRate=0; numerical quality metadata checked against unchanged thresholds. Scenes may differ: consult same_scene_manifest and seeds before attributing differences to policy. These individual trials are not a randomized success-rate study.'}
path=a.runs[-1]/'comparison_report.json';path.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print(json.dumps(out,ensure_ascii=False,indent=2))
