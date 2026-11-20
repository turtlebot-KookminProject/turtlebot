#!/usr/bin/env python3
"""Finalize both sensor RGB and RViz recordings; report actual prior application."""
import argparse,json,time,subprocess,shutil
from pathlib import Path
import cv2
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--ffmpeg',default='/tmp/turtlebot_video_tools/ffmpeg');a=p.parse_args();run=a.run.resolve()
for _ in range(180):
    if (run/'rgb_recording_summary.json').exists() and (run/'full_drive_summary.json').exists():
        # GUI encoder releases its container just after writing summary.
        time.sleep(5);break
    time.sleep(5)
else:raise SystemExit('Recorder did not finish; original data preserved')
s=json.loads((run/'rgb_recording_summary.json').read_text());rows=[json.loads(x) for x in (run/'rgb_frames.jsonl').read_text().splitlines()];duration=rows[-1]['wall_elapsed']-rows[0]['wall_elapsed']+.1;factor=duration/(s['frames']/10)
validation=[]
for source,prefix,filters in [('robot_rgb.avi','robot_rgb',f'setpts=(PTS-STARTPTS)*{factor}'),('full_drive.webm','rviz','crop=720:640:720:0,setpts=PTS-STARTPTS')]:
    for speed in [1,4]:
        name=prefix+('_4x' if speed==4 else '')+'.mp4';vf=filters+(f',setpts=PTS/{speed}' if speed!=1 else '')+',fps=10'
        with (run/(name+'.encode.log')).open('w') as log:subprocess.run([a.ffmpeg,'-nostdin','-y','-i',str(run/source),'-vf',vf,'-c:v','libx264','-preset','ultrafast','-crf','20','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart','-an',str(run/name)],stdout=log,stderr=log,check=True)
        v=cv2.VideoCapture(str(run/name));count=int(v.get(cv2.CAP_PROP_FRAME_COUNT));fps=v.get(cv2.CAP_PROP_FPS);v.set(cv2.CAP_PROP_POS_FRAMES,max(0,int(count*.95)));ok,im=v.read();v.release();assert ok
        subprocess.run([a.ffmpeg,'-v','error','-i',str(run/name),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        validation.append({'file':name,'frames':count,'fps':fps,'duration_s':count/fps,'full_decode':True})
        if speed==1:cv2.imwrite(str(run/(prefix+'_preview.jpg')),im)
m=json.loads((run/'mission.json').read_text());events=[json.loads(x) for x in (run/'prior_alignment_events.jsonl').read_text().splitlines()] if (run/'prior_alignment_events.jsonl').exists() else [];applications=[e for e in events if e['event']=='prior_applied'];first=json.loads((run/'prior_application/first_application.json').read_text()) if (run/'prior_application/first_application.json').exists() else None
report={'mission':m,'prior_first_application':first,'application_count':len(applications),'withdrawal_count':sum(e['event']=='prior_withdrawn' for e in events),'videos':validation,'github_pushed':False,'prior_semantics':'Only fixed occupied walls imported after registration. Historical free space and furniture never imported; unseen interior remains unknown and live SLAM continues.'}
(run/'rollout_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');(run/'mp4_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
text=f"# {run.name}\n\n결과: {m['reason']} · {m['elapsed_seconds']:.2f}초 · 촬영 {m['captured']}/3\n\n[RViz](rviz.mp4) · [RViz 4배속](rviz_4x.mp4) · [로봇 RGB](robot_rgb.mp4) · [RGB 4배속](robot_rgb_4x.mp4)\n\n"
if first:
    reg=first['registration'];text+=f"사전 벽 지도 최초 적용: 임무 시작 {first['mission_elapsed_s']:.2f}초 후. 벽 일치율 {reg['inlier']:.1%}, 중앙 오차 {reg['median_m']:.4f}m, 연속 통과 {first['stable_observations']}회. 내부 관측 비율 {first['known_interior_fraction']:.1%}는 참고값이며 적용 기준이 아님.\n\n"
else:text+='이번 실행에서는 정합 조건을 통과하지 못해 사전 지도가 적용되지 않음.\n\n'
text+='정합 시도·적용·철회 이력: prior_alignment_events.jsonl. 적용 직전/직후 지도: prior_application/live_before 및 fused_after. 원래 SLAM은 계속 갱신하며 과거 실내 장애물·자유공간은 가져오지 않음.\n\n벽은 원본 실측 SLAM의 남측 단차를 보존해 구간별 직선 보정. 마커 위치는 새 seed로 변경. GitHub 푸시 없음.\n'
(run/'README.md').write_text(text)
root=Path(__file__).resolve().parents[1]
if (run/'map.yaml').exists():
    subprocess.run(['python3',str(root/'scripts/rollout_viewer.py'),str(run)],check=True)
    with (run/'README.md').open('a') as readme:
        readme.write('\n[대화형 주행 지도](rollout_map.html)\n')
subprocess.run(['python3',str(root/'scripts/organize_experiments.py'),'--refresh'],check=True)
print(json.dumps({'run':run.name,'elapsed':m['elapsed_seconds'],'captured':m['captured'],'prior_applied_at':first['mission_elapsed_s'] if first else None,'videos':validation}),flush=True)
