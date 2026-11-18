#!/usr/bin/env python3
"""Temporary physics ball and GPU LiDAR probes; never edits delivered world."""
import json,os,re,signal,subprocess,tempfile,time,xml.etree.ElementTree as E
from pathlib import Path
R=Path(__file__).resolve().parents[1];out=R/'docs/validation';env=os.environ.copy();env['GZ_PARTITION']='kookmin_runtime_'+str(os.getpid())
tree=E.parse(R/'worlds/kookmin_track.sdf');w=tree.getroot().find('world')
probe=E.fromstring('''<model name="validation_ball"><pose>8 0.522 0.7 0 0 0</pose><link name="ball"><inertial><mass>0.1</mass><inertia><ixx>0.0004</ixx><iyy>0.0004</iyy><izz>0.0004</izz></inertia></inertial><collision name="sphere"><geometry><sphere><radius>0.1</radius></sphere></geometry></collision><visual name="sphere"><geometry><sphere><radius>0.1</radius></sphere></geometry></visual></link></model>''');w.append(probe)
w.append(E.fromstring('''<model name="validation_lidar"><static>true</static><pose>8 0.522 0.35 0 0 0</pose><link name="sensor"><sensor name="scan" type="gpu_lidar"><always_on>true</always_on><update_rate>5</update_rate><topic>/validation/scan</topic><lidar><scan><horizontal><samples>360</samples><resolution>1</resolution><min_angle>-3.14159265</min_angle><max_angle>3.14159265</max_angle></horizontal></scan><range><min>0.05</min><max>25</max><resolution>0.01</resolution></range></lidar></sensor></link></model>'''))
with tempfile.TemporaryDirectory(prefix='kookmin_runtime_') as tmp, (out/'runtime.log').open('w') as log:
 p=Path(tmp)/'probe.sdf';tree.write(p)
 proc=subprocess.Popen(['gz','sim','-s','-r','--headless-rendering','-v','4',str(p)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  time.sleep(7)
  scan=subprocess.run(['gz','topic','-e','-t','/validation/scan','-n','1'],env=env,capture_output=True,text=True,timeout=45);(out/'lidar_scan.txt').write_text(scan.stdout+scan.stderr)
  # Separate collision check from GPU startup / rendering throughput.
  os.killpg(proc.pid,signal.SIGINT)
  try:proc.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
  w.remove(w.find("model[@name='validation_lidar']"))
  for plugin in list(w.findall('plugin')):
   if plugin.get('name')=='gz::sim::systems::Sensors':w.remove(plugin)
  tree.write(p)
  env['GZ_PARTITION']+='_physics'
  proc=subprocess.Popen(['gz','sim','-s','-r','-v','4',str(p)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  time.sleep(5)
  pose=subprocess.run(['gz','topic','-e','-t','/world/kookmin_track/dynamic_pose/info','-n','1'],env=env,capture_output=True,text=True,timeout=20);(out/'dynamic_pose.txt').write_text(pose.stdout+pose.stderr)
  vals=[float(x) for x in re.findall(r'^ranges: (\S+)',scan.stdout,re.M)];hits=[x for x in vals if .05<x<25];z=re.search(r'name: "validation_ball".*?position \{.*?z: ([\d.eE+-]+)',pose.stdout,re.S)
  result={'lidar_samples':len(vals),'finite_hits':len(hits),'nearest_hit_m':min(hits) if hits else None,'settled_ball_center_z_m':float(z[1]) if z else None}
  result['passed']=len(vals)==360 and len(hits)>100 and z is not None and abs(float(z[1])-.1)<.01
  (out/'runtime.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));assert result['passed'],result
 finally:
  os.killpg(proc.pid,signal.SIGINT)
  try:proc.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)
