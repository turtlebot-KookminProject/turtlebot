#!/usr/bin/env python3
"""Record Gazebo/RViz, start a fresh mission, observe through its own deadline.

Run after run_mission.sh auto_start:=false, with ROS environment sourced.
Does not send navigation goals, teleop commands, or target ground truth.
"""
import ctypes as C
import base64,json,math,os,re,signal,subprocess,time,shutil,sys
import cv2
import numpy as np
cv2.setNumThreads(1)
from pathlib import Path
os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE','LOCALHOST')
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import Trigger
from nav2_msgs.action import NavigateToPose,Spin
from rclpy.action import ActionClient
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavigationPath
from rosgraph_msgs.msg import Clock


def arrange_windows():
    tree=subprocess.check_output(['xwininfo','-root','-tree'],text=True)
    gazebo=re.search(r'(0x[0-9a-f]+) "Gazebo Sim": \("gz-sim-gui"',tree)
    rviz=re.search(r'(0x[0-9a-f]+) "[^"\n]* - RViz": \("rviz2" "rviz2"\)',tree)
    if not gazebo or not rviz:return False
    x=C.CDLL('libX11.so.6');x.XOpenDisplay.restype=C.c_void_p;d=x.XOpenDisplay(None)
    x.XInternAtom.argtypes=[C.c_void_p,C.c_char_p,C.c_int];x.XInternAtom.restype=C.c_ulong
    x.XDefaultRootWindow.argtypes=[C.c_void_p];x.XDefaultRootWindow.restype=C.c_ulong
    class Data(C.Union):_fields_=[('b',C.c_char*20),('s',C.c_short*10),('l',C.c_long*5)]
    class Message(C.Structure):_fields_=[('type',C.c_int),('serial',C.c_ulong),('send_event',C.c_int),('display',C.c_void_p),('window',C.c_ulong),('message_type',C.c_ulong),('format',C.c_int),('data',Data)]
    class Event(C.Union):_fields_=[('client',Message),('pad',C.c_long*24)]
    x.XSendEvent.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_long,C.POINTER(Event)];x.XFlush.argtypes=[C.c_void_p];x.XCloseDisplay.argtypes=[C.c_void_p]
    root=x.XDefaultRootWindow(d)
    for window,left,width in [(int(gazebo[1],16),66,900),(int(rviz[1],16),975,930)]:
        for name,values in [(b'_NET_ACTIVE_WINDOW',[2,0,0,0,0]),(b'_NET_MOVERESIZE_WINDOW',[(2<<12)|(15<<8),left,80,width,800])]:
            event=Event();m=event.client;m.type=33;m.display=d;m.window=window;m.message_type=x.XInternAtom(d,name,0);m.format=32
            for i,v in enumerate(values):m.data.l[i]=v
            x.XSendEvent(d,root,False,(1<<20)|(1<<19),C.byref(event));x.XFlush(d)
    x.XCloseDisplay(d);return (int(gazebo[1],16),int(rviz[1],16))


attach = '--attach' in sys.argv
rclpy.init(args=[] if attach else None);node=rclpy.create_node('full_drive_recorder');state={};distance=[0.];last=[None];clocks=[]
peak_speed = {'linear_mps': 0., 'angular_radps': 0.}
qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
node.create_subscription(String,'mission/status',lambda m:state.update(json.loads(m.data)),qos)
def odom(m):
    p=m.pose.pose.position
    if last[0] is not None:distance[0]+=((p.x-last[0][0])**2+(p.y-last[0][1])**2)**.5
    last[0]=(p.x,p.y)
    if state.get('state') == 'RUNNING':
        twist = m.twist.twist
        peak_speed['linear_mps'] = max(peak_speed['linear_mps'], abs(twist.linear.x))
        peak_speed['angular_radps'] = max(peak_speed['angular_radps'], abs(twist.angular.z))
node.create_subscription(Odometry,'odom',odom,qos_profile_sensor_data)
last_path = []
def planned_path(msg):
    if not out or state.get('state') != 'RUNNING' or msg.header.frame_id != 'map':
        return
    points = [[round(p.pose.position.x, 3), round(p.pose.position.y, 3)] for p in msg.poses]
    if not points or points == last_path:
        return
    last_path[:] = points
    with (out/'navigation_paths.jsonl').open('a') as stream:
        stream.write(json.dumps({'time': state['elapsed'], 'points': points}) + '\n')
node.create_subscription(NavigationPath,'plan',planned_path,qos_profile_sensor_data)
last_live_map = 0.
def live_map(msg):
    global last_live_map
    now = time.monotonic()
    if not out or now - last_live_map < 1.:
        return
    info = msg.info
    cells = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
    raster = np.where(cells < 0, 205, np.where(cells >= 65, 0, 254)).astype(np.uint8)
    ok, encoded = cv2.imencode('.png', np.flipud(raster))
    if not ok:
        return
    p, q = info.origin.position, info.origin.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    payload = {'map': {'origin': [p.x, p.y, yaw], 'resolution': info.resolution},
               'width': info.width, 'height': info.height,
               'image': base64.b64encode(encoded).decode()}
    path = out/'live_map.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, separators=(',', ':')))
    temp.replace(path)
    last_live_map = now
node.create_subscription(OccupancyGrid,'map',live_map,qos)
node.create_subscription(Clock,'clock',lambda m:clocks.append((time.monotonic(),m.clock.sec+m.clock.nanosec/1e9)),10)
start_client=node.create_client(Trigger,'mission/start')
nav_ready=ActionClient(node,NavigateToPose,'navigate_to_pose');spin_ready=ActionClient(node,Spin,'spin')
validated=False;recorder=None;video_log=None;out=None;started=False;start_pending=None;next_attempt=0.;last_record=0.;finished_at=None;wall_start=time.monotonic()
try:
    while time.monotonic()-wall_start<720:
        rclpy.spin_once(node,timeout_sec=.1);now=time.monotonic()
        if state and recorder is None:
            windows=arrange_windows()
            if not windows:continue
            out=Path(state['output_dir']);out.mkdir(parents=True,exist_ok=True)
            if attach:
                if state['state']!='RUNNING':
                    raise RuntimeError('--attach requires an active mission')
                started=True
                for name in ('full_drive.webm','video_recorder.log','video_preview.png'):
                    previous=out/name
                    if previous.exists():previous.rename(out/f'pre_attach_{name}')
                history=out/'full_drive_observer.jsonl'
                if history.exists():
                    last_recorded=json.loads(history.read_text().splitlines()[-1])
                    distance[0]+=last_recorded['odometry_distance_m']
                (out/'rviz_recording_recovery.json').write_text(json.dumps({
                    'attached_at_mission_s':state['elapsed'],
                    'first_segment':'pre_attach_full_drive.webm',
                    'replacement_segment':'full_drive.webm',
                    'distance_note':'Distance includes prior observer total, with a gap between recordings.',
                },indent=2)+'\n')
            session=json.loads((Path(__file__).resolve().parents[1]/'results/.gazebo_session.json').read_text())
            if session.get('scenario_manifest'):
                scenario=out/'scenario';scenario.mkdir(exist_ok=True)
                manifest=Path(session['scenario_manifest']);world_path=Path(session['world_path'])
                shutil.copy2(manifest,scenario/manifest.name);shutil.copy2(world_path,scenario/world_path.name)
                manifest_data=json.loads(manifest.read_text())
                assets=world_path.parent/manifest_data['asset_directory']
                shutil.copytree(assets,scenario/assets.name,dirs_exist_ok=True)
                (scenario/'README.txt').write_text('Evaluation-only scene truth and immutable world snapshot. Not supplied to exploration or marker detection.\n')
            video_log=(out/'video_recorder.log').open('w')
            pipeline=['gst-launch-1.0','-e','compositor','name=mix','background=black','sink_0::xpos=0','sink_1::xpos=720','!',
                'video/x-raw,width=1440,height=640,framerate=10/1,format=I420,colorimetry=bt709','!','videoconvert','!','vp8enc','deadline=1','cpu-used=8','threads=2','target-bitrate=1800000',
                '!','webmmux','!','filesink',f'location={out/"full_drive.webm"}']
            for i,window in enumerate(windows):
                pipeline+=['ximagesrc',f'xid={window}','use-damage=false','show-pointer=false','!',
                    'video/x-raw,framerate=10/1','!','videoscale','!','video/x-raw,width=720,height=640','!','videoconvert','!','video/x-raw,format=I420,colorimetry=bt709','!','queue','!',f'mix.sink_{i}']
            recorder=subprocess.Popen(pipeline,stdout=video_log,stderr=subprocess.STDOUT)
            print(json.dumps({'event':'recording_started','output':str(out),'pid':recorder.pid}),flush=True)
            subprocess.run([str(Path(__file__).resolve().parent/'focus_robot.sh'),'--top'],stdout=video_log,stderr=subprocess.STDOUT,timeout=12)
            next_attempt=time.monotonic()+5
        if not started and now-wall_start>90:raise RuntimeError('SLAM/RGB/Nav2 readiness deadline exceeded; mission not started')
        if recorder and recorder.poll() is not None:raise RuntimeError('Video recorder exited early; see video_recorder.log')
        if recorder and not validated and now>=next_attempt:
            video=cv2.VideoCapture(str(out/'full_drive.webm'));okay=False;frame=None
            for _ in range(600):
                available,candidate=video.read()
                if not available:break
                # Verify rendered content in BOTH panes, beyond startup toolbars.
                left=candidate[100:450,40:450];right=candidate[100:450,1100:1400]
                if left.std()>8 and right.std()>8 and (left.mean(axis=2)>15).mean()>.5:
                    okay=True;frame=candidate;break
            video.release()
            if okay and frame.std()>5:
                cv2.imwrite(str(out/'video_preview.png'),frame);validated=True
                print(json.dumps({'event':'video_preview_verified','width':int(frame.shape[1]),'height':int(frame.shape[0])}),flush=True)
            else:
                next_attempt=now+2
                if now-wall_start>60:raise RuntimeError('Recording preview is missing or black; mission not started')
        if recorder and validated and not started and start_pending is None and now>=next_attempt and start_client.service_is_ready() and nav_ready.server_is_ready() and spin_ready.server_is_ready():
            start_pending=start_client.call_async(Trigger.Request());next_attempt=now+2
        if start_pending is not None and start_pending.done():
            response=start_pending.result();started=response.success
            print(json.dumps({'event':'mission_start','success':response.success,'message':response.message}),flush=True);start_pending=None
        if out and now-last_record>=5:
            record={'wall_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':dict(state),'odometry_distance_m':distance[0]}
            if len(clocks)>2:
                a=clocks[0];b=clocks[-1];record['rtf']=(b[1]-a[1])/(b[0]-a[0]);clocks[:]=[b]
            with (out/'full_drive_observer.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
            print(json.dumps(record,ensure_ascii=False),flush=True);last_record=now
        if started and state.get('state')=='FINISHED':
            if finished_at is None:finished_at=now
            if now-finished_at>3:break
    if out:
        summary={'status':state,'odometry_distance_m':distance[0],'video':'full_drive.webm','recording_wall_seconds':time.monotonic()-wall_start,'navigation_interventions':0,'odometry_peak_speed':peak_speed}
        (out/'full_drive_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False),flush=True)
finally:
    if recorder and recorder.poll() is None:
        recorder.send_signal(signal.SIGINT)
        try:recorder.wait(timeout=15)
        except subprocess.TimeoutExpired:recorder.terminate();recorder.wait(timeout=5)
    if video_log:video_log.close()
    node.destroy_node();rclpy.shutdown()
