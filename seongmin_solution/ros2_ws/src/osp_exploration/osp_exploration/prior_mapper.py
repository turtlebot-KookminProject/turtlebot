"""Asynchronous wall registration and conservative planning-map fusion."""
import copy,json,math,time,hashlib,shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from ament_index_python.packages import get_package_share_directory
from .wall_prior import WallPrior,long_wall_points,grid_points
from .ros_utils import yaw_of,main_node
from .core import atomic_json,save_grid


class PriorMapper(Node):
    def __init__(self):
        super().__init__('prior_mapper')
        self.declare_parameter('prior_yaml',str(Path(get_package_share_directory('osp_exploration'))/'config/studio_wall_prior.yaml'))
        self.declare_parameter('yaw_hint','')
        text=self.get_parameter('yaw_hint').value;self.hint=float(text) if text else None
        self.prior_path=Path(self.get_parameter('prior_yaml').value);self.prior=WallPrior(self.prior_path);self.mission_elapsed=0.;self.state_received=time.monotonic();self.first_applied=None;self.fused=None;self.pending_events=[];self.last_attempt=None;self.live=None;self.live_pts=None;self.running=False;self.run_id='';self.output=None
        self.reg=None;self.candidates=deque(maxlen=3);self.stable=0;self.bad_evals=0;self.last_eval_inlier=0.;self.coverage=0.;self.last_job=-math.inf;self.future=None;self.latest={'ok':False,'reason':'Waiting for wall observations'}
        self.pool=ThreadPoolExecutor(max_workers=1);q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub=self.create_publisher(OccupancyGrid,'/map',q);self.status=self.create_publisher(String,'/prior/status',q)
        self.create_subscription(OccupancyGrid,'/slam/live_map',self.on_map,q)
        self.create_subscription(String,'/mission/status',self.on_state,q)
        self.create_timer(1.,self.tick)

    def on_state(self,msg):
        s=json.loads(msg.data);self.mission_elapsed=s.get('elapsed',0.);self.state_received=time.monotonic();self.running=s['state']=='RUNNING';self.run_id=s['run_id'];self.output=Path(s['output_dir']) if s.get('output_dir') else None

    def on_map(self,msg):
        self.live=msg;self.publish_map()

    def publish_map(self):
        if self.live is None:return
        msg=self.live
        if self.reg is not None:
            g=np.asarray(msg.data,np.int16).reshape(msg.info.height,msg.info.width);o=msg.info.origin
            fused,origin,self.coverage=self.prior.fuse(g,msg.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),self.reg)
            msg=copy.deepcopy(msg);msg.info.width=fused.shape[1];msg.info.height=fused.shape[0];msg.info.origin.position.x=origin[0];msg.info.origin.position.y=origin[1];msg.info.origin.orientation.x=0.;msg.info.origin.orientation.y=0.;msg.info.origin.orientation.z=0.;msg.info.origin.orientation.w=1.;msg.data=fused.ravel().tolist()
        self.fused=msg
        self.pub.publish(msg)

    def tick(self):
        now=self.get_clock().now().nanoseconds/1e9
        if self.future is not None and self.future.done():
            try:self.latest=self.future.result()
            except Exception as exc:self.latest={'ok':False,'reason':str(exc)}
            self.future=None
            current_eval=self.prior.evaluate(self.live_pts,self.reg) if (self.reg is not None and self.live_pts is not None) else None
            self.last_attempt={'mission_elapsed_s':self.elapsed(),'ros_time_s':now,'registration':copy.deepcopy(self.latest)}
            if current_eval is not None:
                self.last_attempt['locked_evaluation']=current_eval
                self.last_eval_inlier=float(current_eval['inlier'])
            self.pending_events.append(dict(self.last_attempt,event='registration_attempt'))
            updated_lock=False
            if self.latest.get('ok'):
                if not all(self.prior.agree(candidate,self.latest) for candidate in self.candidates):
                    self.candidates.clear()
                self.candidates.append(self.latest)
                self.stable=len(self.candidates)
                if self.stable==3:
                    was_locked=self.reg is not None
                    if not was_locked:
                        self.reg=self.blend_registration(snap=True)
                        self.bad_evals=0;updated_lock=True
                        self.pending_events.append({'event':'prior_applied','mission_elapsed_s':self.elapsed(),
                            'ros_time_s':now,'registration':copy.deepcopy(self.reg),
                            'stable_observations':self.stable})
                        self.get_logger().info('Wall prior locked after three consistent registrations.')
                        self.publish_map()
                    else:
                        avg_yaw=math.atan2(sum(math.sin(c['yaw']) for c in self.candidates),
                                           sum(math.cos(c['yaw']) for c in self.candidates))
                        avg_t=np.mean([c['t'] for c in self.candidates],axis=0)
                        delta_t=float(np.linalg.norm(avg_t-np.asarray(self.reg['t'],float)))
                        delta_yaw=abs(math.atan2(math.sin(avg_yaw-self.reg['yaw']),math.cos(avg_yaw-self.reg['yaw'])))
                        large_shift=delta_yaw>math.radians(15.) or delta_t>1.5
                        if not large_shift:
                            self.reg=self.blend_registration(snap=False)
                            self.bad_evals=0;updated_lock=True
                            self.pending_events.append({'event':'prior_adjusted','mission_elapsed_s':self.elapsed(),
                                'ros_time_s':now,'registration':copy.deepcopy(self.reg),
                                'stable_observations':self.stable})
                            self.publish_map()
                        else:
                            new_inlier=float(self.latest.get('inlier',0.))
                            new_cells=int(self.latest.get('wall_cells',0))
                            new_amb=float(self.latest.get('ambiguity_ratio',0.))
                            prev_cells=int(self.reg.get('wall_cells',0))
                            relock_justified=(
                                (current_eval is not None and (
                                    current_eval['inlier']<.55 or
                                    current_eval['contained']<.75 or
                                    new_inlier>=current_eval['inlier']+.08 or
                                    (new_inlier>=current_eval['inlier']-.02 and new_amb>=1.12 and new_cells>=max(220,int(prev_cells*1.25)))
                                )) or
                                (current_eval is None and new_cells>=220 and new_amb>=1.08)
                            )
                            if relock_justified:
                                self.reg=self.blend_registration(snap=True)
                                self.bad_evals=0;updated_lock=True
                                self.pending_events.append({'event':'prior_relocked','mission_elapsed_s':self.elapsed(),
                                    'ros_time_s':now,'registration':copy.deepcopy(self.reg),
                                    'stable_observations':self.stable,'delta_t_m':delta_t,
                                    'delta_yaw_deg':math.degrees(delta_yaw),'previous_evaluation':current_eval})
                                self.get_logger().warning(f'Wall prior relocked cleanly (delta_t={delta_t:.2f}m, delta_yaw={math.degrees(delta_yaw):.1f}deg).')
                                self.publish_map()
            else:
                self.candidates.clear()
                self.stable=0
            if updated_lock and self.reg is not None:
                self.last_eval_inlier=float(self.reg.get('inlier',0.))
            if self.reg is not None and not updated_lock and current_eval is not None:
                if current_eval['inlier']<.45 or current_eval['contained']<.70:
                    self.bad_evals+=1
                    if self.bad_evals>=3:
                        self.reg=None;self.bad_evals=0;self.last_eval_inlier=0.;self.coverage=0.
                        self.pending_events.append({'event':'prior_withdrawn','mission_elapsed_s':self.elapsed(),
                            'ros_time_s':now,'evaluation':current_eval})
                        self.get_logger().warning('Withdrawing misaligned wall prior after 3 inconsistent live wall evaluations.')
                        self.publish_map()
                else:
                    self.bad_evals=0
        job_interval=25. if (self.reg is not None and self.bad_evals==0 and self.last_eval_inlier>=.70) else 5.
        if self.running and self.live is not None and self.future is None and now-self.last_job>=job_interval:
            m=self.live;o=m.info.origin;grid=np.asarray(m.data,np.int16).reshape(m.info.height,m.info.width)
            pts,axes=long_wall_points(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)))
            self.live_pts=pts
            self.future=self.pool.submit(self.prior.register,pts,axes,self.hint,grid_points(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation))));self.last_job=now
        data={'run_id':self.run_id,'locked':self.reg is not None,'stable_observations':self.stable,'required_observations':3,'known_interior_fraction':self.coverage,'registration':self.latest,'applied_registration':self.reg,'source':'wall-only prior; unseen interior remains unknown','heading_hint_rad':self.hint,'mission_elapsed_s':self.elapsed(),'first_applied':self.first_applied}
        self.status.publish(String(data=json.dumps(data)))
        if self.running and self.output:
            try:
                for event in self.pending_events:
                    if event['event']=='prior_applied' and self.first_applied is None:
                        self.first_applied=dict(event,known_interior_fraction=self.coverage,prior_yaml=str(self.prior_path),prior_yaml_sha256=hashlib.sha256(self.prior_path.read_bytes()).hexdigest(),method='FFT coarse rotation/translation + trimmed ICP; 3 consistent accepted registrations; import occupied fixed walls only into /map, live SLAM continues on /slam/live_map')
                        d=self.output/'prior_application';d.mkdir(exist_ok=True)
                        shutil.copy2(self.prior_path,d/self.prior_path.name)
                        import yaml
                        prior_meta=yaml.safe_load(self.prior_path.read_text());shutil.copy2(self.prior_path.parent/prior_meta['image'],d/prior_meta['image'])
                        self.first_applied['thresholds']={'min_wall_cells':120,'nonparallel_axes':2,'min_inlier_fraction':.65,'max_median_error_m':.1,'min_ambiguity_ratio':1.08 if self.hint is None else 1.03,'min_contained_fraction':.85,'consecutive_accepts':3,'max_translation_change_m':.25,'max_yaw_change_deg':3}
                        self.first_applied['source_map_sha256']=prior_meta.get('source_map_sha256')
                        for name,msg in [('live_before',self.live),('fused_after',self.fused)]:
                            if msg is not None:
                                o=msg.info.origin;save_grid(d/name,np.asarray(msg.data).reshape(msg.info.height,msg.info.width),msg.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)))
                        atomic_json(d/'first_application.json',self.first_applied)
                    with (self.output/'prior_alignment_events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                self.pending_events=[];data['first_applied']=self.first_applied
                atomic_json(self.output/'prior_alignment.json',data)
            except OSError as exc:self.get_logger().warning(str(exc))

    def blend_registration(self, snap=False):
        yaw=math.atan2(sum(math.sin(c['yaw']) for c in self.candidates),
                       sum(math.cos(c['yaw']) for c in self.candidates))
        translation=np.mean([c['t'] for c in self.candidates],axis=0)
        if self.reg is not None and not snap:
            previous=np.asarray(self.reg['t'])
            delta=translation-previous
            distance=np.linalg.norm(delta)
            if distance:
                translation=previous+delta*min(.25,.10/distance)
            difference=yaw-self.reg['yaw']
            delta_yaw=math.atan2(math.sin(difference),math.cos(difference))
            limit=math.radians(.5)
            yaw=self.reg['yaw']+max(-limit,min(limit,.25*delta_yaw))
        cosine,sine=math.cos(yaw),math.sin(yaw)
        return dict(self.latest,yaw=yaw,t=translation.tolist(),R=[[cosine,-sine],[sine,cosine]])

    def elapsed(self):return self.mission_elapsed+(time.monotonic()-self.state_received if self.running else 0.)

    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)


def main():main_node(PriorMapper)
