"""Local recording sessions, independent of ROS and robot control."""
import json,os,re,secrets,signal,subprocess,threading,time,zipfile
from pathlib import Path


class RecordingStore:
    def __init__(self,root):
        self.root=Path(root).expanduser().resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock();self.active=None;self.bag=None;self.error=None

    def directory(self,key):
        if not re.fullmatch(r'web_\d{8}T\d{6}_[0-9a-f]{8}',key):raise ValueError('Invalid session')
        path=self.root/key
        if path.is_symlink() or path.resolve().parent!=self.root or not path.is_dir():raise ValueError('Unknown session')
        return path

    def sessions(self):
        with self.lock:
            rows=[]
            for p in sorted(self.root.glob('web_*'),reverse=True):
                try:
                    d=self.directory(p.name);m=json.loads((d/'session.json').read_text());rows.append(m)
                except (ValueError,OSError):continue
            return rows

    def start(self,topics,raw=False):
        with self.lock:
            if self.active:raise ValueError('Recording already active')
            key=time.strftime('web_%Y%m%dT%H%M%S_')+secrets.token_hex(4);p=self.root/key;p.mkdir()
            self.active={'id':key,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'state':'recording','raw_bag':raw,'topics':topics,'samples':0}
            self.error=None
            if raw:
                log=(p/'rosbag.log').open('wb')
                try:self.bag=subprocess.Popen(['ros2','bag','record','-o',str(p/'bag'),*topics],stdout=log,stderr=log,start_new_session=True)
                except OSError:
                    self.active=None;raise
                finally:log.close()
            self._metadata();return dict(self.active)

    def _metadata(self):
        p=self.root/self.active['id']/'session.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(self.active,indent=2,ensure_ascii=False));tmp.replace(p)

    def sample(self,state,map_grid=None,camera=None):
        with self.lock:
            if not self.active:return
            p=self.root/self.active['id']
            if self.bag is not None and self.bag.poll() is not None:
                self.error='rosbag exited; see rosbag.log';self.active['bag_error']=self.error
            with (p/'telemetry.jsonl').open('a') as f:f.write(json.dumps(state,ensure_ascii=False,allow_nan=False)+'\n')
            if map_grid is not None:
                from .core import save_grid
                grid,res,origin=map_grid;save_grid(p,grid,res,origin)
            if camera:
                folder=p/'camera';folder.mkdir(exist_ok=True);(folder/f"{self.active['samples']:06d}.jpg").write_bytes(camera)
            (p/'latest_state.json').write_text(json.dumps(state,ensure_ascii=False,allow_nan=False))
            self.active['samples']+=1;self._metadata()

    def stop(self):
        with self.lock:
            if not self.active:raise ValueError('No active recording')
            if self.bag is not None:
                if self.bag.poll() is None:
                    os.killpg(self.bag.pid,signal.SIGINT)
                    try:self.bag.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(self.bag.pid,signal.SIGTERM);self.bag.wait(timeout=5)
                self.bag=None
            self.active.update(state='stopped',stopped_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            self._metadata();result=dict(self.active);self.active=None;return result

    def export(self,key):
        with self.lock:
            if self.active and self.active['id']==key:raise ValueError('Stop recording before download')
            path=self.directory(key);dest=self.root/(key+'.zip');tmp=dest.with_suffix('.zip.tmp')
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for p in sorted(path.rglob('*')):
                    if p.is_file() and not p.is_symlink() and path in p.resolve().parents:z.write(p,arcname=str(Path(key)/p.relative_to(path)))
            tmp.replace(dest);return dest
