import zipfile,yaml,json,math,time
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
from scipy import ndimage,optimize
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path('docs/reviews/studio_slam_20261106/comparison');OUT.mkdir(parents=True,exist_ok=True)
def load(raw,cfg):
 a=np.array(Image.open(BytesIO(raw)));p=1-a.astype(np.float32)/255;occ=p>=cfg['occupied_thresh'];free=p<=cfg['free_thresh'];known=occ|free
 return dict(a=a,cfg=cfg,occ=occ,free=free,known=known)
def points(m,mask):
 rows,cols=np.nonzero(mask);r=m['cfg']['resolution'];xy=np.column_stack(((cols+.5)*r,(m['a'].shape[0]-rows-.5)*r));x,y,yaw=m['cfg']['origin'];c,s=np.cos(yaw),np.sin(yaw)
 return xy@np.array([[c,s],[-s,c]])+[x,y]
def transform(xy,t):
 x,y,yaw=t;c,s=np.cos(yaw),np.sin(yaw);return xy@np.array([[c,s],[-s,c]])+[x,y]
def inv(xy,t):
 x,y,yaw=t;c,s=np.cos(yaw),np.sin(yaw);return (xy-[x,y])@np.array([[c,-s],[s,c]])
def boundary(m):return m['occ']&~ndimage.binary_erosion(m['occ'],border_value=0)
def sample(p,n=1800):return p[np.linspace(0,len(p)-1,min(n,len(p))).astype(int)]
def fit(src,dst):
 a=sample(points(src,boundary(src)));b=sample(points(dst,boundary(dst)));ta=cKDTree(a);tb=cKDTree(b)
 def cost(t):
  d=tb.query(transform(a,t))[0];e=ta.query(inv(b,t))[0]
  return float((np.minimum(d,.75).mean()+np.minimum(e,.75).mean())/2)
 best=None
 for deg in (0,90,180,270):
  yaw=math.radians(deg);rot=transform(a,[0,0,yaw]);tr=(np.quantile(b,.5,axis=0)-np.quantile(rot,.5,axis=0))
  t=[*tr,yaw];bounds=[(tr[0]-3,tr[0]+3),(tr[1]-3,tr[1]+3),(yaw-.15,yaw+.15)]
  result=optimize.minimize(cost,t,method='Powell',bounds=bounds,options={'maxiter':45,'xtol':.0005,'ftol':.00001})
  print('fit',deg,result.fun,result.x.tolist(),flush=True)
  if best is None or result.fun<best.fun:best=result
 return best.x,best.fun
def classify(m,xy):
 loc=inv(xy,m['cfg']['origin']);cols=np.floor(loc[:,0]/m['cfg']['resolution']).astype(int);rows=m['a'].shape[0]-1-np.floor(loc[:,1]/m['cfg']['resolution']).astype(int)
 inside=(rows>=0)&(rows<m['a'].shape[0])&(cols>=0)&(cols<m['a'].shape[1]);v=np.full(len(xy),-1,np.int8)
 v[inside]=np.where(m['occ'][rows[inside],cols[inside]],1,np.where(m['free'][rows[inside],cols[inside]],0,-1));return v
def stats(ref,real,t,exclude_transform=None):
 def keep(xy):
  if exclude_transform is None:return np.ones(len(xy),bool)
  p=inv(xy,exclude_transform)
  return ~((p[:,0]>=.85)&(p[:,0]<7.7)&(p[:,1]>=-18.5)&(p[:,1]<-17.3))
 # t maps native physical map world into reference (our simulation map) world.
 ar=points(ref,boundary(ref));br=transform(points(real,boundary(real)),t)
 a=ar[(classify(real,inv(ar,t))>=0)&keep(ar)];b=br[(classify(ref,br)>=0)&keep(br)]
 d=cKDTree(b).query(a)[0];e=cKDTree(a).query(b)[0];v=np.r_[d,e]
 ao=points(ref,ref['occ']);bo=transform(points(real,real['occ']),t)
 ao=ao[(classify(real,inv(ao,t))>=0)&keep(ao)];bo=bo[(classify(ref,bo)>=0)&keep(bo)]
 da=cKDTree(bo).query(ao)[0];db=cKDTree(ao).query(bo)[0]
 f1={}
 for tol in [.05,.1,.2]:
  prec=float((db<=tol).mean());rec=float((da<=tol).mean());f1[str(tol)]={'precision':prec,'recall':rec,'f1':2*prec*rec/(prec+rec) if prec+rec else 0}
 # Use our map's footprint as evaluation grid, sample real map via inverse transform.
 h,w=ref['a'].shape;xy=points(ref,np.ones((h,w),bool));r=classify(ref,xy);s=classify(real,inv(xy,t));mut=(r>=0)&(s>=0)&keep(xy)
 tp=int(((r==1)&(s==1)&mut).sum());fp=int(((r==0)&(s==1)&mut).sum());fn=int(((r==1)&(s==0)&mut).sum());tn=int(((r==0)&(s==0)&mut).sum())
 return {'mutually_known_area_m2':float(mut.sum()*ref['cfg']['resolution']**2),'our_known_covered_fraction':float(mut.sum()/((r>=0)&keep(xy)).sum()),'free_iou':tn/(tn+fp+fn),'occupied_cell_f1':2*tp/(2*tp+fp+fn),'boundary_mean_m':float(v.mean()),'boundary_median_m':float(np.median(v)),'boundary_p95_m':float(np.quantile(v,.95)),'occupied_tolerance':f1,'confusion':{'tp':tp,'fp':fp,'fn':fn,'tn':tn},'boundary_samples':[len(a),len(b)]}
with zipfile.ZipFile('turtlebot4_studio_slam_20261106.zip') as z:
 real=load(z.read('maps/studio_final.pgm'),yaml.safe_load(z.read('maps/studio_final.yaml')))
 ref=load(z.read('comparison_inputs/simulation_map.pgm'),yaml.safe_load(z.read('comparison_inputs/simulation_map_unknown_preserved.yaml')))
 reg=json.loads(z.read('registration_bottom_anchored.json'));tx,ty,deg=reg['transform_xy_yaw_deg'];t0=np.array([tx,ty,math.radians(deg)])
 results={};fig,axes=plt.subplots(1,2,figsize=(14,5))
 for ax,run in zip(axes,['7664d8fe76ff','30861fe5e2cb']):
  p=Path('results')/run;ours=load((p/'map.pgm').read_bytes(),yaml.safe_load((p/'map.yaml').read_text()))
  t,cost=fit(ref,ours)
  real_t=np.r_[transform(t0[None,:2],t)[0],t0[2]+t[2]]
  metric=stats(ours,real,real_t);metric['zip_reference_to_our_map_xy_yaw_rad']=t.tolist();metric['physical_to_our_map_xy_yaw_rad']=real_t.tolist();metric['registration_clipped_chamfer_cost_m']=float(cost)
  metric['cabinet_region_excluded']=stats(ours,real,real_t,exclude_transform=t)
  metric['our_mission']=json.loads((p/'mission.json').read_text());results[run]=metric
  print('RESULT',run,json.dumps(metric),flush=True)
  for xy,color,label in [(points(ours,ours['occ']),'tab:blue','Our simulated SLAM'),(transform(points(real,real['occ']),real_t),'tab:orange','Physical SLAM aligned')]:
   ax.scatter(xy[:,0],xy[:,1],s=1,c=color,alpha=.6,label=label)
  a=points(ours,ours['known']);lo=a.min(axis=0)-.4;hi=a.max(axis=0)+.4;ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),title=run,xlabel='Our map X [m]',ylabel='Our map Y [m]');ax.set_aspect('equal');ax.legend(fontsize=7)
 fig.suptitle('Rigid alignment, scale=1. Orange/blue differences include model and SLAM differences.');fig.tight_layout();fig.savefig(OUT/'our_maps_vs_physical.png',dpi=170)
 (OUT/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
