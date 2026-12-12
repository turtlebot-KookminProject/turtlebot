import json, math, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from pathlib import Path
mpl.rcParams.update({'font.family':'NanumGothic','font.size':11,'axes.unicode_minus':False,'text.color':'#112b42'})
fig,axes=plt.subplots(1,2,figsize=(10.2,8.6))
fig.subplots_adjust(left=.08,right=.97,wspace=.15,top=.80,bottom=.15)
fig.text(.07,.935,'도크 출발 주행 비교',fontsize=21,weight='bold')
fig.text(.07,.886,'2026. 12. 12.    /    같은 마커 배치    /    출발 시 LiDAR 정합 기준 방향 차이 약 1°',color='#526579')
for ax,run,title,col in zip(axes,['20261212_124250','20261212_125233'],['FIELD7','clean_rp40'],['#345880','#008477']):
 p=Path.home()/'tb4_demo/runs'/run
 q=json.load(open(p/'trail.json'));m=json.load(open(p/'mission.json'))
 l=[0];total=0;seen=0;back=[];seg=[]
 for i,(a,b) in enumerate(zip(q,q[1:])):
  ds=math.dist(a,b);total+=ds;l.append(total);seg.append([a,b])
  if any(math.dist(b,x)<.5 and total-y>2 for x,y in zip(q,l)):
   seen+=ds;back.append([a,b])
 ax.set_title(f'{title}    {total:.2f} m   /   재방문 {seen/total:.1%}',loc='left',pad=10,fontsize=13,weight='bold',color=col)
 ax.set(xlim=(-1.8,12.2),ylim=(-3.2,16.2),aspect='equal',xlabel='x (m)')
 ax.set_axisbelow(True);ax.grid(color='#e3eaf0');ax.tick_params(colors='#6b7884',length=0,pad=5)
 for s in ax.spines.values():s.set_visible(False)
 ax.add_collection(LineCollection(seg,colors=col,linewidths=2.4,capstyle='round'))
 ax.add_collection(LineCollection(back,colors='#e14e26',linewidths=4.2,capstyle='round'))
 ax.scatter(0,0,s=70,c='#14283d',zorder=4,edgecolors='white')
 ax.annotate('출발',(0,0),xytext=(-13,-17),textcoords='offset points',fontsize=10)
 ax.scatter(*q[-1],marker='s',s=70,c=col,zorder=5,edgecolors='white')
 for t in m['targets']:
  x,y=t['x'],t['y'];ax.scatter(x,y,marker='*',s=155,c='#bf8200',zorder=4,edgecolors='white')
  ax.annotate(str(t['id']),(x,y),xytext=(-9,10),textcoords='offset points',weight='bold')
axes[0].set_ylabel('y (m)')
fig.text(.07,.079,'● 출발     ■ 종료     ★ 확정 마커',fontsize=11)
fig.text(.07,.037,'주황색은 2 m 이상 이동한 뒤 이전 궤적의 0.5 m 이내로 돌아온 구간입니다. 좌표는 각 회차의 지도 기준입니다.',fontsize=10,color='#526579')
fig.savefig('routes.png',dpi=135)
