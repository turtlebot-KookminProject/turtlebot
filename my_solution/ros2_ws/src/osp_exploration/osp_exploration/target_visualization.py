"""Persistent map-frame target annotations, independent of mission scoring."""
import math
from visualization_msgs.msg import Marker,MarkerArray


def target_annotations(observations,captured_ids,stamp):
    result=MarkerArray()
    clear=Marker();clear.action=Marker.DELETEALL;result.markers.append(clear)
    for mid,m in sorted(observations.items()):
        if not all(math.isfinite(m[k]) for k in ('x','y','z')):continue
        status='CAPTURED' if mid in captured_ids else 'CONFIRMED' if m.get('confirmed',False) else 'SEEN'
        color=(.15,1.,.25) if mid in captured_ids else (.1,.85,1.) if m.get('confirmed',False) else (1.,.75,.1)
        for offset,kind in [(0,Marker.SPHERE),(1,Marker.TEXT_VIEW_FACING),(2,Marker.CYLINDER)]:
            marker=Marker();marker.header.frame_id='map';marker.header.stamp=stamp
            marker.ns=f'target_{mid}';marker.id=offset;marker.type=kind;marker.action=Marker.ADD
            marker.pose.position.x=m['x'];marker.pose.position.y=m['y'];marker.pose.orientation.w=1.
            marker.color.r,marker.color.g,marker.color.b=color
            marker.color.a=.35 if offset==2 else 1.
            marker.pose.position.z=.03 if offset==2 else .22 if offset==0 else .8
            if offset==0:marker.scale.x=marker.scale.y=marker.scale.z=.4
            elif offset==2:marker.scale.x=marker.scale.y=.85;marker.scale.z=.04
            else:
                marker.scale.z=.60
                marker.text=f"ID {mid} | {status}\nx={m['x']:+.2f}, y={m['y']:+.2f} m"
            result.markers.append(marker)
    return result
