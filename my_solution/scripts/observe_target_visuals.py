#!/usr/bin/env python3
"""Read-only RViz target evidence recorder. Does not publish goals or detections."""
import json,re,struct,subprocess,tempfile,time
from pathlib import Path
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker,MarkerArray
from PIL import Image


def capture_rviz(path):
    tree=subprocess.check_output(['xwininfo','-root','-tree'],text=True)
    match=re.search(r'(0x[0-9a-f]+) "[^"\n]* - RViz": \("rviz2" "rviz2"\)',tree)
    if not match:return False
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'window.xwd';subprocess.run(['xwd','-silent','-id',match[1],'-out',str(p)],check=True)
        data=p.read_bytes();h=struct.unpack('>25I',data[:100]);raw='BGR' if h[11]==24 else 'BGRX'
        im=Image.frombytes('RGB',(h[4],h[5]),data[h[0]+h[19]*12:],'raw',raw,h[12],1);im.save(path)
    return True


def main():
    rclpy.init();node=rclpy.create_node('target_visual_observer');state={};messages=[];seen=set();pending=[]
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(String,'mission/status',lambda m:state.update(json.loads(m.data)),qos)
    node.create_subscription(MarkerArray,'target_markers',messages.append,qos)
    start=time.monotonic();finished=None
    try:
        while time.monotonic()-start<720:
            rclpy.spin_once(node,timeout_sec=.1)
            if 'output_dir' not in state:continue
            out=Path(state['output_dir'])/'rviz_targets';out.mkdir(parents=True,exist_ok=True)
            for array in messages:
                labels=[m for m in array.markers if m.type==Marker.TEXT_VIEW_FACING and m.action==Marker.ADD]
                for m in labels:
                    stage=m.text.splitlines()[0];key=(m.ns,stage)
                    if key in seen:continue
                    seen.add(key);entry={'elapsed':state.get('elapsed'),'frame':m.header.frame_id,'namespace':m.ns,'label':m.text,'x':m.pose.position.x,'y':m.pose.position.y,'color_rgb':[m.color.r,m.color.g,m.color.b]}
                    with (out/'annotations.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
                    pending.append((time.monotonic()+1,out/(m.ns+'_'+('captured' if 'CAPTURED' in stage else 'confirmed' if 'CONFIRMED' in stage else 'seen')+'.png')))
                    print(json.dumps(entry),flush=True)
            messages.clear()
            for due,path in list(pending):
                if time.monotonic()>=due:
                    try:capture_rviz(path)
                    except Exception as exc:node.get_logger().warning(str(exc))
                    pending.remove((due,path))
            if state.get('state')=='FINISHED':
                if finished is None:finished=time.monotonic()
                if time.monotonic()-finished>3:break
    finally:node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
