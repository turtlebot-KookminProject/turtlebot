"""Bounded Nav2 query for otherwise rejected coverage hops; no motion commands."""
import math
import time
import numpy as np


class PlannerProbe:
    def __init__(self, parent):
        from rclpy.node import Node
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.action import ActionClient
        from nav2_msgs.action import ComputePathToPose
        self.action = ComputePathToPose
        self.node = Node('clearance_path_probe', context=parent.context, namespace=parent.get_namespace(),
                         use_global_arguments=False, enable_rosout=False, start_parameter_services=False)
        self.executor = SingleThreadedExecutor(context=parent.context)
        self.executor.add_node(self.node)
        self.client = ActionClient(self.node, self.action, 'compute_path_to_pose')

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()

    def __call__(self, start, goal):
        from action_msgs.msg import GoalStatus
        if not self.client.server_is_ready():
            return None
        req = self.action.Goal()
        req.goal.header.frame_id = 'map'
        req.goal.pose.position.x, req.goal.pose.position.y = goal
        yaw = math.atan2(goal[1]-start[1], goal[0]-start[0])
        req.goal.pose.orientation.z, req.goal.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        deadline = time.monotonic() + .12
        def wait(future):
            self.executor.spin_until_future_complete(future, timeout_sec=max(0., deadline-time.monotonic()))
            return future.result() if future.done() else None
        handle = wait(self.client.send_goal_async(req))
        if handle is None or not handle.accepted:
            return None
        reply = wait(handle.get_result_async())
        if reply is None:
            handle.cancel_goal_async()
            return None
        if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.error_code:
            return None
        path = reply.result.path
        if path.header.frame_id != 'map' or any(p.header.frame_id not in ('', 'map') for p in path.poses):
            return None
        return [(p.pose.position.x, p.pose.position.y) for p in path.poses]


def validate(path, start, goal, info, centres, cell, clearance):
    if path is None or len(path) < 2:
        return False, None, 'no_path'
    grid, res, (ox, oy, yaw) = info
    pts = np.asarray(path, float)
    if (not np.isfinite(pts).all() or np.linalg.norm(pts[0]-start) > 2*res or
            np.linalg.norm(pts[-1]-goal) > 2*res):
        return False, None, 'endpoint'
    pts = np.vstack([start, pts, goal])
    c,s = math.cos(yaw),math.sin(yaw)
    cells = (pts-[ox,oy]) @ np.array([[c,-s],[s,c]]) / res
    nearest = math.inf
    for a,b,ca,cb in zip(pts,pts[1:],cells,cells[1:]):
        # Split exactly at grid crossings: even a short incursion into unknown is rejected.
        ts = [0.,1.]
        for x,y in zip(ca,cb):
            if x != y:
                ts.extend((i-x)/(y-x) for i in range(math.floor(min(x,y))+1, math.ceil(max(x,y))))
        ts = np.unique(ts)
        ij = np.floor(ca + np.r_[ts,(ts[:-1]+ts[1:])/2][:,None]*(cb-ca)).astype(int)
        x,y = ij.T
        if (np.any(x<0) or np.any(y<0) or np.any(x>=grid.shape[1]) or np.any(y>=grid.shape[0]) or
                np.any(grid[y,x]<0) or np.any(grid[y,x]>=50)):
            return False, None, 'unknown_or_occupied'
        d = b-a
        offsets = centres-a
        u = np.clip((offsets @ d)/(d@d),0,1) if d@d else np.zeros(len(offsets))
        nearest = min(nearest,float(np.linalg.norm(offsets-u[:,None]*d,axis=1).min()))
    margin = nearest-cell/math.sqrt(2)
    return margin > clearance, margin, 'clear' if margin > clearance else 'raised'
