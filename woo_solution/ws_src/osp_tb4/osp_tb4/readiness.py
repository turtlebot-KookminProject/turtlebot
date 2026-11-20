"""Read-only lifecycle readiness; action endpoints also exist while inactive."""
import time
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState


NAVIGATION_NODES=('controller_server','planner_server','behavior_server',
                  'velocity_smoother','bt_navigator')  # collision_monitor removed from the stack 2026-11-20


class LifecycleReadiness:
    def __init__(self,node,names=NAVIGATION_NODES):
        self.clients={name:node.create_client(GetState,'/'+name+'/get_state') for name in names}
        self.states={name:None for name in names}
        self.pending={}
        self.enabled=True

    @property
    def ready(self):
        return bool(self.states) and all(v==State.PRIMARY_STATE_ACTIVE for v in self.states.values())

    def poll(self):
        if not self.enabled:return
        now=time.monotonic()
        for name,client in self.clients.items():
            previous=self.pending.get(name)
            if previous and now-previous[1]>3.:
                self.pending.pop(name,None)
                client.remove_pending_request(previous[0])
                previous[0].cancel()
            if name in self.pending or not client.service_is_ready():continue
            future=client.call_async(GetState.Request())
            self.pending[name]=(future,now)
            future.add_done_callback(lambda f,name=name:self.received(name,f))

    def received(self,name,future):
        if self.pending.get(name,(None,))[0] is not future:return
        self.pending.pop(name,None)
        try:self.states[name]=int(future.result().current_state.id)
        except Exception:self.states[name]=None
