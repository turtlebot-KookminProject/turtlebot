"""Bounded exact RGB-D pairing without assuming ROS callback arrival order."""
from collections import OrderedDict,deque


class ExactPairBuffer:
    def __init__(self,limit=10):
        self.limit=limit
        self.rgb=OrderedDict()
        self.depth=OrderedDict()
        self.done=deque(maxlen=limit*2)
        self.dropped=0

    def push(self,kind,key,message):
        if key in self.done:return None
        own,other=(self.rgb,self.depth) if kind=='rgb' else (self.depth,self.rgb)
        if key in other:
            match=other.pop(key)
            own.pop(key,None)
            self.done.append(key)
            return (message,match) if kind=='rgb' else (match,message)
        own[key]=message
        while len(own)>self.limit:
            own.popitem(last=False)
            self.dropped+=1
        return None
