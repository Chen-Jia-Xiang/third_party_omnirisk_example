#!/usr/bin/env python3
"""Measure published references, not candidate trajectory endpoints."""
import json
from pathlib import Path
import sys
import numpy as np
import rosbag

root=Path(sys.argv[1])
rows=[]; health=[]
with rosbag.Bag(str(root/'references.bag')) as bag:
    for topic,msg,t in bag.read_messages():
        if topic=='/replay/reference':
            rows.append([msg.header.stamp.to_sec()]+[getattr(getattr(msg,f),a) for f in ('position','velocity','acceleration') for a in 'xyz']+[msg.trajectory_flag])
        elif topic.endswith('/health'):
            health.append(json.loads(msg.data))
x=np.asarray(rows)
if not len(x): raise RuntimeError('No published references')
# Original capture interval begins at the user's start marker.
t=x[:,0]-1794465686.0041423
out={'count':len(x),'abort_count':int(np.sum(x[:,-1]==4)), 'tracking_fault_samples':sum(bool(h.get('reference_tracking_fault')) for h in health),
     'capture_dropped':max((h.get('capture_dropped',0) for h in health),default=0),
     'capture_failed':max((h.get('capture_failed',0) for h in health),default=0),
     'abort_times_from_start_s':t[x[:,-1]==4].tolist()}
for label,lo,hi in [('first',3.4,5.3),('second',5.7,7.7),('all',-1,20)]:
    a=x[(t>=lo)&(t<=hi)]
    if len(a)<2: continue
    d=a[:,1:4]-a[0,1:4]
    out[label]={'max_displacement_m':float(np.linalg.norm(d,axis=1).max()),
       'max_axis_displacement_m':np.max(np.abs(d),axis=0).tolist(),
       'max_speed_mps':float(np.linalg.norm(a[:,4:7],axis=1).max()),
       'max_acceleration_mps2':float(np.linalg.norm(a[:,7:10],axis=1).max()),
       'max_position_step_m':float(np.linalg.norm(np.diff(a[:,1:4],axis=0),axis=1).max()),
       'max_velocity_step_mps':float(np.linalg.norm(np.diff(a[:,4:7],axis=0),axis=1).max())}
np.save(root/'references.npy',x)
(root/'audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
