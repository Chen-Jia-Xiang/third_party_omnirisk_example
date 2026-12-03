#!/usr/bin/env python3
"""Summarize an isolated replay without interpreting open-loop motion as avoidance success."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import rosbag


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path);args=ap.parse_args()
    metrics=[];references=[];health=[]
    with rosbag.Bag(str(args.directory/'results.bag')) as bag:
        for topic,msg,stamp in bag.read_messages():
            if topic.endswith('/metrics'):metrics.append(json.loads(msg.data))
            elif topic.endswith('/health'):health.append(json.loads(msg.data))
            elif topic=='/replay/reference':references.append(dict(t=stamp.to_sec(),flag=msg.trajectory_flag,
                goal=msg.trajectory_id,p=[msg.position.x,msg.position.y,msg.position.z]))
    intervals=[(1794471612.6,1794471613.9),(1794471619.1,1794471620.0),(1794471627.3,1794471628.2)]
    frames=[]
    for path in sorted((args.directory/'network').glob('*.npz')):
        with np.load(path) as f:
            frames.append(dict(stamp=float(f['stamp_ns'])/1e9,mask=int(np.count_nonzero(f['mask_input'])),
              installed=bool(f.get('trajectory_installed',False)),committed=bool(f.get('trajectory_committed',False))))
    result=dict(metrics_last=metrics[-1] if metrics else None,health_last=health[-1] if health else None,
       reference_count=len(references),flags=dict(Counter(r['flag'] for r in references)),
       aborts=[r for r in references if r['flag']==4],
       network_frames=len(frames),committed_frames=sum(f['committed'] for f in frames),
       reference_after_goal=next((r for r in references if r['goal']==1),None),
       throws=[dict(start=a,end=b,frames=[f for f in frames if a<=f['stamp']<=b],
                    references=dict(Counter(r['flag'] for r in references if a<=r['t']<=b))) for a,b in intervals])
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
