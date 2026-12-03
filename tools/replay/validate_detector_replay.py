#!/usr/bin/env python3
"""Replay registered clouds into only the detector on an owned loopback master."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,help='Optional workspace with a specific devel build of dynfilter')
    parser.add_argument('--bag',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path(os.environ.get('OMNIRISK_LOG_DIR', Path(__file__).resolve().parents[2]/'logs')).expanduser().resolve()/'replay'/time.strftime('%Y%m%d-%H%M%S-detector'))
    parser.add_argument('--motion-confirm',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    port=11431
    with socket.socket() as probe:probe.bind(('127.0.0.1',port))
    os.environ.update(ROS_MASTER_URI='http://127.0.0.1:%d'%port,ROS_HOSTNAME='127.0.0.1',ROS_IP='127.0.0.1')
    processes=[]; files=[]
    def start(command,name):
        log=open(args.output/(name+'.log'),'w');files.append(log)
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(process);return process
    try:
        start(['roscore','-p',str(port)],'master')
        import rospy,rosbag,yaml
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2
        from m_detector.msg import TrackedObjectArray
        deadline=time.monotonic()+15
        while True:
            try:
                import rosgraph
                rosgraph.Master('/replay_probe').getPid();break
            except Exception:
                if time.monotonic()>deadline:raise
                time.sleep(.1)
        rospy.init_node('detector_validation',disable_signals=True)
        cfg=yaml.safe_load(args.config.read_text())['dyn_obj']
        cfg.update(points_topic='/audit/cloud',odom_topic='/audit/odom',out_file='',out_file_origin='',debug_publish=False)
        cfg['tracker'].update(tracks_topic='/audit/tracks',tentative_tracks_topic='/audit/tentative',
                              debug_print_detections=False,debug_association_rejects=False)
        if args.motion_confirm:
            cfg['tracker'].update(near_range_fast_confirm_hits=3,near_range_fast_confirm_min_displacement=.3,
                                  near_range_fast_confirm_min_path_efficiency=.8,near_range_fast_confirm_min_closing_speed=1.0)
        rospy.set_param('/dyn_obj',cfg)
        (args.output/'params.json').write_text(json.dumps(cfg,indent=2))
        track_bag=rosbag.Bag(str(args.output/'tracks.bag'),'w');files.append(track_bag)
        results=[];pending=threading.Event();last_stamp=[None]
        def receive(msg):
            track_bag.write('/replay/tracks',msg,msg.header.stamp)
            results.append(dict(stamp=msg.header.stamp.to_sec(),tracks=[dict(uid=x.track_uid,matched=x.matched,
              hits=x.total_hits,p=[x.position.x,x.position.y,x.position.z],v=[x.velocity.x,x.velocity.y,x.velocity.z]) for x in msg.tracks]))
            if msg.header.stamp.to_nsec()==last_stamp[0]:pending.set()
        sub=rospy.Subscriber('/audit/tracks',TrackedObjectArray,receive,queue_size=100)
        cp=rospy.Publisher('/audit/cloud',PointCloud2,queue_size=1)
        op=rospy.Publisher('/audit/odom',Odometry,queue_size=1)
        command = [str(args.root/'devel/lib/m_detector/dynfilter')] if args.root else ['rosrun','m_detector','dynfilter']
        detector=start(command+['__name:=audit_detector'],'detector')
        deadline=time.monotonic()+20
        while not(cp.get_num_connections() and op.get_num_connections()):
            if detector.poll() is not None or time.monotonic()>deadline:raise RuntimeError('detector not ready')
            time.sleep(.1)
        topics=['/uav1/omnirisk/perception/cloud_registered','/uav1/omnirisk/perception/cloud_odom']
        with rosbag.Bag(str(args.bag)) as bag:
            odom={m.header.stamp.to_nsec():m for _,m,_ in bag.read_messages(topics=[topics[1]])}
        sent=0;missing=0;timeouts=0
        with rosbag.Bag(str(args.bag)) as bag:
            for _,msg,_ in bag.read_messages(topics=[topics[0]]):
                stamp=msg.header.stamp.to_nsec()
                if stamp not in odom:missing+=1;continue
                pending.clear();last_stamp[0]=stamp
                op.publish(odom[stamp]);time.sleep(.003);cp.publish(msg);sent+=1
                if not pending.wait(2.):timeouts+=1
                if detector.poll() is not None:raise RuntimeError('detector exited')
        summary=dict(sent=sent,missing_odom=missing,timeouts=timeouts,received=len(results),
                     nonempty=sum(bool(x['tracks']) for x in results),
                     first_confirmations={str(uid):min(x['stamp'] for x in results if any(t['uid']==uid for t in x['tracks']))
                       for uid in {t['uid'] for x in results for t in x['tracks']}})
        (args.output/'results.json').write_text(json.dumps(results))
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)
        if not sent or len(results)!=sent or missing or timeouts:raise RuntimeError('incomplete replay; inspect summary')
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGINT)
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=5)
        for log in files:log.close()

if __name__=='__main__':main()
