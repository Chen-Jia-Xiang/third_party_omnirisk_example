#!/usr/bin/env python3
"""Observe the real hardware pipeline; never publishes goals or flight commands."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

import rospy
from diagnostic_msgs.msg import DiagnosticArray
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from m_detector.msg import TrackedObjectArray
from sunray_msgs.msg import UAVControlState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=15.)
    parser.add_argument('--output', default=Path(os.environ.get('OMNIRISK_LOG_DIR', Path(__file__).resolve().parents[2]/'logs')).expanduser().resolve()/'real_uav'/time.strftime('%Y%m%d-%H%M%S-chain')/'chain-check.json')
    args = parser.parse_args()
    if args.duration < 10:
        parser.error('duration must be at least 10 seconds')
    rospy.init_node('omnirisk_chain_check', anonymous=True)
    lock = threading.Lock()
    samples, latest, diagnostics = {}, {}, {}

    def receive(key, msg):
        now = time.monotonic()
        with lock:
            latest[key] = (now, msg)
            samples.setdefault(key, []).append(now)

    subscriptions = []
    for key, topic, kind in [
        ('odom', '/uav1/sunray/localization/local_odom_measured', Odometry),
        ('registered', '/uav1/omnirisk/perception/cloud_registered', PointCloud2),
        ('static', '/uav1/omnirisk/perception/static_cloud', PointCloud2),
        ('tracks', '/uav1/omnirisk/perception/tracks', TrackedObjectArray),
        ('health', '/uav1/omnirisk/health', String),
        ('metrics', '/uav1/omnirisk/metrics', String),
        ('control', '/uav1/sunray/uav_control/control_state', UAVControlState),
    ]:
        subscriptions.append(rospy.Subscriber(topic, kind, lambda m, k=key: receive(k, m), queue_size=10))

    def diagnostic(msg):
        with lock:
            for s in msg.status:
                diagnostics[s.name] = dict(level=s.level, message=s.message,
                                          values={v.key: v.value for v in s.values})
    subscriptions.append(rospy.Subscriber('/uav1/omnirisk/diagnostics', DiagnosticArray, diagnostic))
    deadline = time.monotonic()+args.duration
    while time.monotonic() < deadline and not rospy.is_shutdown():
        time.sleep(.1)
    with lock:
        now = time.monotonic()
        rates = {k: (len(v)-1)/(v[-1]-v[0]) if len(v)>1 else 0. for k,v in samples.items()}
        ages = {k: now-v[0] for k,v in latest.items()}
        decoded = {}
        for key in ('health', 'metrics'):
            try: decoded[key] = json.loads(latest[key][1].data)
            except (KeyError, ValueError): decoded[key] = {}
        inference = decoded['metrics'].get('rates', {})
        flowing = all(rates.get(k,0)>0 and ages.get(k,999)<.5 for k in ('odom','registered','static','tracks','health'))
        flowing = flowing and ages.get('metrics',999)<7 and inference.get('inference_completed',0)>0 and inference.get('trajectory_commit',0)>0
        flowing = flowing and decoded['health'].get('ready',False)
        report = dict(pipeline_flowing=bool(flowing), flight_accepted=False,
                      note='Data flow only. Does not validate extrinsics, obstacle detection accuracy, control or collision avoidance.',
                      rates_hz=rates, last_receive_age_s=ages, diagnostics=diagnostics, **decoded)
        if 'registered' in latest:
            m=latest['registered'][1]
            report['last_registered_points']=m.width*m.height
            report['registered_frame']=m.header.frame_id
            report['registered_stamp_age_s']=(rospy.Time.now()-m.header.stamp).to_sec()
        if 'control' in latest:
            s=latest['control'][1]
            report['control']=dict(odom_ready=s.odom_ready, manual_override=s.manual_override,
                                   armed=s.fcu_arm_state, state=s.control_state)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return 0 if flowing else 1


if __name__ == '__main__':
    raise SystemExit(main())
