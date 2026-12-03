#!/usr/bin/env python3
"""Register LiDAR hits using acquisition-time mocap; never extrapolate stale poses."""
from collections import deque, Counter
from types import SimpleNamespace
import copy
import threading
import time
import numpy as np
import rospy
from scipy.spatial.transform import Rotation
from nav_msgs.msg import Odometry
from std_msgs.msg import Header
from sunray_omnirisk.livox import decode_custom, span_ns, timed_rows
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2 as pc
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from sunray_omnirisk.cloud import read_xyz, xyz_cloud
from sunray_omnirisk.geometry import interpolate_state, register_points, register_timed_points

def configured_scan_duration(input_type):
    duration=rospy.get_param('~scan_duration_s',None)
    if duration is None and input_type=='livox':
        rate_param=rospy.search_param('publish_freq')
        if rate_param is not None:
            rate=float(rospy.get_param(rate_param))
            if not 5.<=rate<=100.:raise ValueError('Livox publish_freq must be 5 to 100 Hz for scan assembly')
            duration=1./rate
    duration=.1 if duration is None else float(duration)
    if not .01<=duration<=.2:raise ValueError('invalid scan duration')
    return duration

class Registration:
    def __init__(self):
        self.lock=threading.Lock();self.history=deque(maxlen=300);self.pending=None
        self.last_cloud_stamp=0.;self.dropped=0;self.frames=0;self.reason='waiting';self.last_good=0.
        self.counts=Counter();self.timings=deque(maxlen=200)
        self.last_pose_gap=0.;self.max_observed_pose_gap=0.;self.registration_failures=0
        self.frame=rospy.get_param('~frame_id','uav1/sunray_local')
        self.sensor=rospy.get_param('~sensor_frame','uav1/sensor')
        self.offset=np.array(rospy.get_param('~sensor_offset',[0.,0.,0.]))
        self.rotation=Rotation.from_euler('xyz',rospy.get_param('~sensor_rotation_deg',[0.,0.,0.]),degrees=True)
        self.max_age=float(rospy.get_param('~max_age_s',.15))
        self.max_gap=float(rospy.get_param('~max_pose_gap_s',.05))
        self.stride=int(rospy.get_param('~point_stride',1))
        self.input_type=rospy.get_param('~input_type','pointcloud2')
        if self.input_type not in ('pointcloud2','livox'):raise ValueError('invalid cloud input_type')
        cloud_type=PointCloud2
        if self.input_type=='livox':
            from livox_ros_driver2.msg import CustomMsg
            cloud_type=rospy.AnyMsg
            self.livox_md5=CustomMsg._md5sum
        self.min_range=float(rospy.get_param('~min_range_m',.3))
        self.scan_duration=configured_scan_duration(self.input_type)
        self.scan_parts=[]
        if self.offset.shape!=(3,) or not np.all(np.isfinite(self.offset)):raise ValueError('invalid sensor_offset')
        if self.max_age<=0 or self.max_gap<=0 or self.stride<1:raise ValueError('invalid registration settings')
        self.cloud_pub=rospy.Publisher('perception/cloud_registered',PointCloud2,queue_size=1)
        self.pose_pub=rospy.Publisher('perception/cloud_odom',Odometry,queue_size=5)
        self.diag=rospy.Publisher('diagnostics',DiagnosticArray,queue_size=5)
        rospy.Subscriber('input/odom',Odometry,self.odom,queue_size=100,tcp_nodelay=True)
        rospy.Subscriber('input/cloud',cloud_type,self.raw_cloud if self.input_type=='livox' else self.cloud,queue_size=256 if self.input_type=='livox' else 1,buff_size=8*1024*1024,tcp_nodelay=True)
        rospy.Timer(rospy.Duration(.005),self.process)
        rospy.Timer(rospy.Duration(.5),self.report)

    def odom(self,m):
        p=m.pose.pose.position;q=m.pose.pose.orientation;v=m.twist.twist.linear;w=m.twist.twist.angular
        a=np.array([p.x,p.y,p.z]);b=np.array([q.x,q.y,q.z,q.w]);c=np.array([v.x,v.y,v.z]);d=np.array([w.x,w.y,w.z])
        if m.header.frame_id!=self.frame or not np.all(np.isfinite(np.r_[a,b,c,d])) or np.linalg.norm(b)<1e-6:return
        t=m.header.stamp.to_sec()
        if t<=0:return
        with self.lock:
            if self.history and t<self.history[-1][0]:self.history.clear();self.pending=None;self.scan_parts=[];self.last_cloud_stamp=0.
            if not self.history or t>self.history[-1][0]:
                if self.history:
                    self.last_pose_gap=t-self.history[-1][0]
                    self.max_observed_pose_gap=max(self.max_observed_pose_gap,self.last_pose_gap)
                    if self.last_pose_gap>self.max_gap:
                        rospy.logwarn_throttle(1., 'OmniRisk registration odom gap=%.1fms limit=%.1fms',1000*self.last_pose_gap,1000*self.max_gap)
                self.history.append((t,a,b/np.linalg.norm(b),c,d))

    def raw_cloud(self, raw):
        started=time.monotonic()
        try:
            connection=raw._connection_header or {}
            if connection.get('type')!='livox_ros_driver2/CustomMsg' or connection.get('md5sum')!=self.livox_md5:
                raise ValueError('unexpected Livox wire schema')
            seq,stamp,frame,timebase,points=decode_custom(raw._buff)
            header=Header(seq=seq,stamp=rospy.Time(stamp//1000000000,stamp%1000000000),frame_id=frame)
            self.cloud(SimpleNamespace(header=header,timebase=timebase,point_num=len(points),points=points))
        except (ValueError,TypeError) as exc:
            self.dropped+=1;self.counts['invalid_wire']+=1;self.reason=str(exc)
        finally:
            self.counts['received_packets']+=1
            self.decode_ms=(time.monotonic()-started)*1000

    def drop(self, kind):
        self.dropped+=1
        if hasattr(self,'counts'):self.counts[kind]+=1

    def cloud(self,m):
        t=m.header.stamp.to_sec()
        if self.input_type=='livox':
            if not len(m.points) or m.point_num!=len(m.points):
                self.reason='empty or invalid Livox scan';self.drop('invalid_input');return
            span=span_ns(m.points)*1e-9
            if span>.2 or abs(m.timebase*1e-9-t)>.001:
                self.reason='invalid Livox scan timing';self.drop('invalid_input');return
            t+=span
        with self.lock:
            if m.header.frame_id!=self.sensor or t<=self.last_cloud_stamp or t<=0:
                self.reason='invalid cloud frame/stamp';self.drop('invalid_input');return
            previous_end=self.last_cloud_stamp
            self.last_cloud_stamp=t
            if self.input_type=='livox':
                # MID360 CustomMsg can be a ~1 ms packet even when publish_freq=10.
                # Accumulate real acquisition times, never count packets as scans.
                if self.scan_parts and (m.header.stamp.to_sec()-previous_end>.02
                                        or len(self.scan_parts)>=512):
                    self.scan_parts=[];self.drop('scan_gap')
                self.scan_parts.append(m)
                # Complete driver scans jitter around the nominal publish period.
                # Accept a single near-period packet, but keep the full window
                # for legacy ~1 ms packets. Never change per-point timestamps.
                complete=(len(self.scan_parts)==1 and span>=.75*self.scan_duration)
                if not complete and t-self.scan_parts[0].header.stamp.to_sec()<self.scan_duration-.001:return
                if hasattr(self,'counts'):
                    self.counts['assembled_scans']+=1
                    self.counts['assembled_packets']+=len(self.scan_parts)
                m=self.scan_parts;self.scan_parts=[]
            if self.pending:self.drop('pending_overwrite')
            self.pending=(m,time.monotonic(),t)

    def process(self,_):
        with self.lock:
            if self.pending is None:return
            m,received,t=self.pending
            parts=m if self.input_type=='livox' else None
            if parts is not None:m=parts[0]
            age=rospy.Time.now().to_sec()-t
            if age<-.01 or age>self.max_age or time.monotonic()-received>self.max_age:
                self.pending=None;self.drop('expired');self.reason='cloud expired';return
            history=list(self.history)
            try: p,q,v,w=interpolate_state(history,t,self.max_gap)
            except ValueError as e:
                self.reason=str(e)
                rospy.logwarn_throttle(1., 'OmniRisk registration waiting: %s; cloud_age=%.1fms poses=%d',self.reason,1000*age,len(history))
                return
            self.pending=None
        started=time.monotonic()
        try:
            # Instantaneous scans have no per-point time. Nonzero offsets require a deskew adapter.
            if self.input_type=='livox':
                rows=timed_rows(parts,self.stride,self.min_range)
                transformed=register_timed_points(rows[:,:3],rows[:,3],
                                                 history,self.offset,self.rotation,self.max_gap)
            else:
                fields={f.name for f in m.fields}
                if 'time' in fields and any(abs(x[0])>1e-9 for x in pc.read_points(m,field_names=('time',),skip_nans=False)):
                    raise ValueError('timed scan requires upstream deskew; refusing instantaneous projection')
                pts=read_xyz(m)[::self.stride]
                transformed=register_points(pts,p,q,self.offset,self.rotation)
            header=copy.deepcopy(m.header);header.frame_id=self.frame
            if parts is not None:
                header.stamp=parts[-1].header.stamp+rospy.Duration(nsecs=span_ns(parts[-1].points))
            cloud=xyz_cloud(header,transformed)
            odom=Odometry();odom.header=header;odom.child_frame_id='uav1/base_link'
            odom.pose.pose.position.x,odom.pose.pose.position.y,odom.pose.pose.position.z=p
            odom.pose.pose.orientation.x,odom.pose.pose.orientation.y,odom.pose.pose.orientation.z,odom.pose.pose.orientation.w=q
            odom.twist.twist.linear.x,odom.twist.twist.linear.y,odom.twist.twist.linear.z=v
            odom.twist.twist.angular.x,odom.twist.twist.angular.y,odom.twist.twist.angular.z=w
            # Account for compute latency as well as queue age. Do not publish
            # an already-expired result just because it was fresh on entry.
            output_age=rospy.Time.now().to_sec()-t
            if output_age>self.max_age or output_age<-.01:
                self.drop('output_expired');self.reason='registered cloud expired';return
            self.timings.append(((started-received)*1000,(time.monotonic()-started)*1000,output_age*1000))
            self.pose_pub.publish(odom);self.cloud_pub.publish(cloud)
            self.frames+=1;self.last_good=time.monotonic();self.reason='registered'
        except (ValueError,TypeError) as e:
            self.drop('registration_failure');self.registration_failures+=1;self.reason=str(e)
            rospy.logwarn_throttle(1., 'OmniRisk registration rejected scan: %s; failures=%d',self.reason,self.registration_failures)

    def report(self,_):
        s=DiagnosticStatus(name='omnirisk/registration',level=0 if time.monotonic()-self.last_good<.3 else 2,message=self.reason)
        s.values=[KeyValue('frames',str(self.frames)),KeyValue('dropped',str(self.dropped)),
                  KeyValue('pose_gap_ms',str(1000*self.last_pose_gap)),
                  KeyValue('max_pose_gap_ms',str(1000*self.max_observed_pose_gap)),
                  KeyValue('registration_failures',str(self.registration_failures))]
        s.values.extend(KeyValue(k,str(self.counts[k])) for k in
                        ('received_packets','assembled_scans','assembled_packets','invalid_wire',
                         'invalid_input','scan_gap','pending_overwrite','expired',
                         'output_expired','registration_failure'))
        s.values.append(KeyValue('receive_callback_ms',str(getattr(self,'decode_ms',0.))))
        timings=np.asarray(list(self.timings))
        if len(timings):
            for i,key in enumerate(('queue_ms','compute_ms','output_age_ms')):
                for pct in (50,95):
                    s.values.append(KeyValue(key+'_p'+str(pct),str(np.percentile(timings[:,i],pct))))
        msg=DiagnosticArray();msg.header.stamp=rospy.Time.now();msg.status=[s];self.diag.publish(msg)

if __name__=='__main__':
    rospy.init_node('cloud_registration');Registration();rospy.spin()
