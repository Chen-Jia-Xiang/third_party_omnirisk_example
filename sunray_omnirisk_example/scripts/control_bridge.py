#!/usr/bin/env python3
"""Exclusive mission gate. Loss of data/control latches stop until a fresh goal."""
import copy
import json
import math
import time
import threading
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from sunray_msgs.msg import UAVControlCMD, UAVControlState
from sunray_msgs.srv import Hover
from std_srvs.srv import Trigger, TriggerResponse
from m_detector.msg import TrackedObjectArray
import sys
from pathlib import Path
import rospkg
pkg=Path(rospkg.RosPack().get_path('sunray_omnirisk_example'))
sys.path.insert(0,str(pkg.parent/'omnirisk' if (pkg.parent/'omnirisk').is_dir() else pkg/'omnirisk'))
from control_msg import PositionCommand

class Bridge:
    def __init__(self):
        self.lock=threading.RLock();self.goal_id=0;self.active=False;self.state=None;self.state_at=0.;self.health={};self.health_at=0.
        self.ages={};self.started=0.;self.command_at=0.;self.accepted=0;self.rejected=0;self.reason='waiting for takeoff and goal'
        self.frame=rospy.get_param('~frame_id','uav1/sunray_local')
        self.odom_timeout_s=float(rospy.get_param('~odom_timeout_s',.25))
        if not 0 < self.odom_timeout_s <= .3:
            raise ValueError('odom_timeout_s must be in (0, 0.3] seconds')
        self.cloud_timeout_s=float(rospy.get_param('~cloud_timeout_s',.5))
        if not 0 < self.cloud_timeout_s <= .6:
            raise ValueError('cloud_timeout_s must be in (0, 0.6] seconds')
        self.goal_pub=rospy.Publisher('policy_goal',PoseStamped,queue_size=1)
        self.pub=rospy.Publisher('/uav1/sunray/uav_control/control_cmd',UAVControlCMD,queue_size=1)
        self.diag=rospy.Publisher('diagnostics',DiagnosticArray,queue_size=5)
        rospy.Service('end_mission',Trigger,self.end_mission)
        self.hover=rospy.ServiceProxy('/uav1/sunray/uav_control/hover',Hover)
        rospy.Subscriber('/uav1/sunray/uav_control/control_state',UAVControlState,self.control,queue_size=1,tcp_nodelay=True)
        rospy.Subscriber('health',String,self.status,queue_size=1,tcp_nodelay=True)
        rospy.Subscriber('input/odom',Odometry,lambda m:self.observe('odom',m),queue_size=1,tcp_nodelay=True)
        rospy.Subscriber('perception/cloud_registered',PointCloud2,lambda m:self.observe('cloud',m),queue_size=1,tcp_nodelay=True,buff_size=8*1024*1024)
        rospy.Subscriber('perception/tracks',TrackedObjectArray,lambda m:self.observe('tracks',m),queue_size=1,tcp_nodelay=True)
        rospy.Subscriber('reference',PositionCommand,self.command,queue_size=1,tcp_nodelay=True)
        rospy.Subscriber('goal',PoseStamped,self.goal,queue_size=1,tcp_nodelay=True)
        rospy.Timer(rospy.Duration(.02),self.watchdog)
        rospy.Timer(rospy.Duration(.5),self.report)

    def end_mission(self,_):
        # Explicitly relinquish planning ownership before a land action. A hover
        # request here could race with and cancel that action.
        with self.lock:
            self.active=False
            self.reason='mission ended: control released'
        return TriggerResponse(True,self.reason)

    def observe(self,key,msg):
        with self.lock:self.ages[key]=(msg.header.stamp.to_sec(),time.monotonic())
    def control(self,m):
        with self.lock:
            self.state=m;self.state_at=time.monotonic()
            # Relinquish immediately on manual takeover. Do not issue a hover
            # service that could compete with the pilot's mode change.
            if self.active and (m.manual_override or not m.fcu_arm_state or
                                m.control_state not in (m.HOVER,m.MOVE)):
                self.active=False;self.reason='manual takeover or control released; fresh goal required'
    def status(self,m):
        try:
            with self.lock:self.health=json.loads(m.data);self.health_at=time.monotonic()
        except ValueError:pass

    def input_snapshot(self):
        now=time.monotonic();rosnow=rospy.Time.now().to_sec()
        values={'control_age_ms':1000*(now-self.state_at),
                'health_age_ms':1000*(now-self.health_at),
                'reference_age_ms':1000*(now-self.command_at),
                'mode':self.health.get('mode','unknown')}
        for key,limit in [('odom',self.odom_timeout_s),('cloud',self.cloud_timeout_s),('tracks',.6)]:
            stamp,arrival=self.ages.get(key,(rosnow-999,now-999))
            values[key+'_stamp_ms']=1000*(rosnow-stamp)
            values[key+'_arrival_ms']=1000*(now-arrival)
            values[key+'_limit_ms']=1000*limit
        return values

    def ready(self):
        now=time.monotonic();s=self.state
        self.readiness_failure=''
        checks=[(s is not None,'missing control state')]
        if s is not None:
            checks += [(now-self.state_at<=.6,'stale control state'),
                       (s.odom_ready,'localization not ready'),
                       (s.fcu_arm_state,'aircraft disarmed'),
                       (not s.manual_override,'manual override'),
                       (s.control_state in (s.HOVER,s.MOVE),'control state not HOVER/MOVE')]
        checks += [(now-self.health_at<=.6,'stale planner health'),
                   (bool(self.health.get('ready')),'planner not ready')]
        for ok,reason in checks:
            if not ok:self.readiness_failure=reason;return False
        snapshot=self.input_snapshot()
        for key in ('odom','cloud','tracks'):
            limit=snapshot[key+'_limit_ms']
            age=snapshot[key+'_stamp_ms'];arrival=snapshot[key+'_arrival_ms']
            if not (0<=age<limit and 0<=arrival<limit):
                self.readiness_failure='%s stale/invalid: stamp=%.1fms arrival=%.1fms limit=%.1fms'%(key,age,arrival,limit)
                return False
        return True

    def goal(self,m):
        with self.lock:
            p=m.pose.position
            q=m.pose.orientation
            qnorm=sum(v*v for v in (q.x,q.y,q.z,q.w))
            if (m.header.frame_id!=self.frame or not all(math.isfinite(v) for v in [p.x,p.y,p.z])
                    or not math.isfinite(qnorm) or qnorm<1e-12 or not self.ready()):
                self.reason='goal rejected: invalid frame/position or inputs/control not ready';self.rejected+=1;return
            self.active=True;self.started=time.monotonic();self.command_at=self.started
            self.reason='navigating';self.goal_id+=1
            self.failure_snapshot={}
            rospy.loginfo('OmniRisk acquired goal=%s inputs=%s',self.goal_id,json.dumps(self.input_snapshot()))
            forwarded=copy.deepcopy(m);forwarded.header.seq=self.goal_id
            self.goal_pub.publish(forwarded)

    def stop(self,reason):
        if not self.active:return
        self.active=False;self.reason=reason
        self.failure_snapshot=self.input_snapshot()
        rospy.logwarn("OmniRisk stopped: %s; inputs=%s",reason,json.dumps(self.failure_snapshot))
        # Service call on a separate thread; do not block the command callback.
        def hold():
            try:self.hover()
            except rospy.ServiceException as e:rospy.logwarn('hover service failed; controller watchdog remains active: %s',e)
        threading.Thread(target=hold,daemon=True).start()

    def command(self,m):
        with self.lock:
            if not self.active:return
            if m.trajectory_id != self.goal_id:return
            if not self.ready():self.stop('input or control lost: '+self.readiness_failure);return
            vals=[getattr(v,k) for v in (m.position,m.velocity,m.acceleration) for k in ('x','y','z')]+[m.yaw,m.yaw_dot]
            age=(rospy.Time.now()-m.header.stamp).to_sec()
            if not all(math.isfinite(v) for v in vals) or age<-.01 or age>.1:
                self.rejected+=1;self.stop('invalid or stale reference');return
            if m.trajectory_flag==m.TRAJECTORY_STATUS_COMPLETED:
                self.stop('arrived');return
            if m.trajectory_flag not in (m.TRAJECTORY_STATUS_READY,m.TRAJECTORY_STATUS_EMPTY):
                self.stop('planner aborted or trajectory expired');return
            # EMPTY denotes a fresh stationary hover or a bounded mode-transition
            # hold. The watchdog validates hover health; expired fallback uses ABORT.
            out=UAVControlCMD();out.header=m.header;out.header.frame_id=self.frame
            out.cmd_source=out.PLANNING;out.control_cmd=out.MOVE_TRAJECTORY
            out.desired_pos=m.position;out.desired_vel=m.velocity;out.desired_acc=m.acceleration
            out.yaw_mode=out.SET_YAW;out.desired_yaw=m.yaw;out.desired_yaw_rate=m.yaw_dot
            self.pub.publish(out);self.accepted+=1;self.command_at=time.monotonic()

    def watchdog(self,_):
        with self.lock:
            if not self.active:return
            if not self.ready():self.stop('input or control lost: '+self.readiness_failure);return
            if time.monotonic()-self.started>.5:
                if self.health.get('goal_id') != self.goal_id:
                    self.stop('planner goal acknowledgement missing');return
                age=self.health.get('trajectory_age')
                transition=self.health.get('transition_age')
                transitioning=transition is not None and 0<=transition<=self.health.get('transition_timeout',.12)
                if self.health.get('arrived'):self.stop('arrived')
                elif self.health.get('hover_hold') and time.monotonic()-self.command_at<=.15:return
                elif transitioning:return
                elif age is None:self.stop('trajectory unavailable')
                # elif age>self.health.get('refresh_timeout',.2):self.stop('trajectory expired')
                elif time.monotonic()-self.command_at>.15:self.stop('reference stream lost')

    def report(self,_):
        with self.lock:
            s=DiagnosticStatus(name='omnirisk/control_bridge',level=0 if self.ready() else 1,message=self.reason)
            s.values=[KeyValue('active',str(self.active)),KeyValue('accepted',str(self.accepted)),KeyValue('rejected',str(self.rejected)),
                      KeyValue('inputs',json.dumps(self.input_snapshot())),
                      KeyValue('failure_inputs',json.dumps(getattr(self,'failure_snapshot',{}))),
                      KeyValue('readiness_failure',self.readiness_failure)]
        m=DiagnosticArray();m.header.stamp=rospy.Time.now();m.status=[s];self.diag.publish(m)

if __name__=='__main__':
    rospy.init_node('control_bridge');Bridge();rospy.spin()
