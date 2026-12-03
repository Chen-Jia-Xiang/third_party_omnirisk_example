#!/usr/bin/env python3
"""Deterministic obstacles rendered by Sunray LiDAR; truth stays in evaluation topics."""
import json
import threading
import numpy as np
import rospy
from sensor_msgs import point_cloud2 as pc
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry
from std_msgs.msg import Header,String
from std_srvs.srv import Trigger,TriggerResponse
from visualization_msgs.msg import Marker,MarkerArray
from sunray_omnirisk.cloud import xyz_cloud
from sunray_omnirisk.geometry import swept_clearance
from sunray_omnirisk.throws import make_throws,active_centers,clipped_segments

class Scene:
    def __init__(self):
        self.lock=threading.RLock();self.scenario=rospy.get_param('~scenario','crossing');self.speed=float(rospy.get_param('~speed',1.))
        self.rng=np.random.RandomState(rospy.get_param('~seed',1));self.radius=.2;self.uav_radius=.2
        self.throws=[];self.shot_stats=[];self.home=None
        self.throw_count=int(rospy.get_param('~throw_count',8));self.throw_interval=float(rospy.get_param('~throw_interval',5.))
        self.seed=int(rospy.get_param('~seed',1))
        self.throw_distance=float(rospy.get_param('~throw_distance',3.5))
        if self.scenario=='random_throws':make_throws([0,0,2],self.seed,self.throw_count,self.throw_interval,self.speed,self.throw_distance)
        self.t0=None;self.start=[];self.vel=[];self.prev=None;self.collisions=0;self.inside=False;self.clearance=None;self.position=None
        self.cloud=rospy.Publisher('/sunray_sim/scene_obstacle_cloud',PointCloud2,queue_size=1)
        self.markers=rospy.Publisher('scene_markers',MarkerArray,queue_size=1)
        self.metrics=rospy.Publisher('evaluation',String,queue_size=1)
        rospy.Service('trigger_obstacles',Trigger,self.trigger)
        rospy.Subscriber('/uav1/sunray_sim/odom',Odometry,self.observe,queue_size=100)
        # Static room/box are generated once by task.py and indexed by the map server.
        self.static=np.empty((0,3),dtype=np.float32)
        self.box=(np.array([4.,-1.,0.]),np.array([5.,1.,3.5])) if self.scenario=='static' else None
        theta=np.linspace(0,2*np.pi,48,endpoint=False);phi=np.linspace(-np.pi/2,np.pi/2,25)
        self.sphere=np.array([(np.cos(p)*np.cos(t),np.cos(p)*np.sin(t),np.sin(p)) for p in phi for t in theta])*self.radius
        rospy.Timer(rospy.Duration(.025),self.render)

    def trigger(self,_):
        with self.lock:
            if self.position is None:return TriggerResponse(False,'no vehicle state')
            if self.t0 is not None:return TriggerResponse(False,'already triggered')
            self.prev=None;self.collisions=0;self.clearance=None;self.inside=False
            self.t0=rospy.Time.now().to_sec();p=self.position.copy();jitter=self.rng.uniform(-.1,.1)
            if self.scenario=='random_throws':
                self.home=p.copy()
                self.throws=make_throws(p,self.seed,self.throw_count,self.throw_interval,self.speed,self.throw_distance)
                self.shot_stats=[dict(id=x['id'],collision_count=0,min_clearance=None,max_displacement_m=0.,
                                     inside=False) for x in self.throws]
            if self.scenario in ('crossing','multi'):
                self.start.append(p+np.array([3.,-3.,jitter]));self.vel.append(np.array([0.,self.speed,0.]))
            if self.scenario=='head_on':self.start.append(p+np.array([6.,0.,jitter]));self.vel.append(np.array([-self.speed,0.,0.]))
            if self.scenario in ('rear','multi'):
                self.start.append(p+np.array([-3.,0. if self.scenario=='rear' else 1.,jitter]));self.vel.append(np.array([self.speed,0.,0.]))
            return TriggerResponse(True,'triggered')

    def centers(self,t):
        if self.scenario=='random_throws':return [c for _,c in active_centers(self.throws,t-self.t0)] if self.t0 is not None else []
        return [p+v*max(0,t-self.t0) for p,v in zip(self.start,self.vel)] if self.t0 is not None else []

    def observe(self,m):
        p=m.pose.pose.position;p=np.array([p.x,p.y,p.z]);t=m.header.stamp.to_sec()
        with self.lock:
            self.position=p
            values=[]
            if self.t0 is not None and self.prev is not None:
                old_t,old_p=self.prev
                if t>old_t:
                    if self.scenario=='random_throws':
                        for i,a,b,c,d in clipped_segments(self.throws,old_t-self.t0,t-self.t0,old_p,p):
                            clearance=swept_clearance(a,b,c,d,.4);values.append(clearance)
                            st=self.shot_stats[i]
                            st['min_clearance']=clearance if st['min_clearance'] is None else min(st['min_clearance'],clearance)
                            if clearance<=0 and not st['inside']:st['collision_count']+=1
                            st['inside']=clearance<=0
                    else:
                        for a,b in zip(self.centers(old_t),self.centers(t)):values.append(swept_clearance(old_p,p,a,b,.4))
                    # Distance to the enclosing room along a linear segment: minimum at endpoints.
                    for x in (old_p,p):
                        values.append(float(min(x[0]+5,19-x[0],x[1]+7,7-x[1],x[2],6-x[2])-.2))
                    if self.box is not None:
                        # Conservative segment subdivision for static geometry (<=1 cm).
                        lo,hi=self.box
                        for u in np.linspace(0,1,max(2,int(np.linalg.norm(p-old_p)/.01)+2)):
                            x=old_p+(p-old_p)*u
                            values.append(float(np.linalg.norm(np.maximum(np.maximum(lo-x,x-hi),0))-.2))
            if self.scenario=='random_throws' and self.t0 is not None:
                elapsed=t-self.t0
                for shot,st in zip(self.throws,self.shot_stats):
                    if shot['launch_s']<=elapsed<shot['end_s']:
                        error=float(np.linalg.norm(p-self.home));st['max_displacement_m']=max(st['max_displacement_m'],error)
            self.prev=(t,p)
            if values:
                d=min(values);self.clearance=d if self.clearance is None else min(d,self.clearance)
                if d<=0 and not self.inside:self.collisions+=1
                self.inside=d<=0

    def render(self,_):
        if rospy.is_shutdown():return
        t=rospy.Time.now();h=Header(stamp=t,frame_id='world')
        with self.lock:
            centers=self.centers(t.to_sec());pts=[self.static]+[self.sphere+c for c in centers]
            report=dict(collision_count=self.collisions,min_clearance=self.clearance,triggered=self.t0 is not None)
            if self.scenario=='random_throws':
                elapsed=t.to_sec()-self.t0 if self.t0 is not None else -1
                report['active_throw_count']=len(centers)
                report['last_throw_end_s']=max((x['end_s'] for x in self.throws),default=0.)
                report['throws']=[dict(**shot,**{k:v for k,v in st.items() if k not in ('id','inside')},
                    completed=elapsed>=shot['end_s']) for shot,st in zip(self.throws,self.shot_stats)]
        self.cloud.publish(xyz_cloud(h,np.concatenate(pts)))
        markers=[Marker(header=h,action=Marker.DELETEALL)]
        for i,c in enumerate(centers):
            m=Marker(header=h,ns='obstacles',id=i,type=Marker.SPHERE,action=Marker.ADD)
            m.pose.position.x,m.pose.position.y,m.pose.position.z=c;m.pose.orientation.w=1
            m.scale.x=m.scale.y=m.scale.z=.4;m.color.r=1.;m.color.a=1.;markers.append(m)
        self.markers.publish(MarkerArray(markers=markers));self.metrics.publish(String(data=json.dumps(report)))

if __name__=='__main__':
    rospy.init_node('scenario');Scene();rospy.spin()
