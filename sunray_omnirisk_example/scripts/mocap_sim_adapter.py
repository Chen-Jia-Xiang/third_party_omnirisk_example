#!/usr/bin/env python3
"""Simulate the ROS boundary of VRPN; noise/delay affect observations only."""
from collections import deque
import copy
import threading
import numpy as np
import rospy
from scipy.spatial.transform import Rotation
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, TwistStamped

class MocapSim:
    def __init__(self):
        self.lock = threading.Lock()
        self.queue = deque(maxlen=1000)
        self.rng = np.random.RandomState(rospy.get_param('~seed', 1))
        self.delay = float(rospy.get_param('~delay_s', 0.))
        self.noise = float(rospy.get_param('~position_noise_std', 0.))
        self.dropout = float(rospy.get_param('~dropout_probability', 0.))
        if self.delay < 0 or self.noise < 0 or not 0 <= self.dropout < 1:
            raise ValueError('invalid mocap noise/delay/dropout')
        self.last_stamp = 0.
        self.frame = rospy.get_param('~frame_id', 'world')
        self.r = Rotation.from_euler('xyz', rospy.get_param('~world_rotation_deg', [0,0,0]), degrees=True)
        self.offset = np.array(rospy.get_param('~world_translation', [0,0,0]))
        self.pose_pub = rospy.Publisher('vrpn_client/pose', PoseStamped, queue_size=10)
        self.twist_pub = rospy.Publisher('vrpn_client/twist', TwistStamped, queue_size=10)
        rospy.Subscriber('sunray_sim/odom', Odometry, self.observe, queue_size=100)
        rospy.Timer(rospy.Duration(.005), self.deliver)

    def observe(self, msg):
        t=msg.header.stamp.to_sec()
        with self.lock:
            if t < self.last_stamp:
                self.queue.clear(); self.last_stamp=0.
            if t-self.last_stamp < .0095: return
            self.last_stamp=t
            if self.rng.uniform() < self.dropout: return
            p=msg.pose.pose.position; q=msg.pose.pose.orientation
            pose=PoseStamped(); pose.header=copy.deepcopy(msg.header); pose.header.frame_id=self.frame
            xyz=self.r.apply([p.x,p.y,p.z])+self.offset+self.rng.normal(0,self.noise,3)
            pose.pose.position.x,pose.pose.position.y,pose.pose.position.z=xyz
            rot=self.r*Rotation.from_quat([q.x,q.y,q.z,q.w])
            pose.pose.orientation.x,pose.pose.orientation.y,pose.pose.orientation.z,pose.pose.orientation.w=rot.as_quat()
            twist=TwistStamped();twist.header=copy.deepcopy(pose.header)
            v=msg.twist.twist.linear
            # Sunray dynamics publishes world linear velocity; angular velocity is body frame.
            vel=self.r.apply([v.x,v.y,v.z])
            twist.twist.linear.x,twist.twist.linear.y,twist.twist.linear.z=vel
            twist.twist.angular=copy.deepcopy(msg.twist.twist.angular)
            self.queue.append((t+self.delay,pose,twist))

    def deliver(self,_):
        ready=[]
        with self.lock:
            now=rospy.Time.now().to_sec()
            while self.queue and self.queue[0][0]<=now: ready.append(self.queue.popleft())
        for _,p,v in ready:self.pose_pub.publish(p);self.twist_pub.publish(v)

if __name__=='__main__':
    rospy.init_node('mocap_sim_adapter');MocapSim();rospy.spin()
