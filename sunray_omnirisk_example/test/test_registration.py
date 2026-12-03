#!/usr/bin/env python3
import time
import unittest
import rospy
import rostest
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2 as pc
from std_msgs.msg import Header

class RegistrationTest(unittest.TestCase):
    def test_registered_hits_keep_measurement_time(self):
        clouds=[];states=[]
        sub=rospy.Subscriber('/uav1/omnirisk/perception/cloud_registered',PointCloud2,clouds.append)
        state_sub=rospy.Subscriber('/uav1/omnirisk/perception/cloud_odom',Odometry,states.append)
        poses=rospy.Publisher('/uav1/omnirisk/input/odom',Odometry,queue_size=10)
        scans=rospy.Publisher('/uav1/omnirisk/input/cloud',PointCloud2,queue_size=1)
        deadline=time.monotonic()+4
        while not poses.get_num_connections() or not scans.get_num_connections():
            self.assertLess(time.monotonic(),deadline);time.sleep(.01)
        time.sleep(.2)
        stamp=rospy.Time.now()-rospy.Duration(.02)
        m=Odometry();m.header.stamp=stamp;m.header.frame_id='uav1/sunray_local'
        m.pose.pose.position.x=10.;m.pose.pose.position.y=3.;m.pose.pose.position.z=1.
        m.pose.pose.orientation.z=2**-.5;m.pose.pose.orientation.w=2**-.5
        poses.publish(m);time.sleep(.01)
        scans.publish(pc.create_cloud_xyz32(Header(stamp=stamp,frame_id='uav1/sensor'),[[2.,0,0]]))
        deadline=time.monotonic()+1
        while not clouds:self.assertLess(time.monotonic(),deadline);time.sleep(.01)
        self.assertEqual(clouds[-1].header.stamp,stamp);self.assertEqual(states[-1].header.stamp,stamp)
        self.assertEqual(clouds[-1].header.frame_id,'uav1/sunray_local')
        point=list(pc.read_points(clouds[-1],field_names=('x','y','z')))[0]
        for actual,expected in zip(point,[10,6,1]):self.assertAlmostEqual(actual,expected,places=5)
        count=len(clouds)
        # New cloud without newer poses cannot be registered using an arbitrary latest state.
        scans.publish(pc.create_cloud_xyz32(Header(stamp=rospy.Time.now(),frame_id='uav1/sensor'),[[2.,0,0]]))
        time.sleep(.25);self.assertEqual(len(clouds),count)

if __name__=='__main__':
    rospy.init_node('test_registration');rostest.rosrun('sunray_omnirisk_example','registration_test',RegistrationTest)
