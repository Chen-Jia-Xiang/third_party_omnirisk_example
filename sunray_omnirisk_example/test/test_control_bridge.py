#!/usr/bin/env python3
import json
from pathlib import Path
import sys
import threading
import time
import unittest
import rospy
import rostest
import rospkg
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from sunray_msgs.msg import UAVControlCMD,UAVControlState
from sunray_msgs.srv import Hover,HoverResponse
from std_srvs.srv import Trigger
from m_detector.msg import TrackedObjectArray
pkg=Path(rospkg.RosPack().get_path('sunray_omnirisk_example'))
sys.path.insert(0,str(pkg.parent/'omnirisk'))
from control_msg import PositionCommand

class BridgeTest(unittest.TestCase):
    def test_reference_and_latched_timeout(self):
        self.messages=[];self.holds=0;self.running=True;self.feed=True;self.flag=PositionCommand.TRAJECTORY_STATUS_READY;self.transition=False;self.goal_id=0;self.old_reference=False;self.hover_hold=False;self.manual=False;self.armed=True
        rospy.Subscriber('/uav1/sunray/uav_control/control_cmd',UAVControlCMD,self.messages.append)
        def hold(_):self.holds+=1;return HoverResponse(True)
        service=rospy.Service('/uav1/sunray/uav_control/hover',Hover,hold)
        pubs={
            'state':rospy.Publisher('/uav1/sunray/uav_control/control_state',UAVControlState,queue_size=1),
            'odom':rospy.Publisher('/uav1/omnirisk/input/odom',Odometry,queue_size=1),
            'cloud':rospy.Publisher('/uav1/omnirisk/perception/cloud_registered',PointCloud2,queue_size=1),
            'tracks':rospy.Publisher('/uav1/omnirisk/perception/tracks',TrackedObjectArray,queue_size=1),
            'health':rospy.Publisher('/uav1/omnirisk/health',String,queue_size=1),
            'ref':rospy.Publisher('/uav1/omnirisk/reference',PositionCommand,queue_size=1),
            'goal':rospy.Publisher('/uav1/omnirisk/goal',PoseStamped,queue_size=1)}
        rospy.Subscriber('/uav1/omnirisk/policy_goal',PoseStamped,lambda m:setattr(self,'goal_id',m.header.seq))
        def feed():
            while self.running:
                now=rospy.Time.now()
                if self.feed:
                    state=UAVControlState();state.control_state=state.HOVER;state.odom_ready=True;state.fcu_arm_state=self.armed;state.manual_override=self.manual;pubs['state'].publish(state)
                    for key,cls in [('odom',Odometry),('cloud',PointCloud2),('tracks',TrackedObjectArray)]:
                        m=cls();m.header.stamp=now;pubs[key].publish(m)
                    pubs['health'].publish(String(data=json.dumps({'goal_id':self.goal_id,'ready':True,'arrived':False,'hover_hold':self.hover_hold,'trajectory_age':None if self.hover_hold else .01,'refresh_timeout':.2,'transition_age':.02 if self.transition else None,'transition_timeout':.12})))
                m=PositionCommand();m.header.stamp=now;m.trajectory_flag=self.flag;m.trajectory_id=self.goal_id
                if self.old_reference:
                    m.trajectory_id=max(0,self.goal_id-1)
                    m.trajectory_flag=PositionCommand.TRAJECTORY_STATUS_COMPLETED
                m.position.x=3.;m.position.z=2.;m.velocity.y=.4;m.acceleration.x=.2;m.yaw=.3;m.yaw_dot=.1;pubs['ref'].publish(m)
                time.sleep(.02)
        thread=threading.Thread(target=feed);thread.start()
        def goal(valid_orientation=True):
            m=PoseStamped();m.header.stamp=rospy.Time.now();m.header.frame_id='uav1/sunray_local';m.pose.orientation.w=1. if valid_orientation else 0.;m.pose.position.x=12.;m.pose.position.z=2.;pubs['goal'].publish(m)
        try:
            time.sleep(1.);self.assertEqual(len(self.messages),0,'references before a goal must not control vehicle')
            goal(valid_orientation=False);time.sleep(.2)
            self.assertEqual(len(self.messages),0,'invalid quaternion must not acquire control')
            self.assertEqual(self.goal_id,0,'invalid goal must not reach the planner')
            goal();time.sleep(.3);self.assertGreater(len(self.messages),5)
            m=self.messages[-1];self.assertEqual(m.cmd_source,m.PLANNING);self.assertEqual(m.desired_pos.x,3.)
            self.assertEqual(m.desired_vel.y,.4);self.assertEqual(m.desired_acc.x,.2)
            holds=self.holds;self.manual=True;time.sleep(.15);count=len(self.messages)
            time.sleep(.15);self.assertEqual(len(self.messages),count)
            self.assertEqual(self.holds,holds,'manual takeover must not send a competing hover request')
            self.manual=False;time.sleep(.2);self.assertEqual(len(self.messages),count,'must not automatically resume')
            self.armed=False;time.sleep(.1);goal();time.sleep(.15);self.assertEqual(len(self.messages),count)
            self.armed=True;time.sleep(.1);goal();time.sleep(.3);self.assertGreater(len(self.messages),count)
            holds=self.holds;self.old_reference=True
            time.sleep(.06);self.old_reference=False
            time.sleep(.1);self.assertEqual(self.holds,holds,'completion from old goal must be ignored')
            holds=self.holds;self.transition=True;self.flag=PositionCommand.TRAJECTORY_STATUS_EMPTY
            time.sleep(.06);self.flag=PositionCommand.TRAJECTORY_STATUS_READY;self.transition=False
            time.sleep(.1);self.assertEqual(self.holds,holds,'bounded mode transition must not abort navigation')
            holds=self.holds;self.hover_hold=True;self.flag=PositionCommand.TRAJECTORY_STATUS_EMPTY
            time.sleep(.7);self.assertEqual(self.holds,holds,'fresh stationary hover must not require a moving trajectory')
            self.feed=False;time.sleep(.5);self.assertGreater(self.holds,holds,'hover must still stop on sensor loss')
            self.hover_hold=False;self.flag=PositionCommand.TRAJECTORY_STATUS_READY
            count=len(self.messages);self.feed=True;time.sleep(.4);self.assertEqual(len(self.messages),count,'must not auto-resume')
            goal();time.sleep(.3);self.assertGreater(len(self.messages),count)
            rospy.wait_for_service('/uav1/omnirisk/end_mission',timeout=2)
            holds=self.holds
            self.assertTrue(rospy.ServiceProxy('/uav1/omnirisk/end_mission',Trigger)().success)
            count=len(self.messages);time.sleep(.15)
            self.assertEqual(len(self.messages),count,'mission end must release control')
            self.assertEqual(self.holds,holds,'mission end must not race landing with hover')
            goal();time.sleep(.3);self.assertGreater(len(self.messages),count)
            self.flag=PositionCommand.TRAJECTROY_STATUS_ABORT;holds=self.holds
            time.sleep(.15);self.assertGreater(self.holds,holds)
        finally:self.running=False;thread.join(timeout=2);service.shutdown()

if __name__=='__main__':
    rospy.init_node('test_control_bridge');rostest.rosrun('sunray_omnirisk_example','control_bridge_test',BridgeTest)
