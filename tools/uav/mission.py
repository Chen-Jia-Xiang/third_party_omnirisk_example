#!/usr/bin/env python3
"""Start avoidance around current hover position, or release control and hover."""
import argparse
import time
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sunray_msgs.msg import UAVControlState
from sunray_msgs.srv import Hover
from std_srvs.srv import Trigger


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['hover-here','stop'])
    args=parser.parse_args()
    rospy.init_node('omnirisk_mission_request',anonymous=True)
    if args.action=='stop':
        rospy.wait_for_service('/uav1/omnirisk/end_mission',timeout=5)
        print(rospy.ServiceProxy('/uav1/omnirisk/end_mission',Trigger)())
        rospy.wait_for_service('/uav1/sunray/uav_control/hover',timeout=5)
        print(rospy.ServiceProxy('/uav1/sunray/uav_control/hover',Hover)())
        return
    pub=rospy.Publisher('/uav1/omnirisk/goal',PoseStamped,queue_size=1)
    deadline=time.monotonic()+5
    while pub.get_num_connections()==0:
        if time.monotonic()>deadline:raise RuntimeError('control bridge is not subscribed to goal')
        rospy.sleep(.02)
    s=rospy.wait_for_message('/uav1/sunray/uav_control/control_state',UAVControlState,timeout=5)
    if not (s.odom_ready and s.fcu_arm_state and not s.manual_override and s.control_state==s.HOVER):
        raise RuntimeError('requires armed stable HOVER, valid localization and operator control permission')
    m=rospy.wait_for_message('/uav1/sunray/localization/local_odom_measured',Odometry,timeout=5)
    if m.header.frame_id!='uav1/sunray_local' or not 0<=(rospy.Time.now()-m.header.stamp).to_sec()<.1:
        raise RuntimeError('invalid or stale measured odometry')
    g=PoseStamped();g.header.frame_id=m.header.frame_id;g.header.stamp=rospy.Time.now();g.pose=m.pose.pose
    pub.publish(g);rospy.sleep(.3)
    print('Hover goal requested at current measured position. Check control_bridge active=True and accepted increasing.')


if __name__=='__main__':
    main()
