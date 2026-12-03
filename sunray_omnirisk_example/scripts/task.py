#!/usr/bin/env python3
"""Start the simulation only after Sunray's parameter daemon is ready."""
import os
import signal
import subprocess
import time
import rospy
import actionlib
from sunray_msgs.msg import TakeoffAction,TakeoffGoal,UAVControlState

if __name__=='__main__':
    rospy.init_node('omnirisk_simulation_task')
    rospy.wait_for_service('/sunray_system/start_features',timeout=60)
    from pathlib import Path
    from sunray_omnirisk.scene_geometry import write_map
    map_dir=Path(os.environ.get('ROS_HOME',str(Path.home()/'.ros')))/'omnirisk_maps'
    map_dir.mkdir(parents=True,exist_ok=True)
    map_path=map_dir/(rospy.get_param('~scenario')+'.pcd')
    write_map(map_path,rospy.get_param('~scenario')=='static')
    command=['roslaunch' ,'sunray_omnirisk_example','stack.launch','map_path:='+str(map_path)]
    for key in ('throw_distance','throw_count','throw_interval','point_stride','flight_mode','python_executable','scenario','seed','speed','require_cuda','mocap_delay','mocap_noise','mocap_dropout','weight_path','lidar_config'):
        value=rospy.get_param('~'+key)
        command.append(key+':='+str(value).lower() if isinstance(value,bool) else key+':='+str(value))
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
    child=subprocess.Popen(command,start_new_session=True,env=env)
    def stop():
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGINT)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM)
    rospy.on_shutdown(stop)
    if rospy.get_param('~auto_takeoff',True):
        deadline=time.monotonic()+90
        while not rospy.is_shutdown() and time.monotonic()<deadline:
            if child.poll() is not None:raise RuntimeError('simulation stack exited')
            try:state=rospy.wait_for_message('/uav1/sunray/uav_control/control_state',UAVControlState,timeout=1)
            except rospy.ROSException:continue
            if state.takeoff_permission==state.TAKEOFF_PERMITTED:break
        else:raise RuntimeError('takeoff not permitted before timeout')
        client=actionlib.SimpleActionClient('/uav1/sunray/uav_control/takeoff',TakeoffAction)
        if not client.wait_for_server(rospy.Duration(10)):raise RuntimeError('takeoff action missing')
        client.send_goal(TakeoffGoal(takeoff_relative_height=2.,takeoff_max_velocity=.6))
        if not client.wait_for_result(rospy.Duration(40)) or not client.get_result().success:raise RuntimeError('takeoff failed')
        rospy.loginfo('OmniRisk simulation hovering. Publish a goal in uav1/sunray_local to /uav1/omnirisk/goal.')
    while not rospy.is_shutdown():
        if child.poll() is not None:raise RuntimeError('simulation stack exited: '+str(child.returncode))
        rospy.sleep(.2)
