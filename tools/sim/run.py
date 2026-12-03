#!/usr/bin/env python3
"""Self-contained Sunray MID360/mocap simulation runner (no external OmniRisk workspace)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import xmlrpc.client
from process_cleanup import stop_process_trees

ROOT=Path(__file__).resolve().parents[2]
PKG=ROOT

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--point-stride',type=int,default=2,help='registered cloud subsampling factor')
    parser.add_argument('--finish',choices=['hover','stop','land'],default=None,help='dodge defaults to continuous hover; stop closes simulation without landing')
    parser.add_argument('--flight-mode',choices=['nav','dodge'],default='nav')
    parser.add_argument('--scenario',choices=['none','static','crossing','head_on','rear','multi','random_throws'],default='crossing')
    parser.add_argument('--seed',type=int,default=1);parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--throw-count',type=int,default=8)
    parser.add_argument('--throw-interval',type=float,default=5.,help='fixed launch interval; no waiting for return')
    parser.add_argument('--recovery-duration',type=float,default=8.,help='final recovery window after the last ball disappears (at least 3 s)')
    parser.add_argument('--throw-distance',type=float,default=3.5,help='random_throws horizontal spawn distance from hover point (m)')
    parser.add_argument('--duration',type=float,default=None);parser.add_argument('--port',type=int,default=11331)
    parser.add_argument('--rviz',action='store_true');parser.add_argument('--cpu-diagnostic',action='store_true')
    parser.add_argument('--mocap-delay',type=float,default=0.);parser.add_argument('--mocap-noise',type=float,default=0.)
    parser.add_argument('--mocap-dropout',type=float,default=0.);parser.add_argument('--no-bag',action='store_true')
    args=parser.parse_args()
    if not all(math.isfinite(v) for v in (args.speed,args.throw_interval,args.throw_distance,args.recovery_duration)) or (args.duration is not None and not math.isfinite(args.duration)):
        parser.error('speed, distance, interval and duration must be finite')
    if args.throw_distance<=0:parser.error('throw distance must be positive')
    if args.scenario=='random_throws':
        if args.flight_mode!='dodge' or args.throw_count<1 or args.speed<=0 or args.throw_interval<=0 or args.recovery_duration<3:
            parser.error('random_throws requires dodge, positive count/speed/interval and recovery-duration >= 3')
        last_throw_end=(args.throw_count-1)*args.throw_interval+2*args.throw_distance/args.speed
        from sunray_omnirisk.throws import observation_duration
        minimum_duration=observation_duration(args.throw_count,args.throw_interval,args.speed,args.throw_distance,args.recovery_duration)
        if args.duration is None:args.duration=minimum_duration+.5
        if args.duration<minimum_duration:
            parser.error(f'duration must be >= {minimum_duration:g} s (last ball lifetime plus final recovery)')
    elif args.duration is None:args.duration=45.
    if args.finish is None:args.finish='hover' if args.flight_mode=='dodge' else 'land'
    if args.point_stride<1:parser.error('point stride must be positive')
    if args.speed<=0 or args.duration<=0 or not 1024<=args.port<=65535:parser.error('invalid speed/duration/port')
    if args.flight_mode=='dodge' and (args.scenario not in ('head_on','random_throws') or (args.scenario=='head_on' and args.duration<6/args.speed+8)):
        parser.error('dodge test requires --scenario head_on and duration >= 6/speed + 8 seconds')
    manifest=json.loads((PKG/'models/models.json').read_text());model=PKG/manifest['checkpoint']['path']
    if not model.is_file() or hashlib.sha256(model.read_bytes()).hexdigest()!=manifest['checkpoint']['sha256']:
        parser.error('missing or mismatched model; run tools/setup/prepare.py --weights PATH')
    os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='2')
    if args.cpu_diagnostic:os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    if not torch.cuda.is_available() and not args.cpu_diagnostic:parser.error('CUDA unavailable; --cpu-diagnostic is functional testing only')
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1',args.port))==0:parser.error('ROS port already in use')
    directory=Path(os.environ.get('OMNIRISK_LOG_DIR', ROOT/'logs')).expanduser().resolve()/'sim'/f'{time.strftime("%Y%m%d-%H%M%S")}-{args.scenario}-{args.seed}'
    directory.mkdir(parents=True)
    os.environ.update(ROS_MASTER_URI=f'http://127.0.0.1:{args.port}',ROS_HOSTNAME='127.0.0.1',ROS_HOME=str(directory/'ros_home'),ROS_LOG_DIR=str(directory/'ros'),PYTHONUNBUFFERED='1')
    os.environ.pop('ROS_IP',None)
    import rospy
    import actionlib
    import numpy as np
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import String,Bool
    from std_srvs.srv import Trigger
    from nav_msgs.msg import Odometry
    from diagnostic_msgs.msg import DiagnosticArray
    from sunray_msgs.msg import LandAction,LandGoal,UAVControlState,UAVControlCMD
    from m_detector.msg import TrackedObjectArray
    children=[];streams=[]
    state={'control':None,'position':None,'tracks':0,'commands':0,'collision':False,'evaluation':{},'bridge':{},'health':{},'health_at':0.,'samples':[],'tracking_errors':[],'mission_faults':[],'health_history':[]}
    result={'passed':False,'functional_passed':False,'cpu_diagnostic':args.cpu_diagnostic,'finish':args.finish,'flight_mode':args.flight_mode,'scenario':args.scenario,'seed':args.seed,'speed':args.speed,'model_sha256':manifest['checkpoint']['sha256'],'backend':'cuda' if torch.cuda.is_available() else 'cpu'}
    try:result['git_revision']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except subprocess.CalledProcessError:result['git_revision']='unavailable'
    (directory/'invocation.json').write_text(json.dumps(vars(args),indent=2))
    source_hashes={}
    import rospkg
    packages = rospkg.RosPack()
    sources = {name: Path(packages.get_path(name)) for name in ('sunray_mocap', 'localization_fusion',
               'sunray_sim', 'sunray_uav_control', 'm_detector', 'sunray_omnirisk_example')}
    sources.update({name: ROOT/name for name in ('omnirisk', 'tools', 'profiles')})
    for scope, folder in sources.items():
        for source in folder.rglob('*'):
            if source.is_file() and not source.is_symlink() and source.suffix in ('.py','.cpp','.h','.hpp','.yaml','.launch','.xml','.sh','.txt') and '__pycache__' not in source.parts:
                source_hashes[str(Path(scope)/source.relative_to(folder))]=hashlib.sha256(source.read_bytes()).hexdigest()
    (directory/'source-manifest.json').write_text(json.dumps(source_hashes,indent=2,sort_keys=True))

    def spawn(name,command):
        stream=(directory/(name+'.log')).open('w');streams.append(stream)
        proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
        children.append((name,proc));return proc
    def wait(predicate,timeout,label):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            for n,p in children:
                if p.poll() is not None:raise RuntimeError(f'{n} exited {p.returncode}; see {directory}')
            if predicate():return
            time.sleep(.1)
        raise RuntimeError('timeout: '+label)
    def diagnostics(msg):
        for s in msg.status:
            if s.name=='omnirisk/control_bridge':
                state['bridge']={'message':s.message,**{v.key:v.value for v in s.values}}
                if state.get('mission') and state['bridge'].get('active')=='False' and s.message!='arrived':
                    if s.message not in state['mission_faults']:state['mission_faults'].append(s.message)
    def position(msg):
        p=msg.pose.pose.position;state['position']=np.array([p.x,p.y,p.z])
        if state.get('mission'):
            q=msg.pose.pose.orientation;w=msg.twist.twist.angular
            state.setdefault('dynamics_actual',[]).append([
                msg.header.stamp.to_sec(), float(np.degrees(np.arccos(np.clip(1-2*(q.x*q.x+q.y*q.y),-1,1)))),
                float(np.linalg.norm([w.x,w.y,w.z]))])
    def track(msg):
        count=sum(t.confirmed for t in msg.tracks);state['tracks']=max(state['tracks'],count)
    def command(msg):
        state['commands']+=1
        if state['position'] is not None:
            p=msg.desired_pos;state['tracking_errors'].append(float(np.linalg.norm(state['position']-[p.x,p.y,p.z])))
        if state.get('mission'):
            state.setdefault('dynamics_reference',[]).append([msg.header.stamp.to_sec()]+[
                getattr(v,k) for v in (msg.desired_pos,msg.desired_vel,msg.desired_acc) for k in ('x','y','z')])
    def health(msg):
        state['health']=json.loads(msg.data);state['health_at']=time.monotonic()
        if state.get('mission'):
            state['health_history'].append({'wall_time':time.time(),**state['health']})
            if str(state['health'].get('mode')).upper()=='DODGE':
                state['dodge_triggered']=True
    def collision(msg):
        if state.get('mission',False):state['collision']|=msg.data
    def control(msg):state['control']=msg
    airborne=False
    def interrupted(_signal, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        spawn('master',['roscore','-p',str(args.port)])
        master=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
        def ready():
            try:return master.getPid('/omnirisk_probe')[0]==1
            except OSError:return False
        wait(ready,15,'ROS master');rospy.init_node('omnirisk_test',disable_signals=True)
        rospy.Subscriber('/uav1/sunray/localization/local_odom',Odometry,position)
        rospy.Subscriber('/uav1/sunray/uav_control/control_state',UAVControlState,control)
        rospy.Subscriber('/uav1/sunray/uav_control/control_cmd',UAVControlCMD,command)
        rospy.Subscriber('/uav1/sunray_sim/collision',Bool,collision)
        rospy.Subscriber('/uav1/omnirisk/perception/tracks',TrackedObjectArray,track)
        rospy.Subscriber('/uav1/omnirisk/evaluation',String,lambda m:state.update(evaluation=json.loads(m.data)))
        rospy.Subscriber('/uav1/omnirisk/diagnostics',DiagnosticArray,diagnostics)
        rospy.Subscriber('/uav1/omnirisk/health',String,health)
        rospy.Subscriber('/uav1/omnirisk/metrics',String,lambda m:state.update(metrics=json.loads(m.data)))
        goals=rospy.Publisher('/uav1/omnirisk/goal',PoseStamped,queue_size=1)
        launch=['roslaunch','sunray_omnirisk_example','simulation.launch','python_executable:='+os.environ.get('OMNIRISK_PYTHON','python3'),f'throw_distance:={args.throw_distance}',f'throw_count:={args.throw_count}',f'throw_interval:={args.throw_interval}',f'point_stride:={args.point_stride}',f'flight_mode:={args.flight_mode}',f'scenario:={args.scenario}',f'seed:={args.seed}',f'speed:={args.speed}',f'require_cuda:={str(not args.cpu_diagnostic).lower()}',f'rviz:={str(args.rviz).lower()}',f'mocap_delay:={args.mocap_delay}',f'mocap_noise:={args.mocap_noise}',f'mocap_dropout:={args.mocap_dropout}']
        spawn('simulation',launch)
        if not args.no_bag:
            spawn('bag',['rosbag','record','-O',str(directory/'flight.bag'),'--lz4','--buffsize=64','/uav1/vrpn_client/pose','/uav1/vrpn_client/twist','/uav1/sunray_sim/cloud_sensor_frame','/uav1/omnirisk/input/odom','/uav1/omnirisk/perception/cloud_registered','/uav1/omnirisk/perception/static_cloud','/uav1/omnirisk/perception/tracks','/uav1/omnirisk/goal','/uav1/omnirisk/reference','/uav1/omnirisk/diagnostics','/uav1/sunray/uav_control/control_cmd','/uav1/sunray/uav_control/control_state','/uav1/omnirisk/evaluation'])
        wait(lambda:state['control'] is not None and state['control'].takeoff_permission==1 and state['control'].control_state==state['control'].HOVER,100,'stable takeoff')
        airborne=True
        wait(lambda:state['health'].get('ready') and goals.get_num_connections()>0,20,'policy readiness')
        # Let the static detector background settle before entering navigation.
        time.sleep(2)
        target=state['position'].copy() if args.flight_mode=='dodge' else np.array([12.,0.,2.])
        goal=PoseStamped();goal.header.stamp=rospy.Time.now();goal.header.frame_id='uav1/sunray_local'
        goal.pose.position.x,goal.pose.position.y,goal.pose.position.z=target;goal.pose.orientation.w=1.
        if args.flight_mode=='dodge':
            goals.publish(goal)
            time.sleep(3)
            result['pre_obstacle_hover_error_m']=float(np.linalg.norm(state['position']-target))
        rospy.wait_for_service('/uav1/omnirisk/trigger_obstacles',timeout=10)
        rospy.ServiceProxy('/uav1/omnirisk/trigger_obstacles',Trigger)()
        state['mission_started']=time.monotonic();state['collision']=False;state['mission']=True
        if args.flight_mode=='nav':goals.publish(goal)
        started=time.monotonic()
        while time.monotonic()-started<args.duration:
            wait(lambda:True,1,'running')
            if state['position'] is not None:state['samples'].append([time.monotonic()-started,*state['position'].tolist()])
            if args.flight_mode=='nav' and state['bridge'].get('message')=='arrived':break
            time.sleep(.1)
        error=float(np.linalg.norm(state['position']-target))
        result.update(final_position=state['position'].tolist(),goal_error_m=error,max_confirmed_tracks=state['tracks'],forwarded_commands=state['commands'],bridge=state['bridge'],evaluation=state['evaluation'],sensor_collision=state['collision'])
        dynamic=args.scenario not in ('none','static')
        result['depth_completion_backend']=state['health'].get('depth_completion_backend','unknown')
        result['pipeline_metrics']=state.get('metrics',{})
        latency=result['pipeline_metrics'].get('percentiles_ms',{}).get('source_age_at_commit_ms',[0,0,0])[1]
        rate=result['pipeline_metrics'].get('rates',{}).get('trajectory_commit',0)
        result['timing_passed']=bool(latency>0 and latency<=50 and rate>=18)
        result['functional_passed']=bool(error<2. and state['commands']>100 and not state['collision'] and state['evaluation'].get('collision_count',1)==0 and (not dynamic or state['tracks']>0))
        if args.flight_mode=='dodge':
            offsets=[float(np.linalg.norm(np.asarray(row[1:])-target)) for row in state['samples']]
            settled=[row for row in state['samples'] if row[0]>=args.duration-3.]
            settled_error=max((float(np.linalg.norm(np.asarray(row[1:])-target)) for row in settled),default=float('inf'))
            result.update(hover_target=target.tolist(),dodge_triggered=state.get('dodge_triggered',False),
                          max_hover_displacement_m=max(offsets,default=0.),return_error_last_3s_max_m=settled_error)
            result['functional_passed']=bool(result['functional_passed'] and state.get('dodge_triggered')
                and result['pre_obstacle_hover_error_m']<.2 and max(offsets,default=0.)>.2
                and settled_error<.5 and len(settled)>=20 and not state['mission_faults'] and state['bridge'].get('active')=='True')
        if args.scenario=='random_throws':
            from sunray_omnirisk.throws import throws_completed_collision_free
            shots=state['evaluation'].get('throws',[])
            for shot in shots:
                shot['collision_free']=bool(shot['completed'] and shot['collision_count']==0 and
                    shot['min_clearance'] is not None and shot['min_clearance']>0)
            result.update(throws=shots,scenario_protocol='continuous_throws',
                          last_throw_end_s=last_throw_end,recovery_duration_s=args.duration-last_throw_end)
            result['functional_passed']=bool(result['functional_passed'] and
                throws_completed_collision_free(shots,args.throw_count))
        result['passed']=result['functional_passed'] and result['timing_passed'] and not args.cpu_diagnostic
        if state['tracking_errors']:result['tracking_error_p95_m']=float(np.percentile(state['tracking_errors'],95))
        result['mission_faults']=list(state['mission_faults'])
        rows=np.asarray(state.get('dynamics_reference',[]))
        if len(rows)>2:
            dt=np.diff(rows[:,0]);valid=dt>1e-5
            acc=rows[:,7:10];force=acc+np.array([0.,0.,9.81])
            jerk=np.linalg.norm(np.diff(acc,axis=0)[valid]/dt[valid,None],axis=1)
            actual=np.asarray(state.get('dynamics_actual',[]))
            result['reference_dynamics']={
                'speed_max_m_s':float(np.linalg.norm(rows[:,4:7],axis=1).max()),
                'acceleration_max_m_s2':float(np.linalg.norm(acc,axis=1).max()),
                'sampled_jerk_max_m_s3':float(jerk.max()) if len(jerk) else None,
                'specific_thrust_max_m_s2':float(np.linalg.norm(force,axis=1).max()),
                'tilt_max_deg':float(np.degrees(np.arctan2(np.linalg.norm(force[:,:2],axis=1),force[:,2])).max()),
                'actual_tilt_max_deg':float(actual[:,1].max()) if len(actual) else None,
                'actual_angular_speed_max_rad_s':float(actual[:,2].max()) if len(actual) else None}
            (directory/'dynamics-reference.json').write_text(json.dumps(state['dynamics_reference']))
            (directory/'dynamics-actual.json').write_text(json.dumps(state.get('dynamics_actual',[])))
        result['hover_validation_passed']=bool(args.flight_mode=='dodge' and result['functional_passed']
            and not args.cpu_diagnostic and not state['mission_faults'])
        if args.scenario=='random_throws':result['continuous_avoidance_passed']=result['hover_validation_passed']
        if args.finish=='hover':
            (directory/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
            (directory/'trajectory.json').write_text(json.dumps(state['samples']))
            (directory/'health-history.json').write_text(json.dumps(state['health_history']))
            print(json.dumps({'report':str(directory),**result},indent=2,ensure_ascii=False),flush=True)
            if result['hover_validation_passed']:
                print('Observation passed. Simulation stays active at the hover target. Ctrl+C closes this simulation; no landing command will be sent.',flush=True)
            else:
                print('Observation FAILED; return to the hover target is not confirmed. Check summary.json and bridge status. Ctrl+C closes this simulation.',flush=True)
            # Keep safety monitoring and references running. The outcome above is
            # the fixed observation window, not an unlimited-duration guarantee.
            state['mission']=False
            while not rospy.is_shutdown():
                wait(lambda:True,1,'holding')
                time.sleep(.2)
    except KeyboardInterrupt:result['interrupted']=True
    except Exception as e:result['error']=str(e)
    finally:
        # A second Ctrl+C must not abort cleanup before the master is stopped.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        print('Stopping this simulation and its ROS processes; please wait...',flush=True)
        state['mission']=False
        if args.finish=='land' and state['control'] is not None and state['control'].fcu_arm_state:
            try:
                rospy.wait_for_service('/uav1/omnirisk/end_mission',timeout=3)
                released=rospy.ServiceProxy('/uav1/omnirisk/end_mission',Trigger)()
                result['control_released']=bool(released.success)
            except Exception as e:result['control_release_error']=str(e)
            try:
                land=actionlib.SimpleActionClient('/uav1/sunray/uav_control/land',LandAction)
                if land.wait_for_server(rospy.Duration(3)):
                    land.send_goal(LandGoal(land_max_velocity=.5))
                    result['landing_success']=bool(land.wait_for_result(rospy.Duration(30)) and land.get_result().success)
            except Exception as e:result['landing_error']=str(e)
        result['passed']=bool(result['passed'] and (args.finish!='land' or result.get('landing_success',False)))
        try:
            params=subprocess.check_output(['rosparam','dump','/dev/stdout'],text=True,timeout=5)
            (directory/'parameters.yaml').write_text(params)
        except Exception:pass
        result['cleanup']=stop_process_trees(children)
        with socket.socket() as probe:
            probe.settimeout(1.)
            result['cleanup']['ros_port_released']=probe.connect_ex(('127.0.0.1',args.port))!=0
        if result['cleanup']['remaining_pids'] or not result['cleanup']['ros_port_released']:
            print('Cleanup incomplete: '+json.dumps(result['cleanup']),flush=True)
        else:
            print(f'Simulation stopped; ROS port {args.port} released.',flush=True)
        for stream in streams:stream.close()
        result['mission_faults']=state['mission_faults']
        (directory/'health-history.json').write_text(json.dumps(state['health_history']))
        (directory/'trajectory.json').write_text(json.dumps(state['samples']))
        (directory/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
        print(json.dumps({'report':str(directory),**result},indent=2,ensure_ascii=False))
    return 0 if result['passed'] or (args.cpu_diagnostic and result['functional_passed'] and result.get('landing_success')) else 1

if __name__=='__main__':raise SystemExit(main())
