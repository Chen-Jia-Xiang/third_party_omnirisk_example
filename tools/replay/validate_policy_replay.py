#!/usr/bin/env python3
"""Replay recorded policy inputs on an owned master, with no flight-control nodes."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import xml.etree.ElementTree as ET
import yaml
from capture_paths import resolve_policy_resources


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--flight',type=Path,required=True)
    ap.add_argument('--template',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=Path(os.environ.get('OMNIRISK_LOG_DIR', Path(__file__).resolve().parents[2]/'logs')).expanduser().resolve()/'replay'/time.strftime('%Y%m%d-%H%M%S-policy'))
    ap.add_argument('--baseline-backup',type=Path)
    ap.add_argument('--tracks-override',type=Path)
    ap.add_argument('--start',type=float,default=150.)
    ap.add_argument('--duration',type=float,default=70.)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    port=11329
    with socket.socket() as probe:probe.bind(('127.0.0.1',port))
    env=dict(os.environ,ROS_MASTER_URI='http://127.0.0.1:%d'%port,ROS_HOSTNAME='127.0.0.1',ROS_IP='127.0.0.1')
    tree=ET.parse(args.template);group=tree.getroot().find('group')
    for child in list(group):
        if child.tag=='node' and child.get('name')!='omnirisk':group.remove(child)
        elif child.tag=='rosparam':child.set('file',str((args.flight/'detector.yaml.original').resolve()))
    node=group.find('node');settings=node.find("rosparam[@param='settings']")
    resolve_policy_resources(node, args.flight.resolve())
    cfg=yaml.safe_load(settings.text)
    cfg.update(yaml.safe_load((args.flight/'flight-test-overrides.yaml').read_text())['omnirisk']['settings'])
    cfg.update(auto_takeoff=False,capture_preview=True,visualize=False,
               ctrl_topic='/replay/reference',goal_topic='/uav1/omnirisk/policy_goal',
               network_capture_dir=str(args.output/'network'))
    if args.tracks_override:cfg['tracks_topic']='/replay/tracks'
    settings.text=yaml.safe_dump(cfg)
    param=node.find("param[@name='capture_network_enabled']")
    if param is None:param=ET.SubElement(node,'param',name='capture_network_enabled')
    param.set('value','true')
    ET.SubElement(node,'param',name='algorithm/trajectory_refresh_timeout',value='0.3',type='double')
    if args.baseline_backup:
        relative=Path('example_pro/third_party_omnirisk_example/omnirisk')
        source=args.root/'omnirisk' if (args.root/'omnirisk').is_dir() else args.root/relative
        backup=args.baseline_backup/'omnirisk' if (args.baseline_backup/'omnirisk').is_dir() else args.baseline_backup/relative
        baseline=args.output/'baseline-core';baseline.mkdir()
        for entry in source.iterdir():
            if entry.name=='policy':shutil.copytree(entry,baseline/entry.name,ignore=shutil.ignore_patterns('__pycache__'))
            elif entry.name!='omnirisk_node.py':(baseline/entry.name).symlink_to(entry)
        for name in ('omnirisk_node.py','policy/state_transform.py'):
            shutil.copy2(backup/name,baseline/name)
        runner=args.output/'run_baseline.py'
        runner.write_text('import sys,runpy\nsys.path.insert(0,%r)\nsys.argv=[%r]+sys.argv[2:]\nrunpy.run_path(%r,run_name="__main__")\n'%(str(baseline),str(baseline/'omnirisk_node.py'),str(baseline/'omnirisk_node.py')))
        node.set('launch-prefix',node.get('launch-prefix')+' '+str(runner))
    tree.write(args.output/'replay.launch')
    processes=[];files=[]
    def start(command,name):
        log=open(args.output/(name+'.log'),'w');files.append(log)
        process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(process);return process
    try:
        start(['roscore','-p',str(port)],'master');time.sleep(2)
        subprocess.run(['rosparam','set','/use_sim_time','true'],env=env,check=True)
        policy=start(['roslaunch',str(args.output/'replay.launch')],'policy')
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            if policy.poll() is not None:raise RuntimeError('policy exited')
            info=subprocess.run(['rosnode','info','/uav1/omnirisk/omnirisk'],env=env,capture_output=True,text=True)
            if '/uav1/omnirisk/perception/cloud_registered' in info.stdout:break
            time.sleep(.5)
        else:raise RuntimeError('policy subscriptions not ready')
        start(['rosbag','record','-O',str(args.output/'results.bag'),'/replay/reference','/uav1/omnirisk/health','/uav1/omnirisk/metrics'],'record')
        time.sleep(1.)
        topics=['/uav1/omnirisk/'+name for name in ('policy_goal','input/odom','perception/cloud_registered','perception/static_cloud','perception/tracks')]
        bags=sorted(args.flight.glob('flight_*.bag'))
        if not bags:raise RuntimeError('no flight bags')
        if args.tracks_override:
            import rosbag
            arrivals={}
            for path in bags:
                with rosbag.Bag(str(path)) as bag:
                    for _,msg,stamp in bag.read_messages(topics=['/uav1/omnirisk/perception/tracks']):
                        arrivals[msg.header.stamp.to_nsec()]=stamp
            replacement=args.output/'replacement-tracks.bag'
            with rosbag.Bag(str(args.tracks_override)) as source, rosbag.Bag(str(replacement),'w') as out:
                for _,msg,_ in source.read_messages(topics=['/replay/tracks']):
                    stamp=arrivals.get(msg.header.stamp.to_nsec())
                    if stamp is not None:out.write('/replay/tracks',msg,stamp)
            topics.remove('/uav1/omnirisk/perception/tracks');topics.append('/replay/tracks')
            bags.append(replacement)
        player=start(['rosbag','play','--clock','--delay=1','--start',str(args.start),'--duration',str(args.duration)]+[str(p) for p in bags]+['--topics']+topics,'play')
        player.wait(timeout=args.duration+40)
        if player.returncode:raise RuntimeError('playback failed')
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGINT)
                try:process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=5)
        for log in files:log.close()

if __name__=='__main__':main()
