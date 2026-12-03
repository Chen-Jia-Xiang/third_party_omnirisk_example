#!/usr/bin/env python3
"""Replay only policy inputs on a dedicated local ROS master; no flight nodes."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
import yaml
from capture_paths import resolve_policy_resources


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('capture', type=Path)
    ap.add_argument('output', type=Path, nargs='?', default=Path(os.environ.get('OMNIRISK_LOG_DIR', Path(__file__).resolve().parents[2]/'logs')).expanduser().resolve()/'replay'/time.strftime('%Y%m%d-%H%M%S-throws'))
    ap.add_argument('--baseline', action='store_true')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ROS_MASTER_URI='http://127.0.0.1:11329', ROS_HOSTNAME='127.0.0.1', ROS_IP='127.0.0.1')
    # Fail if the port is already owned. Never attach to an existing graph.
    import socket
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 11329))
    tree = ET.parse(args.capture / 'perception.launch')
    group = tree.getroot().find('group')
    for child in list(group):
        if child.tag == 'node' and child.get('name') != 'omnirisk':
            group.remove(child)
        elif child.tag == 'rosparam' and child.get('file'):
            child.set('file', str((args.capture/'detector.capture.yaml').resolve()))
    policy = group.find('node')
    resolve_policy_resources(policy, args.capture.resolve())
    settings = policy.find("rosparam[@param='settings']")
    cfg = yaml.safe_load(settings.text)
    cfg.update(auto_takeoff=False, capture_preview=True, visualize=False,
               continuous_dodge_reference=not args.baseline,
               dodge_hold_after=0.2 if args.baseline else 1.0,
               reference_tracking_limit=0.75, reference_odom_timeout=0.15,
               dodge_stop_time=0.6, network_capture_dir=str(args.output / 'network'),
               ctrl_topic='/replay/reference')
    settings.text = yaml.safe_dump(cfg)
    policy.find("param[@name='capture_network_enabled']").set('value', 'true')
    if not args.baseline:
        ET.SubElement(policy, 'param', name='algorithm/trajectory_refresh_timeout', value='0.3', type='double')
    tree.write(args.output / 'replay.launch')
    processes = []
    files = []
    def start(argv, name):
        log = open(args.output / (name + '.log'), 'w'); files.append(log)
        p = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        processes.append(p)
        return p
    try:
        start(['roscore', '-p', '11329'], 'master')
        time.sleep(2)
        subprocess.run(['rosparam', 'set', '/use_sim_time', 'true'], env=env, check=True)
        policy_proc = start(['roslaunch', str(args.output / 'replay.launch')], 'policy')
        # CUDA/TensorRT initialization; subscriptions exist only after initialization.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if policy_proc.poll() is not None:
                raise RuntimeError('policy exited; inspect policy.log')
            info = subprocess.run(['rosnode', 'info', '/uav1/omnirisk/omnirisk'], env=env, capture_output=True, text=True)
            if '/uav1/omnirisk/perception/cloud_registered' in info.stdout:
                break
            time.sleep(0.5)
        else:
            raise RuntimeError('policy subscriptions not ready')
        start(['rosbag', 'record', '-O', str(args.output / 'references.bag'),
               '/replay/reference', '/uav1/omnirisk/health'], 'record')
        time.sleep(1)
        # Explicit allowlist excludes recorded flight commands and all flight-state topics.
        topics = ['/uav1/omnirisk/' + t for t in (
            'capture/goal', 'input/odom', 'perception/cloud_registered',
            'perception/static_cloud', 'perception/tracks')]
        player = start(['rosbag', 'play', '--clock', '--delay=1', str(args.capture / 'capture_0.bag'),
                        '--topics'] + topics, 'play')
        player.wait(timeout=60)
        if player.returncode:
            raise RuntimeError('bag playback failed')
    finally:
        for p in reversed(processes):
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
                try: p.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=5)
        for f in files: f.close()


if __name__ == '__main__':
    main()
