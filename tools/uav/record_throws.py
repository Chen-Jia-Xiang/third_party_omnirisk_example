#!/usr/bin/env python3
"""Interactive perception and planner preview: 1=start, 0=save; no control bridge."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

import yaml

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO
ROS_PACKAGE = PACKAGE / 'sunray_omnirisk_example' if (PACKAGE / 'sunray_omnirisk_example').is_dir() else PACKAGE
TOPICS = [
    '/uav1/livox/lidar', '/uav1/livox/imu', '/uav1/livox/alignment',
    '/uav1/livox/lidar_aligned', '/uav1/livox/imu_aligned', '/uav1/livox/lidar_pointcloud',
    '/uav1/omnirisk/perception/cloud_registered', '/uav1/omnirisk/perception/cloud_odom',
    '/m_detector/point_out', '/m_detector/frame_out',
    '/uav1/omnirisk/perception/static_cloud', '/uav1/omnirisk/perception/tracks',
    '/m_detector/tentative_tracks', '/m_detector/predicted_tracks',
    '/uav1/sunray/localization/local_odom_measured', '/uav1/sunray/localization/odom_state',
    '/uav1/sunray/uav_control/control_state', '/uav1/mavros/state', '/uav1/mavros/extended_state',
    '/uav1/omnirisk/diagnostics', '/uav1/livox/diagnostics', '/tf', '/tf_static', '/rosout_agg']
TOPICS += ['/uav1/omnirisk/input/odom', '/uav1/omnirisk/capture/reference',
           '/uav1/omnirisk/capture/goal', '/uav1/omnirisk/health', '/uav1/omnirisk/metrics',
           '/omnirisk/depth_input', '/omnirisk/best_traj_visual', '/omnirisk/all_trajs_visual',
           '/omnirisk/dynamic_score_trajs_visual', '/omnirisk/dodge_state',
           '/uav1/sunray/uav_control/control_cmd', '/uav1/mavros/setpoint_raw/local',
           '/uav1/mavros/setpoint_raw/attitude']


def stop(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            raise RuntimeError('进程尚未退出，请保留日志，不要删除 .active 文件')


def make_launch(output, profile):
    root = ET.Element('launch')
    group = ET.SubElement(root, 'group', ns='uav1/omnirisk')
    node = ET.SubElement(group, 'node', pkg='sunray_omnirisk_example',
                         type='cloud_registration.py', name='cloud_registration',
                         required='true', output='screen')
    for key, value in [('sensor_frame', profile['sensor_frame']),
                       ('input_type', profile['cloud_input_type']), ('point_stride', profile['point_stride'])]:
        ET.SubElement(node, 'param', name=key, value=str(value))
    for key in ['sensor_offset', 'sensor_rotation_deg']:
        ET.SubElement(node, 'rosparam', param=key).text = json.dumps(profile[key])
    ET.SubElement(node, 'remap', attrib={'from': 'input/cloud', 'to': profile['cloud_topic']})
    ET.SubElement(node, 'remap', attrib={'from': 'input/odom', 'to': profile['odom_topic']})
    ET.SubElement(group, 'rosparam', file=str(output / 'detector.capture.yaml'))
    detector = ET.SubElement(group, 'node', pkg='m_detector', type='dynfilter', name='dynfilter',
                             required='true', output='screen')
    for source, target in [('/m_detector/std_points', 'perception/static_cloud'),
                           ('/m_detector/confirmed_tracks', 'perception/tracks')]:
        ET.SubElement(detector, 'remap', attrib={'from': source, 'to': target})
    ET.SubElement(group, 'node', pkg='topic_tools', type='relay', name='odom_interface',
                  args=profile['odom_topic'] + ' input/odom', required='true')
    policy = ET.SubElement(group, 'node', pkg='sunray_omnirisk_example', type='policy_node.py',
                           name='omnirisk', required='true', output='screen',
                           attrib={'launch-prefix': os.environ.get('OMNIRISK_PYTHON', str(REPO / '.venv-omnirisk/bin/python')),
                                   'args': '--weight_path ' + str(PACKAGE / 'models/tensorrt/omnirisk_trt.pth') +
                                           ' --flight_mode dodge --use_tensorrt 1'})
    ET.SubElement(policy, 'rosparam', file=str(ROS_PACKAGE / 'config/policy.yaml'))
    settings = dict(flight_mode='dodge', hover_test=True, auto_takeoff=False,
                    capture_preview=True, continuous_dodge_reference=True,
                    dodge_hold_after=1.0, dodge_stop_time=0.6,
                    reference_tracking_limit=0.75, reference_odom_timeout=0.15,
                    network_capture_dir=str(output / 'network'),
                    ctrl_topic='/uav1/omnirisk/capture/reference',
                    goal_topic='/uav1/omnirisk/capture/goal')
    ET.SubElement(policy, 'rosparam', param='settings').text = yaml.safe_dump(settings)
    ET.SubElement(policy, 'param', name='algorithm/trajectory_refresh_timeout', value='0.3', type='double')
    ET.SubElement(policy, 'param', name='capture_network_enabled', value='false', type='bool')
    ET.ElementTree(root).write(output / 'perception.launch', encoding='unicode')


def summarize(output, start, end):
    """Inventory within user-marked interval, not automatic box identification."""
    import rosbag
    counts = Counter()
    raw_points = 0
    nonempty = matched = 0
    ids = set()
    bags = sorted(output.glob('capture*.bag'))
    for path in bags:
        with rosbag.Bag(str(path)) as bag:
            for topic, msg, stamp in bag.read_messages():
                if not start <= stamp.to_sec() <= end:
                    continue
                counts[topic] += 1
                if topic == '/uav1/livox/lidar':
                    raw_points += msg.point_num
                if topic == '/uav1/omnirisk/perception/tracks':
                    nonempty += bool(msg.tracks)
                    matched += sum(x.matched for x in msg.tracks)
                    ids.update(x.track_uid for x in msg.tracks)
    summary = dict(start=start, end=end, duration_s=end-start, topic_counts=dict(counts),
                   raw_points=raw_points, confirmed_nonempty_frames=nonempty,
                   matched_observations=matched, track_ids=sorted(ids),
                   missing_required_topics=[t for t in REQUIRED if not counts[t]],
                   note='仅统计数据流，不把目标ID当作盒子，也不把全局点数当作盒子检出证据。')
    import numpy as np
    tensor_files = list((output / 'network').glob('*.npz'))
    commits = installs = threats = 0
    for path in tensor_files:
        with np.load(path, allow_pickle=False) as tensors:
            commits += bool(tensors.get('trajectory_committed', False))
            installs += bool(tensors.get('trajectory_installed', False))
            threats += bool(tensors['threat_detected'])
    summary.update(network_frames=len(tensor_files), trajectory_commits=commits,
                   trajectory_installs=installs, threat_frames=threats,
                   control_bridge_enabled=False,
                   preview_reference_messages=counts['/uav1/omnirisk/capture/reference'])
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print('录包保存完成。原始点数={}，已确认目标非空帧={}，轨迹ID数={}。'.format(raw_points, nonempty, len(ids)), flush=True)
    print('网络记录={}帧，轨迹提交={}，轨迹安装={}，预览运动参考={}条；控制桥关闭。'.format(
        len(tensor_files), commits, installs, summary['preview_reference_messages']), flush=True)
    if summary['missing_required_topics']:
        print('警告：缺少必要数据：' + ', '.join(summary['missing_required_topics']), flush=True)


REQUIRED = ['/uav1/livox/lidar', '/uav1/livox/lidar_aligned',
            '/uav1/omnirisk/perception/cloud_registered', '/uav1/omnirisk/perception/cloud_odom',
            '/m_detector/point_out', '/m_detector/frame_out', '/uav1/omnirisk/perception/tracks',
            '/uav1/sunray/localization/local_odom_measured']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, default=REPO / 'profiles/hardware.local.yaml')
    parser.add_argument('--self-check', action='store_true', help='检查配置和launch生成，不启动ROS节点')
    args = parser.parse_args()
    config_path = ROS_PACKAGE / 'config/detector.yaml'
    params = yaml.safe_load(config_path.read_text())
    profile = yaml.safe_load(args.profile.read_text())['launch']
    output = Path(os.environ.get('OMNIRISK_LOG_DIR', PACKAGE/'logs')).expanduser().resolve()/'real_uav' / ('throw-capture-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    output.mkdir(parents=True)
    (output / 'detector.original.yaml').write_bytes(config_path.read_bytes())
    (output / 'hardware-profile.yaml').write_bytes(args.profile.read_bytes())
    params['dyn_obj'].update(publish_point_out=True, publish_frame_out=True, debug_publish=True)
    params['dyn_obj']['tracker'].update(debug_track_lifecycle=True, debug_bbox_prior_rejects=True,
                                        debug_distance_rejects=True, debug_association_rejects=True,
                                        debug_print_detections=True)
    (output / 'detector.capture.yaml').write_text(yaml.safe_dump(params, sort_keys=False))
    make_launch(output, profile)
    manifest = dict(topics=TOPICS, profile=profile, detector_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    box_dimensions_m=[.20, .15, .10], nominal_release_distance_m=3.5,
                    control_bridge_enabled=False, reference_topic='/uav1/omnirisk/capture/reference',
                    note='网络推理和规划预览；记录完整原始输入和诊断输出，不发送飞行控制命令。调试发布可能增加处理负载。')
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('日志目录：' + str(output), flush=True)
    if args.self_check:
        ET.parse(output / 'perception.launch')
        print('配置/launch检查通过；未启动ROS节点。')
        return

    import rospy
    import rosnode
    from rospy.msg import AnyMsg
    from geometry_msgs.msg import QuaternionStamped, PoseStamped
    from nav_msgs.msg import Odometry
    rospy.init_node('throw_capture_console', anonymous=True, disable_signals=True)
    existing = rosnode.get_node_names()
    conflicts = [n for n in existing if n.startswith('/uav1/omnirisk/')]
    if conflicts:
        raise RuntimeError('请先退出已有OmniRisk程序，避免重复感知/控制：' + ', '.join(conflicts))
    launch = recorder = None
    start = end = None
    observed = {}
    subs = [rospy.Subscriber(topic, Odometry if topic == profile['odom_topic'] else AnyMsg,
                            lambda msg, key=topic: observed.update({key: time.monotonic()}), queue_size=1)
            for topic in REQUIRED]
    events = open(output / 'events.jsonl', 'a', buffering=1)

    def event(kind):
        stamp = rospy.Time.now().to_sec()
        events.write(json.dumps(dict(event=kind, ros_time=stamp, wall_time=time.time())) + '\n')
        return stamp

    try:
        with open(output / 'perception.log', 'w') as log, open(output / 'record.log', 'w') as rec_log:
            launch = subprocess.Popen(['roslaunch', str(output / 'perception.launch')],
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 90
            while any(t not in observed for t in REQUIRED):
                if launch.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('感知未就绪，缺少：' + ', '.join(t for t in REQUIRED if t not in observed))
                time.sleep(.1)
            rospy.wait_for_message('/uav1/omnirisk/health', AnyMsg, timeout=120)
            print('感知与OmniRisk已启动，控制桥关闭。输入 1 开始录制；输入 0 结束并保存。', flush=True)
            while True:
                command = input('指令 [1开始 / 0结束] > ').strip()
                if command == '0':
                    end = event('stop_requested')
                    break
                if command != '1':
                    print('请输入1或0。')
                    continue
                if recorder is not None:
                    print('已在录制，可继续抛盒子，完成后输入0。')
                    continue
                stale = [t for t in REQUIRED if time.monotonic() - observed.get(t, 0) > 2]
                if stale or launch.poll() is not None:
                    raise RuntimeError('输入/感知已中断：' + ', '.join(stale))
                # Alignment may be latched before recording: preserve it explicitly.
                alignment = rospy.wait_for_message('/uav1/livox/alignment', QuaternionStamped, timeout=5)
                (output / 'alignment.yaml').write_text(str(alignment) + '\n')
                subprocess.run(['rosparam', 'dump', str(output / 'runtime_params.yaml'), '/uav1/omnirisk'], check=True)
                recorder = subprocess.Popen(['rosbag', 'record', '--buffsize=512', '--split', '--size=1024',
                                             '-O', str(output / 'capture.bag')] + TOPICS,
                                            stdout=rec_log, stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic() + 15
                while not list(output.glob('capture*.bag.active')):
                    if recorder.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError('录包启动失败，请看record.log')
                    time.sleep(.1)
                time.sleep(.5)
                if recorder.poll() is not None:
                    raise RuntimeError('录包异常退出')
                start = event('recording_ready')
                rospy.set_param('/uav1/omnirisk/omnirisk/capture_network_enabled', True)
                # Diagnostic-only goal and output topics have no control-bridge consumer.
                odom = rospy.wait_for_message(profile['odom_topic'], Odometry, timeout=5)
                goal = PoseStamped(header=odom.header, pose=odom.pose.pose)
                goal_pub = rospy.Publisher('/uav1/omnirisk/capture/goal', PoseStamped, queue_size=1, latch=True)
                deadline = time.monotonic() + 5
                while goal_pub.get_num_connections() == 0 and time.monotonic() < deadline:
                    time.sleep(.05)
                if not goal_pub.get_num_connections():
                    raise RuntimeError('OmniRisk诊断目标订阅未就绪')
                goal_pub.publish(goal)
                print('正在录制原始雷达、M-detector、网络张量和规划预览！先静止约5秒，再逐个抛盒子；完成后静止约5秒，输入0保存。', flush=True)
    except (KeyboardInterrupt, EOFError):
        end = event('interrupted_stop')
        print('\n正在保存，请等待……', flush=True)
    finally:
        rospy.set_param('/uav1/omnirisk/omnirisk/capture_network_enabled', False)
        if start is not None and end is None:
            end = event('error_stop')
        try:
            stop(recorder)
        finally:
            stop(launch)
            events.close()
            rospy.signal_shutdown('capture finished')
    if start is not None:
        summarize(output, start, end)
    print('目录：' + str(output))
    print('请保留全部日志，并告知投掷次数、方向；盒子身份和漏检需要点云逐帧核对。')


if __name__ == '__main__':
    main()
