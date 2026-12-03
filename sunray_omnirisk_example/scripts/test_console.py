#!/usr/bin/env python3
"""Interactive real-vehicle test; no action is sent until a menu selection."""
import os
import json
from pathlib import Path
import signal
import sys
import subprocess
import time
import math
import shutil
import tempfile
import threading
import actionlib
import rospy
import rospkg
from mavros_msgs.msg import ExtendedState, State
from mavros_msgs.srv import CommandBool
from sunray_msgs.msg import UAVControlState, TakeoffAction, TakeoffGoal, LandAction, LandGoal, JoyState
from std_srvs.srv import Trigger, SetBool
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Log
from diagnostic_msgs.msg import DiagnosticArray
from sensor_msgs.msg import PointCloud2, Imu
from m_detector.msg import TrackedObjectArray
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from sunray_omnirisk.encounter_log import ODOM, RECEIPT, write_summary

PREVIEW_REF = '/uav1/omnirisk/capture/reference'
PREVIEW_GOAL = '/uav1/omnirisk/capture/goal'
THREAT_TOPIC = '/uav1/omnirisk/threat_tracks'


class TakeoffPoseWatch:
    timeout = 2.0

    def __init__(self):
        self.lock = threading.Lock()
        self.changed = None

    @staticmethod
    def pose(msg):
        value = msg.pose.pose
        position = (value.position.x, value.position.y, value.position.z)
        rotation = (value.orientation.x, value.orientation.y, value.orientation.z, value.orientation.w)
        norm = math.hypot(*rotation)
        if (msg.header.frame_id != 'uav1/sunray_local' or not all(map(math.isfinite, position))
                or not math.isfinite(norm) or abs(norm-1.) > .01):
            return None
        return position, tuple(component/norm for component in rotation)

    def start(self, baseline):
        pose = self.pose(baseline)
        if pose is None:
            raise RuntimeError('起飞定位保护：起飞前实测位姿无效，未发送起飞指令')
        with self.lock:
            self.position, self.rotation = pose
            self.stamp = baseline.header.stamp
            self.changed = self.received = time.monotonic()

    def observe(self, msg):
        stamp = msg.header.stamp
        if not 0 <= (rospy.Time.now()-stamp).to_sec() < .1:
            return
        pose = self.pose(msg)
        if pose is None:
            return
        position, rotation = pose
        with self.lock:
            now = time.monotonic()
            if self.changed is None or now-self.changed > self.timeout or stamp <= self.stamp:
                return
            self.stamp, self.received = stamp, now
            if (math.dist(position, self.position) > 1e-6 or
                    min(math.dist(rotation, self.rotation),
                        math.dist(rotation, tuple(-component for component in self.rotation))) > 1e-6):
                self.position, self.rotation, self.changed = position, rotation, now

    def failure(self):
        with self.lock:
            now = time.monotonic()
            if now-self.changed > self.timeout:
                reason = '没有新的有效实测位姿' if now-self.received > self.timeout else '实测位置和姿态均未变化'
                return '%s已超过 2 秒（%.2f 秒）' % (reason, now-self.changed)


class Console:
    preview_only = False
    dodge_open = False

    def __init__(self):
        package = Path(rospkg.RosPack().get_path('sunray_omnirisk_example'))
        self.root = next((p for p in (package.parent, package) if (p/'tools/uav/run.sh').is_file()), None)
        if self.root is None:
            raise RuntimeError('Cannot locate OmniRisk tools/uav')
        # roslaunch redirects node stdin. Use the controlling SSH/local terminal.
        try:
            self.tty = open('/dev/tty', 'w', buffering=1)
            self.tty_input = open('/dev/tty', 'r')
        except OSError:
            # roslaunch starts a new session, so /dev/tty is unavailable even
            # when its parent has an SSH PTY. Open that explicit PTY instead.
            terminal = os.readlink('/proc/%d/fd/0' % os.getppid())
            if not terminal.startswith('/dev/pts/'):
                raise RuntimeError('需要交互终端：请使用 ssh -t 登录后运行 roslaunch')
            self.tty = open(terminal, 'w', buffering=1)
            self.tty_input = open(terminal, 'r')
        self.terminal_ownership = False
        self.mission_requested = False
        self.algorithm_prepared = False
        self.child = None
        self.log = None
        self.flight_dir = None
        self.key_logging = False
        self.flight_log = None
        self.recorder = None
        self.recorder_log = None
        self.recorder_warned = False
        self.bridge_was_active = False
        self.preview_only = False
        self.preview_started = False
        self.display_odom = None
        self.target_ids = ()
        self.last_target_output = 0.
        self.threat_ids = ()
        self.last_threat_output = 0.
        self.dodge_number = 0
        self.dodge_open = False
        self.last_reference_output = 0.
        sys.path.insert(0, str(self.root/'omnirisk'))
        from control_msg import PositionCommand
        self.reference_type = PositionCommand
        self.display_subs = [
            rospy.Subscriber('/uav1/omnirisk/input/odom', Odometry,
                             lambda msg: setattr(self, 'display_odom', msg), queue_size=1),
            rospy.Subscriber('/uav1/omnirisk/perception/tracks', TrackedObjectArray,
                             self.target_status, queue_size=1),
            rospy.Subscriber(THREAT_TOPIC, String, self.threat_status, queue_size=10),
            rospy.Subscriber('/uav1/omnirisk/reference/trace', String,
                             self.reference_status, queue_size=10)]
        self.last_fsm_state = None
        self.safety_log_sub = rospy.Subscriber('/rosout_agg', Log, self.safety_log, queue_size=100)
        self.fsm_state_sub = rospy.Subscriber('/uav1/sunray/uav_control/control_state',
                                              UAVControlState, self.safety_state, queue_size=20)
        self.bridge_status_sub = rospy.Subscriber(
            '/uav1/omnirisk/diagnostics', DiagnosticArray,
            self.bridge_status, queue_size=10)
        self.profile = rospy.get_param('~profile', str(self.root/'profiles/hardware.local.yaml'))
        self.height = float(rospy.get_param('~takeoff_height', .9))
        self.speed = float(rospy.get_param('~takeoff_speed', .3))
        self.land_speed = float(rospy.get_param('~land_speed', .3))
        for x in (self.height, self.speed, self.land_speed):
            if not math.isfinite(x) or x <= 0:
                raise ValueError('heights and speeds must be finite and positive')

    def safety_log(self, msg):
        if msg.name == '/uav1/omnirisk/omnirisk' and msg.msg.startswith('避障失败，无可选轨迹'):
            if 0 <= (rospy.Time.now() - msg.header.stamp).to_sec() < 2.:
                prefix = '[仅预览] ' if self.preview_only else '' if self.bridge_was_active else '[未接管] '
                self.say(prefix + msg.msg)
            return
        if msg.name != '/uav1/sunray_uav_control_node':
            return
        if msg.msg.startswith('heading alignment unavailable:'):
            self.say('[控制器诊断] 飞控 IMU 与本地里程计姿态无法进行航向对齐：样本无效、过期或时间不同步。')
        elif msg.msg.startswith('controller error:'):
            self.say('[控制器诊断] ' + msg.msg)

    def safety_state(self, msg):
        previous, self.last_fsm_state = self.last_fsm_state, msg.control_state
        if previous == UAVControlState.TAKEOFF and msg.control_state == UAVControlState.LAND:
            self.say('[降落] 控制器从起飞直接转入降落，未进入悬停。具体原因请对照同时刻的控制器诊断。')

    def dodge_label(self):
        return ('[仅预览轨迹 #%d]' if self.preview_only else '[第 #%d 次避障]') % self.dodge_number

    def bridge_status(self, msg):
        if not 0 <= (rospy.Time.now() - msg.header.stamp).to_sec() < 1.0:
            return
        for status in msg.status:
            if status.name != 'omnirisk/control_bridge':
                continue
            values = {v.key: v.value for v in status.values}
            active = values.get('active') == 'True'
            if self.bridge_was_active and not active:
                if self.dodge_open:
                    self.say('%s 中止：控制桥已退出接管（桥状态事件，无对应参考点）' % self.dodge_label())
                    self.dodge_open = False
                self.say('OmniRisk 已退出接管：%s。当前不执行算法避障；请检查状态，稳定悬停后输入3重新申请。' % status.message)
            if active and time.monotonic()-getattr(self,'last_bridge_debug',0.)>=1.0:
                self.last_bridge_debug=time.monotonic()
                self.say('[OmniRisk调试] accepted=%s rejected=%s inputs=%s' %
                         (values.get('accepted'),values.get('rejected'),values.get('inputs','未提供')), terminal=False)
            if self.bridge_was_active and not active:
                self.say('[退出瞬间输入] '+values.get('failure_inputs','未提供'))
            self.bridge_was_active = active

    def target_status(self, msg):
        if not self.flight_log or not 0 <= (rospy.Time.now()-msg.header.stamp).to_sec() < .3:
            return
        tracks = [track for track in msg.tracks if track.confirmed]
        ids = tuple(sorted(track.track_uid for track in tracks))
        now = time.monotonic()
        if ids == self.target_ids and (not ids or now-self.last_target_output < .5):
            return
        self.target_ids, self.last_target_output = ids, now
        if not tracks:
            self.say('[目标] 当前无已确认目标', terminal=False)
            return
        odom = self.display_odom
        aligned = (odom and odom.header.frame_id == msg.header.frame_id and msg.header.frame_id
                   and abs((msg.header.stamp-odom.header.stamp).to_sec()) < .1)
        details = []
        for track in tracks[:6]:
            relative = '相对位置不可用'
            if aligned:
                pose = odom.pose.pose
                dx, dy, dz = (getattr(track.position, axis)-getattr(pose.position, axis) for axis in 'xyz')
                relative = '中心距 %.2f m' % math.sqrt(dx*dx+dy*dy+dz*dz)
                quat = pose.orientation
                norm = sum(getattr(quat, axis)**2 for axis in 'xyzw')
                if math.isfinite(norm) and norm > 1e-8:
                    yaw = math.atan2(2*(quat.w*quat.z+quat.x*quat.y), norm-2*(quat.y**2+quat.z**2))
                    relative += ' 前/左/上=(%.2f,%.2f,%.2f)m' % (math.cos(yaw)*dx+math.sin(yaw)*dy,
                                -math.sin(yaw)*dx+math.cos(yaw)*dy, dz)
            vel = track.velocity
            speed = '地速XYZ=(%.2f,%.2f,%.2f)m/s' % (vel.x,vel.y,vel.z)
            details.append('#%s %s %s' % (track.track_uid,relative,speed))
        self.say('[目标] %d个：%s' % (len(tracks), '；'.join(details)), terminal=False)

    def threat_status(self, msg):
        report = json.loads(msg.data)
        stamp = rospy.Time(*divmod(report['stamp_ns'], 10**9))
        if not 0 <= (rospy.Time.now()-stamp).to_sec() < .3:
            return
        targets = report['targets']
        ids = tuple(sorted(target['track_uid'] for target in targets))
        now = time.monotonic()
        if ids == self.threat_ids and (not ids or now-self.last_threat_output < .5):
            return
        self.threat_ids, self.last_threat_output = ids, now
        for target in targets:
            offset = target['offset_flu']
            self.say('[避障威胁 #%d] 中心距 %.2f m | 前/左/上=(%.2f,%.2f,%.2f)m | 地速XYZ=(%.2f,%.2f,%.2f)m/s' %
                     (target['track_uid'], math.hypot(*offset), *offset, *target['velocity']))

    def reference_status(self, msg):
        preview = self.preview_only
        if not (self.preview_started if preview else self.bridge_was_active):
            return
        trace = json.loads(msg.data)
        stamp_ns = trace['reference_stamp_ns']
        stamp = rospy.Time(*divmod(stamp_ns, 10**9))
        if not 0 <= (rospy.Time.now()-stamp).to_sec() < .1:
            return
        now = time.monotonic()
        sequence = trace['plan_sequence']
        identity = '参考时间戳=%d ns，规划序号=%s' % (stamp_ns, '无' if sequence is None else sequence)
        if sequence is not None:
            identity += '，规划输入时间戳=%d ns，候选=%s' % (trace['plan_stamp_ns'], trace['action_id'] if trace['action_id'] is not None else '无')
        if trace['flag'] == self.reference_type.TRAJECTORY_STATUS_READY:
            if not self.dodge_open:
                self.dodge_number += 1
                self.dodge_open = True
                state = '开始'
            elif now-self.last_reference_output >= .5:
                state = '执行中'
            else:
                return
            self.last_reference_output = now
            odom = self.display_odom
            current = '不可用'
            if odom is not None and abs((stamp-odom.header.stamp).to_sec()) < .1:
                measured = odom.pose.pose.position
                current = '(%.2f,%.2f,%.2f)m' % (measured.x,measured.y,measured.z)
            position = '(%.2f,%.2f,%.2f)m' % tuple(trace['position'])
            prefix = '%s %s' % (self.dodge_label(),state)
            observation = trace.get('first_reference_observation')
            if observation is not None:
                track_ns = observation['track_stamp_ns']
                ranges = '、'.join('#%d %.3f m' % (target['track_uid'], target['center_distance_m'])
                                  for target in observation['targets'])
                identity += '，首条参考时最近观测中心距=%s，目标帧时间戳=%s，里程计时间戳=%s' % (
                    ranges or '不可用:'+observation['status'], track_ns, observation['odom_stamp_ns'])
                if track_ns is not None:
                    identity += '，观测早于参考=%.3f ms' % ((stamp_ns-track_ns)/1e6)
            self.say('%s：当前位置=%s，参考位置=%s，%s' % (prefix,current,position,identity),
                     screen_text='%s | 当前位置 %s → 参考位置 %s' % (prefix,current,position))
        elif self.dodge_open:
            self.dodge_open = False
            state = {self.reference_type.TRAJECTORY_STATUS_EMPTY:'结束，返回保持/等待',
                     self.reference_type.TRAJECTORY_STATUS_COMPLETED:'完成', self.reference_type.TRAJECTROY_STATUS_ABORT:'中止'}.get(
                         trace['flag'], '停止，状态码 %s' % trace['flag'])
            summary = '%s %s' % (self.dodge_label(),state)
            self.say('%s，%s' % (summary,identity), screen_text=summary)

    def show_settings(self, health):
        base = '/uav1/omnirisk/'
        settings = rospy.get_param(base+'omnirisk/settings', {})
        tracker = rospy.get_param(base+'dyn_obj/tracker', {})
        self.say('[避障配置] 连续避障参考=%s，威胁消失后保持=%s s，平滑减速时长配置=%s s' % (
            health.get('continuous_dodge_reference', '未知'), settings.get('dodge_hold_after', '节点默认'),
            settings.get('dodge_stop_time', '节点默认')))
        from collections import defaultdict
        values = defaultdict(lambda: '未知', tracker)
        for text in (
                '聚类匹配/新建最少点数={cluster_min_points_process}/{cluster_min_points}，普通确认命中={min_init_hits}',
                '近距快确认={near_range_fast_confirm_en}，半径={near_range_fast_confirm_distance} m，命中={near_range_fast_confirm_hits}，最小位移={near_range_fast_confirm_min_displacement} m，路径效率下限={near_range_fast_confirm_min_path_efficiency}，接近速度下限={near_range_fast_confirm_min_closing_speed} m/s',
                '距离筛选={target_distance_filter_en}，水平/垂直距离上限={target_max_xy_distance}/{target_max_z_distance} m',
                '世界边界={target_origin_bbox_filter_en}，X=[{target_origin_bbox_min_x},{target_origin_bbox_max_x}]，Y=[{target_origin_bbox_min_y},{target_origin_bbox_max_y}]，Z=[{target_origin_bbox_min_z},{target_origin_bbox_max_z}] m；地面筛选={target_ground_filter_en}，最低Z={target_min_world_z} m',
                '体积筛选={target_volume_filter_en}，范围=[{target_min_bbox_volume},{target_max_bbox_volume}] m³；速度筛选={target_speed_filter_en}，地速门槛={target_min_speed} m/s，已达标后降速宽限={target_speed_filter_grace_time} s'):
            self.say('[目标筛选] '+text.format_map(values))
        if settings.get('center_distance_threat'):
            self.say('[避障触发] 同一已确认目标：当前三维中心距 < %s m、目标相对飞机正在靠近，且未来 1 s 内预测最近中心距 < 3 m。' % settings.get('threat_radius', '未知'))
        else:
            self.say('[避障触发] 未检测到中心距离双门槛模式。')

    def say(self, text, *, terminal=True, screen_text=None):
        if terminal:
            self.tty.write((text if screen_text is None else screen_text)+'\n'); self.tty.flush()
        if getattr(self, 'flight_log', None):
            self.flight_log.write(time.strftime('%Y-%m-%d %H:%M:%S')+' '+text+'\n')
            self.flight_log.flush()

    def select_flight_logging(self):
        while not rospy.is_shutdown():
            self.tty.write('是否记录此次飞行日志？1=完整记录，0=不记录，2=仅记录关键日志 > ')
            self.tty.flush()
            line = self.tty_input.readline()
            if not line: return False
            choice = line.strip()
            if choice=='0':
                self.say('本次不记录飞行数据和算法终端日志；ROS及飞控原有系统日志不受此选项控制。')
                return True
            if choice not in ('1','2'):
                self.say('请输入0、1或2。')
                continue
            try:
                self.start_flight_logging(key_only=choice=='2')
                return True
            except Exception as error:
                self.stop_flight_logging()
                self.flight_dir = None
                self.say('日志启动失败：%s；请重新选择0、1或2。' % error)
        return False

    def flight_capture_module(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('flight_test_config', self.root/'tools/uav/flight_test_config.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module

    def start_flight_logging(self, key_only=False):
        self.key_logging = key_only
        parent = Path(os.environ.get('OMNIRISK_LOG_DIR', self.root/'logs')).expanduser().resolve()/'real_uav'
        parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(parent).free < 1024**3:
            raise RuntimeError('可用空间不足1GiB')
        self.flight_dir = Path(tempfile.mkdtemp(prefix=time.strftime('%Y%m%d-%H%M%S')+'-', dir=str(parent)))
        self.flight_log = open(self.flight_dir/'console.log', 'w', buffering=1)
        self.recorder_log = open(self.flight_dir/'recorder.log', 'w')
        if Path(self.profile).is_file():
            shutil.copy2(self.profile, self.flight_dir/'hardware-profile.yaml')
        topics = [
            '/uav1/vrpn_client/pose', '/uav1/omnirisk/perception/tracks', THREAT_TOPIC,
            '/uav1/omnirisk/diagnostics',
            '/uav1/sunray/uav_control/control_state', '/uav1/sunray/uav_control/control_cmd',
            '/uav1/mavros/state', ODOM,
        ]
        if not self.preview_only:
            topics.append(RECEIPT)
        reference = PREVIEW_REF if self.preview_only else '/uav1/omnirisk/reference'
        topics.extend([reference, PREVIEW_GOAL if self.preview_only else '/uav1/omnirisk/policy_goal'])
        if key_only:
            topics.append('/uav1/omnirisk/metrics')
        else:
            if self.preview_only:
                from rosgraph.names import is_legal_name
                ball_topic = rospy.get_param('~ball_mocap_topic', '')
                if ball_topic and (not ball_topic.startswith('/') or ball_topic == '/' or not is_legal_name(ball_topic)):
                    raise ValueError('ball_mocap_topic 必须是球刚体的绝对 ROS 话题名')
                if ball_topic:
                    topics.append(ball_topic)
                    self.say('将订阅球动捕真值（仅录制）：'+ball_topic+'；请确认该刚体话题实际有消息。')
                topics.extend(['/uav1/sunray/odometry_measured', '/uav1/mavros/imu/data'])
            topics.extend(['/uav1/vrpn_client/twist', '/uav1/sunray/odometry',
                           '/uav1/sunray/localization/local_odom_measured', '/uav1/omnirisk/goal',
                           '/uav1/omnirisk/policy_goal', '/uav1/omnirisk/reference', '/uav1/omnirisk/health',
                           '/uav1/sunray/joystick_bridge/JoyState', '/uav1/mavros/extended_state',
                           '/uav1/mavros/local_position/odom', '/uav1/mavros/setpoint_raw/target_local',
                           '/uav1/mavros/setpoint_raw/target_attitude', reference+'/trace',
                           '/uav1/livox/lidar_aligned', '/uav1/omnirisk/perception/cloud_registered',
                           '/uav1/omnirisk/perception/static_cloud'])
            topics.extend(self.flight_capture_module().capture_topics(self.root))
        topics = sorted(set(topics))
        (self.flight_dir/'topics.txt').write_text('\n'.join(topics)+'\n')
        self.recorder = subprocess.Popen(
            ['rosbag', 'record', '--split', '--size=1024', '--buffsize=512', '--min-space=1G',
             '-O', str(self.flight_dir/'flight.bag')] + topics +
            (['__name:=omnirisk_preview_recorder'] if self.preview_only else []),
            stdin=subprocess.DEVNULL, stdout=self.recorder_log,
            stderr=subprocess.STDOUT, start_new_session=True)
        time.sleep(.5)
        if self.recorder.poll() is not None:
            raise RuntimeError('rosbag退出，请检查 '+str(self.flight_dir/'recorder.log'))
        self.say(('关键日志' if key_only else '完整日志')+'已开始记录：'+str(self.flight_dir))

    def snapshot_preview_frames(self):
        if not (self.preview_only and self.flight_dir and not self.key_logging):
            return
        import yaml
        try:
            transforms = {}
            for namespace, names in (
                ('/uav1/mocap_odom_node', ('local_from_mocap_translation', 'local_from_mocap_rotation_deg',
                                           'marker_to_body_translation', 'marker_to_body_rotation_deg')),
                ('/uav1/omnirisk/cloud_registration', ('sensor_frame', 'sensor_offset', 'sensor_rotation_deg')),
                ('/uav1/omnirisk/omnirisk/settings', ('frame_id', 'lidar_points_in_world_frame'))):
                params = rospy.get_param(namespace, {})
                transforms[namespace] = {name: params.get(name) for name in names}
            lattice = yaml.safe_load((self.root/'omnirisk/config/traj_opt.yaml').read_text())
            lattice.update(rospy.get_param('/uav1/omnirisk/omnirisk/algorithm', {}))
            snapshot = dict(stamp_ns=rospy.Time.now().to_nsec(), ros_params=transforms,
                            ball_mocap_topic=rospy.get_param('~ball_mocap_topic', '') or None,
                            lattice={key: lattice[key] for key in ('omnidirectional', 'horizon_num', 'vertical_num',
                                     'radio_num', 'horizon_camera_fov', 'vertical_camera_fov', 'vertical_center_deg',
                                     'horizon_anchor_fov', 'vertical_anchor_fov', 'runtime_modes')})
            (self.flight_dir/'preview_frames.json').write_text(json.dumps(snapshot, indent=2)+'\n')
        except Exception as error:
            self.say('坐标参数快照未保存：%s；其余日志继续录制。' % error)

    def stop_flight_logging(self):
        recorder = getattr(self, 'recorder', None)
        status = recorder.poll() if recorder is not None else None
        if recorder is not None and status is None:
            self.say('正在保存飞行日志，请等待写入完成。')
            os.killpg(recorder.pid, signal.SIGINT)
            try:
                status = recorder.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.say('日志尚未完成写入，请保留进程并检查 .bag.active 文件。')
        if getattr(self, 'flight_dir', None):
            if status in (0, -signal.SIGINT):
                try:
                    write_summary(self.flight_dir, self.preview_only)
                except Exception as error:
                    self.say('交会摘要未生成：'+str(error), terminal=False)
            elif recorder is not None:
                self.say('交会摘要未生成：录包未正常结束。', terminal=False)
            self.say('飞行日志目录：'+str(self.flight_dir))
        for name in ('recorder_log', 'flight_log'):
            handle = getattr(self, name, None)
            if handle: handle.close()
            setattr(self, name, None)

    def menu(self):
        entry = '5 只预览轨迹（不接管）' if self.preview_only else '3 接入 OmniRisk 避障'
        self.say('指令对照：0 重新检查 | 1 解锁 | 2 起飞并悬停 | %s | 4 地面上锁/空中降落 | q 退出' % entry)

    def state(self):
        s = rospy.wait_for_message('/uav1/sunray/uav_control/control_state', UAVControlState, timeout=3)
        if not 0 <= (rospy.Time.now()-s.header.stamp).to_sec() < .5:
            raise RuntimeError('控制状态已过期')
        return s

    def can_exit(self):
        try:
            ground = rospy.wait_for_message('/uav1/mavros/extended_state', ExtendedState, timeout=2)
            flight = rospy.wait_for_message('/uav1/mavros/state', State, timeout=2)
            now = rospy.Time.now()
            if not flight.connected:
                raise ValueError('飞控未连接')
            if not all(msg.header.stamp.to_sec() > 0 and 0 <= (now-msg.header.stamp).to_sec() < 2
                       for msg in (ground, flight)):
                raise ValueError('飞控消息时间戳无效或已过期')
            reasons = []
            if ground.landed_state != ExtendedState.LANDED_STATE_ON_GROUND:
                reasons.append({2: '飞机仍在空中', 3: '飞机正在起飞', 4: '飞机正在降落'}.get(
                    ground.landed_state, '着地状态未知'))
            if flight.armed:
                reasons.append('飞控仍解锁')
            if reasons:
                self.say('拒绝退出：'+'；'.join(reasons)+'。请确认状态；输入4可降落或地面上锁。')
                return False
            return True
        except Exception as error:
            self.say('拒绝退出：无法确认已落地且已上锁（%s）。控制台保留。' % error)
            return False

    def preflight(self):
        self.say('\n启动前检查（只读，不解锁、不切换模式）')
        try:
            s = self.state()
            reasons = {0:'允许起飞', 1:'已经起飞成功', 2:'急停/KILL闭锁',
                       3:'控制器不在INIT', 4:'人工接管生效', 5:'控制器未就绪',
                       6:'遥控输入未就绪', 7:'定位无效或超时', 8:'电子围栏限制', 9:'起飞参数非法'}
            self.say('[%s] 定位 odom_ready=%s' % ('通过' if s.odom_ready else '阻塞', s.odom_ready))
            self.say('[%s] 人工接管 manual_override=%s' % ('阻塞' if s.manual_override else '通过', s.manual_override))
            self.say('[状态] 解锁=%s，着地=%s，控制状态=%s' % (s.fcu_arm_state, s.fcu_land_state, s.control_state))
            self.say('[许可] takeoff_permission=%s：%s' % (s.takeoff_permission, reasons.get(s.takeoff_permission,'未知原因')))
            if not s.odom_ready:
                self.say('  请检查动捕pose/twist和 /uav1/sunray/localization/local_odom_measured。')
        except Exception as error:
            self.say('[阻塞] 无法读取有效Sunray控制状态：'+str(error))
        try:
            m = rospy.wait_for_message('/uav1/mavros/state', State, timeout=3)
            fresh = 0 <= (rospy.Time.now()-m.header.stamp).to_sec() < 2
            self.say('[%s] 飞控连接=%s，模式=%s' % ('通过' if m.connected and fresh else '阻塞', m.connected, m.mode))
        except Exception as error:
            self.say('[阻塞] 无法读取飞控状态：'+str(error))
        try:
            j = rospy.wait_for_message('/uav1/sunray/joystick_bridge/JoyState', JoyState, timeout=3)
            self.say('[遥控] connected=%s，control_busy=%s，mode_switch=%s，kill_switch=%s' %
                     (j.device_connect_state,j.control_busy,j.mode_switch_state,j.kill_switch_state))
            if j.control_busy: self.say('  Hover人工接管已锁存，请按实际遥控映射解除，再输入0复查。')
            if j.mode_switch_state == 0: self.say('  当前为遥控定点档；起飞稳定悬停、摇杆回中后，选项3可申请空中接管。')
            if j.kill_switch_state == 2: self.say('  锁桨输入为高档，请核对实际锁桨开关。')
        except Exception as error:
            self.say('[未确认] 遥控状态：'+str(error))
        self.say('[算法配置] %s：%s' % (self.profile, '文件存在，选项3仍将校验标定内容' if Path(self.profile).is_file() else '不存在，选项3不可用'))
        self.say('检查仅为当前快照；3允许从空中POSCTL申请接管，仍拒绝Hover/KILL闭锁。')

    def permit(self):
        s = self.state()
        if s.manual_override or not s.odom_ready:
            raise RuntimeError('定位 odom_ready=%s，人工接管 manual_override=%s；输入0查看诊断' % (s.odom_ready,s.manual_override))
        return s

    def action(self, name, kind, goal):
        client = actionlib.SimpleActionClient('/uav1/sunray/uav_control/'+name, kind)
        if not client.wait_for_server(rospy.Duration(5)):
            raise RuntimeError(name+' Action 未启动')
        if name == 'takeoff':
            land = actionlib.SimpleActionClient('/uav1/sunray/uav_control/land', LandAction)
            if not land.wait_for_server(rospy.Duration(5)):
                raise RuntimeError('起飞定位保护：降落 Action 未就绪，未发送起飞指令')
            watch = TakeoffPoseWatch()
            sub = rospy.Subscriber('/uav1/sunray/localization/local_odom_measured', Odometry,
                                   watch.observe, queue_size=1)
            try:
                watch.start(self.wait_stable(before_takeoff=True))
                client.send_goal(goal)
                failure = self.wait_action(name, client, watch)
                if failure:
                    self.land_for_frozen_pose(client, land, failure)
            finally:
                sub.unregister()
            return
        client.send_goal(goal)
        self.wait_action(name, client)

    def land_for_frozen_pose(self, takeoff, land, failure):
        try:
            land.send_goal(LandGoal(land_max_velocity=self.land_speed))
            self.say('[起飞定位保护] %s；已发送紧急降落请求，请准备遥控接管。' % failure)
            self.wait_action('land', land, require_acceptance=True)
        except Exception as error:
            if takeoff.get_state() in (0, 1):
                takeoff.cancel_goal()
            raise RuntimeError('[起飞定位保护] %s；未确认安全降落，请立即遥控接管。原因：%s' % (failure, error)) from error
        raise RuntimeError('起飞已中止；降落 Action 已确认落地并上锁。')

    def wait_action(self, name, client, watch=None, require_acceptance=False):
        self.say('任务进行中，遥控器保留接管能力。')
        # Wall-clock deadline also works if ROS clock stops.
        started = time.monotonic()
        deadline = started+90
        while not rospy.is_shutdown() and time.monotonic()<deadline:
            state = client.get_state()
            if state in (2,3,4,5,8,9):
                result = client.get_result()
                if state!=3 or result is None or not result.success:
                    raise RuntimeError(client.get_goal_status_text() or '任务失败')
                return
            if require_acceptance and state == 0 and time.monotonic()-started > 1.:
                raise RuntimeError('降落请求超过 1 秒未确认受理，未撤销降落请求')
            if watch:
                failure = watch.failure()
                if failure:
                    return failure
            time.sleep(.02 if watch else .1)
        if name=='takeoff':
            client.cancel_goal()
        raise RuntimeError('未确认任务完成；起飞已请求取消，降落不会因终端超时而取消。请检查飞控状态')

    def land_on_interrupt(self):
        self.say('[应急] 收到 Ctrl+C，正在检查飞控状态；保留遥控接管。')
        try:
            state = self.state()
            if not state.fcu_arm_state and state.fcu_land_state and self.can_exit():
                self.say('[应急] 已确认落地且上锁，退出。')
                return
            if not state.fcu_arm_state:
                raise RuntimeError('飞控未解锁，但无法确认安全着地')
            if state.manual_override:
                raise RuntimeError('遥控已接管，请由飞手降落')
            if state.control_state != state.LAND:
                self.stop_or_land()
            else:
                self.say('[应急] 已在降落中，不重复发送目标。')
            deadline = time.monotonic() + 90
            while not rospy.is_shutdown() and time.monotonic() < deadline:
                if self.can_exit():
                    self.say('[应急] 已确认落地且上锁，退出。')
                    return
                time.sleep(1)
            raise RuntimeError('未收到落地且上锁确认')
        except Exception as error:
            self.say('[应急] 未确认安全降落：%s。请立即检查飞机并准备遥控接管。' % error)

    def stop_or_land(self):
        s = self.state()
        if s.fcu_land_state and s.control_state in (s.INIT, s.POSCTL):
            self.release()
            self.mission_requested = False
            # Re-read immediately before ordinary disarm; never force disarm
            # or infer ground contact from INIT alone.
            s = self.state()
            if not s.fcu_land_state or s.control_state not in (s.INIT, s.POSCTL):
                raise RuntimeError('状态已变化，未执行地面上锁；请检查状态后重新选择4')
            if s.fcu_arm_state:
                rospy.wait_for_service('/uav1/mavros/cmd/arming', timeout=3)
                result = rospy.ServiceProxy('/uav1/mavros/cmd/arming', CommandBool)(False)
                if not result.success:
                    raise RuntimeError('飞控拒绝地面上锁；未使用强制停桨，请检查着地状态')
                deadline = time.monotonic()+5
                while not rospy.is_shutdown() and time.monotonic()<deadline:
                    state = self.state()
                    if not state.fcu_arm_state:
                        break
                    time.sleep(.1)
                else:
                    raise RuntimeError('地面上锁尚未确认，请检查飞控状态')
            self.release_terminal()
            self.say('已确认地面上锁；尚未执行起飞。')
            return
        if s.control_state == s.INIT:
            raise RuntimeError('INIT但飞控未确认着地，拒绝地面停桨；请用遥控器处置并检查状态')
        self.release()
        self.mission_requested = False
        self.action('land', LandAction, LandGoal(land_max_velocity=self.land_speed))
        self.release_terminal()
        self.say('已确认落地并上锁。')

    def release(self):
        if self.preview_only:
            return
        # Only call an existing service; no need for planner to be running to land.
        import rosservice
        if '/uav1/omnirisk/end_mission' in rosservice.get_service_list():
            response = rospy.ServiceProxy('/uav1/omnirisk/end_mission', Trigger)()
            if not response.success: raise RuntimeError('无法释放算法控制权')

    def airborne_state(self):
        s = self.state()
        if not s.fcu_arm_state or s.fcu_land_state or not s.odom_ready:
            raise RuntimeError('需要遥控起飞后稳定悬停，且定位就绪；不会自动起飞')
        if s.control_state not in (s.POSCTL, s.HOVER):
            raise RuntimeError('只允许从 POSCTL 或 HOVER 接入，当前状态='+str(s.control_state))
        return s

    @staticmethod
    def hover_stability_errors(odom, imu, now):
        errors = []
        for name, msg, frame in [('动捕', odom, 'uav1/sunray_local'),
                                 ('IMU', imu, 'base_link')]:
            if msg is None:
                errors.append(name+'数据缺失')
                continue
            age = (now-msg.header.stamp).to_sec()
            if msg.header.stamp.to_sec() <= 0 or not math.isfinite(age) or not 0 <= age < .1:
                errors.append('%s数据过期或时间戳无效(age=%.3fs，要求0≤age<0.100s)' % (name, age))
            if msg.header.frame_id != frame:
                errors.append('%s坐标系错误(%s，要求%s)' % (name, msg.header.frame_id, frame))
        if odom is not None:
            v = odom.twist.twist.linear
            speed = math.hypot(v.x, v.y, v.z)
            if not math.isfinite(speed):
                errors.append('动捕线速度无效')
            elif speed > .2:
                errors.append('动捕线速度超限(%.3fm/s > 0.200m/s)' % speed)
        if imu is not None:
            w = imu.angular_velocity
            rate = math.hypot(w.x, w.y, w.z)
            if imu.angular_velocity_covariance[0] < 0:
                errors.append('IMU标记角速度不可用')
            if not math.isfinite(rate):
                errors.append('IMU角速度无效')
            elif rate > .3:
                errors.append('IMU角速度超限(%.3frad/s > 0.300rad/s)' % rate)
        return errors

    @staticmethod
    def heading_error(odom, imu):
        if abs((odom.header.stamp - imu.header.stamp).to_sec()) > .05:
            return '动捕与飞控姿态时间差超过50ms'
        if imu.orientation_covariance[0] < 0:
            return '飞控姿态不可用'
        headings = []
        for quat in (odom.pose.pose.orientation, imu.orientation):
            norm = math.sqrt(sum(component**2 for component in (quat.w, quat.x, quat.y, quat.z)))
            if not math.isfinite(norm) or abs(norm-1.) > .01:
                return '姿态四元数无效'
            headings.append(math.atan2(2*(quat.w*quat.z + quat.x*quat.y),
                                       norm*norm - 2*(quat.y**2 + quat.z**2)))
        difference = math.degrees(math.remainder(headings[1]-headings[0], 2*math.pi))
        if abs(difference) > 5.:
            return '航向未对齐(动捕 %.1f°，飞控 %.1f°，差 %+.1f°，上限 5°)' % (
                math.degrees(headings[0]), math.degrees(headings[1]), difference)
        return None

    def wait_stable(self, before_takeoff=False):
        deadline = time.monotonic()+5
        stable_since = None
        longest = 0.0
        failures = {}
        samples = {}
        subscribers = []
        def receive(msg, key):
            samples[key] = msg
        try:
            subscribers.append(rospy.Subscriber(
                '/uav1/sunray/localization/local_odom_measured', Odometry,
                receive, callback_args='odom', queue_size=1))
            subscribers.append(rospy.Subscriber(
                '/uav1/mavros/imu/data', Imu,
                receive, callback_args='imu', queue_size=1))
            while time.monotonic()<deadline and not rospy.is_shutdown():
                if not before_takeoff:
                    self.airborne_state()
                odom, imu = samples.get('odom'), samples.get('imu')
                errors = self.hover_stability_errors(odom, imu, rospy.Time.now())
                if before_takeoff and not errors:
                    error = self.heading_error(odom, imu)
                    if error:
                        errors.append(error)
                tick = time.monotonic()
                if errors:
                    stable_since = None
                    for error in errors:
                        failures[error.split('(')[0]] = error
                elif stable_since is None:
                    stable_since = tick
                else:
                    longest = max(longest, tick-stable_since)
                    if longest >= 1:
                        return odom
                time.sleep(.02)
        finally:
            for subscriber in subscribers:
                subscriber.unregister()
        detail = '；'.join(failures.values()) or '检查被中断'
        if before_takeoff:
            raise RuntimeError('未放行：需要地面静止且动捕与飞控航向连续1秒一致。'+detail)
        raise RuntimeError('未检测到持续1秒的稳定悬停：最长连续%.2fs；检查期间不满足条件：%s；请排除原因后重试3'
                           % (longest, detail))

    def release_terminal(self):
        if self.terminal_ownership:
            rospy.wait_for_service('/uav1/sunray/uav_control/terminal_takeover', timeout=3)
            result = rospy.ServiceProxy('/uav1/sunray/uav_control/terminal_takeover', SetBool)(False)
            if not result.success: raise RuntimeError(result.message)
            self.terminal_ownership = False

    def acquire_hover(self):
        self.wait_stable()
        s = self.airborne_state()
        if s.control_state==s.POSCTL:
            rospy.wait_for_service('/uav1/sunray/uav_control/terminal_takeover', timeout=3)
            # Mark before the call: a lost response must still release a possible grant.
            self.terminal_ownership = True
            response = rospy.ServiceProxy('/uav1/sunray/uav_control/terminal_takeover', SetBool)(True)
            if not response.success: raise RuntimeError(response.message)
            self.say('已请求空中接管，等待 OFFBOARD + HOVER。')
        deadline = time.monotonic()+6
        while time.monotonic()<deadline and not rospy.is_shutdown():
            s = self.airborne_state()
            if (s.control_state==s.HOVER and not s.manual_override
                    and s.fcu_control_state==s.OFFBOARD_CONTROL): return
            time.sleep(.05)
        raise RuntimeError('未确认 OFFBOARD + HOVER，取消接管')

    def start_algorithm(self):
        if self.preview_only:
            raise RuntimeError('本次为预览场次，3 已禁用')
        self.airborne_state()
        try:
            self.check_algorithm_ready()
            self.verify_perception()
            self.acquire_hover()
            self.mission_requested = True
            subprocess.run(['python3', str(self.root/'tools/uav/mission.py'), 'hover-here'],
                           check=True, timeout=10)
            deadline = time.monotonic()+5
            first_accepted = None
            while time.monotonic()<deadline and not rospy.is_shutdown():
                msg = rospy.wait_for_message('/uav1/omnirisk/diagnostics', DiagnosticArray, timeout=1)
                if not 0<=(rospy.Time.now()-msg.header.stamp).to_sec()<1: continue
                for status in msg.status:
                    if status.name!='omnirisk/control_bridge': continue
                    values = {v.key:v.value for v in status.values}
                    if values.get('active')!='True': continue
                    accepted = int(values.get('accepted','0'))
                    if first_accepted is None: first_accepted = accepted
                    elif accepted>first_accepted:
                        self.say('OmniRisk 避障已接管：OFFBOARD，控制指令持续发送。输入4降落。')
                        return
            raise RuntimeError('算法未确认持续输出控制指令')
        except BaseException:
            try:
                if self.mission_requested:
                    self.release()
                    self.mission_requested = False
            finally: self.release_terminal()
            raise

    def start_preview(self):
        if not self.preview_only:
            raise RuntimeError('本次已预加载实控配置；请在落地上锁后重新启动并选择5')
        self.check_algorithm_ready()
        self.verify_perception()
        self.wait_stable()
        odom = rospy.wait_for_message('/uav1/omnirisk/input/odom', Odometry, timeout=2)
        state = self.airborne_state()
        if (state.control_state != state.HOVER or state.manual_override or
                state.fcu_control_state != state.OFFBOARD_CONTROL or
                not 0 <= (rospy.Time.now()-odom.header.stamp).to_sec() < .15):
            raise RuntimeError('预览需要稳定 OFFBOARD + HOVER 和新鲜定位，不会切换模式')
        import rosgraph
        pubs, subs, services = rosgraph.Master(rospy.get_name()).getSystemState()
        bridge = '/uav1/omnirisk/control_bridge'
        policy = '/uav1/omnirisk/omnirisk'
        allowed = {rospy.get_name()}
        if self.recorder is not None and self.recorder.poll() is None:
            allowed.add('/omnirisk_preview_recorder')
        if (any(bridge in nodes for _, nodes in pubs+subs+services) or
                set(dict(pubs).get(PREVIEW_REF, [])) != {policy} or
                set(dict(subs).get(PREVIEW_REF, []))-allowed or
                set(dict(subs).get(PREVIEW_GOAL, []))-{policy}-allowed or
                policy not in dict(subs).get(PREVIEW_GOAL, []) or
                not self.preview_goal_pub.get_num_connections()):
            raise RuntimeError('预览话题连接与隔离配置不符，未发送目标')
        if not self.preview_started:
            self.preview_goal_pub.publish(PoseStamped(header=odom.header, pose=odom.pose.pose))
            self.preview_started = True
        self.say('仅预览已开启：等待威胁触发，轨迹不发送给控制器；4 仍可降落。')

    def verify_perception(self):
        for topic, kind, limit in [
                ('/uav1/omnirisk/input/odom', Odometry, .1),
                ('/uav1/omnirisk/perception/cloud_registered', PointCloud2, .25),
                ('/uav1/omnirisk/perception/tracks', TrackedObjectArray, .3)]:
            msg = rospy.wait_for_message(topic, kind, timeout=3)
            if not 0<=(rospy.Time.now()-msg.header.stamp).to_sec()<limit:
                raise RuntimeError('感知数据过期，保持人工控制：'+topic)

    def check_algorithm_ready(self):
        if not self.algorithm_prepared or self.child is None or self.child.poll() is not None:
            raise RuntimeError('算法尚未准备完成或已退出；选项3不会重新加载，请检查日志后重新启动test.launch')
        from std_msgs.msg import String
        import json
        msg = rospy.wait_for_message('/uav1/omnirisk/health', String, timeout=1)
        if not json.loads(msg.data).get('ready'):
            raise RuntimeError('算法当前未就绪，未接入控制')

    def previous_console_processes(self):
        expected = {os.path.abspath(sys.argv[0]),
                    str(self.root/'sunray_omnirisk_example/scripts/test_console.py')}
        found = []
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit() or int(proc.name) == os.getpid():
                continue
            try:
                args = (proc/'cmdline').read_bytes().decode().split('\0')
                if len(args) > 1 and args[1] in expected:
                    found.append(int(proc.name))
            except (OSError, UnicodeError):
                continue
        return found

    def stop_previous_consoles(self):
        pids = self.previous_console_processes()
        if not pids:
            return
        s = self.state()
        if s.fcu_arm_state or not s.fcu_land_state:
            raise RuntimeError('请落地并锁桨后重启；不停止飞行中的旧终端')
        self.say('正在退出旧测试终端并保存旧日志：'+str(pids))
        for pid in pids:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        deadline = time.monotonic()+35
        while self.previous_console_processes():
            if time.monotonic() >= deadline:
                raise RuntimeError('旧终端尚未退出，未开始新记录或预加载')
            time.sleep(.2)

    def stop_previous_algorithm(self):
        import rosnode
        def remaining():
            return sorted(n for n in rosnode.get_node_names()
                          if n.startswith('/uav1/omnirisk/'))
        nodes = remaining()
        if not nodes:
            return
        s = self.state()
        if s.fcu_arm_state or not s.fcu_land_state:
            raise RuntimeError('已有 OmniRisk 实例；请落地并锁桨后重启，飞行中不自动停止旧实例')
        self.say('正在停止旧 OmniRisk 实例：'+', '.join(nodes))
        # Request graceful ROS shutdown, allowing required=true to stop the old
        # hardware.launch too. Never kill MAVROS, localization or Sunray control.
        result = subprocess.run(['rosnode', 'kill'] + nodes,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=15)
        deadline = time.monotonic()+20
        while not rospy.is_shutdown():
            nodes = remaining()
            if not nodes:
                self.say('旧 OmniRisk 实例已停止，开始重新加载。')
                return
            if time.monotonic() >= deadline:
                raise RuntimeError('旧实例未完全退出，未启动新实例：'+', '.join(nodes)
                                   +'；'+result.stdout.strip())
            time.sleep(.2)
        raise RuntimeError('终端正在退出，取消重新加载')

    def runtime_overrides(self, continuous_dodge):
        import yaml
        output = self.flight_dir or Path(tempfile.mkdtemp(prefix='omnirisk-flight-test-'))
        full_logging = self.flight_dir is not None and not self.key_logging
        if continuous_dodge:
            overrides = self.flight_capture_module().write_overrides(self.root, output, full_logging)
            data = yaml.safe_load(overrides.read_text())
        else:
            overrides = output/'trace-overrides.yaml'
            data = {'omnirisk': {'settings': {}}}
        policy = data['omnirisk']
        policy.setdefault('algorithm', {})['trajectory_switch_margin'] = 1.0
        settings = policy['settings']
        settings['ranked_dodge_guard'] = True
        settings['candidate_capture_dir'] = str(output/'candidates') if full_logging else ''
        settings['score_capture_dir'] = str(output/'scores') if self.flight_dir is not None and self.key_logging else ''
        if not full_logging or not continuous_dodge:
            policy['capture_network_enabled'] = False
            settings['network_capture_dir'] = ''
        if self.preview_only:
            settings.update(ctrl_topic=PREVIEW_REF, goal_topic=PREVIEW_GOAL,
                            capture_preview=True, auto_takeoff=False)
        overrides.write_text(yaml.safe_dump(data, sort_keys=False))
        return overrides

    def prepare_algorithm(self):
        self.algorithm_prepared = False
        self.say('正在准备 OmniRisk：启动感知、加载模型；完成前不会接管。')
        if self.child is None or self.child.poll() is not None:
            # Reuse the calibrated-profile validator; do not accept diagnostic extrinsics.
            import importlib.util
            spec = importlib.util.spec_from_file_location('hardware_launcher', self.root/'tools/uav/launch.py')
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            overrides = self.runtime_overrides(rospy.get_param('~continuous_dodge', True))
            command = module.arguments(['--profile', self.profile, 'flight_mode:=dodge',
                                        'enable_control:=false' if self.preview_only else 'enable_control:=true',
                                        'runtime_overrides:='+str(overrides)])
            self.stop_previous_algorithm()
            if self.log: self.log.close()
            self.log = open(self.flight_dir/'algorithm.log' if self.flight_dir else os.devnull, 'w')
            self.child = subprocess.Popen(command, cwd=str(self.root), stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        from std_msgs.msg import String
        import json
        started = time.monotonic()
        deadline = started+60
        next_progress = started+5
        while time.monotonic()<deadline and not rospy.is_shutdown():
            if self.child.poll() is not None: raise RuntimeError('算法退出；'+('请检查 '+str(self.flight_dir/'algorithm.log') if self.flight_dir else '本次未记录日志，可重启终端选择1记录'))
            try:
                msg = rospy.wait_for_message('/uav1/omnirisk/health', String, timeout=1)
                health = json.loads(msg.data)
                if health.get('ready'):
                    self.show_settings(health)
                    self.say('模型与定位已就绪，正在检查点云和动态目标数据。')
                    self.verify_perception()
                    self.snapshot_preview_frames()
                    self.algorithm_prepared = True
                    self.say('OmniRisk 已准备完成。'+('本场无控制桥，稳定悬停后输入5预览轨迹。' if self.preview_only else '尚未接管，起飞悬停后输入3接入避障。'))
                    return
            except rospy.ROSException: pass
            if time.monotonic()>=next_progress:
                self.say('OmniRisk 准备中（%.0f秒）：等待模型/定位/感知；日志 %s' %
                         (time.monotonic()-started, self.log.name if self.flight_dir else '未开启'))
                next_progress = time.monotonic()+5
        raise RuntimeError('算法准备未完成，未发送目标；'+('请检查 '+str(self.flight_dir/'algorithm.log') if self.flight_dir else '本次未记录日志'))

    def run(self):
        self.stop_previous_consoles()
        while not rospy.is_shutdown():
            self.tty.write('本次用途：3=实际避障（回车默认），5=仅预览轨迹、不接管 > '); self.tty.flush()
            line = self.tty_input.readline()
            if not line: return
            if line.strip() in ('', '3', '5'):
                self.preview_only = line.strip() == '5'
                break
        if self.preview_only:
            self.display_subs[-1].unregister()
            self.display_subs[-1] = rospy.Subscriber(PREVIEW_REF+'/trace', String, self.reference_status, queue_size=10)
            self.preview_goal_pub = rospy.Publisher(PREVIEW_GOAL, PoseStamped, queue_size=1)
        if not self.select_flight_logging(): return
        self.preflight()
        try:
            self.prepare_algorithm()
        except (Exception, SystemExit) as error:
            self.say('算法预加载失败：'+str(error))
            self.say('算法入口不可用；降落入口仍保留。检查日志后重新启动test.launch。')
        self.say('仅 uav1；q 仅在确认落地且上锁后退出，不自动降落。')
        while not rospy.is_shutdown():
            if self.recorder is not None and self.recorder.poll() is not None and not self.recorder_warned:
                self.say('飞行日志记录进程已退出，请检查 recorder.log；不影响降落入口。')
                self.recorder_warned = True
            self.menu()
            self.tty.write('等待指令（输入后回车）\n'); self.tty.flush()
            line = self.tty_input.readline()
            if not line:
                if self.can_exit(): break
                time.sleep(1)
                continue
            choice = line.strip()
            if self.flight_log:
                self.flight_log.write(time.strftime('%Y-%m-%d %H:%M:%S')+' 输入指令: '+choice+'\n')
            try:
                if choice=='0': self.preflight()
                elif choice=='1':
                    s = self.permit()
                    if s.fcu_arm_state: self.say('已经解锁'); continue
                    if s.takeoff_permission!=s.TAKEOFF_PERMITTED:
                        raise RuntimeError('Sunray 未允许起飞：'+str(s.takeoff_permission))
                    self.wait_stable(before_takeoff=True)
                    rospy.wait_for_service('/uav1/mavros/cmd/arming', timeout=5)
                    if not rospy.ServiceProxy('/uav1/mavros/cmd/arming', CommandBool)(True).success:
                        raise RuntimeError('飞控拒绝解锁，请检查 PX4 预检信息')
                    self.say('解锁请求已接受，等待起飞；输入2起飞，输入4地面上锁。')
                elif choice=='2':
                    s = self.permit()
                    if s.takeoff_permission!=s.TAKEOFF_PERMITTED: raise RuntimeError('当前不允许起飞')
                    self.tty.write('相对起飞高度（米，回车使用 %.2f）> '%self.height); self.tty.flush()
                    text = self.tty_input.readline().strip()
                    height = float(text) if text else self.height
                    if not math.isfinite(height) or height<=0: raise ValueError('高度必须为正数')
                    self.action('takeoff', TakeoffAction, TakeoffGoal(takeoff_relative_height=height, takeoff_max_velocity=self.speed))
                    self.say('起飞成功，保持原地悬停；不会定时降落。')
                elif choice=='3': self.start_algorithm()
                elif choice=='5': self.start_preview()
                elif choice=='4': self.stop_or_land()
                elif choice=='q':
                    if self.can_exit(): break
                else: self.menu()
            except (Exception, SystemExit) as error:
                self.say('未完成：'+str(error))

    def close(self):
        try:
            self.close_control()
        finally:
            self.stop_flight_logging()
            if self.log: self.log.close()

    def close_control(self):
        try:
            if self.mission_requested:
                self.release()
            self.release_terminal()
        except Exception as error:
            self.say('释放接管未确认：'+str(error))
        if self.child and self.child.poll() is None:
            try:
                s = self.state()
                if self.mission_requested and not s.manual_override and s.control_state in (s.HOVER,s.MOVE):
                    subprocess.run(['python3', str(self.root/'tools/uav/mission.py'), 'stop'], timeout=12, check=False)
            except Exception: pass
            os.killpg(self.child.pid, signal.SIGINT)
            try: self.child.wait(timeout=10)
            except subprocess.TimeoutExpired: self.say('算法仍在退出，请检查节点状态')
        if self.log: self.log.close()


if __name__=='__main__':
    rospy.init_node('omnirisk_test_console', disable_signals=True)
    console = Console()
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try: console.run()
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        console.land_on_interrupt()
    finally: console.close(); rospy.signal_shutdown('console exited')
