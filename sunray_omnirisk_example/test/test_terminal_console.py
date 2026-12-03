import importlib.util
import io
import tempfile
import signal
import yaml
from pathlib import Path
from types import SimpleNamespace as N
from unittest import TestCase,main
from unittest.mock import patch,Mock
spec=importlib.util.spec_from_file_location('console',Path(__file__).resolve().parents[1]/'scripts/test_console.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class TakeoffPoseTests(TestCase):
 def setUp(self):
  self.now=10.
  self.watch=m.TakeoffPoseWatch()
  for clock in (patch.object(m.time,'monotonic',side_effect=lambda:self.now),
                patch.object(m.rospy.Time,'now',side_effect=lambda:m.rospy.Time.from_sec(self.now))):
   clock.start();self.addCleanup(clock.stop)

 def sample(self,height=0.,yaw=0.,sign=1.):
  msg=m.Odometry();msg.header.frame_id='uav1/sunray_local';msg.header.stamp=m.rospy.Time.now()
  msg.pose.pose.position.z=height
  msg.pose.pose.orientation.w=sign*m.math.cos(yaw/2);msg.pose.pose.orientation.z=sign*m.math.sin(yaw/2)
  return msg

 def test_fresh_stamps_and_quaternion_sign_do_not_mask_freeze(self):
  self.watch.start(self.sample());self.now=12.;self.watch.observe(self.sample(sign=-1.))
  self.assertIsNone(self.watch.failure());self.now=12.001
  self.assertIn('均未变化',self.watch.failure())
  self.watch.observe(self.sample(height=.3));self.assertIsNotNone(self.watch.failure())

 def test_translation_or_rotation_resets_then_refreeze_trips(self):
  self.watch.start(self.sample());self.now=11.9;self.watch.observe(self.sample(height=.05))
  self.now=13.8;self.watch.observe(self.sample(height=.05,yaw=.1));self.now=15.7
  self.assertIsNone(self.watch.failure());self.watch.observe(self.sample(height=.05,yaw=.1))
  self.now=15.81;self.assertIn('均未变化',self.watch.failure())

 def test_missing_invalid_or_replayed_data_do_not_reset_wall_timer(self):
  for fault in ('missing','nan','badquat','duplicate','stale','frame'):
   with self.subTest(fault=fault):
    self.now=10.;self.watch.start(self.sample());self.now=11.5;msg=self.sample(height=1.)
    if fault=='nan':msg.pose.pose.position.z=float('nan')
    if fault=='badquat':msg.pose.pose.orientation.w=0.
    if fault=='duplicate':msg.header.stamp=m.rospy.Time.from_sec(10.)
    if fault=='stale':msg.header.stamp=m.rospy.Time.from_sec(11.)
    if fault=='frame':msg.header.frame_id='wrong'
    if fault!='missing':self.watch.observe(msg)
    self.now=12.01;self.assertIn('没有新的有效实测位姿',self.watch.failure())

 def run_action(self, outcome, land_result=3):
  console=object.__new__(m.Console);console.land_speed=.3;console.say=Mock();console.wait_stable=Mock(return_value=self.sample())
  takeoff,land=Mock(),Mock();self.takeoff,self.land,self.console=takeoff,land,console
  takeoff.get_state.side_effect=lambda:outcome if self.now>=11. and outcome!=1 else 1
  takeoff.get_result.return_value.success=True;land.get_state.return_value=land_result;land.get_result.return_value.success=True
  land.get_goal_status_text.return_value='rejected';sub=Mock();self.sub=sub
  def sleep(delay):self.now+=delay
  with patch.object(m.rospy,'Subscriber',return_value=sub),patch.object(m.rospy,'is_shutdown',return_value=False),patch.object(m.time,'sleep',side_effect=sleep),patch.object(m.actionlib,'SimpleActionClient',side_effect=[takeoff,land]):
   console.action('takeoff',m.TakeoffAction,m.TakeoffGoal())

 def test_freeze_requests_one_land_and_never_reports_takeoff_success(self):
  with self.assertRaisesRegex(RuntimeError,'起飞已中止'):self.run_action(1)
  self.assertGreater(self.now,12.);self.assertLess(self.now,12.03)
  self.takeoff.send_goal.assert_called_once();self.land.send_goal.assert_called_once_with(m.LandGoal(land_max_velocity=.3))
  self.takeoff.cancel_goal.assert_not_called();self.sub.unregister.assert_called_once()
  self.assertTrue(any('[起飞定位保护]' in call.args[0] for call in self.console.say.call_args_list))

 def test_rejected_emergency_landing_warns_and_requests_takeoff_cancel(self):
  with self.assertRaisesRegex(RuntimeError,'立即遥控接管'):self.run_action(1,land_result=5)
  self.takeoff.cancel_goal.assert_called_once();self.land.send_goal.assert_called_once();self.land.cancel_goal.assert_not_called()

 def test_unacknowledged_land_warns_promptly_without_canceling_descent(self):
  with self.assertRaisesRegex(RuntimeError,'未确认受理'):self.run_action(1,land_result=0)
  self.assertLess(self.now,13.2);self.takeoff.cancel_goal.assert_called_once();self.land.cancel_goal.assert_not_called()

 def test_success_and_external_preemption_do_not_request_landing(self):
  self.run_action(3);self.land.send_goal.assert_not_called();self.sub.unregister.assert_called_once()
  self.now=10.
  with self.assertRaises(RuntimeError):self.run_action(2)
  self.land.send_goal.assert_not_called();self.takeoff.cancel_goal.assert_not_called()

 def test_land_server_required_before_sending_takeoff(self):
  takeoff,land=Mock(),Mock();land.wait_for_server.return_value=False
  with patch.object(m.actionlib,'SimpleActionClient',side_effect=[takeoff,land]),self.assertRaisesRegex(RuntimeError,'降落 Action 未就绪'):
   object.__new__(m.Console).action('takeoff',m.TakeoffAction,m.TakeoffGoal())
  takeoff.send_goal.assert_not_called()

class Tests(TestCase):
 def test_preflight_heading_rejects_flight_offset_but_wraps_at_pi(self):
  def quat(degrees):
   angle=m.math.radians(degrees)/2
   return N(w=m.math.cos(angle),z=m.math.sin(angle),x=0.,y=0.)
  stamp=m.rospy.Time(10); odom=N(header=N(stamp=stamp),pose=N(pose=N(orientation=quat(-31.4))))
  imu=N(header=N(stamp=stamp),orientation_covariance=[0.]*9,orientation=quat(.3))
  self.assertIn('航向未对齐',m.Console.heading_error(odom,imu))
  odom.pose.pose.orientation=quat(179);imu.orientation=quat(-179)
  self.assertIsNone(m.Console.heading_error(odom,imu))
  imu.header.stamp=m.rospy.Time(10,60000000);self.assertIn('时间差',m.Console.heading_error(odom,imu))
  imu.header.stamp=stamp;imu.orientation_covariance[0]=-1;self.assertIn('不可用',m.Console.heading_error(odom,imu))
 def test_heading_failure_does_not_send_takeoff_goal(self):
  console=self.console();console.wait_stable=Mock(side_effect=RuntimeError('航向未对齐'))
  with patch.object(m.rospy,'Subscriber'),patch.object(m.actionlib,'SimpleActionClient') as make_client,self.assertRaisesRegex(RuntimeError,'航向未对齐'):
   console.action('takeoff',m.TakeoffAction,m.TakeoffGoal())
  make_client.return_value.send_goal.assert_not_called()
 def test_ranked_failure_message_in_terminal_and_log(self):
  console=self.console();del console.say
  console.tty=io.StringIO();console.flight_log=io.StringIO();console.preview_only=True
  text='避障失败，无可选轨迹（规划 1272，36 个候选均未通过，发送悬停参考）'
  msg=N(name='/uav1/omnirisk/omnirisk',msg=text,header=N(stamp=m.rospy.Time(10)))
  with patch.object(m.rospy.Time,'now',return_value=m.rospy.Time(10)):
   console.safety_log(msg);msg.header.stamp=m.rospy.Time(4);console.safety_log(msg)
  self.assertEqual(console.tty.getvalue(),'[仅预览] '+text+'\n');self.assertIn(text,console.flight_log.getvalue())
 def test_only_planner_threats_reach_screen_including_before_takeover(self):
  console=self.console();del console.say
  console.tty=io.StringIO();console.flight_log=io.StringIO();console.display_odom=None
  console.target_ids=console.threat_ids=();console.last_target_output=console.last_threat_output=0.
  stamp=m.rospy.Time(10);header=N(stamp=stamp);velocity=N(x=1.,y=0.,z=0.)
  raw=N(header=header,tracks=[N(track_uid=uid,confirmed=True,velocity=velocity) for uid in (4,7)])
  targets=[dict(track_uid=7,offset_flu=[3.,0.,0.],velocity=[-2.,0.,0.])]
  def report(items,when=stamp):return N(data=m.json.dumps(dict(stamp_ns=when.to_nsec(),targets=items)))
  with patch.object(m.rospy.Time,'now',return_value=stamp),patch.object(m.time,'monotonic',return_value=1.):
   console.target_status(raw);console.target_status(N(header=header,tracks=[]))
   console.threat_status(report([]));console.threat_status(report(targets,m.rospy.Time(9)))
   self.assertEqual(console.tty.getvalue(),'');self.assertIn('#4',console.flight_log.getvalue())
   console.threat_status(report(targets));console.threat_status(report(targets))
   console.threat_status(report([]));console.threat_status(report(targets))
   self.assertEqual(console.tty.getvalue().count('[避障威胁 #7] 中心距 3.00 m'),2)
   self.assertNotIn('#4',console.tty.getvalue());self.assertNotIn('无已确认目标',console.tty.getvalue())
 def test_reference_displays_recent_measured_position_before_setpoint(self):
  stamp=m.rospy.Time(10,123);msg=N(data=m.json.dumps(dict(reference_stamp_ns=stamp.to_nsec(),plan_stamp_ns=9990000001,plan_sequence=685,action_id=4,flag=1,position=[1,2,3],first_reference_observation=dict(targets=[dict(track_uid=9,center_distance_m=1.875)],status='ok',track_stamp_ns=9900000123,odom_stamp_ns=9899000123))))
  for age,expected in [(0.02,'(4.00,5.00,6.00)m'),(.2,'不可用'),(None,'不可用')]:
   with self.subTest(age=age),patch.object(m.rospy.Time,'now',return_value=stamp):
    console=self.console();console.bridge_was_active=True;console.dodge_number=0;console.reference_type=N(TRAJECTORY_STATUS_READY=1)
    console.display_odom=None if age is None else N(header=N(stamp=stamp-m.rospy.Duration(age)),pose=N(pose=N(position=N(x=4,y=5,z=6))))
    del console.say
    console.tty=io.StringIO();console.flight_log=io.StringIO()
    console.reference_status(msg)
    self.assertEqual(console.tty.getvalue(),'[第 #1 次避障] 开始 | 当前位置 %s → 参考位置 (1.00,2.00,3.00)m\n' % expected)
    self.assertIn('[第 #1 次避障] 开始',console.flight_log.getvalue())
    self.assertIn('参考时间戳=10000000123 ns，规划序号=685，规划输入时间戳=9990000001 ns，候选=4',console.flight_log.getvalue())
    self.assertIn('首条参考时最近观测中心距=#9 1.875 m',console.flight_log.getvalue());self.assertIn('观测早于参考=100.000 ms',console.flight_log.getvalue())
 def test_preview_end_keeps_trace_in_file_only(self):
  console=self.console();del console.say
  console.preview_only=console.preview_started=console.dodge_open=True;console.dodge_number=2
  console.reference_type=N(TRAJECTORY_STATUS_READY=1,TRAJECTORY_STATUS_EMPTY=0,TRAJECTORY_STATUS_COMPLETED=2,TRAJECTROY_STATUS_ABORT=3)
  console.tty=io.StringIO();console.flight_log=io.StringIO();stamp=m.rospy.Time(10)
  msg=N(data=m.json.dumps(dict(reference_stamp_ns=stamp.to_nsec(),plan_sequence=None,flag=0)))
  with patch.object(m.rospy.Time,'now',return_value=stamp):console.reference_status(msg)
  self.assertEqual(console.tty.getvalue(),'[仅预览轨迹 #2] 结束，返回保持/等待\n')
  self.assertIn('参考时间戳=10000000000 ns，规划序号=无',console.flight_log.getvalue())
 def stop_console(self,armed=True,landed=True,state=1):
  c=self.console();c.land_speed=.3
  c.state=Mock(return_value=N(fcu_arm_state=armed,fcu_land_state=landed,control_state=state,INIT=1,POSCTL=7))
  c.release=Mock();c.release_terminal=Mock();c.action=Mock()
  return c
 def test_ground_stop_uses_normal_disarm_and_confirms_state(self):
  c=self.stop_console();armed=c.state.return_value
  stopped=N(**vars(armed));stopped.fcu_arm_state=False
  c.state.side_effect=[armed,armed,stopped]
  service=Mock(return_value=N(success=True))
  with patch.object(m.rospy,'wait_for_service'),patch.object(m.rospy,'ServiceProxy',return_value=service),patch.object(m.rospy,'is_shutdown',return_value=False):c.stop_or_land()
  service.assert_called_once_with(False);c.action.assert_not_called();c.release_terminal.assert_called_once()
 def test_ground_stop_rejects_airborne_init(self):
  c=self.stop_console(landed=False)
  with patch.object(m.rospy,'ServiceProxy') as service:
   with self.assertRaises(RuntimeError):c.stop_or_land()
  service.assert_not_called();c.action.assert_not_called()
 def test_ground_stop_rechecks_state_before_disarm(self):
  c=self.stop_console();changed=N(**vars(c.state.return_value));changed.fcu_land_state=False
  c.state.side_effect=[c.state.return_value,changed]
  with patch.object(m.rospy,'ServiceProxy') as service:
   with self.assertRaises(RuntimeError):c.stop_or_land()
  service.assert_not_called()
 def test_disarm_rejection_does_not_report_success(self):
  c=self.stop_console()
  with patch.object(m.rospy,'wait_for_service'),patch.object(m.rospy,'ServiceProxy',return_value=Mock(return_value=N(success=False))):
   with self.assertRaises(RuntimeError):c.stop_or_land()
  c.say.assert_not_called();c.action.assert_not_called()
 def test_airborne_stop_uses_land_action_not_disarm(self):
  c=self.stop_console(landed=False,state=3)
  with patch.object(m.rospy,'ServiceProxy') as service:c.stop_or_land()
  service.assert_not_called();self.assertEqual(c.action.call_args[0][0],'land')
 def test_already_disarmed_ground_stop_is_idempotent(self):
  c=self.stop_console(armed=False)
  with patch.object(m.rospy,'ServiceProxy') as service:c.stop_or_land()
  service.assert_not_called();c.action.assert_not_called()
 def test_old_console_shutdown_waits_for_log_flush(self):
  c=self.console();c.state=Mock(return_value=N(fcu_arm_state=False,fcu_land_state=True))
  c.previous_console_processes=Mock(side_effect=[[123],[123],[]])
  with patch.object(m.os,'kill') as kill,patch.object(m.time,'sleep'):
   c.stop_previous_consoles()
  kill.assert_called_once_with(123,signal.SIGINT)
 def test_old_console_is_not_stopped_in_flight(self):
  c=self.console();c.state=Mock(return_value=N(fcu_arm_state=True,fcu_land_state=False))
  c.previous_console_processes=Mock(return_value=[123])
  with patch.object(m.os,'kill') as kill:
   with self.assertRaises(RuntimeError):c.stop_previous_consoles()
  kill.assert_not_called()
 def test_cleanup_precedes_new_logging(self):
  c=self.console();c.stop_previous_consoles=Mock(side_effect=RuntimeError('old console alive'));c.select_flight_logging=Mock()
  with self.assertRaises(RuntimeError):c.run()
  c.select_flight_logging.assert_not_called()
 def test_previous_instance_cleanup_is_scoped_and_waits(self):
  c=self.console();c.state=Mock(return_value=N(fcu_arm_state=False,fcu_land_state=True))
  import rosnode
  with patch.object(rosnode,'get_node_names',side_effect=[['/uav1/mavros','/uav1/omnirisk/omnirisk'],['/uav1/omnirisk/omnirisk'],[]]),patch.object(m.subprocess,'run',return_value=N(stdout='')) as run,patch.object(m.time,'sleep'),patch.object(m.rospy,'is_shutdown',return_value=False):
   c.stop_previous_algorithm()
  self.assertEqual(run.call_args[0][0],['rosnode','kill','/uav1/omnirisk/omnirisk'])
 def test_previous_instance_is_preserved_unless_landed_and_disarmed(self):
  import rosnode
  for armed,landed in [(True,False),(True,True),(False,False)]:
   c=self.console();c.state=Mock(return_value=N(fcu_arm_state=armed,fcu_land_state=landed))
   with patch.object(rosnode,'get_node_names',return_value=['/uav1/omnirisk/omnirisk']),patch.object(m.subprocess,'run') as run:
    with self.assertRaises(RuntimeError):c.stop_previous_algorithm()
    run.assert_not_called()
 def test_previous_instance_cleanup_requires_fresh_state(self):
  c=self.console();c.state=Mock(side_effect=RuntimeError('stale'))
  import rosnode
  with patch.object(rosnode,'get_node_names',return_value=['/uav1/omnirisk/omnirisk']),patch.object(m.subprocess,'run') as run:
   with self.assertRaises(RuntimeError):c.stop_previous_algorithm()
   run.assert_not_called()
 def test_previous_instance_cleanup_timeout_prevents_restart(self):
  c=self.console();c.state=Mock(return_value=N(fcu_arm_state=False,fcu_land_state=True))
  import rosnode
  with patch.object(rosnode,'get_node_names',return_value=['/uav1/omnirisk/omnirisk']),patch.object(m.subprocess,'run',return_value=N(stdout='failed')),patch.object(m.time,'monotonic',side_effect=[0,21]),patch.object(m.rospy,'is_shutdown',return_value=False):
   with self.assertRaisesRegex(RuntimeError,'未完全退出'):c.stop_previous_algorithm()
 def test_no_previous_instance_needs_no_shutdown(self):
  c=self.console();c.state=Mock()
  import rosnode
  with patch.object(rosnode,'get_node_names',return_value=[]),patch.object(m.subprocess,'run') as run:c.stop_previous_algorithm()
  c.state.assert_not_called();run.assert_not_called()
 def console(self):
  c=object.__new__(m.Console);c.root=Path('/tmp');c.terminal_ownership=False;c.mission_requested=False;c.algorithm_prepared=False;c.say=Mock();return c
 def test_loss_of_active_bridge_is_reported_once(self):
  c=self.console();c.bridge_was_active=False;c.dodge_open=True;c.dodge_number=2
  def diag(active):return N(header=N(stamp=m.rospy.Time(1)),status=[N(name='omnirisk/control_bridge',message='planner aborted',values=[N(key='active',value=str(active))])])
  with patch.object(m.rospy.Time,'now',return_value=m.rospy.Time(1)):
   c.bridge_status(diag(False));c.bridge_status(diag(True));c.bridge_status(diag(False));c.bridge_status(diag(False))
  self.assertEqual(c.say.call_count,4);self.assertIn('[第 #2 次避障] 中止',c.say.call_args_list[-3][0][0]);self.assertIn('已退出接管',c.say.call_args_list[-2][0][0])
 def test_ground_rejected_before_algorithm_or_service(self):
  c=self.console();c.state=Mock(return_value=N(fcu_arm_state=False,fcu_land_state=True,odom_ready=True))
  c.prepare_algorithm=Mock()
  with self.assertRaises(RuntimeError):c.start_algorithm()
  c.prepare_algorithm.assert_not_called()
 def test_not_prepared_never_acquires(self):
  c=self.console();c.airborne_state=Mock();c.check_algorithm_ready=Mock(side_effect=RuntimeError('model failure'));c.acquire_hover=Mock();c.release=Mock();c.release_terminal=Mock()
  with self.assertRaises(RuntimeError):c.start_algorithm()
  c.acquire_hover.assert_not_called()
 def test_airborne_posctl_calls_controller_then_waits_for_confirmed_hover(self):
  c=self.console();c.wait_stable=Mock()
  base=dict(POSCTL=7,HOVER=3,OFFBOARD_CONTROL=2,manual_override=False,fcu_control_state=2)
  c.airborne_state=Mock(side_effect=[N(control_state=7,**base),N(control_state=3,**base)])
  service=Mock(return_value=N(success=True,message='queued'))
  with patch.object(m.rospy,'wait_for_service'),patch.object(m.rospy,'ServiceProxy',return_value=service),patch.object(m.rospy,'is_shutdown',return_value=False):c.acquire_hover()
  service.assert_called_once_with(True);self.assertTrue(c.terminal_ownership)
 def test_goal_failure_releases_control(self):
  c=self.console()
  for method in ['airborne_state','check_algorithm_ready','verify_perception','acquire_hover','release','release_terminal']:setattr(c,method,Mock())
  with patch.object(m.subprocess,'run',side_effect=RuntimeError('goal failed')):
   with self.assertRaises(RuntimeError):c.start_algorithm()
  c.release.assert_called_once();c.release_terminal.assert_called_once()
 def test_success_requires_advancing_accepted_counter(self):
  c=self.console()
  for method in ['airborne_state','check_algorithm_ready','verify_perception','acquire_hover','release','release_terminal']:setattr(c,method,Mock())
  def diag(n):return N(header=N(stamp=m.rospy.Time(1)),status=[N(name='omnirisk/control_bridge',values=[N(key='active',value='True'),N(key='accepted',value=str(n))])])
  with patch.object(m.subprocess,'run'),patch.object(m.rospy,'is_shutdown',return_value=False),patch.object(m.rospy.Time,'now',return_value=m.rospy.Time(1)),patch.object(m.rospy,'wait_for_message',side_effect=[diag(4),diag(5)]):c.start_algorithm()
  c.release.assert_not_called();self.assertIn('已接管',c.say.call_args[0][0])
 def test_preload_on_ground_never_requests_control(self):
  c=self.console();c.child=Mock();c.child.poll.return_value=None;c.log=Mock();c.log.name='test.log'
  c.airborne_state=Mock(side_effect=AssertionError('preload must work on ground'))
  c.acquire_hover=Mock();c.release=Mock();c.verify_perception=Mock();c.show_settings=Mock()
  with patch.object(m.rospy,'is_shutdown',return_value=False),patch.object(m.rospy,'wait_for_message',return_value=N(data='{"ready":true}')),patch.object(m.subprocess,'run') as run:
   c.prepare_algorithm()
  self.assertTrue(c.algorithm_prepared);self.assertFalse(c.mission_requested)
  c.acquire_hover.assert_not_called();c.release.assert_not_called();run.assert_not_called()
 def test_option_three_does_not_cold_start(self):
  c=self.console();c.airborne_state=Mock();c.child=None;c.prepare_algorithm=Mock();c.release_terminal=Mock()
  with self.assertRaises(RuntimeError):c.start_algorithm()
  c.prepare_algorithm.assert_not_called()
 def test_quit_after_preload_sends_no_control_requests(self):
  c=self.console();c.child=Mock();c.child.poll.return_value=None;c.child.pid=123;c.log=Mock()
  c.state=Mock(return_value=N(manual_override=False,control_state=3,HOVER=3,MOVE=5))
  c.release=Mock()
  with patch.object(m.os,'killpg'),patch.object(m.subprocess,'run') as run,patch.object(m.rospy,'ServiceProxy') as service:
   c.close()
  c.release.assert_not_called();run.assert_not_called();service.assert_not_called()
 def test_logging_zero_creates_no_recorder(self):
  c=self.console();c.tty=io.StringIO();c.tty_input=io.StringIO('0\n');c.start_flight_logging=Mock()
  with patch.object(m.rospy,'is_shutdown',return_value=False):self.assertTrue(c.select_flight_logging())
  c.start_flight_logging.assert_not_called()
 def test_logging_prompt_rejects_other_values(self):
  c=self.console();c.tty=io.StringIO();c.tty_input=io.StringIO('yes\n1\n');c.start_flight_logging=Mock()
  with patch.object(m.rospy,'is_shutdown',return_value=False):self.assertTrue(c.select_flight_logging())
  c.start_flight_logging.assert_called_once()
 def test_logging_start_failure_requires_new_choice(self):
  c=self.console();c.tty=io.StringIO();c.tty_input=io.StringIO('1\n0\n')
  c.start_flight_logging=Mock(side_effect=RuntimeError('disk full'));c.stop_flight_logging=Mock()
  with patch.object(m.rospy,'is_shutdown',return_value=False):self.assertTrue(c.select_flight_logging())
  c.stop_flight_logging.assert_called_once();self.assertIsNone(c.flight_dir)
 def test_key_logging_records_only_diagnostic_topics_for_selected_mode(self):
  for preview in (False,True):
   with self.subTest(preview=preview),tempfile.TemporaryDirectory() as root:
    c=self.console();c.root=Path(root);c.profile=str(c.root/'profile.yaml');c.preview_only=preview
    c.tty=io.StringIO();c.tty_input=io.StringIO('2\n');proc=Mock();proc.poll.return_value=None
    with patch.object(m.rospy,'is_shutdown',return_value=False),patch.object(m.shutil,'disk_usage',return_value=N(free=2*1024**3)),patch.object(m.subprocess,'Popen',return_value=proc) as start,patch.object(m.time,'sleep'):
     self.assertTrue(c.select_flight_logging())
    topics=(c.flight_dir/'topics.txt').read_text().splitlines()
    expected=['vrpn_client/pose','omnirisk/perception/tracks','omnirisk/threat_tracks','omnirisk/diagnostics','omnirisk/metrics',
              'sunray/uav_control/control_state','sunray/uav_control/control_cmd','mavros/state']
    expected+=['omnirisk/input/odom']
    expected+=['omnirisk/capture/reference','omnirisk/capture/goal'] if preview else ['omnirisk/reference','omnirisk/policy_goal','sunray/uav_control/trajectory_consumed']
    self.assertEqual(sorted('/uav1/'+name for name in expected),topics);self.assertTrue(c.key_logging)
    command=start.call_args[0][0];self.assertEqual(command[command.index('-O')+2:],topics+(['__name:=omnirisk_preview_recorder'] if preview else []))
    proc.poll.return_value=0
    with patch.object(m,'write_summary') as summary:c.stop_flight_logging()
    summary.assert_called_once_with(c.flight_dir,preview)
    self.assertNotIn('交会',c.tty.getvalue())
 def test_snapshot_overrides_for_all_logging_modes(self):
  for continuous in (False,True):
   for mode in ('off','key','full'):
    with self.subTest(continuous=continuous,mode=mode),tempfile.TemporaryDirectory() as output:
     c=self.console();c.root=Path(__file__).resolve().parents[2];c.preview_only=mode=='key'
     c.flight_dir=None if mode=='off' else Path(output);c.key_logging=mode=='key'
     with patch.object(m.tempfile,'mkdtemp',return_value=output):
      policy=yaml.safe_load(c.runtime_overrides(continuous).read_text())['omnirisk']
     settings=policy['settings'];full_network=mode=='full' and continuous
     self.assertEqual(policy['algorithm']['trajectory_switch_margin'],1.0)
     self.assertTrue(settings['ranked_dodge_guard']);self.assertNotIn('dodge_guard_min_center_distance_m',settings)
     self.assertEqual(policy['capture_network_enabled'],full_network)
     self.assertEqual(settings['network_capture_dir'],str(Path(output)/'network') if full_network else '')
     self.assertEqual(settings['candidate_capture_dir'],str(Path(output)/'candidates') if mode=='full' else '')
     self.assertEqual(settings['score_capture_dir'],str(Path(output)/'scores') if mode=='key' else '')
     if c.preview_only:
      self.assertEqual((settings['ctrl_topic'],settings['goal_topic']),(m.PREVIEW_REF,m.PREVIEW_GOAL))
 def test_preview_frame_evidence(self):
  for ball in ('','/mocap/ball/pose'):
   with self.subTest(ball=ball),tempfile.TemporaryDirectory() as output:
    c=self.console();c.root=Path(__file__).resolve().parents[2];c.profile='';c.preview_only=True
    params={'~ball_mocap_topic':ball,'/uav1/mocap_odom_node':{'local_from_mocap_rotation_deg':[0,0,90]},
            '/uav1/omnirisk/omnirisk/algorithm':{'vertical_center_deg':17.0}}
    proc=Mock();proc.poll.return_value=None
    with patch.dict(m.os.environ,OMNIRISK_LOG_DIR=output),patch.object(m.rospy,'get_param',side_effect=params.get),patch.object(m.time,'sleep'),patch.object(m.shutil,'disk_usage',return_value=N(free=2*1024**3)),patch.object(m.subprocess,'Popen',return_value=proc) as start,patch.object(m.rospy.Time,'now',return_value=m.rospy.Time(10)):
     c.start_flight_logging();c.snapshot_preview_frames()
    topics=(c.flight_dir/'topics.txt').read_text().splitlines()
    for topic in (m.PREVIEW_REF,m.PREVIEW_REF+'/trace','/uav1/sunray/odometry_measured','/uav1/mavros/imu/data'):
     self.assertIn(topic,topics);self.assertIn(topic,start.call_args[0][0])
    self.assertEqual('/mocap/ball/pose' in topics,bool(ball))
    data=m.json.loads((c.flight_dir/'preview_frames.json').read_text())
    self.assertEqual(data['stamp_ns'],10**10);self.assertEqual(data['ball_mocap_topic'],ball or None)
    self.assertEqual(data['lattice']['vertical_center_deg'],17.)
    transform=data['ros_params']['/uav1/mocap_odom_node']
    self.assertEqual(transform['local_from_mocap_rotation_deg'],[0,0,90]);self.assertIsNone(transform['marker_to_body_rotation_deg'])
    proc.poll.return_value=0
    with patch.object(m,'write_summary'):c.stop_flight_logging()
 def test_recording_captures_control_and_sensors_and_flushes_on_exit(self):
  with tempfile.TemporaryDirectory() as root:
   c=self.console();c.root=Path(root);c.profile=str(c.root/'profile.yaml')
   tools=c.root/'tools/uav';tools.mkdir(parents=True)
   (tools/'flight_test_config.py').write_bytes((Path(__file__).resolve().parents[2]/'tools/uav/flight_test_config.py').read_bytes())
   (tools/'record_throws.py').write_bytes((Path(__file__).resolve().parents[2]/'tools/uav/record_throws.py').read_bytes())
   Path(c.profile).write_text('extrinsics_calibrated: true\n')
   proc=Mock();proc.poll.return_value=None;proc.pid=123
   with patch.object(m.shutil,'disk_usage',return_value=N(free=2*1024**3)),patch.object(m.subprocess,'Popen',return_value=proc) as start,patch.object(m.time,'sleep'):
    c.start_flight_logging()
   command=start.call_args[0][0]
   self.assertEqual(command[:2],['rosbag','record'])
   for topic in ['/uav1/omnirisk/reference','/uav1/omnirisk/perception/tracks','/uav1/sunray/uav_control/control_cmd']:
    self.assertIn(topic,command)
   for topic in ['/uav1/livox/lidar','/m_detector/point_out','/m_detector/frame_out','/uav1/omnirisk/metrics',
                 '/uav1/omnirisk/reference/trace','/uav1/vrpn_client/twist','/uav1/mavros/local_position/odom',
                 '/uav1/sunray/odometry','/uav1/sunray/localization/local_odom_measured']:
    self.assertIn(topic,command)
   self.assertTrue((c.flight_dir/'hardware-profile.yaml').is_file())
   with patch.object(m.os,'killpg') as kill:c.stop_flight_logging()
   kill.assert_called_once_with(123,signal.SIGINT);proc.wait.assert_called_once_with(timeout=20)
   self.assertIsNone(c.flight_log)
if __name__=='__main__':main()
