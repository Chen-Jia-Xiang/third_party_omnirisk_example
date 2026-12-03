import importlib.util
from pathlib import Path
from types import SimpleNamespace as N
from unittest import TestCase, main
from unittest.mock import patch, Mock
import rospy
spec=importlib.util.spec_from_file_location('bridge',Path(__file__).resolve().parents[1]/'scripts/control_bridge.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(TestCase):
 def bridge(self):
  b=object.__new__(m.Bridge);b.state=N(odom_ready=True,fcu_arm_state=True,manual_override=False,control_state=3,HOVER=3,MOVE=5)
  b.state_at=b.health_at=b.command_at=100.;b.health={'ready':True,'mode':'HOVER'}
  b.odom_timeout_s=.25;b.cloud_timeout_s=.5
  b.ages={k:(100.,100.) for k in ('odom','cloud','tracks')};return b
 def test_previous_incident_onset_is_tolerated(self):
  b=self.bridge();b.ages={'odom':(99.923,99.924),'cloud':(99.745,99.794),'tracks':(99.745,99.843)}
  with patch.object(m.time,'monotonic',return_value=100.),patch.object(m.rospy.Time,'now',return_value=rospy.Time(100)):
   self.assertTrue(b.ready())
 def test_real_odom_loss_is_not_hidden(self):
  b=self.bridge();b.ages['odom']=(99.75,99.75)
  with patch.object(m.time,'monotonic',return_value=100.),patch.object(m.rospy.Time,'now',return_value=rospy.Time(100)):
   self.assertFalse(b.ready());self.assertIn('odom stale',b.readiness_failure)
 def test_watchdog_skips_only_trajectory_refresh_timeout(self):
  with patch.object(m.time,'monotonic',return_value=100.),patch.object(m.rospy.Time,'now',return_value=rospy.Time(100)):
   for trajectory_age,command_age,expected in ((.39,.003,None),(.39,.16,'reference stream lost'),(None,.003,'trajectory unavailable')):
    with self.subTest(trajectory_age=trajectory_age,command_age=command_age):
     bridge=self.bridge();bridge.lock=m.threading.RLock();bridge.active=True;bridge.started=99.;bridge.goal_id=1
     bridge.health.update(goal_id=1,mode='DODGE',hover_hold=False,trajectory_age=trajectory_age,refresh_timeout=.3)
     bridge.command_at=100.-command_age;bridge.stop=Mock()
     bridge.watchdog(None)
     if expected is None:bridge.stop.assert_not_called()
     else:bridge.stop.assert_called_once_with(expected)
 def test_hardware_odom_grace_checks_both_clocks(self):
  bridge=self.bridge();bridge.odom_timeout_s=.3
  with patch.object(m.time,'monotonic',return_value=100.),patch.object(m.rospy.Time,'now',return_value=rospy.Time(100)):
   for stamp_age,arrival_age,expected in [(.259,.2575,True),(.299,.299,True),(.301,.259,False),(.259,.301,False)]:
    with self.subTest(stamp_age=stamp_age,arrival_age=arrival_age):
     bridge.ages['odom']=(100.-stamp_age,100.-arrival_age)
     self.assertEqual(bridge.ready(),expected)
     self.assertEqual(bridge.input_snapshot()['odom_limit_ms'],300.)
     if not expected:self.assertIn('odom stale/invalid',bridge.readiness_failure)
 def test_stop_freezes_failure_snapshot_after_input_recovers(self):
  b=self.bridge();b.active=True;b.hover=Mock();b.ages['cloud']=(99.7,99.75)
  with patch.object(m.time,'monotonic',return_value=100.),patch.object(m.rospy.Time,'now',return_value=rospy.Time(100)),patch.object(m.rospy,'logwarn'),patch.object(m.threading,'Thread'):
   b.stop('cloud stale');saved=b.failure_snapshot.copy();b.ages['cloud']=(100.,100.);b.ready()
   self.assertEqual(b.failure_snapshot,saved);self.assertFalse(b.active)
 def test_stale_transport_with_fresh_stamp_is_rejected(self):
  b=self.bridge();b.ages['tracks']=(100.,99.3)
  with patch.object(m.time,'monotonic',return_value=100.),patch.object(m.rospy.Time,'now',return_value=rospy.Time(100)):
   self.assertFalse(b.ready());self.assertIn('tracks stale',b.readiness_failure)
 def test_cloud_beyond_relaxed_limit_still_rejected(self):
  b=self.bridge();b.ages['cloud']=(99.49,99.8)
  with patch.object(m.time,'monotonic',return_value=100.),patch.object(m.rospy.Time,'now',return_value=rospy.Time(100)):
   self.assertFalse(b.ready());self.assertIn('cloud stale',b.readiness_failure)
   self.assertIn('500.0ms',b.readiness_failure)
 def test_hardware_cloud_grace_checks_both_clocks(self):
  b=self.bridge();b.cloud_timeout_s=.6
  with patch.object(m.time,'monotonic',return_value=100.),patch.object(m.rospy.Time,'now',return_value=rospy.Time(100)):
   for stamp_age,arrival_age,expected in [(.5095,.4893,True),(.599,.599,True),(.601,.4893,False),(.5095,.601,False)]:
    with self.subTest(stamp_age=stamp_age,arrival_age=arrival_age):
     b.ages['cloud']=(100.-stamp_age,100.-arrival_age)
     self.assertEqual(b.ready(),expected)
     self.assertEqual(b.input_snapshot()['cloud_limit_ms'],600.)
     if not expected:self.assertIn('cloud stale/invalid',b.readiness_failure)
if __name__=='__main__':main()
