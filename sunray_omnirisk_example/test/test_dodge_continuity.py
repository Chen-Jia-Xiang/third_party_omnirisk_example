"""Exercise actual stop/control methods without loading CUDA or starting ROS."""
import ast
import json
import os
from pathlib import Path
import sys
from threading import Lock, Condition, Thread
from types import SimpleNamespace as NS
import unittest
import time
import tempfile
from unittest.mock import patch
from threading import Event
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'omnirisk'), str(ROOT/'sunray_omnirisk_example/src')]
from policy.poly_solver import Poly5Solver
from sunray_omnirisk.geometry import trajectory_feasible
from runtime_modes import RuntimeMode
from control_state import trajectory_is_executable, latch_hover_target, mode_allows_trajectory_control
from ranked_dodge import EncounterFrame, first_qualified
from hover_threat import center_distance_threat_tracks
from capture_writer import CaptureWriter
from perception_sync import StampedCache, source_age_within_limit
sys.path.insert(0, str(ROOT/'tools/replay'))
from reconstruct_candidates import reconstruct
from goal_yaw import quaternion_yaw
from rc_home import advance_height_reference
from trajectory_selection import add_endpoint_continuity_cost, select_action_with_hysteresis

class Clock:
    value = 10.
    @classmethod
    def now(cls): return cls(cls.value)
    def __init__(self, value): self.value = value
    def to_sec(self): return self.value
    def to_nsec(self): return round(self.value * 1e9)
    def __sub__(self, other): return Clock(self.value - other.value)

class Command:
    TRAJECTORY_STATUS_EMPTY = 0
    TRAJECTROY_STATUS_ABORT = 3
    def __init__(self):
        self.header = NS()
        for f in ('position','velocity','acceleration','jerk'):
            setattr(self, f, NS(x=0., y=0., z=0.))

def make_node(settings=None):
    source = ast.parse((ROOT/'omnirisk/omnirisk_node.py').read_text())
    loader = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name=='_load_hover_recovery')
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name=='OmniRiskNode')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('_select_runtime_snapshot_locked','_publish_dodge_return','_publish_dodge_stop','_publish_dodge_stop_locked','control_pub','_control_pub_locked','_publish_hold','_publish_rc_home','callback_set_goal', '_review_dodge_frame','_clear_trajectory_locked','_invalidate_active_trajectory','_ranked_hold_fresh','_publish_fallback_hover_locked')]
    scope = dict(time=time, np=np, Poly5Solver=Poly5Solver, trajectory_feasible=trajectory_feasible,
                 RuntimeMode=RuntimeMode, PositionCommand=Command, quaternion_yaw=quaternion_yaw,
                 advance_height_reference=advance_height_reference,
                 EncounterFrame=EncounterFrame, first_qualified=first_qualified, latch_hover_target=latch_hover_target,
                 source_age_within_limit=source_age_within_limit, mode_allows_trajectory_control=mode_allows_trajectory_control,
                 rospy=NS(Time=Clock, is_shutdown=lambda:False, logwarn=lambda *a:None, logwarn_throttle=lambda *a:None))
    exec(compile(ast.Module(body=[loader, *methods], type_ignores=[]), '<actual-node-methods>', 'exec'), scope)
    class Node: pass
    for method in methods: setattr(Node, method.name, scope[method.name])
    n=Node(); n.lock=Lock(); n.sync_condition=Condition(); n.config=dict(settings or {})
    n.hover_recovery=scope[loader.name](n.config)
    n.dodge_return=None
    n.ranked_hold_source=n.ranked_hold_reason=None
    n.dodge_stop=None; n.dodge_stop_time=.6; n.last_control_msg=Command()
    n.desire_pos=np.array([.2,.1,.3]); n.desire_vel=np.array([.3,-.2,.1]); n.desire_acc=np.array([.1,.2,-.1])
    n.last_yaw=.4; n.messages=[]; n._publish_reference=n.messages.append
    return n

class ContinuityTest(unittest.TestCase):
    def test_hardware_returns_to_latched_home_without_hover_recovery(self):
        with patch.dict(sys.modules, {'hover_recovery': None}):
            node = make_node({'upstream_lidar_planning': True, 'center_distance_threat': True})
            self.assertIsNone(node.hover_recovery)
            node.home = np.array([1., -1., 1.1])
            node.home_set = True
            node.nav_mode = node.external_goal_received = node.continuous_dodge_reference = False
            node.last_threat_time = Clock.now().to_sec() - 1.
            node.hold_after = .2
            node._rc_home_required = lambda: False
            node.control_pub(None)
            msg, = node.messages
            self.assertEqual(msg.trajectory_flag, Command.TRAJECTORY_STATUS_EMPTY)
            np.testing.assert_allclose([msg.position.x, msg.position.y, msg.position.z], node.home)
            for vector in (msg.velocity, msg.acceleration):
                np.testing.assert_allclose([vector.x, vector.y, vector.z], np.zeros(3))

            node._rc_home_required = lambda: True
            node.rc_home = np.array([2., 3., 1.2])
            node.odom_lock = Lock(); node.rc_lock = Lock()
            node.odom = NS(pose=NS(pose=NS(position=NS(z=1.0))))
            node.rc_home_z_ref = None; node.rc_return_speed = .2; node.ctrl_dt = .01
            node.control_pub(None)
            msg = node.messages[-1]
            self.assertEqual(msg.trajectory_flag, Command.TRAJECTORY_STATUS_EMPTY)
            np.testing.assert_allclose([msg.position.x, msg.position.y, msg.position.z], [2., 3., 1.002])

    def test_hover_recovery_only_required_by_enabled_extensions(self):
        with patch.dict(sys.modules, {'hover_recovery': None}):
            for settings in ({'predictive_hover_threat': True}, {'dodge_return_home': True},
                             {'continuous_dodge_reference': True}, {'upstream_lidar_planning': True,
                              'bounded_hover_dodge': True, 'hover_braking_fallback': True}):
                with self.subTest(settings=settings):
                    self.assertIsNone(make_node(settings).hover_recovery)
            for settings in ({'bounded_hover_dodge': True}, {'hover_braking_fallback': True},
                             {'dodge_return_home': True, 'predictive_hover_threat': True},
                             {'upstream_lidar_planning': True, 'smooth_hover_reference': True}):
                with self.subTest(settings=settings), self.assertRaisesRegex(RuntimeError, 'hover_recovery.py'):
                    make_node(settings)

    def test_optional_checked_return_still_requires_fresh_tracks(self):
        node = make_node({'dodge_return_home': True, 'predictive_hover_threat': True})
        node.home = np.array([0., 0., 2.])
        node._current_odom_state = lambda: dict(position=np.array([.5, 0., 2.]), velocity=np.zeros(3))
        node.hover_safety_tracks = []
        node.hover_tracks_stamp = None
        self.assertFalse(node._publish_dodge_return())
        self.assertFalse(node.messages)
        node.hover_tracks_stamp = Clock.now().to_sec()
        self.assertTrue(node._publish_dodge_return())
        self.assertFalse(node.dodge_return_is_brake)
        self.assertEqual(len(node.messages), 1)

    def test_frame_worker_survives_hover_transition_and_keeps_assembling(self):
        source=ast.parse((ROOT/'omnirisk/omnirisk_node.py').read_text())
        cls=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='OmniRiskNode')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_frame_assembly_worker')
        cycles=[]
        class Sync:
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def wait(self,**kw): cycles.append(1)
        scope=dict(time=time, rospy=NS(is_shutdown=lambda:len(cycles)>=3),
                   select_latest_complete=lambda *a,**kw:None)
        exec(compile(ast.Module(body=[method],type_ignores=[]),'<assembly>','exec'),scope)
        n=NS(sync_condition=Sync(),config={'smooth_hover_reference':True},ctrl_time=None,
             transition_started_mono=time.monotonic(),output_max_age_ms=120.,dodge_stop=object(),
             tracks_cache=None,lidar_cache=None,static_cache=None,static_input_mode='pointcloud',
             last_assembled_stamp_ns=None,static_fallback_tolerance=0.,sync_timeout=.1)
        misses=[];n._report_incomplete_sync_locked=lambda now:misses.append(now)
        n._publish_dodge_stop_locked=lambda:self.fail('perception must never publish control')
        scope[method.name](n)
        self.assertEqual(len(misses),2)

    def test_smooth_return_starts_from_last_command_not_measured_pose(self):
        n=make_node({'smooth_hover_reference':True});Clock.value=10.
        n.home=np.array([0.,0.,2.]);n.desire_pos=np.array([1.,0.,2.])
        before=[v.copy() for v in (n.desire_pos,n.desire_vel,n.desire_acc)]
        n._current_odom_state=lambda:dict(position=np.array([.8,0.,2.]),velocity=np.zeros(3),acceleration=np.zeros(3))
        self.assertTrue(n._publish_dodge_return())
        for actual,expected in zip((n.desire_pos,n.desire_vel,n.desire_acc),before):
            np.testing.assert_allclose(actual,expected)

    def test_new_threat_discards_old_return_before_replanning(self):
        n=make_node(); Clock.value=10.; n.hold_after=3.; n.last_threat_time=0.
        n.dodge_return=object()
        n._navigation_active_for_runtime=lambda:False
        n.runtime_modes=NS(version=1,select=lambda threat,nav:NS(version=1))
        n._select_runtime_snapshot_locked(True)
        self.assertIsNone(n.dodge_return)
        self.assertEqual(n.last_threat_time,10.)

    def test_return_starts_at_measured_state_and_finishes_at_home(self):
        n=make_node(); Clock.value=10.; n.home=np.array([0.,0.,2.])
        position=np.array([2.,-1.,2.]); velocity=np.array([.4,.2,0.])
        acceleration=n.desire_acc.copy()
        n._current_odom_state=lambda:dict(position=position,velocity=velocity)
        self.assertTrue(n._publish_dodge_return())
        np.testing.assert_allclose(n.desire_pos,position)
        np.testing.assert_allclose(n.desire_vel,velocity)
        np.testing.assert_allclose(n.desire_acc,acceleration)
        polys,began,duration=n.dodge_return
        self.assertTrue(trajectory_feasible([p.A for p in polys],duration,6.,6.))
        Clock.value=began+duration+1.
        self.assertTrue(n._publish_dodge_return())
        np.testing.assert_allclose(n.desire_pos,n.home,atol=1e-10)
        np.testing.assert_allclose(n.desire_vel,0.)
        np.testing.assert_allclose(n.desire_acc,0.)

    def test_flight_handover_anchors_actual_height_without_preview(self):
        n=make_node(); n.config={'hover_test':True,'capture_preview':False}
        n.rc_lock=Lock(); n.rc_state_received=False; n.sync_generation=0
        n.perception_slot=NS(clear=lambda:None); n.inference_slot=NS(clear=lambda:None)
        n._invalidate_active_trajectory=lambda:None
        n.home_set=False; n.desire_init=True; n.hover_height=1.5
        goal=NS(header=NS(seq=7),pose=NS(position=NS(x=.2,y=-.1,z=.9),
                                      orientation=NS(x=0.,y=0.,z=0.,w=1.)))
        n.callback_set_goal(goal)
        self.assertTrue(n.home_set); self.assertTrue(n.desire_init)
        self.assertEqual(n.hover_height,.9); self.assertEqual(n.goal_generation,7)
        np.testing.assert_allclose(n.home,[.2,-.1,.9])

    def test_return_does_not_mix_measured_state_with_old_reference_acceleration(self):
        n=make_node(); Clock.value=10.; n.home=np.array([0., 0., 2.])
        n.desire_acc=np.array([5., 0., 0.])
        n._current_odom_state=lambda:dict(position=np.array([1., 0., 2.]),
                                         velocity=np.zeros(3), acceleration=np.zeros(3))
        self.assertTrue(n._publish_dodge_return())
        np.testing.assert_allclose(n.desire_acc, 0.)

    def test_handover_discards_stopped_or_moving_reference(self):
        for finished in (False, True):
            n=make_node(); Clock.value=10.; n._publish_dodge_stop()
            if finished:
                Clock.value=11.; n._publish_dodge_stop()
            n.config={'hover_test':True}; n.rc_lock=Lock(); n.rc_state_received=False
            n.sync_generation=0; n.perception_slot=NS(clear=lambda:None)
            n.inference_slot=NS(clear=lambda:None); n._invalidate_active_trajectory=lambda:None
            n.fallback_hover_target=object(); n.reference_tracking_fault=True; n.dodge_return=object()
            n.continuous_dodge_reference=True; n.nav_mode=False
            n.last_threat_time=0.; n.hold_after=1.
            n.reference_odom_timeout=.15; n.reference_tracking_limit=.75
            position=np.array([.525442302,-1.739429832,.968285441])
            n._current_odom_state=lambda:dict(stamp=Clock.now(),position=position)
            n._rc_home_required=lambda:False
            goal=NS(header=NS(seq=1),pose=NS(position=NS(**dict(zip('xyz',position))),
                         orientation=NS(x=0.,y=0.,z=0.,w=1.)))
            n.callback_set_goal(goal)
            n.control_pub(None)
            msg=n.messages[-1]
            np.testing.assert_allclose([msg.position.x,msg.position.y,msg.position.z],position)
            np.testing.assert_allclose(n.desire_vel,0.)
            np.testing.assert_allclose(n.desire_acc,0.)
            self.assertIsNone(n.dodge_stop); self.assertIsNone(n.dodge_return); self.assertIsNone(n.fallback_hover_target)
            self.assertFalse(n.reference_tracking_fault)

    def test_publication_waits_for_goal_reset_lock(self):
        n=make_node(); entered=Event(); done=Event()
        n._control_pub_locked=lambda timer:entered.set()
        def publish():
            n.control_pub(None); done.set()
        with n.sync_condition:
            worker=Thread(target=publish); worker.start()
            self.assertFalse(entered.wait(.05))
        self.assertTrue(done.wait(1.)); worker.join()

    def test_stop_preserves_pva_then_stays_stopped(self):
        n=make_node(); initial=[n.desire_pos.copy(),n.desire_vel.copy(),n.desire_acc.copy()]
        Clock.value=10.; self.assertTrue(n._publish_dodge_stop())
        for got,want in zip((n.desire_pos,n.desire_vel,n.desire_acc),initial): np.testing.assert_allclose(got,want)
        for i in range(1,81):
            Clock.value=10.+i*.01; self.assertTrue(n._publish_dodge_stop())
        np.testing.assert_allclose(n.desire_pos,initial[0]+.3*initial[1],atol=1e-12)
        np.testing.assert_allclose(n.desire_vel,0.,atol=1e-12)
        np.testing.assert_allclose(n.desire_acc,0.,atol=1e-12)
    def test_stale_mocap_and_tracking_error_inhibit_motion(self):
        for stale,lag in ((True,False),(False,True)):
            n=make_node(); Clock.value=10.; n.home_set=True; n.last_threat_time=10.; n.hold_after=.8
            n.continuous_dodge_reference=True; n.reference_odom_timeout=.15; n.reference_tracking_limit=.75
            n.reference_tracking_fault=False
            n._current_odom_state=lambda:dict(stamp=Clock(9. if stale else 10.),position=n.desire_pos+([1.,0,0] if lag else np.zeros(3)))
            n._current_odom_hover_pose=lambda:((0,0,0),0)
            aborts=[]; n._publish_fallback_hover_locked=lambda *a,**kw:aborts.append(kw)
            n.control_pub(None)
            self.assertTrue(n.reference_tracking_fault); self.assertEqual(aborts,[{'force_abort':True}])
    def test_next_threat_keeps_previous_stopping_point(self):
        n=make_node(); Clock.value=10.; n._publish_dodge_stop()
        Clock.value=11.; n._publish_dodge_stop(); previous=n.desire_pos.copy()
        n.home_set=True; n.last_threat_time=11.; n.hold_after=1.
        n.continuous_dodge_reference=True; n.reference_odom_timeout=.15
        n.reference_tracking_limit=.75; n.reference_tracking_fault=False
        n._current_odom_state=lambda:dict(stamp=Clock(11.),position=np.zeros(3))
        n._current_odom_hover_pose=lambda:((0,0,0),0)
        n._rc_home_required=lambda:False
        n.nav_mode=False; n.external_goal_received=False; n.ctrl_time=None
        n.transition_started_mono=time.monotonic(); n.output_max_age_ms=150.
        n.control_pub(None)
        np.testing.assert_allclose(n.desire_pos,previous)
        self.assertGreater(np.linalg.norm(n.desire_pos),.1)

    def test_expired_replacement_preserves_previous_stop(self):
        self.check_replacement(False)

    def test_hardware_installs_first_choice_from_measured_pv_and_reference_acc(self):
        with patch.dict(sys.modules, {'hover_recovery': None}):
            self.check_replacement(True)

    def test_hardware_dodge_replacement_cadence(self):
        self.check_replacement(True, replan_interval=.2)

    def test_ranked_real_dodge_and_failure_hold(self):
        self.check_replacement(True, replan_interval=.2, after_install=self.check_ranked_dodge)

    def check_ranked_dodge(self, node, prepared, cls, scope):
        origin = np.zeros(3)
        pose = [origin, .4]
        node.config['ranked_dodge_guard'] = True
        node.track_ballistic_model = False
        node._current_odom_state = lambda: dict(position=origin, velocity=origin)
        node._current_odom_hover_pose = lambda: tuple(pose)
        node._rc_home_required = lambda: False
        node.home_set = True
        node.arrive = node.nav_mode = node.external_goal_received = node.continuous_dodge_reference = False
        node.runtime_modes.mode, node.runtime_modes.version = RuntimeMode.DODGE, prepared.runtime_snapshot.version
        node.desire_acc = origin
        prepared.odom_state_at_ref['position'] = origin
        non_threat = dict(track_uid=43, centroid=np.array([0.,-4.,0.]), v=origin, size=np.full(3,.1))
        prepared.tracks_at_ref = [non_threat, dict(track_uid=9, centroid=np.array([3.,.7,0.]), v=np.array([-4.,0.,0.]), size=np.full(3,.1))]
        prepared.current_valid = prepared.final_valid = prepared.static_delta_ms = prepared.odom_delta_ms = None
        for key in ('range_cloud','mid360_fov','best_traj','lattice_traj','all_trajs','dynamic_score_trajs',
                    'range_image_single','range_image','range_image_inpaint','range_coverage','depth_input'):
            setattr(node, key+'_pub', NS(get_num_connections=lambda: 0))
        node._record_sync_metrics = lambda *args: None
        node.control_pub = lambda event: None
        warnings = []
        scope.update(source_age_within_limit=source_age_within_limit, latch_hover_target=latch_hover_target)
        scope['rospy'].logwarn = lambda *args: warnings.append(args)
        terminal = np.zeros((36,9)); terminal[:,1] = 1.
        costs = np.arange(36, dtype=float)
        node.process_output = lambda *args, **kwargs: (terminal, costs, np.zeros(36))

        def frame(stamp_age=0.):
            Clock.value += .02
            prepared.threat_tracks_at_ref = tuple(center_distance_threat_tracks(prepared.tracks_at_ref, origin, origin, origin))
            if prepared.threat_tracks_at_ref:
                node.last_threat_time = Clock.value
            prepared.stamp_ns, prepared.sequence = round((Clock.value - stamp_age) * 1e9), prepared.sequence + 1
            prepared.lidar_arrival_mono = time.monotonic()
            capture = {}
            scope['_run_prepared_inference_impl'](node, prepared, time.monotonic(), capture, scores_only=True)
            return capture

        terminal[0,1] = -1.
        first = frame()
        self.assertEqual(first['guard_track_ids'], [9])
        self.assertEqual(first['guard_distance_rule'], 'no_worse_than_hold')
        np.testing.assert_allclose(first['guard_hold_distance_m'], [.7])
        np.testing.assert_array_equal(first['guard_checked_ids'], [0])
        self.assertEqual(node.active_plan_key[2], 0)
        terminal[1,1] = -1.
        node.trajectory_switch_margin = 1.
        costs[2:] += 20.
        costs[:2] = (17.758, 4.922)
        second = frame()
        np.testing.assert_array_equal(second['guard_checked_ids'], [1])
        self.assertEqual(second['guard_reasons'][-1], 'accepted')
        self.assertEqual(node.active_plan_key[2], 1)
        self.assertTrue(second['trajectory_installed'])
        for scores in ((3.384, 3.914), (3., 4.)):
            costs[:2] = scores
            retained = frame()
            np.testing.assert_array_equal(retained['guard_checked_ids'], [1])
            self.assertFalse(retained['trajectory_installed'])
        node.optimal_poly_y = Poly5Solver(0.,0.,0.,1.,0.,0.,2.)
        self.assertTrue(frame()['trajectory_installed'])
        terminal[1,1] = 1.
        active_plan = node.active_plan_key
        active_since = node.active_trajectory_commit_mono
        node.ctrl_time = .09
        for new_score in (3.5, 3.):
            costs[0] = new_score
            retained = frame()
            np.testing.assert_array_equal(retained['guard_reasons'], ['worse_than_hold', 'accepted'])
            self.assertEqual((retained['action_id'], retained['active_action_id']), (0, 1))
            self.assertFalse(retained['trajectory_installed'])
            self.assertEqual((node.active_plan_key, node.last_action_id, node.ctrl_time,
                              node.active_trajectory_commit_mono), (active_plan, 1, .09, active_since))
        node.optimal_poly_y = Poly5Solver(0.,0.,0.,1.,0.,0.,2.)
        fallback = frame()
        np.testing.assert_array_equal(fallback['guard_checked_ids'], [1,0])
        np.testing.assert_array_equal(fallback['guard_reasons'], ['worse_than_hold', 'accepted'])
        self.assertTrue(fallback['trajectory_installed'])
        terminal[0,1] = 1.
        rejected = frame()
        np.testing.assert_array_equal(rejected['guard_checked_ids'], np.arange(36))
        self.assertEqual(rejected['guard_result'], 'exhausted')
        self.assertTrue(rejected['guard_hold_committed'])
        self.assertFalse(rejected['trajectory_committed']); self.assertIsNone(node.active_plan_key)
        self.assertIsNone(node.ctrl_time); self.assertIsNone(node.optimal_poly_y)
        pose[0] = np.ones(3)
        frame()
        self.assertEqual(len(warnings), 1)
        type(node).control_pub(node, None)
        hold = node.messages[-1]
        self.assertEqual(hold.trajectory_flag, Command.TRAJECTORY_STATUS_EMPTY)
        np.testing.assert_equal([hold.position.x, hold.position.y, hold.position.z], origin)
        self.assertEqual((hold.yaw, hold.velocity.x, hold.acceleration.y, hold.jerk.z), (.4,0.,0.,0.))
        node.ranked_hold_source -= 1.
        type(node).control_pub(node, None)
        self.assertEqual(node.messages[-1].trajectory_flag, Command.TRAJECTROY_STATUS_ABORT)
        terminal[2,1] = -1.
        self.assertEqual(frame()['action_id'], 2)
        self.assertIsNone(node.ranked_hold_source)
        active_plan = node.active_plan_key
        tracks = prepared.tracks_at_ref
        passed_ball = dict(tracks[1], centroid=np.array([-.5,.7,0.]))
        prepared.tracks_at_ref = [non_threat, passed_ball]
        with patch.object(node, '_review_dodge_frame', side_effect=AssertionError('unexpected review')):
            unguarded = frame()
        self.assertEqual(prepared.threat_tracks_at_ref, ())
        self.assertNotIn('guard_checked_ids', unguarded); self.assertNotIn('guard_hold_committed', unguarded)
        self.assertEqual(node.active_plan_key, active_plan); self.assertIsNone(node.ranked_hold_source)
        prepared.tracks_at_ref = []
        empty = frame()
        self.assertNotIn('guard_checked_ids', empty); self.assertNotIn('guard_result', empty)
        self.assertFalse(empty['trajectory_installed']); self.assertEqual(node.active_plan_key, active_plan)
        self.assertIsNone(node.ranked_hold_source); self.assertEqual(len(warnings), 1)
        self.assertEqual(frame(stamp_age=.4)['guard_result'], 'expired')
        self.assertEqual(node.active_plan_key, active_plan)
        prepared.tracks_at_ref = tracks
        self.assertEqual(frame()['guard_result'], 'accepted')

        terminal[2,1] = 1.
        self.assertTrue(frame()['guard_hold_committed'])
        prepared.tracks_at_ref = []
        self.assertTrue(frame()['trajectory_installed'])
        self.assertIsNone(node.ranked_hold_source); self.assertEqual(len(warnings), 2)
        node.hold_after = .2
        node.home = np.array([1., -1., 1.1])
        Clock.value = node.last_threat_time + node.hold_after + .001
        type(node).control_pub(node, None)
        home = node.messages[-1]
        self.assertEqual(home.trajectory_flag, Command.TRAJECTORY_STATUS_EMPTY)
        np.testing.assert_equal([home.position.x, home.position.y, home.position.z], node.home)
        node._invalidate_active_trajectory(); self.assertIsNone(node.ranked_hold_source)

    def test_center_distance_can_equal_hold_even_below_half_a_metre(self):
        origin = np.zeros(3)
        for size in (.06, .40):
            track = dict(centroid=np.array([1., .25, 0.]), v=np.array([-2., 0., 0.]), size=np.full(3, size))
            encounter = EncounterFrame([track], origin, origin, 0., 1.)
            self.assertAlmostEqual(encounter.baselines[0], .25)
            for speed, expected in ((-.2, 'accepted'), (0., 'accepted'), (.2, 'worse_than_hold')):
                with self.subTest(size=size, speed=speed):
                    curve = np.zeros((3, 6)); curve[1, 1] = speed
                    self.assertEqual(encounter.check(curve)[0], expected)

    def test_larger_end_distance_does_not_hide_mid_window_collision(self):
        origin = np.zeros(3)
        track = dict(centroid=np.array([1., .25, 0.]), v=np.array([-2., 0., 0.]), size=np.full(3, .1))
        encounter = EncounterFrame([track], origin, origin, 0., 1.)
        curve = np.zeros((3, 6)); curve[1, 2] = 1.
        target_end = track['centroid'] + track['v']
        self.assertGreater(np.linalg.norm(curve.sum(axis=1) - target_end), np.linalg.norm(origin - target_end))
        self.assertAlmostEqual(encounter.baselines[0], .25)
        reason, index, distance = encounter.check(curve)
        self.assertEqual((reason, index), ('worse_than_hold', 0))
        self.assertAlmostEqual(distance, 0.)

    def test_distance_improvement_does_not_require_kinematic_feasibility(self):
        origin = np.zeros(3)
        track = dict(centroid=np.array([1., .25, 0.]), v=np.array([-2., 0., 0.]), size=np.full(3, .1))
        encounter = EncounterFrame([track], origin, origin, 0., 1.)
        trial = tuple(Poly5Solver(0., 0., 0., end, 0., 0., 1.) for end in (0., -10., 0.))
        self.assertFalse(trajectory_feasible([poly.A for poly in trial], 1., 6., 6.))
        result = first_qualified([0.], lambda index: trial, encounter, lambda: True, {})
        self.assertEqual(result[:2], ('accepted', 0))

    def test_center_distance_above_half_a_metre_can_still_be_worse_than_hold(self):
        origin = np.zeros(3)
        track = dict(centroid=np.array([.8, 0., 0.]), v=origin, size=np.full(3, .1))
        encounter = EncounterFrame([track], origin, origin, 0., 1.)
        approaching = np.zeros((3, 6)); approaching[0, 1] = .1
        reason, index, distance = encounter.check(approaching)
        self.assertEqual((reason, index), ('worse_than_hold', 0))
        self.assertAlmostEqual(distance, .7)

    def test_ballistic_review_uses_same_time_for_all_tracks_and_old_curve(self):
        gravity = np.array([0., 0., -8.])
        tracks = [dict(centroid=np.array([2.,0.,2.]), v=np.array([-4.,0.,-2.]), size=np.full(3,.1)),
                  dict(centroid=np.array([-.1,.35,2.]), v=np.array([1.,0.,0.]), size=np.full(3,.1))]
        encounter = EncounterFrame(tracks, np.zeros(3), gravity, .1, .8)
        self.assertLess(encounter.baselines[0], 1e-7)
        moving = np.zeros((3,6)); moving[0,1] = 1.
        baseline = encounter.check(moving)
        self.assertEqual(baseline[:2], ('worse_than_hold', 1))
        self.assertAlmostEqual(baseline[2], .35)
        shifted = moving.copy(); shifted[0,0] = -.2
        retained = encounter.check(shifted,.2)
        self.assertEqual(baseline[:2], retained[:2]); self.assertAlmostEqual(baseline[2],retained[2])

    def test_invalid_scores_and_deadline_do_not_build_unchecked_curves(self):
        capture = {}
        build = lambda index: self.fail('invalid score must not build a curve')
        result = first_qualified(np.array([np.nan,np.inf]), build, None, lambda: True,capture)
        self.assertEqual(result[0], 'exhausted')
        np.testing.assert_array_equal(capture['guard_reasons'], ['invalid_score','invalid_score'])
        result = first_qualified(np.arange(36), build, None, lambda: False,capture)
        self.assertEqual(result[0], 'expired'); self.assertEqual(len(capture['guard_checked_ids']),0)

    def test_36_score_archives_match_for_full_and_key_logging(self):
        self.check_replacement(True, replan_interval=.2, after_install=self.check_score_archives)

    def check_score_archives(self, node, prepared, cls, scope):
        wrapper = next(method for method in cls.body if method.name == '_run_prepared_inference')
        wrapper.decorator_list = []
        scope.update(os=os)
        exec(compile(ast.Module(body=[wrapper], type_ignores=[]), '<actual-capture>', 'exec'), scope)
        node._run_prepared_inference_impl = lambda *args, **kwargs: scope['_run_prepared_inference_impl'](node, *args, **kwargs)
        static = np.arange(36, dtype=np.float32)[::-1]
        dynamic = np.arange(36, dtype=np.float32)/100
        terminal = np.zeros((36,9)); terminal[:,0] = np.arange(36)
        node.process_output = lambda *args, **kwargs: (terminal, static, dynamic)
        node.trajectory_continuity_weight = .8; node.trajectory_switch_margin = .5
        prepared.stamp_ns = 100_000_000; prepared.sequence = 2; prepared.t_wb = np.zeros(3)
        tensor = NS(detach=lambda: NS(cpu=lambda: NS(numpy=lambda: np.ones(1))))
        prepared.depth_input = prepared.mask_input = prepared.velocity_input = prepared.obs_input = tensor
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            node.capture_writer = CaptureWriter()
            try:
                for mode in ('network', 'candidates', 'scores', 'off'):
                    for key, target in [('network_capture_dir','network'), ('candidate_capture_dir','candidates'),
                                        ('score_capture_dir','scores')]:
                        node.config[key] = str(root/target) if target == mode else ''
                    scope['rospy'].get_param_cached = lambda *args: mode == 'network'
                    node.active_trajectory_commit_mono = time.monotonic()
                    scope[wrapper.name](node, prepared, time.monotonic())
                node.config['score_capture_dir'] = str(root/'scores')
                node._current_odom_state = lambda: None
                prepared.sequence = 3
                scope[wrapper.name](node, prepared, time.monotonic())
            finally:
                node.capture_writer.close()
            self.assertEqual(len(list(root.rglob('*.npz'))), 4)
            for mode in ('network', 'candidates', 'scores'):
                with np.load(root/mode/'100000000_2.npz', allow_pickle=False) as frame:
                    np.testing.assert_array_equal(frame['static_score'], static)
                    np.testing.assert_array_equal(frame['dynamic_score'], dynamic)
                    np.testing.assert_allclose(frame['weighted_dynamic_score'], 10*dynamic)
                    np.testing.assert_allclose(frame['fused_score'], static+10*dynamic)
                    np.testing.assert_allclose(frame['continuity_cost'], .8*np.arange(36)/35, atol=2e-6)
                    np.testing.assert_allclose(frame['selection_score'], frame['fused_score']+frame['continuity_cost'])
                    self.assertEqual((int(frame['stamp_ns']), int(frame['sequence'])), (100_000_000, 2))
                    self.assertEqual((float(frame['fusion_lambda']), float(frame['switch_margin'])), (10., .5))
                    self.assertEqual((int(frame['previous_action_id']), int(frame['action_id'])), (0, 35))
                    self.assertFalse(frame['trajectory_installed'])
                    self.assertEqual((int(frame['active_plan_sequence']), int(frame['active_action_id'])), (1, 0))
                    self.assertEqual('depth_input' in frame, mode == 'network')
                    self.assertEqual('target_pos' in frame, mode != 'scores')
                    self.assertEqual('endstate_pred' in frame, mode != 'scores')
            with np.load(root/'scores/100000000_3.npz', allow_pickle=False) as skipped:
                np.testing.assert_array_equal(skipped['static_score'], static)
                self.assertNotIn('selection_score', skipped); self.assertEqual(int(skipped['action_id']), -1)

    def check_replacement(self, upstream, replan_interval=0., after_install=None):
        source=ast.parse((ROOT/'omnirisk/omnirisk_node.py').read_text())
        cls=next(x for x in source.body if isinstance(x,ast.ClassDef) and x.name=='OmniRiskNode')
        method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_run_prepared_inference_impl')
        method.decorator_list=[]
        tensor=NS(cpu=lambda:NS(numpy=lambda:np.zeros((1,9))))
        scope=dict(np=np,time=time,RuntimeMode=RuntimeMode,Poly5Solver=Poly5Solver,
            trajectory_is_executable=trajectory_is_executable,
            trajectory_feasible=trajectory_feasible,
            forward_with_contiguous_inputs=lambda *a:(tensor,tensor,tensor),
            result_is_committable=lambda *a,**kw:True,
            source_age_within_limit=lambda *a:False,
            add_endpoint_continuity_cost=add_endpoint_continuity_cost,
            select_action_with_hysteresis=select_action_with_hysteresis,
            rospy=NS(Time=Clock,is_shutdown=lambda:False,logwarn_throttle=lambda *a:None))
        exec(compile(ast.Module(body=[method],type_ignores=[]),'<actual-inference-method>','exec'),scope)
        n=make_node({'upstream_lidar_planning': upstream}); Clock.value=10.; n._publish_dodge_stop(); previous=n.dodge_stop
        n.policy=None; n.continuous_dodge_reference=True; n.reference_tracking_fault=False
        n.process_output=lambda *a,**kw:(np.zeros((1,9)),np.zeros(1),np.zeros(1))
        n._current_odom_state=lambda:dict(position=n.desire_pos.copy(),velocity=np.zeros(3))
        n._record_pipeline_event=lambda *a:None; n._record_pipeline_value=lambda *a:None
        n.runtime_modes=NS(is_current=lambda snapshot:True)
        n.sync_generation=1; n.last_committed_sequence=0; n.output_max_age_ms=120.
        n.output_stale_drop_count=0; n.last_threat_time=10.; n.hold_after=1.
        n.last_action_id=None; n.trajectory_continuity_weight=0.; n.trajectory_switch_margin=0.
        prepared=NS(runtime_snapshot=NS(mode=RuntimeMode.DODGE,config=NS(fusion_lambda=10.,trajectory_time=2.)),
            depth_input=None,mask_input=None,velocity_input=None,obs_input=None,rotation_wc=np.eye(3),
            odom_state_at_ref=dict(position=n.desire_pos.copy()),generation=1,sequence=1,lidar_arrival_mono=0.)
        if upstream:
            n.dodge_replan_interval=replan_interval; n.trajectory_refresh_timeout=.3
            n.active_plan_key=None; n.ctrl_dt=.01
            measured_position=np.array([1.,2.,3.]); measured_velocity=np.array([.5,.3,.2])
            n._current_odom_state=lambda:dict(position=measured_position,velocity=measured_velocity,acceleration=np.ones(3))
            terminal=np.zeros((2,9)); terminal[0,0]=20.
            n.process_output=lambda *args,**kw:(terminal,np.array([0.,1.]),np.zeros(2))
            prepared.runtime_snapshot.version=4; prepared.threat_tracks_at_ref=(dict(track_uid=9),); prepared.stamp_ns=0
            scope.update(mode_allows_trajectory_control=lambda mode:True,elapsed_since_arrival_ms=lambda *args:0.)
            class Installed(Exception): pass
            def stop_after_install(_): raise Installed()
            n.control_pub=stop_after_install
            capture={}
            with self.assertRaises(Installed): scope[method.name](n,prepared,time.monotonic(),capture)
            candidates=reconstruct(capture)
            self.assertEqual(n.active_plan_key,(0,1,0))
            self.assertEqual(candidates.shape,(2,3,6))
            np.testing.assert_allclose(candidates[0],capture['polynomial'])
            np.testing.assert_allclose(candidates @ (2. ** np.arange(6)),capture['target_pos'],atol=1e-12)
            self.assertEqual(n.last_action_id,0); self.assertEqual(n.active_trajectory_version,4)
            self.assertEqual(n.ctrl_time,0.); self.assertTrue(n.repeat_first_trajectory_sample)
            expected_target=prepared.odom_state_at_ref['position']+np.array([20.,0.,0.])
            for axis,poly in enumerate((n.optimal_poly_x,n.optimal_poly_y,n.optimal_poly_z)):
                expected=Poly5Solver(measured_position[axis],measured_velocity[axis],n.desire_acc[axis],expected_target[axis],0.,0.,2.)
                np.testing.assert_allclose(poly.A,expected.A)
            if after_install is not None:
                after_install(n, prepared, cls, scope)
                return

            def frame(stamp_ms, install):
                prepared.sequence+=1; prepared.stamp_ns=stamp_ms*1_000_000
                state=(n.active_plan_key,n.last_action_id,n.active_trajectory_commit_mono,n.last_committed_sequence,n.ctrl_time)
                capture={}
                if install:
                    with self.assertRaises(Installed): scope[method.name](n,prepared,time.monotonic(),capture)
                    self.assertEqual(n.active_plan_key[:2],(prepared.stamp_ns,prepared.sequence))
                else:
                    scope[method.name](n,prepared,time.monotonic(),capture)
                    self.assertEqual((n.active_plan_key,n.last_action_id,n.active_trajectory_commit_mono,n.last_committed_sequence,n.ctrl_time),state)
                self.assertEqual(bool(capture['trajectory_committed']),install)
                self.assertEqual(bool(capture['trajectory_installed']),install)

            n.ctrl_time=.09
            frame(100,not replan_interval)
            if replan_interval:
                frame(199,True)
                frame(301,False)
                frame(401,True)
                prepared.runtime_snapshot.version+=1
                frame(501,True)
                n.active_trajectory_commit_mono=time.monotonic()-.31
                frame(601,True)
                prepared.runtime_snapshot.mode=RuntimeMode.CRUISE
                frame(701,True)
            return
        scope[method.name](n,prepared,time.monotonic())
        self.assertIs(n.dodge_stop,previous)
        self.assertEqual(n.output_stale_drop_count,1)

    def test_reference_trace_preserves_goal_id_and_does_not_reuse_plan_for_hold(self):
        source=ast.parse((ROOT/'omnirisk/omnirisk_node.py').read_text())
        methods=[node for node in ast.walk(source) if isinstance(node,ast.FunctionDef) and node.name in ('_publish_reference','_observed_center_ranges')]
        scope={'json':json,'np':np};exec(compile(ast.Module(body=methods,type_ignores=[]),'<reference-publish>','exec'),scope)
        refs=[];traces=[]
        node=NS(config={},goal_generation=7,reference_output_sequence=0,ctrl_pub=NS(publish=lambda msg:refs.append(msg.trajectory_id)),
                reference_trace_pub=NS(get_num_connections=lambda:1,publish=lambda text:traces.append(json.loads(text))))
        stamp=1795573190931000123
        node.reference_ready_open=False;node.tracks_cache=StampedCache(1.);node.odom_cache=StampedCache(1.);node.odom_sync_tolerance=.03
        node._observed_center_ranges=lambda ref:scope['_observed_center_ranges'](node,ref)
        header=NS(frame_id='world');point=NS(x=1.,y=2.,z=3.)
        tracks=NS(header=header,tracks=[NS(confirmed=True,matched=True,position=point,track_uid=9),NS(confirmed=True,matched=False)])
        node.tracks_cache.append(stamp-100000000,tracks);node.tracks_cache.append(stamp+1,NS(header=header,tracks=[]))
        node.odom_cache.append(stamp-105000000,NS(header=header,pose=NS(pose=NS(position=NS(x=1.,y=-1.,z=-1.)))))
        msg=NS(header=NS(stamp=NS(to_nsec=lambda:stamp)),position=point,trajectory_flag=1,TRAJECTORY_STATUS_READY=1)
        publish=scope['_publish_reference'];publish(node,msg,(1795573190800000001,685,4),.03)
        first=traces[0]['first_reference_observation'];self.assertEqual(first['targets'],[dict(track_uid=9,center_distance_m=5.)])
        self.assertEqual((first['track_stamp_ns'],first['odom_stamp_ns']),(stamp-100000000,stamp-105000000))
        publish(node,msg,(stamp,686,2),.01);self.assertIsNone(traces[-1]['first_reference_observation'])
        msg.trajectory_flag=0;publish(node,msg)
        msg.trajectory_flag=1;msg.header.stamp.to_nsec=lambda:stamp+2;publish(node,msg)
        self.assertEqual(traces[-1]['first_reference_observation']['status'],'no_confirmed_match')
        self.assertEqual(refs,[7]*4);self.assertEqual(traces[0]['reference_stamp_ns'],1795573190931000123)
        self.assertEqual((traces[0]['plan_sequence'],traces[0]['action_id'],traces[0]['sample_time']),(685,4,.03))
        self.assertIsNone(traces[2]['plan_sequence']);self.assertEqual(traces[2]['reference_sequence'],3)

    def test_capture_writer_owns_buffers_and_flushes(self):
        with tempfile.TemporaryDirectory() as directory:
            writer=CaptureWriter(); values=np.array([1.,2.])
            target=Path(directory)/'frame.npz'
            self.assertTrue(writer.submit(target, {'input':values}))
            values[:]=99.; writer.close()
            with np.load(target) as saved: np.testing.assert_allclose(saved['input'],[1.,2.])
            self.assertEqual(writer.failed,0)

    def test_capture_full_queue_does_not_block_planning(self):
        entered=Event(); release=Event()
        def slow_save(*args,**kwargs): entered.set(); release.wait(timeout=2.)
        with patch('capture_writer.np.savez',slow_save):
            writer=CaptureWriter(capacity=1)
            try:
                writer.submit('first',{}); self.assertTrue(entered.wait(timeout=1.))
                self.assertTrue(writer.submit('second',{}))
                self.assertFalse(writer.submit('third',{}))
                self.assertEqual(writer.dropped,1)
            finally:
                release.set(); writer.close()

    def test_expired_or_wrong_version_never_executable(self):
        args=[RuntimeMode.DODGE,2,2,.1,2.,10.,10.1,.3]
        self.assertTrue(trajectory_is_executable(*args))
        args[6]=10.31; self.assertFalse(trajectory_is_executable(*args))
        args[6]=10.1; args[2]=1; self.assertFalse(trajectory_is_executable(*args))

if __name__=='__main__': unittest.main()
