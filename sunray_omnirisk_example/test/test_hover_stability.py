"""Exercise console admission without ROS services or flight commands."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as N
import unittest

SOURCE = Path(__file__).resolve().parents[1]/'scripts/test_console.py'

def load_console(source=SOURCE):
    tree = ast.parse(Path(source).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Console')
    cls.body = [n for n in cls.body if getattr(n, 'name', '') in ('wait_stable', 'hover_stability_errors')]
    env = {'math': math, 'Odometry': object, 'Imu': object}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), env)
    return env

class Stamp(float):
    def to_sec(self): return float(self)
    def __sub__(self, other): return Stamp(float(self)-float(other))

def messages(t=10):
    return (N(header=N(stamp=Stamp(t), frame_id='uav1/sunray_local'),
              twist=N(twist=N(linear=N(x=0., y=0., z=0.), angular=N(x=10., y=0., z=0.)))),
            N(header=N(stamp=Stamp(t), frame_id='base_link'),
              angular_velocity=N(x=0., y=0., z=0.), angular_velocity_covariance=[0.]*9))

class HoverTests(unittest.TestCase):
    def setUp(self):
        self.env = load_console()
        self.check = self.env['Console'].hover_stability_errors
    def test_mocap_angular_spikes_do_not_reject_stationary_imu(self):
        self.assertEqual(self.check(*messages(), Stamp(10.01)), [])
    def test_actual_rotation_rejected_using_three_axis_norm(self):
        o,i=messages(); i.angular_velocity=N(x=.2,y=.2,z=.2)
        self.assertIn('IMU角速度超限', ';'.join(self.check(o,i,Stamp(10.01))))
    def test_translation_rejected(self):
        o,i=messages();o.twist.twist.linear.x=.21
        self.assertIn('线速度超限', ';'.join(self.check(o,i,Stamp(10.01))))
    def test_missing_stale_future_zero_frames_and_unavailable_rejected(self):
        for key in ('missing','stale','future','zero','frame','unavailable','nan','inf'):
            with self.subTest(key=key):
                o,i=messages()
                if key=='missing':i=None
                elif key in ('stale','future','zero'):i.header.stamp=Stamp({'stale':9,'future':11,'zero':0}[key])
                elif key=='frame':i.header.frame_id='wrong'
                elif key=='unavailable':i.angular_velocity_covariance[0]=-1
                else:i.angular_velocity.x=float(key)
                self.assertTrue(self.check(o,i,Stamp(10.01)))
        o,i=messages();o.header.stamp=Stamp(9)
        self.assertTrue(self.check(o,i,Stamp(10.01)))
    def run_wait(self, mode):
        env=self.env; clock=[10.]; callbacks={}; unsub=[]
        def subscriber(topic,typ,cb,callback_args,queue_size):
            callbacks[callback_args]=cb
            return N(unregister=lambda:unsub.append(callback_args))
        def sleep(dt):
            clock[0]+=dt;o,i=messages(clock[0])
            if mode=='rotation' or (mode=='spike' and 10.5<clock[0]<10.6): i.angular_velocity.x=1.
            if mode=='stale':i.header.stamp=Stamp(9)
            callbacks['odom'](o,'odom')
            if mode!='missing':callbacks['imu'](i,'imu')
        env['time']=N(monotonic=lambda:clock[0],sleep=sleep)
        env['rospy']=N(Subscriber=subscriber,Time=N(now=lambda:Stamp(clock[0])),is_shutdown=lambda:False)
        c=env['Console']();c.airborne_state=lambda:None
        try:c.wait_stable()
        finally:self.assertCountEqual(unsub,['odom','imu'])
        return clock[0]-10
    def test_stable_requires_full_second(self):self.assertGreaterEqual(self.run_wait('good'),1.)
    def test_rotation_spike_resets_timer(self):self.assertGreaterEqual(self.run_wait('spike'),1.6)
    def test_missing_stale_and_rotation_report_specific_reason(self):
        for mode,reason in [('missing','IMU数据缺失'),('stale','IMU数据过期'),('rotation','IMU角速度超限')]:
            with self.subTest(mode=mode),self.assertRaisesRegex(RuntimeError,reason):self.run_wait(mode)

if __name__=='__main__':unittest.main()
