from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'omnirisk'), str(ROOT/'sunray_omnirisk_example/src')]
from hover_recovery import braking_trajectory, local_hover_candidate, trajectory_clear_of_tracks, flight_dynamics_feasible, hover_escape_trajectory
from policy.poly_solver import Poly5Solver
from sunray_omnirisk.geometry import trajectory_feasible


class BrakingTest(unittest.TestCase):
    def test_fixed_heading_rate_bound_keeps_feasible_escape(self):
        # A 1.5 m stopped escape was rejected by the old 2*jerk/fz
        # estimate, even though fixed-heading rotation stays below 3 rad/s.
        duration = 5. / 3.
        polys = tuple(Poly5Solver(x, 0., 0., y, 0., 0., duration)
                      for x, y in zip((0., 0., 2.), (1.5, 0., 2.)))
        self.assertTrue(flight_dynamics_feasible(polys, duration))
        times = np.linspace(0., duration, 2001)
        acc = np.array([[p.get_acceleration(t) for p in polys] for t in times])
        jerk = np.array([[p.get_jerk(t) for p in polys] for t in times])
        force = acc + np.array([0., 0., 9.81])
        z = force / np.linalg.norm(force, axis=1)[:, None]
        heading = np.broadcast_to([1., 0., 0.], z.shape)
        y = np.cross(z, heading)
        y /= np.linalg.norm(y, axis=1)[:, None]
        rotation = np.stack([np.cross(y, z), y, z], axis=2)
        # ||dR/dt||_F / sqrt(2) independently measures angular speed.
        rate = np.linalg.norm(np.diff(rotation, axis=0), axis=(1, 2)) / (
            np.sqrt(2.) * (times[1] - times[0]))
        bound = np.linalg.norm(jerk, axis=1).max() / (9.81*np.cos(np.deg2rad(40.)))
        self.assertGreater(2*np.linalg.norm(jerk, axis=1).max()/9.81, 3.)
        self.assertLessEqual(rate.max(), bound)
        self.assertLess(bound, 3.)

    def test_local_escape_when_stopping_would_be_hit(self):
        p=np.array([0.,0.,2.]);v=np.zeros(3)
        tracks=[dict(centroid=np.array([3.,0.,2.]),v=np.array([-2.,0.,0.]),size=np.ones(3)*.4)]
        self.assertIsNone(braking_trajectory(p,v,v,5./3.,tracks))
        polys=hover_escape_trajectory(p,v,v,p,5./3.,tracks)
        self.assertIsNotNone(polys)
        self.assertTrue(flight_dynamics_feasible(polys,5./3.))
        self.assertTrue(trajectory_clear_of_tracks(polys,5./3.,tracks))
    def test_flight_envelope_accepts_hover_and_smooth_motion(self):
        polys = tuple(Poly5Solver(x, 0., 0., y, 0., 0., 3.)
                      for x,y in zip((0.,0.,2.),(1.,0.,2.)))
        self.assertTrue(flight_dynamics_feasible(polys, 3.))

    def test_kinematically_feasible_jerk_spike_is_rejected(self):
        polys = tuple(Poly5Solver(x, 0., 0., y, 0., 0., .3)
                      for x,y in zip((0.,0.,2.),(.02,0.,2.)))
        self.assertTrue(trajectory_feasible([p.A for p in polys], .3, 6., 6.))
        self.assertFalse(flight_dynamics_feasible(polys, .3))
    def test_stop_preserves_full_state_and_respects_limits(self):
        p = np.array([0., 0., 2.]); v = np.array([1., .2, 0.]); a = np.array([.3, -.2, .1])
        duration = 5./3.
        polys = braking_trajectory(p, v, a, duration, [])
        self.assertIsNotNone(polys)
        for method, initial in [('get_position', p), ('get_velocity', v), ('get_acceleration', a)]:
            np.testing.assert_allclose([getattr(poly, method)(0.) for poly in polys], initial)
        for method in ('get_velocity', 'get_acceleration'):
            np.testing.assert_allclose([getattr(poly, method)(duration) for poly in polys], 0., atol=1e-10)
        self.assertTrue(trajectory_feasible([poly.A for poly in polys], duration, 6., 6.))

    def test_stationary_hover_is_valid(self):
        self.assertIsNotNone(braking_trajectory(np.array([0., 0., 2.]), np.zeros(3), np.zeros(3), 1., []))

    def test_ball_intersection_is_rejected_even_between_samples(self):
        track = dict(centroid=np.array([0., 10., 2.]), v=np.array([0., -30., 0.]), size=np.ones(3)*.3)
        self.assertIsNone(braking_trajectory(np.array([0., 0., 2.]), np.zeros(3), np.zeros(3), 1., [track]))

    def test_impossible_brake_and_ground_intersection_are_rejected(self):
        self.assertIsNone(braking_trajectory(np.array([0., 0., 2.]), np.array([7., 0., 0.]), np.zeros(3), 1., []))
        self.assertIsNone(braking_trajectory(np.array([0., 0., .5]), np.array([0., 0., -1.]), np.zeros(3), 1., []))

    def test_outward_prefix_rejected_but_return_allowed(self):
        home = np.array([0., 0., 2.])
        outward = (Poly5Solver(1.9, 1., 0., 4., 0., 0., 1.667),
                   Poly5Solver(0., 0., 0., 0., 0., 0., 1.667),
                   Poly5Solver(2., 0., 0., 2., 0., 0., 1.667))
        self.assertFalse(local_hover_candidate(outward, home, 1.667))
        returning = (Poly5Solver(1.9, -1., 0., 0., 0., 0., 1.667), *outward[1:])
        self.assertTrue(local_hover_candidate(returning, home, 1.667))

    def test_safe_endpoints_do_not_make_a_crossing_return_safe(self):
        # Both endpoints are clear; the ball and aircraft meet at t=1.
        polys = (Poly5Solver(-1., 0., 0., 1., 0., 0., 2.),
                 Poly5Solver(0., 0., 0., 0., 0., 0., 2.),
                 Poly5Solver(2., 0., 0., 2., 0., 0., 2.))
        track = dict(centroid=np.array([0., 2., 2.]), v=np.array([0., -2., 0.]), size=np.ones(3)*.3)
        self.assertFalse(trajectory_clear_of_tracks(polys, 2., [track]))
        # Rechecking an executing trajectory uses elapsed time consistently.
        newer = dict(track, centroid=track['centroid']+.5*track['v'])
        self.assertFalse(trajectory_clear_of_tracks(polys, 2., [newer], start_time=.5))
        self.assertTrue(trajectory_clear_of_tracks(polys, 2., [track], track_age=1.8, start_time=1.8))

    def test_braking_must_not_stop_at_a_future_collision_point(self):
        track = dict(centroid=np.array([4., 0., 2.]), v=np.array([-2., 0., 0.]), size=np.ones(3)*.3)
        self.assertIsNone(braking_trajectory(np.array([0., 0., 2.]), np.zeros(3), np.zeros(3), 1., [track]))


if __name__ == '__main__':
    unittest.main()
