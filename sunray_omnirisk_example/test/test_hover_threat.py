"""Regressions for hover-return threat gating (no ROS or CUDA needed)."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'omnirisk'))
from hover_threat import center_distance_threat, center_distance_threat_tracks, hover_threat, threat_report, HoverTrackMemory


class HoverThreatTest(unittest.TestCase):
    def test_report_uses_only_triggering_ids_and_the_planning_pose(self):
        odom = dict(position=np.array([5., 3., 0.]), quaternion=np.array([0., 0., 1., 1.])/np.sqrt(2))
        tracks = [dict(track_uid=4, centroid=[9., 3., 0.], v=[1., 0., 0.]),
                  dict(track_uid=7, centroid=[5., 7., 0.], v=[0., -4., 0.]),
                  dict(track_uid=9, centroid=[5., 2., 0.], v=[1., 0., 0.])]
        threats = list(center_distance_threat_tracks(tracks, odom['position'], np.zeros(3), np.zeros(3)))
        report = threat_report(123, threats, odom)
        self.assertEqual(report['stamp_ns'], 123)
        self.assertEqual([target['track_uid'] for target in report['targets']], [7])
        np.testing.assert_allclose(report['targets'][0]['offset_flu'], [4., 0., 0.], atol=1e-12)
        self.assertEqual(report['targets'][0]['velocity'], [0., -4., 0.])
        self.assertEqual(threat_report(124, [], odom)['targets'], [])

    def test_hardware_strict_distances_and_same_target(self):
        far = dict(centroid=[5., 0., 0.], v=[-5., 0., 0.])
        grazing = dict(centroid=[-1., 3., 0.], v=[2., 0., 0.])
        self.assertFalse(center_distance_threat([far, grazing], np.zeros(3), np.zeros(3), np.zeros(3)))
        for clearance, expected in ((2.99, True), (3.01, False)):
            with self.subTest(clearance=clearance):
                track = dict(grazing, centroid=[-1., clearance, 0.])
                self.assertEqual(center_distance_threat([track], np.zeros(3), np.zeros(3), np.zeros(3)), expected)

    def test_hardware_motion_horizon_and_ballistic_pass(self):
        track = dict(centroid=[0., 0., 4.], v=[0., 0., 0.])
        self.assertFalse(center_distance_threat([track], np.zeros(3), [0., 0., 1.0], np.zeros(3)))
        self.assertTrue(center_distance_threat([track], np.zeros(3), [0., 0., 1.1], np.zeros(3)))
        for vertical_speed, expected in ((0., False), (1., False), (-.1, True)):
            with self.subTest(vertical_speed=vertical_speed):
                ball = dict(track, v=[0., 0., vertical_speed])
                self.assertEqual(center_distance_threat([ball], np.zeros(3), np.zeros(3), [0., 0., -16.]), expected)

    def test_close_pass_only_triggers_before_closest_approach(self):
        for along_path, expected in ((-.1, True), (0., False), (.1, False)):
            with self.subTest(along_path=along_path):
                ball = dict(centroid=[along_path, .5, 0.], v=[2., 0., 0.])
                self.assertEqual(center_distance_threat([ball], np.zeros(3), np.zeros(3), np.zeros(3)), expected)

    def test_closing_uses_velocity_relative_to_aircraft(self):
        ball = dict(centroid=[2., 0., 0.], v=[1., 0., 0.])
        for aircraft_speed, expected in ((0., False), (1., False), (2., True)):
            with self.subTest(aircraft_speed=aircraft_speed):
                self.assertEqual(center_distance_threat([ball], np.zeros(3), [aircraft_speed, 0., 0.], np.zeros(3)), expected)

    def test_invalid_track_does_not_hide_valid_target(self):
        tracks = [dict(centroid=[3., 0., 0.], v=[np.nan, 0., 0.]),
                  dict(centroid=[4., 0., 0.], v=[-3., 0., 0.])]
        self.assertTrue(center_distance_threat(tracks, np.zeros(3), np.zeros(3), np.zeros(3)))

    def check(self, p, v, position=(0., 0., 0.), velocity=(0., 0., 0.), home=(0., 0., 0.)):
        return hover_threat([dict(centroid=np.array(p), v=np.array(v), size=np.ones(3)*.3)],
                            np.array(position), np.array(velocity), np.array(home))

    def test_approaching_ball_triggers_before_contact(self):
        self.assertTrue(self.check((4., 0., 0.), (-2., 0., 0.)))

    def test_passed_ball_releases_even_within_old_six_metre_gate(self):
        self.assertFalse(self.check((-2., 0., 0.), (-2., 0., 0.)))

    def test_ball_still_approaching_home_prevents_early_return(self):
        self.assertTrue(self.check((2., 0., 0.), (-2., 0., 0.), position=(0., 2., 0.)))

    def test_relative_aircraft_motion_is_not_ignored(self):
        self.assertTrue(self.check((0., 2., 0.), (0., 0., 0.), velocity=(0., 2., 0.)))

    def test_safe_parallel_pass_does_not_trigger(self):
        self.assertFalse(self.check((3., 2., 0.), (-2., 0., 0.)))

    def test_close_stationary_or_receding_obstacle_stays_active(self):
        self.assertTrue(self.check((.2, 0., 0.), (0., 0., 0.)))
        self.assertTrue(self.check((.2, 0., 0.), (2., 0., 0.)))

    def test_far_future_approach_does_not_trigger(self):
        self.assertFalse(self.check((10., 0., 0.), (-2., 0., 0.)))

    def test_all_tracks_are_checked(self):
        self.assertTrue(hover_threat([
            dict(centroid=np.array([-2., 0., 0.]), v=np.array([-2., 0., 0.]), size=np.ones(3)*.3),
            dict(centroid=np.array([0., 4., 0.]), v=np.array([0., -2., 0.]), size=np.ones(3)*.3)
        ], np.zeros(3), np.zeros(3), np.zeros(3)))

    def test_brief_track_loss_is_predicted_but_not_kept_forever(self):
        memory = HoverTrackMemory()
        track = dict(track_uid=3, centroid=np.array([2., 0., 0.]),
                     v=np.array([-2., 0., 0.]), size=np.ones(3)*.3)
        memory.update([track], 10.)
        predicted = memory.update([], 10.3)
        np.testing.assert_allclose(predicted[0]['centroid'], [1.4, 0., 0.])
        self.assertTrue(hover_threat(predicted, np.zeros(3), np.zeros(3), np.zeros(3)))
        self.assertEqual(memory.update([], 10.7), [])

    def test_new_observation_replaces_prediction_and_clock_reset_clears_it(self):
        memory = HoverTrackMemory()
        track = dict(track_uid=3, centroid=np.array([2., 0., 0.]),
                     v=np.array([-2., 0., 0.]), size=np.ones(3)*.3)
        memory.update([track], 10.)
        update = dict(track, centroid=np.array([1.7, 0., 0.]))
        actual = memory.update([update], 10.3)
        self.assertEqual(len(actual), 1)
        np.testing.assert_allclose(actual[0]['centroid'], update['centroid'])
        self.assertEqual(memory.update([], 1.), [])


if __name__ == '__main__':
    unittest.main()
