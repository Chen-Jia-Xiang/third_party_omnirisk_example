import unittest
import numpy as np
from sunray_omnirisk.throws import make_throws, active_centers, clipped_segments, observation_duration, throws_completed_collision_free
from sunray_omnirisk.geometry import swept_clearance

class ThrowsTest(unittest.TestCase):
    def test_seed_sector_coverage_and_target_intersection(self):
        shots=make_throws([0,0,2],7,8,18,1)
        self.assertEqual(shots,make_throws([0,0,2],7,8,18,1))
        self.assertNotEqual(shots,make_throws([0,0,2],8,8,18,1))
        self.assertEqual(len({round(s['azimuth_deg']/45)%8 for s in shots}),8)
        for s in shots:
            midpoint=(s['launch_s']+s['end_s'])/2
            centers=active_centers(shots,midpoint)
            self.assertEqual(len(centers),1)
            np.testing.assert_allclose(centers[0][1],s['target'],atol=1e-12)
            self.assertLess(np.linalg.norm(centers[0][1]-[0,0,2]),.4)
        self.assertEqual(active_centers(shots,8*18),[])
    def test_birth_and_death_segments_do_not_join_different_balls(self):
        shots=make_throws([0,0,2],1,2,18,1)
        segments=list(clipped_segments(shots,-1,26,[0,0,2],[0,0,2]))
        self.assertEqual([x[0] for x in segments],[0,1])
        for _,a,b,c,d in segments:self.assertLess(swept_clearance(a,b,c,d,.4),0)
        self.assertEqual(list(clipped_segments(shots,8,17,[0,0,2],[0,0,2])),[])
    def test_configurable_distance_and_flight_time(self):
        for distance in (2.,3.5,6.):
            shots=make_throws([0,0,2],1,2,2*distance+6,1,radius=distance)
            for shot in shots:
                self.assertAlmostEqual(np.linalg.norm(np.asarray(shot['start'])[:2]),distance)
                self.assertEqual(shot['distance_m'],distance)
                self.assertAlmostEqual(shot['end_s']-shot['launch_s'],2*distance)
                t=shot['launch_s']+distance
                np.testing.assert_allclose(active_centers(shots,t)[0][1],shot['target'],atol=1e-12)
        for distance in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):make_throws([0,0,2],1,1,18,1,radius=distance)

    def test_continuous_schedule_overlaps_and_does_not_wait_for_return(self):
        shots=make_throws([0,0,2],1,8,5,2,radius=4)
        self.assertEqual([x['launch_s'] for x in shots],list(range(0,40,5)))
        self.assertEqual(shots[-1]['end_s'],39)
        self.assertEqual(observation_duration(8,5,2,4),47)
        overlapping=make_throws([0,0,2],1,8,1,2,radius=4)
        self.assertEqual(len(active_centers(overlapping,3.5)),4)
        segments=list(clipped_segments(overlapping,3.25,3.75,[0,0,2],[0,0,2]))
        self.assertEqual({x[0] for x in segments},{0,1,2,3})
        self.assertEqual(observation_duration(8,1,2,4),19)

    def test_collision_gate_ignores_intermediate_return_and_rejects_missing_evidence(self):
        shots=[dict(completed=True,collision_count=0,min_clearance=.2,max_displacement_m=2.) for _ in range(8)]
        self.assertTrue(throws_completed_collision_free(shots,8))
        self.assertFalse(throws_completed_collision_free(shots,9))
        for key,bad in [('completed',False),('collision_count',1),('min_clearance',None),('min_clearance',-.1)]:
            changed=[dict(x) for x in shots];changed[0][key]=bad
            self.assertFalse(throws_completed_collision_free(changed,8))
        with self.assertRaises(ValueError):observation_duration(8,5,2,4,recovery=2)

    def test_invalid_schedule(self):
        for count,interval,speed in [(0,18,1),(8,0,1),(8,-1,1),(8,18,0)]:
            with self.assertRaises(ValueError):make_throws([0,0,2],1,count,interval,speed)

if __name__=='__main__':unittest.main()
