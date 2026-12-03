import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'omnirisk'))
from goal_yaw import quaternion_yaw, advance_yaw, wrap_angle


class GoalYawTest(unittest.TestCase):
    def test_quaternion_and_invalid_inputs(self):
        self.assertAlmostEqual(quaternion_yaw((0,0,2,2)), math.pi/2)
        for q in [(0,0,0,0), (0,0,float('nan'),1), (0,0,float('inf'),1)]:
            with self.assertRaises(ValueError): quaternion_yaw(q)

    def test_shortest_turn_across_wrap(self):
        yaw, rate = advance_yaw(math.radians(179), math.radians(-179), .6, .02)
        self.assertGreater(rate, 0)
        self.assertAlmostEqual(wrap_angle(yaw-math.radians(179)), .012)

    def test_rate_limit_and_convergence(self):
        yaw = 0.
        for _ in range(200):
            previous = yaw
            yaw, rate = advance_yaw(yaw, math.pi/2, .6, .02)
            self.assertLessEqual(abs(wrap_angle(yaw-previous)), .012+1e-12)
            self.assertLessEqual(abs(rate), .6+1e-12)
        self.assertAlmostEqual(yaw, math.pi/2)
        self.assertEqual(advance_yaw(yaw, 0, .6, 0), (yaw, 0.))

if __name__ == '__main__': unittest.main()
