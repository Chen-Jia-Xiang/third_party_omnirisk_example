import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'omnirisk'))
import depth_completion as depth


class DepthCompletionTests(unittest.TestCase):
    def test_native_matches_numpy_and_preserves_measurements(self):
        if depth._native is None:
            self.skipTest('source devel/setup.bash after building native depth library')
        native = depth._native
        rng = np.random.RandomState(23)
        try:
            for shape in ((96, 360), (96, 180), (1, 7), (7, 1), (1, 1)):
                for density in (0., .001, .25, .8, 1.):
                    source = rng.uniform(.1, 20., shape).astype(np.float32)
                    missing = rng.rand(*shape) > density
                    source[missing] = np.nan
                    depth._native = None
                    expected = depth.complete_depth(source, missing, 20.)
                    depth._native = native
                    actual = depth.complete_depth(source, missing, 20.)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(actual[~missing], source[~missing])
                    self.assertTrue(np.isfinite(actual).all())
        finally:
            depth._native = native

    def test_panorama_seam_and_empty_lines(self):
        source = np.array([[2., 0., 0., 0., 6., 0.], [0.]*6], dtype=np.float32)
        valid = source > 0
        values, distances = depth._interpolate_lines(source, valid, axis=1, wrap=True)
        self.assertEqual(values[0, 5], 4.)
        self.assertEqual(distances[0, 5], 1.)
        self.assertTrue(np.isnan(values[1]).all())
        self.assertTrue(np.isinf(distances[1]).all())


if __name__ == '__main__':
    unittest.main()
