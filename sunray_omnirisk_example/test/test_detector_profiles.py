"""Resolve ROS launch parameters to guard against hardware/simulation profile leakage."""
from pathlib import Path
import unittest

import roslaunch

PACKAGE = Path(__file__).resolve().parents[1]
PREFIX = '/uav1/omnirisk/dyn_obj/tracker/'


def parameters(filename, args):
    config = roslaunch.config.ROSLaunchConfig()
    roslaunch.xmlloader.XmlLoader().load(
        str(PACKAGE / 'launch' / filename), config, argv=args, verbose=False)
    return {name: param.value for name, param in config.params.items()}


class DetectorProfilesTest(unittest.TestCase):
    def test_simulation_keeps_constant_velocity_sparse_scan_profile(self):
        params = parameters('stack.launch', ['map_path:=/tmp/omnirisk-profile-test.pcd'])
        self.assertEqual(params['/uav1/omnirisk/control_bridge/odom_timeout_s'], .25)
        self.assertEqual(params['/uav1/omnirisk/control_bridge/cloud_timeout_s'], .5)
        self.assertTrue(params['/uav1/omnirisk/omnirisk/settings/dodge_return_home'])
        self.assertEqual(params['/uav1/omnirisk/omnirisk/settings/dodge_hold_after'], 0.3)
        for setting in ('predictive_hover_threat', 'hover_braking_fallback', 'bounded_hover_dodge'):
            self.assertTrue(params['/uav1/omnirisk/omnirisk/settings/'+setting])
        self.assertFalse(params['/uav1/omnirisk/omnirisk/settings/repeat_first_trajectory_sample'])
        self.assertEqual(params['/uav1/omnirisk/omnirisk/algorithm/runtime_modes/dodge/velocity'], 6.0)
        self.assertEqual(params['/uav1/omnirisk/omnirisk/algorithm/runtime_modes/dodge/radio_range'], 5.0)
        self.assertFalse(params[PREFIX + 'ballistic_model_en'])
        self.assertTrue(params[PREFIX + 'point_out_dynamic_support_en'])
        self.assertEqual(params[PREFIX + 'cluster_min_points_process'], 1)
        self.assertEqual(params[PREFIX + 'cluster_min_points'], 2)
        self.assertEqual(params[PREFIX + 'near_range_fast_confirm_hits'], 2)

    def test_hardware_keeps_throw_profile(self):
        params = parameters('hardware.launch', [
            'sensor_offset:=[0,0,0]', 'sensor_rotation_deg:=[0,0,0]',
            'python_executable:=python3', 'enable_control:=true'])
        self.assertEqual(params['/uav1/omnirisk/control_bridge/odom_timeout_s'], .3)
        self.assertEqual(params['/uav1/omnirisk/control_bridge/cloud_timeout_s'], .6)
        self.assertNotIn('/uav1/omnirisk/omnirisk/settings/dodge_return_home', params)
        for setting in ('predictive_hover_threat', 'hover_braking_fallback', 'bounded_hover_dodge'):
            self.assertNotIn('/uav1/omnirisk/omnirisk/settings/'+setting, params)
        self.assertTrue(params[PREFIX + 'ballistic_model_en'])
        self.assertFalse(params[PREFIX + 'point_out_dynamic_support_en'])
        self.assertEqual(params[PREFIX + 'cluster_min_points_process'], 2)
        self.assertEqual(params[PREFIX + 'cluster_min_points'], 3)
        self.assertEqual(params[PREFIX + 'min_init_hits'], 1)
        self.assertEqual(params[PREFIX + 'init_window_size'], 6)
        self.assertTrue(params[PREFIX + 'near_range_fast_confirm_en'])
        self.assertEqual(params[PREFIX + 'near_range_fast_confirm_distance'], 5.)
        self.assertEqual(params[PREFIX + 'near_range_fast_confirm_hits'], 2)


if __name__ == '__main__':
    unittest.main()
