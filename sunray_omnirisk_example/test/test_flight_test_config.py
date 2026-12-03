import importlib.util
from pathlib import Path
import tempfile
import sys
import unittest
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'omnirisk'))
from runtime_modes import RuntimeMode, build_runtime_profiles
spec=importlib.util.spec_from_file_location('flight_test_config',ROOT/'tools/uav/flight_test_config.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class FlightTestConfigTest(unittest.TestCase):
    def profiles(self, settings):
        values=dict(velocity=4.,radio_range=4.,fusion_lambda=0.)
        return build_runtime_profiles(dict(cruise=values,dodge=values),4.,6.,settings)

    def test_duration_fallback_and_validation(self):
        self.assertEqual(self.profiles({})[RuntimeMode.DODGE].trajectory_time,2.)
        for invalid in (0,-1,None,True,'fast',float('nan'),float('inf')):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError,'execution_trajectory_time'):
                self.profiles({'execution_trajectory_time':invalid})

    def test_recording_and_no_record_overrides_are_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);package=root/'sunray_omnirisk_example'
            (package/'config').mkdir(parents=True)
            (package/'config/detector.yaml').write_text(yaml.safe_dump({'dyn_obj':{'tracker':{}}}))
            (package/'config/policy.yaml').write_text('settings: {}\n')
            path=module.write_overrides(root,root/'run',True);data=yaml.safe_load(path.read_text())
            p=data['omnirisk'];self.assertFalse(p['settings']['continuous_dodge_reference'])
            self.assertEqual(p['settings']['dodge_hold_after'],.2)
            self.assertEqual(p['settings']['dodge_stop_time'],1.)
            self.assertEqual(p['settings']['reference_tracking_limit'],.75)
            self.assertEqual(p['settings']['reference_odom_timeout'],.15)
            self.assertFalse(p['settings']['auto_takeoff']);self.assertFalse(p['settings']['capture_preview'])
            self.assertEqual(p['algorithm']['trajectory_refresh_timeout'],.3)
            self.assertTrue(p['capture_network_enabled'])
            self.assertTrue(data['dyn_obj']['publish_point_out']);self.assertTrue(data['dyn_obj']['publish_frame_out'])
            off=module.write_overrides(root,root/'no-record',False);no=yaml.safe_load(off.read_text())['omnirisk']
            self.assertFalse(no['capture_network_enabled']);self.assertNotIn('dyn_obj',yaml.safe_load(off.read_text()))
            self.assertEqual(no['settings']['ctrl_topic'],'/uav1/omnirisk/reference')
            self.assertEqual(no['settings']['goal_topic'],'/uav1/omnirisk/policy_goal')
            for settings in (p['settings'],no['settings']):
                self.assertEqual(settings['dodge_replan_interval'],.2)
                profiles=self.profiles(settings)
                self.assertEqual(profiles[RuntimeMode.DODGE].trajectory_time,1.4)
                for mode in (RuntimeMode.HOVER,RuntimeMode.CRUISE):
                    self.assertEqual(profiles[mode].trajectory_time,2.)

if __name__=='__main__':unittest.main()
