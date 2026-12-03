import importlib.util
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import rospy
import io
import struct
import numpy as np
from sunray_omnirisk.livox import decode_custom, timed_rows, POINT_DTYPE

spec=importlib.util.spec_from_file_location('registration',Path(__file__).resolve().parents[1]/'scripts/cloud_registration.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ScanDurationTest(unittest.TestCase):
    def test_driver_rate_and_override(self):
        params={'/uav1/publish_freq':20.}
        with patch.object(rospy,'get_param',side_effect=params.get), patch.object(rospy,'search_param',return_value='/uav1/publish_freq') as search:
            self.assertEqual(module.configured_scan_duration('livox'),.05)
            search.assert_called_once_with('publish_freq')
            params['/uav1/publish_freq']=10.
            self.assertEqual(module.configured_scan_duration('livox'),.1)
            params['/uav1/publish_freq']=0.
            with self.assertRaises(ValueError):module.configured_scan_duration('livox')
            params['~scan_duration_s']=.08
            self.assertEqual(module.configured_scan_duration('livox'),.08)

    def test_simulation_and_replay_without_driver(self):
        with patch.object(rospy,'get_param',return_value=None), patch.object(rospy,'search_param',return_value=None) as search:
            self.assertEqual(module.configured_scan_duration('pointcloud2'),.1)
            search.assert_not_called()
            self.assertEqual(module.configured_scan_duration('livox'),.1)


class LivoxPacketsTest(unittest.TestCase):
    def setUp(self):
        self.node=module.Registration.__new__(module.Registration)
        self.node.input_type='livox';self.node.sensor='lidar'
        self.node.lock=threading.Lock();self.node.scan_parts=[];self.node.pending=None
        self.node.scan_duration=.1;self.node.last_cloud_stamp=0.;self.node.dropped=0

    def packet(self,t,span=.0009):
        return SimpleNamespace(header=SimpleNamespace(stamp=rospy.Time.from_sec(t),frame_id='lidar'),
                               timebase=int(t*1e9),point_num=1,
                               points=[SimpleNamespace(offset_time=int(span*1e9))])

    def test_small_packets_form_scans_not_thousand_inferences(self):
        for i in range(99):self.node.cloud(self.packet(1.+i*.001))
        self.assertIsNone(self.node.pending)
        self.node.cloud(self.packet(1.099))
        parts,received,end=self.node.pending
        self.assertEqual(len(parts),100)
        self.assertAlmostEqual(end,1.0999)

    def test_complete_scan_and_missing_packet_gap(self):
        self.node.cloud(self.packet(1.,.0999))
        self.assertEqual(len(self.node.pending[0]),1)
        self.node.pending=None
        self.node.cloud(self.packet(1.1))
        self.node.cloud(self.packet(1.2))
        self.assertIsNone(self.node.pending)
        self.assertEqual(len(self.node.scan_parts),1)
        self.assertEqual(self.node.dropped,1)

    def test_bad_timebase_is_rejected(self):
        m=self.packet(1.);m.timebase=0
        self.node.cloud(m)
        self.assertEqual(self.node.dropped,1)
        self.assertIsNone(self.node.pending)

    def test_complete_20hz_scans_with_publish_jitter(self):
        self.node.scan_duration=.05
        for i,span in enumerate((.0381,.048,.0502,.0597)):
            self.node.cloud(self.packet(2.+i*.05,span))
            self.assertIsNotNone(self.node.pending)
            self.assertEqual(len(self.node.pending[0]),1)
            self.assertAlmostEqual(self.node.pending[2],2.+i*.05+span)
            self.node.pending=None
        self.assertEqual(self.node.dropped,0)

    def test_half_window_still_accumulates(self):
        self.node.scan_duration=.1
        self.node.cloud(self.packet(1.,.0499))
        self.assertIsNone(self.node.pending)
        self.node.cloud(self.packet(1.05,.0499))
        self.assertEqual(len(self.node.pending[0]),2)


class WireTest(unittest.TestCase):
    def wire(self):
        frame=b'lidar'
        pts=[(0,1.,2.,3.,4,0,0),(1000000,2.,3.,4.,5,16,1),
             (2000000,3.,4.,5.,6,32,2),(3000000,float('nan'),1.,2.,7,0,0)]
        return (struct.pack('<IIII',7,123,400,len(frame))+frame+
                struct.pack('<QIB3BI',123000000400,4,1,0,0,0,4)+
                b''.join(struct.pack('<IfffBBB',*p) for p in pts))

    def test_decode_filter_stride_and_buffer_lifetime(self):
        wire=self.wire()
        seq,ns,frame,base,points=decode_custom(wire)
        self.assertEqual((seq,ns,frame,base),(7,123000000400,'lidar',123000000400))
        self.assertEqual(POINT_DTYPE.itemsize,19)
        self.assertFalse(points.flags.owndata)
        part=SimpleNamespace(header=SimpleNamespace(stamp=rospy.Time(123,400)),points=points)
        rows=timed_rows([part],1,.3)
        np.testing.assert_array_equal(rows[:,:3],[[1,2,3],[2,3,4]])
        base=part.header.stamp.to_sec()
        np.testing.assert_array_equal(rows[:,3],[base,base+1000000*1e-9])
        self.assertEqual(len(timed_rows([part],2,.3)),1)

    def test_reject_corrupt_lengths(self):
        wire=self.wire()
        for bad in (wire[:12],wire[:-1],wire+b'X',wire[:12]+struct.pack('<I',999999)+wire[16:]):
            with self.assertRaises(ValueError):decode_custom(bad)

    def test_generated_ros_serializer_compatibility(self):
        from livox_ros_driver2.msg import CustomMsg
        original=CustomMsg().deserialize(self.wire())
        out=io.BytesIO();original.serialize(out)
        self.assertEqual(out.getvalue(),self.wire())
        _,_,_,_,points=decode_custom(out.getvalue())
        for actual,expected in zip(points,original.points):
            self.assertEqual(int(actual['offset_time']),expected.offset_time)
            self.assertEqual(int(actual['tag']),expected.tag)


if __name__=='__main__':unittest.main()
