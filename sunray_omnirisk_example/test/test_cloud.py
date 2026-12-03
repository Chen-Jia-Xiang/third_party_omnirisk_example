import unittest
import struct
import numpy as np
from std_msgs.msg import Header
from sensor_msgs.msg import PointCloud2,PointField
from sunray_omnirisk.cloud import read_xyz,xyz_cloud

class CloudTests(unittest.TestCase):
    def test_offsets_endianness_and_row_padding(self):
        rows=[]
        for x,y,z in [(1,2,3),(4,5,6)]:rows.append(struct.pack('>ffff',99,z,x,y)+b'padding!')
        m=PointCloud2(height=2,width=1,is_bigendian=True,point_step=16,row_step=24,
                      fields=[PointField('z',4,7,1),PointField('x',8,7,1),PointField('y',12,7,1)],data=b''.join(rows))
        np.testing.assert_array_equal(read_xyz(m),[[1,2,3],[4,5,6]])
    def test_roundtrip_and_invalid_points(self):
        msg=xyz_cloud(Header(frame_id='sensor'),[[1,2,3],[np.nan,0,0]])
        self.assertFalse(msg.is_dense)
        np.testing.assert_array_equal(read_xyz(msg),[[1,2,3]])
        msg.data=msg.data[:-1]
        with self.assertRaises(ValueError):read_xyz(msg)

if __name__=='__main__':unittest.main()
