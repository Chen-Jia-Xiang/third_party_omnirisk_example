"""Vectorized PointCloud2 I/O: honor field offsets, row padding and endianness."""
import numpy as np
from sensor_msgs.msg import PointCloud2,PointField


def read_xyz(msg):
    fields={f.name:f for f in msg.fields}
    formats={PointField.FLOAT32:'f4',PointField.FLOAT64:'f8'}
    endian='>' if msg.is_bigendian else '<'
    if msg.height==0 or msg.width==0:return np.empty((0,3),dtype=np.float32)
    if msg.row_step<msg.point_step*msg.width or len(msg.data)<msg.row_step*msg.height:raise ValueError('truncated cloud')
    cols=[]
    for name in ('x','y','z'):
        if name not in fields:raise ValueError('missing cloud coordinate '+name)
        f=fields[name]
        if f.datatype not in formats or f.count!=1:raise ValueError('unsupported coordinate type')
        dtype=np.dtype(endian+formats[f.datatype])
        if f.offset+dtype.itemsize>msg.point_step:raise ValueError('invalid coordinate offset')
        cols.append(np.ndarray((msg.height,msg.width),dtype=dtype,buffer=msg.data,offset=f.offset,strides=(msg.row_step,msg.point_step)).reshape(-1))
    xyz=np.stack(cols,axis=1).astype(np.float32)
    return xyz[np.isfinite(xyz).all(axis=1)]


def xyz_cloud(header,xyz):
    a=np.ascontiguousarray(xyz,dtype='<f4').reshape(-1,3)
    return PointCloud2(header=header,height=1,width=len(a),fields=[PointField(n,i*4,PointField.FLOAT32,1) for i,n in enumerate(('x','y','z'))],is_bigendian=False,point_step=12,row_step=len(a)*12,data=a.tobytes(),is_dense=bool(np.isfinite(a).all()))
