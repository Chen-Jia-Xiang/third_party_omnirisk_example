"""Deterministic static environment, generated once rather than reindexed each scan."""
import numpy as np


def room_points(with_box=False):
    pts=[]
    for x in np.arange(-5,19.01,.25):
        for y in np.arange(-7,7.01,.25):pts.extend([(x,y,0),(x,y,6)])
    for z in np.arange(0,6.01,.25):
        for x in np.arange(-5,19.01,.25):pts.extend([(x,-7,z),(x,7,z)])
        for y in np.arange(-7,7.01,.25):pts.extend([(-5,y,z),(19,y,z)])
    if with_box:
        for z in np.arange(0,3.51,.08):
            for x in np.arange(4,5.01,.08):pts.extend([(x,-1,z),(x,1,z)])
            for y in np.arange(-1,1.01,.08):pts.extend([(4,y,z),(5,y,z)])
        for x in np.arange(4,5.01,.08):
            for y in np.arange(-1,1.01,.08):pts.extend([(x,y,0),(x,y,3.5)])
    return np.array(pts,dtype='<f4')


def write_map(path,with_box=False):
    points=room_points(with_box)
    header=f'''# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA binary\n'''
    path.write_bytes(header.encode()+points.tobytes())
