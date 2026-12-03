"""Checked, zero-copy decoding of the ROS1 Livox CustomMsg wire format.

CustomPoint is 19 packed bytes (no C struct padding). The numpy view retains
the received buffer, avoiding thousands of Python point objects per scan.
"""
import struct
import numpy as np

POINT_DTYPE = np.dtype([('offset_time', '<u4'), ('x', '<f4'), ('y', '<f4'),
                       ('z', '<f4'), ('reflectivity', 'u1'), ('tag', 'u1'), ('line', 'u1')])


def decode_custom(data):
    """Return (seq, stamp_ns, frame_id, timebase, packed_points)."""
    if len(data) < 36:
        raise ValueError('truncated Livox header')
    seq, sec, nsec, size = struct.unpack_from('<IIII', data)
    if nsec >= 1000000000 or size > len(data)-36:
        raise ValueError('invalid Livox header')
    end = 16 + size
    try:
        frame = data[16:end].decode('utf-8')
    except UnicodeError as exc:
        raise ValueError('invalid Livox frame encoding') from exc
    timebase, count = struct.unpack_from('<QI', data, end)
    length = struct.unpack_from('<I', data, end+16)[0]
    if count != length or len(data) != end+20+length*POINT_DTYPE.itemsize:
        raise ValueError('invalid Livox point count/length')
    points = np.frombuffer(data, dtype=POINT_DTYPE, count=length, offset=end+20)
    return seq, sec*1000000000+nsec, frame, timebase, points


def span_ns(points):
    if isinstance(points, np.ndarray):
        return int(points['offset_time'].max())
    return max(x.offset_time for x in points)


def timed_rows(parts, stride, min_range):
    """Keep the original per-packet stride, tag filter and acquisition times."""
    chunks = []
    for part in parts:
        base = part.header.stamp.to_sec()
        points = part.points[::stride]
        if isinstance(points, np.ndarray):
            tags = points['tag'] & 0x30
            points = points[(tags == 0) | (tags == 0x10)]
            rows = np.empty((len(points), 4), dtype=np.float64)
            for i, field in enumerate(('x', 'y', 'z')):
                rows[:, i] = points[field]
            rows[:, 3] = base + points['offset_time'].astype(np.float64)*1e-9
        else:
            rows = np.array([(x.x, x.y, x.z, base+x.offset_time*1e-9)
                             for x in points if (x.tag & 0x30) in (0, 0x10)],
                            dtype=float).reshape(-1, 4)
        valid = np.all(np.isfinite(rows), axis=1) & (np.linalg.norm(rows[:, :3], axis=1) >= min_range)
        chunks.append(rows[valid])
    return np.concatenate(chunks) if chunks else np.empty((0, 4), dtype=float)
