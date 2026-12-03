"""Navigation heading, independent of omnidirectional translation planning."""
import math


def wrap_angle(value):
    return math.atan2(math.sin(value), math.cos(value))


def quaternion_yaw(values):
    x, y, z, w = (float(v) for v in values)
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError('goal orientation must be a finite nonzero quaternion')
    x, y, z, w = (v/norm for v in (x, y, z, w))
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def advance_yaw(current, target, rate, dt):
    step = max(-rate*dt, min(rate*dt, wrap_angle(target-current)))
    return wrap_angle(current+step), step/dt if dt > 0 else 0.
