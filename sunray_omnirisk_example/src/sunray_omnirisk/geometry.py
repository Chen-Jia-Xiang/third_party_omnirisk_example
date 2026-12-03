"""Pure geometry shared by sensor registration and independent simulation tests."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def interpolate_state(samples, stamp, max_gap=0.05):
    """No extrapolation. samples are (seconds, p, xyzw, world_v, body_w)."""
    times = np.array([s[0] for s in samples])
    i = int(np.searchsorted(times, stamp))
    if i < len(samples) and abs(times[i] - stamp) < 1e-8:
        return samples[i][1:]
    if i == 0 or i == len(samples):
        raise ValueError('pose history does not bracket cloud')
    a, b = samples[i-1], samples[i]
    if b[0] - a[0] > max_gap:
        raise ValueError('pose interpolation gap')
    t = (stamp-a[0])/(b[0]-a[0])
    q = Slerp([0., 1.], Rotation.from_quat([a[2], b[2]]))([t]).as_quat()[0]
    return ((1-t)*a[1]+t*b[1], q, (1-t)*a[3]+t*b[3], (1-t)*a[4]+t*b[4])


def register_points(points, p, q, offset, rotation):
    return Rotation.from_quat(q).apply(rotation.apply(points) + offset) + p


def register_timed_points(points, stamps, samples, offset, rotation, max_gap=0.05):
    """Ego-motion deskew into world coordinates, using each return's time.

    Does not compensate motion of obstacles. Never extrapolates missing poses.
    Relative times avoid unnecessary precision loss with epoch timestamps.
    """
    points = np.asarray(points, dtype=float)
    stamps = np.asarray(stamps, dtype=float)
    times = np.asarray([s[0] for s in samples], dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or stamps.shape != (len(points),)
            or not np.all(np.isfinite(points)) or not np.all(np.isfinite(stamps))):
        raise ValueError('invalid timed cloud')
    if len(points) == 0:
        return points.copy()
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError('insufficient ordered pose history')
    if stamps.min() < times[0] or stamps.max() > times[-1]:
        raise ValueError('pose history does not bracket scan')
    hi = np.clip(np.searchsorted(times, stamps, side='right'), 1, len(times)-1)
    lo = hi-1
    exact = (stamps == times[lo]) | (stamps == times[hi])
    if np.any((times[hi]-times[lo] > max_gap) & ~exact):
        raise ValueError('pose interpolation gap within scan')
    alpha = ((stamps-times[lo])/(times[hi]-times[lo]))[:, None]
    positions = np.asarray([s[1] for s in samples])
    positions = positions[lo]*(1-alpha) + positions[hi]*alpha
    attitudes = Slerp(times-times[0], Rotation.from_quat([s[2] for s in samples]))(stamps-times[0])
    return attitudes.apply(rotation.apply(points)+offset) + positions


def swept_clearance(a0, a1, b0, b1, combined_radius):
    r0 = np.asarray(a0)-b0
    dr = (np.asarray(a1)-a0)-(np.asarray(b1)-b0)
    u = float(np.clip(-np.dot(r0, dr)/max(np.dot(dr, dr), 1e-16), 0, 1))
    return float(np.linalg.norm(r0+u*dr)-combined_radius)


def polynomial_norm_max(coefficients, duration, derivative):
    c = np.asarray(coefficients, dtype=float)
    for _ in range(derivative):
        c = c[:, 1:] * np.arange(1, c.shape[1])
    squared = np.sum([np.convolve(v, v) for v in c], axis=0)
    derivative_c = squared[1:] * np.arange(1, len(squared))
    roots = np.polynomial.polynomial.polyroots(derivative_c)
    ts = np.r_[0., duration, roots.real[(np.abs(roots.imag)<1e-7) & (roots.real>0) & (roots.real<duration)]]
    return float(np.sqrt(max(0., np.max(np.polynomial.polynomial.polyval(ts, squared)))))



def trajectory_feasible(coefficients, duration, max_velocity, max_acceleration):
    c = np.asarray(coefficients)
    return bool(np.all(np.isfinite(c)) and np.isfinite(duration) and duration > 0 and
                polynomial_norm_max(c, duration, 1) <= max_velocity and
                polynomial_norm_max(c, duration, 2) <= max_acceleration)
