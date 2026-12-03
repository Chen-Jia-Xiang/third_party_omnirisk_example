"""Predictive threat gate for the constant-velocity, open-space hover demo."""
import numpy as np


def center_distance_threat_tracks(tracks, position, velocity, acceleration, radius=5.0):
    acceleration = np.asarray(acceleration, dtype=float)
    for track in tracks:
        offset = np.asarray(track['centroid'], dtype=float) - position
        if not np.dot(offset, offset) < radius ** 2:
            continue
        relative = np.asarray(track['v'], dtype=float) - velocity
        if not np.isfinite(relative).all():
            continue
        radial_dot = offset @ relative
        if radial_dot >= 0.:
            continue
        times = [0.0, 1.0]
        # Interior minima of squared distance satisfy separation(t) dot velocity(t) = 0.
        coefficients = [0.5 * (acceleration @ acceleration), 1.5 * (relative @ acceleration),
                        relative @ relative + offset @ acceleration, radial_dot]
        for root in np.roots(coefficients):
            if abs(root.imag) < 1e-9 and 0.0 < root.real < 1.0:
                times.append(root.real)
        for time in times:
            separation = offset + time * (relative + 0.5 * time * acceleration)
            if separation @ separation < 3.0 ** 2:
                yield track
                break


def center_distance_threat(tracks, position, velocity, acceleration, radius=5.0):
    return next(center_distance_threat_tracks(tracks, position, velocity, acceleration, radius), None) is not None


def threat_report(stamp_ns, tracks, odom):
    targets = []
    if tracks:
        qx, qy, qz, qw = odom['quaternion']
        yaw = np.arctan2(2*(qw*qz + qx*qy), qw*qw + qx*qx - qy*qy - qz*qz)
        cosine, sine = np.cos(yaw), np.sin(yaw)
        for track in tracks:
            dx, dy, dz = np.asarray(track['centroid']) - odom['position']
            targets.append(dict(track_uid=track['track_uid'],
                                offset_flu=[float(cosine*dx+sine*dy), float(-sine*dx+cosine*dy), float(dz)],
                                velocity=np.asarray(track['v']).tolist()))
    return dict(stamp_ns=stamp_ns, targets=targets)


class HoverTrackMemory:
    """Bridge brief detector gaps with bounded constant-velocity prediction."""
    def __init__(self, max_gap=.6):
        self.max_gap = max_gap
        self.observations = {}
        self.stamp = None

    def update(self, tracks, stamp):
        if self.stamp is not None and stamp < self.stamp:
            self.observations.clear()
        self.stamp = stamp
        for track in tracks:
            self.observations[track['track_uid']] = (stamp, track)
        self.observations = {uid: item for uid, item in self.observations.items()
                             if stamp-item[0] <= self.max_gap}
        return [dict(track, centroid=np.asarray(track['centroid'])
                     + (stamp-observed)*np.asarray(track['v']))
                for observed, track in self.observations.values()]


def hover_threat(tracks, position, velocity, home, horizon=2.5, margin=0.65):
    """Protect both the moving aircraft and its return destination.

    A receding ball is not a threat merely because it remains visible. Keeping
    home in the test prevents an early return across a ball still approaching it.
    """
    for track in tracks:
        radius = margin + 0.5 * float(np.max(track['size']))
        for point, point_velocity in ((position, velocity), (home, np.zeros(3))):
            if point is None:
                continue
            relative = np.asarray(track['centroid']) - point
            speed = np.asarray(track['v']) - point_velocity
            speed2 = float(speed @ speed)
            t = np.clip(-float(relative @ speed) / max(speed2, 1e-9), 0., horizon)
            if np.linalg.norm(relative + t * speed) < radius:
                return True
    return False
