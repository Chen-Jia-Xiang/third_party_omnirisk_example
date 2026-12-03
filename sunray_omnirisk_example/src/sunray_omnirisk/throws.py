"""Seeded horizontal projectile schedules; truth is used only by simulation/evaluation."""
import numpy as np


def make_throws(home, seed, count, interval, speed, radius=3.5):
    if count < 1 or not np.isfinite([interval,speed,radius]).all() or speed <= 0 or radius <= 0 or interval <= 0:
        raise ValueError('throws require positive count, interval, speed and distance')
    rng = np.random.RandomState(seed)
    sectors = []
    while len(sectors) < count:
        sectors.extend(rng.permutation(8).tolist())
    home = np.asarray(home, dtype=float)
    result = []
    for i, sector in enumerate(sectors[:count]):
        angle = (sector + rng.uniform(-.35,.35))*np.pi/4
        outward = np.array([np.cos(angle),np.sin(angle),0.])
        target = home + np.array([0.,0.,rng.uniform(-.08,.08)])
        result.append(dict(id=i,azimuth_deg=float(np.degrees(angle)%360),
            launch_s=i*interval,end_s=i*interval+2*radius/speed,
            start=(target+radius*outward).tolist(),
            velocity=(-speed*outward).tolist(),target=target.tolist(),speed_mps=speed,distance_m=radius))
    return result


def active_centers(throws, elapsed):
    return [(s['id'],np.asarray(s['start'])+np.asarray(s['velocity'])*(elapsed-s['launch_s']))
            for s in throws if s['launch_s'] <= elapsed < s['end_s']]


def clipped_segments(throws, t0, t1, p0, p1):
    """Clip both motions to each projectile's lifetime, including spawn/despawn crossings."""
    if t1 <= t0:
        return
    p0,p1=np.asarray(p0),np.asarray(p1)
    for s in throws:
        lo,hi=max(t0,s['launch_s']),min(t1,s['end_s'])
        if hi <= lo:continue
        a=p0+(p1-p0)*(lo-t0)/(t1-t0);b=p0+(p1-p0)*(hi-t0)/(t1-t0)
        v=np.asarray(s['velocity']);start=np.asarray(s['start'])
        yield s['id'],a,b,start+v*(lo-s['launch_s']),start+v*(hi-s['launch_s'])


def observation_duration(count, interval, speed, distance, recovery=8.):
    """Finish after the LAST projectile disappears, then observe final recovery."""
    if count < 1 or not np.isfinite([interval,speed,distance,recovery]).all() or min(interval,speed,distance)<=0 or recovery<3:
        raise ValueError('positive schedule parameters and recovery >= 3 seconds required')
    return (count-1)*interval+2*distance/speed+recovery


def throws_completed_collision_free(shots, expected_count):
    return bool(len(shots)==expected_count and all(
        s['completed'] and s['collision_count']==0 and s['min_clearance'] is not None
        and s['min_clearance']>0 for s in shots))
