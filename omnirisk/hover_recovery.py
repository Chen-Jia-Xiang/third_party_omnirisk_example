"""Feasibility-checked braking for the open-space simulation hover task."""
import numpy as np
from policy.poly_solver import Poly5Solver
from sunray_omnirisk.geometry import trajectory_feasible, polynomial_norm_max


def _extrema(c, start, end):
    roots = np.polynomial.polynomial.polyroots(c[1:] * np.arange(1, len(c)))
    times = np.r_[start, end, roots.real[(abs(roots.imag)<1e-7) &
                                        (roots.real>start) & (roots.real<end)]]
    return np.polynomial.polynomial.polyval(times, c)


def flight_dynamics_feasible(polys, duration):
    """Conservative fixed-yaw flatness envelope for the Iris hover simulation.

    Reserve thrust below 28.3 N / 1.5 kg, tilt below 45 deg and rate
    below 3.14 rad/s. Exact polynomial extrema bound force and jerk;
    this is a reference envelope, not a motor/torque feasibility proof.
    """
    c = np.asarray([p.A for p in polys])
    # Cheap necessary conditions before the exact extrema solves. These only
    # reject candidates; acceptance still requires every continuous-time check.
    samples = np.linspace(0., duration, 9)
    velocity = np.polynomial.polynomial.polyval(samples, (c[:, 1:] * np.arange(1, 6)).T)
    acceleration = np.polynomial.polynomial.polyval(
        samples, (c[:, 2:] * np.arange(2, 6) * np.arange(1, 5)).T)
    sampled_jerk = np.polynomial.polynomial.polyval(
        samples, (c[:, 3:] * np.array([6., 24., 60.])).T)
    if (not np.isfinite(c).all() or np.linalg.norm(velocity, axis=0).max() > 6.
            or np.linalg.norm(acceleration, axis=0).max() > 6.
            or np.linalg.norm(sampled_jerk, axis=0).max() > 20.):
        return False
    if not trajectory_feasible(c, duration, 6., 6.):
        return False
    force = c[:, 2:] * np.arange(2, 6) * np.arange(1, 5)
    force[2, 0] += 9.81
    fz_min = _extrema(force[2], 0., duration).min()
    if fz_min < 5.:
        return False
    force2 = sum(np.convolve(axis, axis) for axis in force)
    tilt_margin = (np.tan(np.deg2rad(40.))**2 * np.convolve(force[2], force[2])
                   - np.convolve(force[0], force[0]) - np.convolve(force[1], force[1]))
    jerk = polynomial_norm_max(c, duration, 3)
    # Fixed heading: heading-basis rotation adds tan(tilt) times the
    # thrust-axis rotation in quadrature, hence sec(tilt), not a factor 2.
    return bool(_extrema(force2, 0., duration).max() <= 16.**2
                and _extrema(tilt_margin, 0., duration).min() >= -1e-9
                and jerk <= 20. and jerk/(fz_min*np.cos(np.deg2rad(40.))) <= 3.)


def trajectory_clear_of_tracks(polys, duration, tracks, track_age=0.,
                               start_time=0., margin=.5):
    """Continuous minimum separation on the remaining polynomial interval.

    track_age is the age of the supplied tracks at start_time, not at t=0.
    This also works for an already executing return polynomial.
    """
    coefficients = np.asarray([p.A for p in polys])
    if not np.isfinite(coefficients).all():
        return False
    for track in tracks:
        relative = coefficients.copy()
        relative[:, 0] -= (np.asarray(track['centroid'])
                           + (track_age-start_time) * np.asarray(track['v']))
        relative[:, 1] -= track['v']
        distance2 = sum(np.convolve(axis, axis) for axis in relative)
        radius = margin + .5 * float(np.max(track['size']))
        if _extrema(distance2, start_time, duration).min() <= radius * radius:
            return False
    return True


def local_hover_candidate(polys, home, duration, radius=2., speed=2.5):
    """Reject outward/high-speed prefixes before the next replanning cycles.

    Keep the trained full-horizon neural candidates intact. The 0.75 s guard
    covers multiple updates plus stopping distance; it is not a new lattice.
    """
    c = np.asarray([p.A for p in polys]).copy()
    c[:, 0] -= home
    horizon = min(.75, duration)
    return (polynomial_norm_max(c, horizon, 0) <= radius and
            polynomial_norm_max(c, horizon, 1) <= speed)


def hover_escape_trajectory(position, velocity, acceleration, home, duration, tracks, track_age=0.):
    """Local stopped endpoints when the learned lattice has no admissible path.

    This supplements, rather than rescales, the trained network outputs. Every
    complete path must pass the same dynamics and continuous collision checks.
    """
    endpoints = [position+np.array([r*np.cos(a), r*np.sin(a), z])
                 for r in (.25, .5, .75, 1., 1.5) for z in (0., .7, -.7)
                 for a in np.linspace(0., 2*np.pi, 12, endpoint=False)]
    endpoints.sort(key=lambda p: np.linalg.norm(p-home)+.25*np.linalg.norm(p-position))
    for endpoint in endpoints:
        if not .5 <= endpoint[2] <= 4.5 or np.linalg.norm(endpoint-home)>2.5:
            continue
        polys=tuple(Poly5Solver(position[k],velocity[k],acceleration[k],endpoint[k],0.,0.,duration)
                    for k in range(3))
        if (trajectory_clear_of_tracks(polys,duration,tracks,track_age)
                and flight_dynamics_feasible(polys,duration)):
            return polys
    return None


def braking_trajectory(position, velocity, acceleration, duration, tracks,
                       track_age=0., max_velocity=6., max_acceleration=6.,
                       floor=.4, ceiling=5., margin=.5, hold_until=2.5):
    """Stop without a step in p/v/a; reject paths intersecting tracked balls.

    Only enabled in the open-space hover simulation, not a static-map planner.
    Distance extrema are solved over the entire polynomial, not sampled.
    """
    endpoint = position + .5 * duration * velocity
    polys = tuple(Poly5Solver(position[k], velocity[k], acceleration[k],
                             endpoint[k], 0., 0., duration) for k in range(3))
    coefficients = np.asarray([p.A for p in polys])
    if not trajectory_feasible(coefficients, duration, max_velocity, max_acceleration):
        return None
    heights = _extrema(coefficients[2], 0., duration)
    if heights.min() < floor or heights.max() > ceiling:
        return None
    if not trajectory_clear_of_tracks(polys, duration, tracks, track_age, margin=margin):
        return None
    # A clear braking segment is insufficient if the ball will hit the stopping
    # point immediately afterwards. Check stationary occupancy as well.
    hold_duration = max(0., hold_until-duration)
    if hold_duration:
        hold = tuple(Poly5Solver(x, 0., 0., x, 0., 0., hold_duration) for x in endpoint)
        if not trajectory_clear_of_tracks(hold, hold_duration, tracks,
                                           track_age+duration, margin=margin):
            return None
    return polys
