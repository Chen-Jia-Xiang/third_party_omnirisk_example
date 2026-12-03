"""Lazy, same-frame review of world-frame dodge references (no ROS or network)."""
import numpy as np

def closest_distance(relative, begin, end):
    squared = sum(np.convolve(axis, axis) for axis in relative)
    derivative = squared[1:] * np.arange(1, len(squared))
    roots = np.polynomial.polynomial.polyroots(derivative)
    interior = roots.real[(abs(roots.imag) < 1e-7) & (roots.real > begin) & (roots.real < end)]
    offsets = np.polynomial.polynomial.polyval(np.r_[begin, interior, end], relative.T)
    return float(np.min(np.linalg.norm(offsets, axis=0)))


class EncounterFrame:
    def __init__(self, tracks, position, gravity, age, horizon):
        self.horizon = horizon
        self.balls = []
        self.baselines = []
        if not np.isfinite([age, horizon]).all() or age < 0 or horizon <= 0:
            raise ValueError('invalid encounter time')
        for track in tracks:
            size = np.asarray(track['size'])
            velocity = np.asarray(track['v'], dtype=float)
            center = track['centroid'] + age * (velocity + .5 * age * gravity)
            ball = np.column_stack((center, velocity + age * gravity, .5 * gravity))
            if not (np.isfinite(ball).all() and np.isfinite(size).all() and (size > 0).all()):
                raise ValueError('invalid confirmed track')
            offset = ball.copy()
            offset[:, 0] -= position
            self.baselines.append(closest_distance(offset, 0., horizon))
            self.balls.append(ball)

    def check(self, coefficients, phase=0.):
        for index, ball in enumerate(self.balls):
            relative = coefficients.copy()
            relative[:, :3] -= ball
            if phase:
                relative[:, 0] += phase * (ball[:, 1] - phase * ball[:, 2])
                relative[:, 1] += 2. * phase * ball[:, 2]
            distance = closest_distance(relative, phase, phase + self.horizon)
            baseline = self.baselines[index]
            if not np.isfinite(distance) or not np.isfinite(baseline):
                return 'invalid_distance', index, distance
            if distance < baseline:
                return 'worse_than_hold', index, distance
        return 'accepted', -1, np.nan


def first_qualified(scores, build, encounter, fresh, capture, *, previous_action_id=None, switch_margin=0.):
    checked, reasons, tracks, distances = [], [], [], []
    result = 'exhausted'
    winner = polys = None
    ranking_scores = np.where(np.isfinite(scores), scores, np.inf).astype(float, copy=False)
    order = np.argsort(ranking_scores, kind='stable')
    if (switch_margin > 0. and previous_action_id is not None and 0 <= previous_action_id < len(order)
            and np.isfinite(ranking_scores[previous_action_id])):
        others = order[order != previous_action_id]
        clearly_better = ranking_scores[others] + switch_margin < ranking_scores[previous_action_id]
        order = np.concatenate((others[clearly_better], [previous_action_id], others[~clearly_better]))
    for candidate in order:
        if not fresh():
            result = 'expired'
            break
        candidate = int(candidate)
        checked.append(candidate)
        reason, track, distance = 'invalid_score', -1, np.nan
        if np.isfinite(scores[candidate]):
            trial = build(candidate)
            coefficients = np.array([poly.A for poly in trial])
            reason = 'invalid_curve'
            if np.isfinite(coefficients).all():
                reason, track, distance = encounter.check(coefficients)
        reasons.append(reason)
        tracks.append(track)
        distances.append(distance)
        if reason == 'accepted':
            result, winner, polys = reason, candidate, trial
            break
    if capture is not None:
        capture.update(guard_checked_ids=np.asarray(checked, dtype=int), guard_reasons=np.asarray(reasons, dtype='U24'),
                       guard_reject_track_index=np.asarray(tracks, dtype=int), guard_reject_distance_m=np.asarray(distances))
    return result, winner, polys
