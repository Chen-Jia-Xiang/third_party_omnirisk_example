"""Export every candidate of a recorded planning frame as sampled XYZ in CSV."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'omnirisk'))
from policy.poly_solver import Poly5Solver


def reconstruct(frame):
    required = ('start_pos', 'start_vel', 'start_acc', 'target_pos', 'target_vel', 'target_acc', 'trajectory_time')
    missing = [name for name in required if name not in frame]
    if missing:
        raise ValueError('No reconstructable candidate set (old or skipped frame); missing: '+', '.join(missing))
    duration = float(frame['trajectory_time'])
    return np.array([[Poly5Solver(frame['start_pos'][axis], frame['start_vel'][axis], frame['start_acc'][axis],
                                  target[axis], velocity[axis], acceleration[axis], duration).A
                      for axis in range(3)] for target, velocity, acceleration in
                     zip(frame['target_pos'], frame['target_vel'], frame['target_acc'])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--samples', type=int, default=101)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error('--samples must include at least the start and the end')
    with np.load(args.snapshot, allow_pickle=False) as frame:
        try:
            coefficients = reconstruct(frame)
        except ValueError as error:
            parser.error(str(error))
        selected = int(frame['action_id']) if 'action_id' in frame else -1
        writer = csv.writer(sys.stdout)
        writer.writerow(('plan_stamp_ns','plan_sequence','candidate','selected','sample_s','x','y','z'))
        for candidate, axes in enumerate(coefficients):
            for sample in np.linspace(0., float(frame['trajectory_time']), args.samples):
                writer.writerow((int(frame['stamp_ns']), int(frame['sequence']), candidate, candidate == selected,
                                 sample, *(axes @ (sample ** np.arange(6)))))


if __name__ == '__main__':
    main()
