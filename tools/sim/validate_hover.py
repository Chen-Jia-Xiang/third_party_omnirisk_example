#!/usr/bin/env python3
"""Repeat the stationary head-on avoidance test sequentially; retain every result."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--point-stride',type=int,default=2)
p.add_argument('--runs', type=int, default=5)
p.add_argument('--rviz', action='store_true')
p.add_argument('--record-bag', action='store_true')
a = p.parse_args()
if a.runs < 1:
    p.error('--runs must be positive')
folder = Path(os.environ.get('OMNIRISK_LOG_DIR', ROOT/'logs')).expanduser().resolve()/'sim'
folder.mkdir(parents=True, exist_ok=True)
report = folder / ('hover-validation-' + time.strftime('%Y%m%d-%H%M%S') + '.json')
records = []
for seed in range(1, a.runs + 1):
    before = set(folder.glob('*/summary.json'))
    cmd = ['bash', 'tools/sim/run.sh', '--flight-mode', 'dodge',
           '--point-stride', str(a.point_stride), '--scenario', 'head_on', '--speed', '1', '--duration', '25', '--finish', 'stop', '--seed', str(seed)]
    if a.rviz:
        cmd.append('--rviz')
    if not a.record_bag:
        cmd.append('--no-bag')
    print(f'Hover validation {seed}/{a.runs}', flush=True)
    completed = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    added = set(folder.glob('*/summary.json')) - before
    record = {'seed': seed, 'exit_code': completed.returncode}
    if len(added) == 1:
        path = added.pop()
        record.update(json.loads(path.read_text()))
        record['report'] = str(path)
    else:
        record['error'] = completed.stdout[-3000:]
    # This gate is the requested functional hover exercise. The original
    # overall passed/timing_passed fields remain separate and unchanged.
    record['hover_validation_passed'] = bool(record.get('functional_passed')
        and record.get('backend') == 'cuda' and not record.get('mission_faults'))
    records.append(record)
    data = {'runs_requested': a.runs, 'runs_completed': len(records),
            'hover_validation_passed': len(records) == a.runs and all(r['hover_validation_passed'] for r in records),
            'timing_passed_all': len(records) == a.runs and all(r.get('timing_passed') for r in records),
            'records': records}
    report.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(json.dumps({k: record.get(k) for k in ('seed', 'hover_validation_passed', 'evaluation',
          'return_error_last_3s_max_m', 'mission_faults', 'landing_success', 'report')}, ensure_ascii=False), flush=True)
print('Report:', report, flush=True)
raise SystemExit(0 if data['hover_validation_passed'] else 1)
