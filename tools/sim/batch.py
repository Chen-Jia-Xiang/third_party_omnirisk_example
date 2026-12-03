#!/usr/bin/env python3
"""Sequential seeded validation; never benchmark concurrent GPU simulations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--smoke',action='store_true',help='one static and each remaining dynamic scenario')
p.add_argument('--no-bag',action='store_true',help='diagnostic runs only; formal suite keeps replay data')
a=p.parse_args()
cases=([('static',1,1),('head_on',1,1),('rear',1,1),('multi',1,1)] if a.smoke else
       [(s,seed,1) for s in ('none','static') for seed in range(1,6)]+
       [(s,seed,speed) for s in ('crossing','head_on','rear','multi') for speed in (1,2) for seed in range(1,11)])
report=Path(os.environ.get('OMNIRISK_LOG_DIR', ROOT/'logs')).expanduser().resolve()/'sim'/('batch-'+time.strftime('%Y%m%d-%H%M%S')+'.json');report.parent.mkdir(parents=True,exist_ok=True)
results=[]
for scenario,seed,speed in cases:
    print(f'Running {scenario} seed={seed} speed={speed}',flush=True)
    before=set(report.parent.glob('*/summary.json'))
    cmd=['bash','tools/sim/run.sh','--scenario',scenario,'--seed',str(seed),'--speed',str(speed),'--duration','45']
    if a.no_bag:cmd.append('--no-bag')
    result=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    added=set(report.parent.glob('*/summary.json'))-before
    record={'scenario':scenario,'seed':seed,'speed':speed,'exit_code':result.returncode}
    if len(added)==1:
        summary=added.pop();record.update(json.loads(summary.read_text()));record['report']=str(summary)
    else:record['error']=result.stdout[-3000:]
    results.append(record);report.write_text(json.dumps(results,indent=2,ensure_ascii=False))
    print(json.dumps({k:record.get(k) for k in ('scenario','functional_passed','timing_passed','landing_success','error','report')},ensure_ascii=False),flush=True)
print('Batch report:',report)
raise SystemExit(0 if all(r.get('passed') for r in results) else 1)
