#!/usr/bin/env python3
"""Submit a resumable afterok chain; every accepted job ID is persisted."""
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
plan = json.loads((HERE/'plan.json').read_text())
path = HERE/'submitted_jobs.json'
submitted = json.loads(path.read_text()) if path.exists() else []
tasks = [('PREPARE', HERE/'jobs/prepare.sh')]
tasks += [(sim, HERE/'jobs'/f'{sim}.sh') for sim in plan['sims']]
if [s['sim'] for s in submitted] != [s for s, _ in tasks[:len(submitted)]]:
    raise RuntimeError('Saved submissions do not match this plan')
for sim, script in tasks[len(submitted):]:
    cmd = ['sbatch', '--parsable']
    if submitted:
        cmd += ['--dependency=afterok:'+submitted[-1]['job_id']]
    cmd += [str(script)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    job = result.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError(f'Unrecognized sbatch result: {result.stdout}')
    submitted.append(dict(sim=sim, job_id=job, script=str(script)))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(submitted, indent=2)+'\n')
    tmp.replace(path)
    print(sim, job, flush=True)
print('Accepted jobs:', len(submitted), flush=True)
