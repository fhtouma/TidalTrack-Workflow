#!/usr/bin/env python3
import json
import getpass
from pathlib import Path
from collections import Counter
import subprocess

here = Path(__file__).resolve().parent
plan_path = here/'selected_plan.json' if (here/'selected_plan.json').exists() else here/'plan.json'
plan = json.loads(plan_path.read_text())
states = {}
for sim in plan['sims']:
    p = here/'status'/f'{sim}.json'
    states[sim] = json.loads(p.read_text()) if p.exists() else {'phase':'WaitingForIC'}
print(f'{len(plan["sims"])} simulation repair phases:', dict(Counter(s['phase'] for s in states.values())))
for sim, s in states.items():
    if s['phase'] in ['ICGenerating','GadgetRunning','HBTRunning','CatalogRunning','ValidatingForPublication','Failed']:
        print(sim, s)
prep = here/'status/PREPARE.json'
if prep.exists():
    print('PREPARE:', json.loads(prep.read_text()))
subprocess.run(['squeue','-u',getpass.getuser(),'-o','%.10i %.20j %.2t %.10M %.6C %R'])
