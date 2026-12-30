#!/usr/bin/env python3
"""Validated IC preparation and serial Gadget4 -> HBT -> catalog rerun."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

import agama
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE/'sources'))
from IC_generate import SubhaloFactory
from audit_ics import audit_one, sersic_reference

PYTHON = sys.executable
MPI = shutil.which('mpirun') or 'mpirun'
GADGET = ROOT/'Gadget4'
HBT = Path(os.environ.get('TT_HBT', ROOT.parent.parent/'HBTplus_tt/HBT'))


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=float)+'\n')
    os.replace(tmp, path)


def state(sim, phase, **extra):
    save(HERE/'status'/f'{sim}.json', dict(sim=sim, phase=phase, updated=stamp(), **extra))
    print(stamp(), sim, phase, extra, flush=True)


def registry_status(sims, status):
    with (HERE/'registry.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (ROOT/'sim_registry.csv').open() as f:
            reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
        for row in rows:
            if row['ID'] in sims:
                row['status'] = status
        tmp = ROOT/'sim_registry.csv.ic_rerun_tmp'
        with tmp.open('w') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
        os.replace(tmp, ROOT/'sim_registry.csv')


def check_sources(plan):
    for path, sha in plan['source_sha256'].items():
        if digest(path) != sha:
            raise RuntimeError(f'Source changed since submission: {path}')


def check_original(sim, plan):
    for name, identity in plan['original_inputs'][sim].items():
        path = ROOT/sim/name
        st = path.stat()
        if [st.st_size, st.st_mtime_ns] != identity:
            raise RuntimeError(f'Original input changed during preparation: {path}')


def disk_check(particles=None, total=None):
    # New snapshots, HBT particles, and logs; always retain a 250 GiB reserve.
    need = total if total is not None else particles*32*1001*1.12
    free = shutil.disk_usage(ROOT).free
    if free < need+250*2**30:
        raise RuntimeError(f'Insufficient free space: {free/2**40:.3f} TiB, need {need/2**40:.3f} TiB + reserve')


def prepare(plan):
    refs = {n: sersic_reference(n) for n in [.5, 1., 2.5, 4.]}
    staged = HERE/'ready'
    staged.mkdir(exist_ok=True)
    if (HERE/'prepared.json').exists():
        raise RuntimeError('Preparation already completed; refusing to replace simulations again')
    disk_check(total=plan['estimated_additional_bytes'])
    rows = []
    for sim in plan['sims']:
        check_original(sim, plan)
        dest = staged/sim
        state(sim, 'ICGenerating')
        pilot = HERE/'analytic_pilot'/sim
        complete_stage = all((dest/name).exists() for name in ['ics.hdf5','particles_raw.npy','params.json','density_check.png'])
        if dest.exists() and not complete_stage:
            partial = HERE/'partial_staging'
            partial.mkdir(exist_ok=True)
            os.rename(dest, partial/f'{sim}_{int(datetime.now().timestamp())}')
        if complete_stage:
            # A cancelled preparation may be resumed; verify it again below.
            old_p = json.loads((ROOT/sim/'params.json').read_text())
            new_p = json.loads((dest/'params.json').read_text())
            if old_p != new_p:
                raise RuntimeError(f'Staged parameters do not match original: {sim}')
            print('Revalidating previously generated IC', sim, flush=True)
        elif (pilot/'ics.hdf5').exists():
            shutil.copytree(pilot, dest)
            print('Reusing validated analytic-density pilot', sim, flush=True)
        else:
            params = json.loads((ROOT/sim/'params.json').read_text())
            agama.setRandomSeed(20261027+int(sim[4:]))
            factory = SubhaloFactory(dest, params)
            dm, stars = factory.generate_particles()
            factory.check_profile(dm, stars)
            factory.create_gadget_ic(dm, stars)
            del dm, stars, factory
        row = audit_one(dest, refs, .001/(480*4*2))
        save(HERE/'validation'/f'{sim}.json', row)
        if row['anomalous']:
            raise RuntimeError(f'{sim} regenerated IC failed audit: {row}')
        for name in ['param.txt', 'tt.conf']:
            shutil.copy2(ROOT/sim/name, dest/name)
        provenance = dict(sim=sim, generated=stamp(), seed=20261027+int(sim[4:]),
                          source_sha256=plan['source_sha256'],
                          old_ic_sha256=digest(ROOT/sim/'ics.hdf5'),
                          new_ic_sha256=digest(dest/'ics.hdf5'),
                          validation=row,
                          note='Stellar DF uses analytic Sersic density; configurations preserved.')
        save(dest/'ic_provenance.json', provenance)
        rows.append(row)
        with (HERE/'audit_regenerated.csv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
        state(sim, 'ICValidated', rmax_over_Re=row['rmax_over_Re'])
    # No executed simulation is touched until every regenerated IC passes.
    backup = HERE/'backups'
    backup.mkdir(exist_ok=True)
    for sim in plan['sims']:
        check_original(sim, plan)
        if (backup/sim).exists():
            raise RuntimeError(f'Backup already exists: {backup/sim}')
    for sim in plan['sims']:
        old = ROOT/sim; new = staged/sim; archived = backup/sim
        os.rename(old, archived)
        try:
            os.rename(new, old)
        except BaseException:
            os.rename(archived, old)
            raise
        (old/'snapshots').mkdir()
        (old/'subcat').mkdir()
        state(sim, 'RerunPending', backup=str(archived))
    registry_status(set(plan['sims']), 'RerunPending')
    save(HERE/'prepared.json', dict(completed=stamp(), sims=plan['sims'], passed=len(rows)))


def run_logged(cmd, cwd, path, env):
    print(stamp(), 'Running', cmd, 'in', cwd, flush=True)
    with path.open('w') as log:
        subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def gadget_output_schedule(parameters, config):
    """Reproduce this Gadget4 build's non-cosmological output timeline.

    src/main/run.cc::find_next_outputtime first converts to integer time,
    then rounds to the closest power-of-two subdivision of MaxSizeTimestep.
    Snapshot times therefore need not equal index * TimeBetSnapshot.
    """
    if int(parameters['ComovingIntegrationOn']) or int(parameters['OutputListOn']):
        raise RuntimeError('This repair pipeline expects non-cosmological periodic snapshot output')
    start = float(parameters['TimeBegin'])
    end = float(parameters['TimeMax'])
    period = float(parameters['TimeBetSnapshot'])
    max_step = float(parameters['MaxSizeTimestep'])
    if end <= start or period <= 0 or max_step <= 0:
        raise RuntimeError('Invalid Gadget output time parameters')
    timebase = 1 << (60 if 'ENLARGE_DYNAMIC_RANGE_IN_TIME' in config else 29)
    tick = (end-start)/timebase
    max_integer_step = int(max_step/tick)
    if max_integer_step < 1:
        raise RuntimeError('MaxSizeTimestep is smaller than one integer time tick')
    output_step = timebase
    while output_step > max_integer_step:
        output_step >>= 1
    t = float(parameters['TimeOfFirstSnapshot'])
    outputs = []
    for _ in range(1000000):
        if t > end:
            break
        if t >= start:
            ti = int((t-start)/tick)
            if 'OUTPUT_NON_SYNCHRONIZED_ALLOWED' not in config:
                ti = int(ti/float(output_step)+0.5)*output_step
            if ti <= timebase and (not outputs or ti > outputs[-1]):
                outputs.append(ti)
        t += period
    else:
        raise RuntimeError('Cannot determine Gadget output schedule')
    # Gadget writes a final snapshot when integration reaches TimeMax.
    if not outputs or outputs[-1] < timebase:
        outputs.append(timebase)
    return np.asarray(outputs,dtype=np.float64)*tick+start


def validate_gadget(run):
    with h5py.File(run/'ics.hdf5', 'r') as f:
        counts = f['Header'].attrs['NumPart_Total']
    with h5py.File(run/'snapshots/snap_000.hdf5','r') as f:
        parameters = dict(f['Parameters'].attrs)
        expected_times = gadget_output_schedule(parameters,set(f['Config'].attrs))
    if len(expected_times) != 1001:
        raise RuntimeError(f'Unexpected snapshot schedule length: {len(expected_times)}')
    previous_time = -np.inf
    for i in range(1001):
        path = run/'snapshots'/f'snap_{i:03d}.hdf5'
        with h5py.File(path, 'r') as f:
            actual_time = float(f['Header'].attrs['Time'])
            if not np.isfinite(actual_time) or actual_time <= previous_time:
                raise RuntimeError(f'Nonfinite or unordered time in {path}: {actual_time}')
            if not np.isclose(actual_time,expected_times[i],rtol=0,atol=1e-10):
                raise RuntimeError(f'Unexpected time in {path}: {actual_time}, expected {expected_times[i]}')
            previous_time = actual_time
            if not np.array_equal(f['Header'].attrs['NumPart_Total'], counts):
                raise RuntimeError(f'Particle counts changed in {path}')
            for t in [1,4]:
                group = f[f'PartType{t}']
                if len(group['Coordinates']) != counts[t]:
                    raise RuntimeError(f'Dataset count mismatch: {path}, type {t}')
                if i in [0,1000] and not np.isfinite(group['Coordinates'][:]).all():
                    raise RuntimeError(f'Nonfinite particle positions in {path}')
    # Explicitly connect the executed snapshot-zero particle realization to the IC.
    with h5py.File(run/'ics.hdf5', 'r') as ic, h5py.File(run/'snapshots/snap_000.hdf5', 'r') as snap:
        for t in [1,4]:
            g = f'PartType{t}'
            order = np.argsort(snap[g+'/ParticleIDs'][:])
            if not np.array_equal(ic[g+'/ParticleIDs'][:], snap[g+'/ParticleIDs'][:][order]):
                raise RuntimeError('Snapshot-zero IDs do not match regenerated IC')
            if not np.allclose(ic[g+'/Coordinates'][:], snap[g+'/Coordinates'][:][order], rtol=0, atol=1e-5):
                raise RuntimeError('Snapshot-zero positions do not match regenerated IC')


def validate_hbt(run):
    masses = np.full(1001, np.nan)
    counts = np.full(1001, -1, dtype=np.int64)
    for i in range(1001):
        path = run/'subcat'/f'SubSnap_{i:03d}.hdf5'
        with h5py.File(path, 'r') as f:
            if int(np.asarray(f['SnapshotId']).reshape(-1)[0]) != i:
                raise RuntimeError(f'Incorrect SnapshotId in {path}')
            if len(f['Subhalos']):
                sub = f['Subhalos'][0]
                masses[i] = sub['Mbound']; counts[i] = sub['Nbound']
                if not np.isfinite(masses[i]) or masses[i] < 0:
                    raise RuntimeError(f'Invalid bound mass in {path}')
    return masses, counts


def validate_catalog(run, masses, counts, plan):
    log = (run/'catalog.log').read_text()
    if 'Error processing Snapshot' in log:
        raise RuntimeError('Catalog extractor reported a snapshot processing error')
    out = run/'subhalo_properties.hdf5'
    with h5py.File(out, 'r+') as f:
        for name in ['Computed','HBT','Mock']:
            if name not in f or any(ds.shape[0] != 1001 for ds in f[name].values()):
                raise RuntimeError(f'Invalid catalog group {name}')
        if not np.allclose(f['HBT/Mbound'][:], masses, equal_nan=True, rtol=1e-5):
            raise RuntimeError('Catalog bound masses do not match new HBT outputs')
        if not np.array_equal(f['HBT/Nbound'][:], counts):
            raise RuntimeError('Catalog particle counts do not match new HBT outputs')
        if not np.isfinite(f['Computed/Star_Rhalf_3D'][0]):
            raise RuntimeError('Missing initial stellar half-mass radius')
        f.attrs['IC_SHA256'] = digest(run/'ics.hdf5')
        f.attrs['IC_Repair'] = 'Analytic Sersic tracer density for stellar DF'
        f.attrs['Pipeline_Completed_Asia_Shanghai'] = stamp()
        f.attrs['Extractor_SHA256'] = plan['source_sha256'][str(HERE/'sources/extract_subhalo_properties.py')]


def run_sim(sim, plan):
    if sim not in plan['sims'] or not (HERE/'prepared.json').exists():
        raise RuntimeError('Simulation not prepared by this repair plan')
    prepared = json.loads((HERE/'prepared.json').read_text())
    if sim not in prepared['sims']:
        raise RuntimeError('Simulation is outside the approved prepared subset')
    run = ROOT/sim
    provenance = json.loads((run/'ic_provenance.json').read_text())
    if digest(run/'ics.hdf5') != provenance['new_ic_sha256']:
        raise RuntimeError('IC changed since validation')
    if any((run/'snapshots').iterdir()) or any((run/'subcat').iterdir()):
        raise RuntimeError('Refusing to overwrite existing simulation output')
    p = json.loads((run/'params.json').read_text())
    disk_check(particles=p['N_dm_actual']+p['N_star_actual'])
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    # Use the same MPICH installation as the linked Gadget executable.
    env['PATH'] = str(Path(MPI).parent)+':'+env.get('PATH','')
    state(sim, 'GadgetRunning', job_id=env.get('SLURM_JOB_ID'))
    registry_status({sim}, 'GadgetRunning')
    run_logged([MPI, '-np', os.environ.get('TT_RANKS','64'), GADGET, 'param.txt'], run, run/'gadget.log', env)
    validate_gadget(run)
    state(sim, 'HBTRunning')
    registry_status({sim}, 'HBTRunning')
    run_logged([HBT, 'tt.conf'], run, run/'hbt.log', env)
    masses, counts = validate_hbt(run)
    state(sim, 'CatalogRunning')
    registry_status({sim}, 'CatalogRunning')
    run_logged([PYTHON, HERE/'sources/extract_subhalo_properties.py', sim, '--base_dir', ROOT],
               run, run/'catalog.log', env)
    validate_catalog(run, masses, counts, plan)
    state(sim, 'Completed', catalog=str(run/'subhalo_properties.hdf5'),
          catalog_sha256=digest(run/'subhalo_properties.hdf5'))
    registry_status({sim}, 'Completed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare','run'])
    parser.add_argument('sim', nargs='?')
    args = parser.parse_args()
    plan = json.loads((HERE/'plan.json').read_text())
    try:
        check_sources(plan)
        if args.phase == 'prepare':
            prepare(plan)
        else:
            run_sim(args.sim, plan)
    except BaseException as exc:
        state(args.sim or 'PREPARE', 'Failed', error=str(exc), traceback=traceback.format_exc())
        if args.sim:
            registry_status({args.sim}, 'RerunFailed')
        raise


if __name__ == '__main__':
    main()
