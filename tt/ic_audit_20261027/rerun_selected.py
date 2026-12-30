#!/usr/bin/env python3
"""Run the approved >1% subset, publish verified results, then prune bad outputs.

The existing Sim_0032 job is left running. Its afterok finalizer performs the
same publication checks and backup pruning as the six new staged reruns.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import traceback

import agama
import h5py
import numpy as np

import pipeline as core
from audit_ics import audit_one, sersic_reference

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = HERE/'reruns'
BACKUPS = HERE/'backups'
APPROVED = ['Sim_0032','Sim_0053','Sim_0304','Sim_0321','Sim_0389','Sim_0400','Sim_0469']
KEEP_OLD = {'ics.hdf5','density_check.png','particles_raw.npy','params.json','param.txt','tt.conf'}
BAK_NAMES = {'ics.hdf5':'ics_bak.hdf5','density_check.png':'density_check_bak.png',
             'particles_raw.npy':'particles_raw_bak.npy','params.json':'params_bak.json'}


def load_plan():
    plan = json.loads((HERE/'selected_plan.json').read_text())
    if plan['sims'] != APPROVED:
        raise RuntimeError('Plan does not match the user-approved seven simulations')
    core.check_sources(plan)
    return plan


def verify_old(sim, plan, path=None):
    base = path or ROOT/sim
    for name, identity in plan['original_inputs'][sim].items():
        st = (base/name).stat()
        if [st.st_size, st.st_mtime_ns] != identity:
            raise RuntimeError(f'Old input changed: {base/name}')
    if core.digest(base/'ics.hdf5') != plan['old_ic_sha256'][sim]:
        raise RuntimeError(f'Old IC fingerprint changed: {sim}')


def hbt_runtime_config(run):
    text = (run/'tt.conf').read_text()
    for name, path in [('SnapshotPath',run/'snapshots'),('HaloPath',run/'subcat'),
                       ('SubhaloPath',run/'subcat')]:
        text, n = re.subn(r'^'+name+r'\s+[^\n]+',name+' '+str(path),text,flags=re.M)
        if n != 1:
            raise RuntimeError(f'Expected one {name} in HBT config')
    (run/'tt.runtime.conf').write_text(text)


def prepare(plan):
    refs = {n:sersic_reference(n) for n in [.5,1.,2.5,4.]}
    WORK.mkdir(exist_ok=True)
    core.disk_check(total=plan['estimated_additional_bytes'])
    for sim in APPROVED:
        if sim == 'Sim_0032':
            result = audit_one(ROOT/sim,refs,.001/(480*8))
            if result['anomalous']:
                raise RuntimeError('Running Sim_0032 no longer has a valid repaired IC')
            core.save(HERE/'selected_validation'/f'{sim}.json',result)
            continue
        verify_old(sim,plan)
        run = WORK/sim
        if run.exists():
            raise RuntimeError(f'Existing work directory requires inspection: {run}')
        cached = HERE/'ready'/sim
        if all((cached/name).exists() for name in KEEP_OLD-{'param.txt','tt.conf'}):
            provenance = json.loads((cached/'ic_provenance.json').read_text())
            source = str(HERE/'sources/IC_generate.py')
            if provenance['source_sha256'][source] != plan['source_sha256'][source]:
                raise RuntimeError(f'Cached IC used a different generator: {sim}')
            if core.digest(cached/'ics.hdf5') != provenance['new_ic_sha256']:
                raise RuntimeError(f'Cached IC was changed after generation: {sim}')
            shutil.copytree(cached,run)
        else:
            params = json.loads((ROOT/sim/'params.json').read_text())
            agama.setRandomSeed(20261027+int(sim[4:]))
            factory = core.SubhaloFactory(run,params)
            dm, stars = factory.generate_particles()
            factory.check_profile(dm,stars)
            factory.create_gadget_ic(dm,stars)
            del dm,stars,factory
        # Preserve every physical/orbital/resolution parameter; realized counts may differ.
        old_p = json.loads((ROOT/sim/'params.json').read_text())
        new_p = json.loads((run/'params.json').read_text())
        for key in old_p.keys()-{'N_dm_actual','N_star_actual'}:
            if old_p[key] != new_p[key]:
                raise RuntimeError(f'Unexpected parameter change: {sim}, {key}')
        result = audit_one(run,refs,.001/(480*8))
        if result['anomalous']:
            raise RuntimeError(f'New IC failed the distribution/integrity audit: {sim}')
        core.save(HERE/'selected_validation'/f'{sim}.json',result)
        for name in ['param.txt','tt.conf']:
            shutil.copy2(ROOT/sim/name,run/name)
        for name in ['snapshots','subcat']:
            (run/name).mkdir(exist_ok=True)
            if any((run/name).iterdir()):
                raise RuntimeError(f'Output already exists: {run/name}')
        hbt_runtime_config(run)
        provenance = dict(sim=sim,prepared=core.stamp(),seed=20261027+int(sim[4:]),
                          old_ic_sha256=plan['old_ic_sha256'][sim],
                          new_ic_sha256=core.digest(run/'ics.hdf5'),
                          source_sha256=plan['source_sha256'],validation=result,
                          selection=plan['selection'][sim],
                          hbt_runtime_config=(run/'tt.runtime.conf').read_text())
        core.save(run/'ic_provenance.json',provenance)
        core.state(sim,'RerunPending',work_dir=str(run),outer_percent=plan['selection'][sim]['outer_mass_percent'])
    core.registry_status(set(APPROVED)-{'Sim_0032'},'RerunPending')
    core.save(HERE/'selected_prepared.json',dict(sims=APPROVED,completed=core.stamp()))


def verify_result(run, plan):
    core.validate_gadget(run)
    masses, counts = core.validate_hbt(run)
    core.validate_catalog(run,masses,counts,plan)
    return dict(new_ic_sha256=core.digest(run/'ics.hdf5'),
                catalog_sha256=core.digest(run/'subhalo_properties.hdf5'),
                validated=core.stamp(),snapshots=1001,hbt_snapshots=1001,catalog_rows=1001)


def directory_bytes(path):
    if path.is_symlink():
        return path.lstat().st_size
    if path.is_file():
        return path.stat().st_size
    total = 0
    for base, _, files in os.walk(path,followlinks=False):
        for name in files:
            total += (Path(base)/name).lstat().st_size
    return total


def prune_old(sim, plan, verification):
    run = ROOT/sim
    old = BACKUPS/sim
    if (old/'cleanup_receipt.json').exists():
        receipt = json.loads((old/'cleanup_receipt.json').read_text())
        if receipt['verification']['new_ic_sha256'] != verification['new_ic_sha256']:
            raise RuntimeError('Previous cleanup receipt refers to another IC')
        return receipt
    if old.is_symlink() or old.resolve().parent != BACKUPS.resolve() or old.name not in APPROVED:
        raise RuntimeError('Refusing cleanup outside the approved backup directory')
    if run.resolve().parent != ROOT.resolve() or run.is_symlink():
        raise RuntimeError('Unexpected publication path')
    verify_old(sim,plan,old)
    if core.digest(run/'ics.hdf5') != verification['new_ic_sha256']:
        raise RuntimeError('Published IC changed before old-result cleanup')
    if core.digest(run/'subhalo_properties.hdf5') != verification['catalog_sha256']:
        raise RuntimeError('Published catalog changed before old-result cleanup')
    for srcname, bakname in BAK_NAMES.items():
        src = old/srcname
        if not src.is_file() or src.is_symlink():
            raise RuntimeError(f'Missing original IC/check backup: {src}')
        bak = run/bakname
        if bak.exists():
            if core.digest(bak) != core.digest(src):
                raise RuntimeError(f'Existing bak file differs: {bak}')
        else:
            os.link(src,bak)
    # These artifacts are copies of the erroneous run, explicitly approved for deletion.
    # Keep original ICs/checks/config metadata; remove snapshots, HBT, catalogs and caches.
    removed = []
    for path in sorted(old.iterdir()):
        if path.name in KEEP_OLD or '_bak' in path.name:
            continue
        size = directory_bytes(path)
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(dict(name=path.name,bytes=size))
    receipt = dict(sim=sim,completed=core.stamp(),verification=verification,
                   removed=removed,removed_bytes=sum(x['bytes'] for x in removed),
                   retained=sorted(x.name for x in old.iterdir()),
                   bak_files={name:core.digest(run/name) for name in BAK_NAMES.values()})
    core.save(old/'cleanup_receipt.json',receipt)
    core.save(HERE/'completion'/f'{sim}.json',receipt)
    return receipt


def finish(sim, plan, run):
    core.state(sim,'ValidatingForPublication',work_dir=str(run))
    verification = verify_result(run,plan)
    if run != ROOT/sim:
        verify_old(sim,plan)
        archived = BACKUPS/sim
        if archived.exists():
            raise RuntimeError(f'Backup destination already exists: {archived}')
        # tt.conf has always retained its original final paths; only the temporary
        # tt.runtime.conf used staged paths, recorded in ic_provenance.json.
        os.rename(ROOT/sim,archived)
        try:
            os.rename(run,ROOT/sim)
        except BaseException:
            os.rename(archived,ROOT/sim)
            raise
        (ROOT/sim/'tt.runtime.conf').unlink()
    receipt = prune_old(sim,plan,verification)
    core.state(sim,'Completed',catalog=str(ROOT/sim/'subhalo_properties.hdf5'),
               catalog_sha256=verification['catalog_sha256'],
               old_results_deleted=True,removed_bytes=receipt['removed_bytes'],
               bak_files=list(BAK_NAMES.values()))
    core.registry_status({sim},'Completed')
    receipts = [HERE/'completion'/f'{name}.json' for name in APPROVED]
    if all(path.exists() for path in receipts):
        records = {name:json.loads(path.read_text()) for name,path in zip(APPROVED,receipts)}
        core.save(HERE/'selected_completed.json',dict(
            completed=core.stamp(),sims=APPROVED,all_published=True,old_outputs_deleted=True,
            removed_bytes=sum(r['removed_bytes'] for r in records.values()),records=records))


def run_one(sim,plan,resume=False):
    if sim not in APPROVED or (sim=='Sim_0032' and not resume):
        raise RuntimeError('Use resume for the already-integrated Sim_0032')
    ready = json.loads((HERE/'selected_prepared.json').read_text())
    if sim not in ready['sims']:
        raise RuntimeError('Simulation has not been prepared')
    run = ROOT/sim if sim=='Sim_0032' else WORK/sim
    verify_old(sim,plan,BACKUPS/sim if sim=='Sim_0032' else None)
    provenance = json.loads((run/'ic_provenance.json').read_text())
    if core.digest(run/'ics.hdf5') != provenance['new_ic_sha256']:
        raise RuntimeError('Prepared IC changed')
    has_snapshots = any((run/'snapshots').iterdir())
    if not resume and (has_snapshots or any((run/'subcat').iterdir())):
        raise RuntimeError('Refusing to overwrite existing staged output')
    p = json.loads((run/'params.json').read_text())
    core.disk_check(particles=p['N_dm_actual']+p['N_star_actual'])
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env['PATH'] = str(Path(core.MPI).parent)+':'+env.get('PATH','')
    if has_snapshots:
        print(core.stamp(),'Resuming from existing Gadget snapshots',sim,flush=True)
    elif resume:
        raise RuntimeError('No Gadget snapshots available to resume')
    else:
        core.state(sim,'GadgetRunning',job_id=env.get('SLURM_JOB_ID'),work_dir=str(run))
        core.registry_status({sim},'GadgetRunning')
        core.run_logged([core.MPI,'-np',os.environ.get('TT_RANKS','64'),core.GADGET,'param.txt'],run,run/'gadget.log',env)
    core.validate_gadget(run)
    hbt_complete = all((run/'subcat'/f'SubSnap_{i:03d}.hdf5').exists() for i in range(1001))
    if not hbt_complete:
        core.state(sim,'HBTRunning',job_id=env.get('SLURM_JOB_ID'),work_dir=str(run))
        core.registry_status({sim},'HBTRunning')
        hbt_config = 'tt.conf' if sim=='Sim_0032' else 'tt.runtime.conf'
        core.run_logged([core.HBT,hbt_config],run,run/'hbt.log',env)
    core.validate_hbt(run)
    if not (run/'subhalo_properties.hdf5').exists():
        core.state(sim,'CatalogRunning',job_id=env.get('SLURM_JOB_ID'),work_dir=str(run))
        core.registry_status({sim},'CatalogRunning')
        base = ROOT if sim=='Sim_0032' else WORK
        core.run_logged([core.PYTHON,HERE/'sources/extract_subhalo_properties.py',sim,'--base_dir',base],
                        run,run/'catalog.log',env)
    finish(sim,plan,run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','run','resume','finalize'])
    parser.add_argument('sim',nargs='?')
    args = parser.parse_args()
    plan = load_plan()
    try:
        if args.phase=='prepare':
            prepare(plan)
        elif args.phase=='finalize':
            if args.sim!='Sim_0032':
                raise RuntimeError('Only the already-running Sim_0032 needs a separate finalizer')
            status = json.loads((HERE/'status/Sim_0032.json').read_text())
            if status['phase']!='Completed':
                raise RuntimeError('Sim_0032 pipeline has not completed successfully')
            finish(args.sim,plan,ROOT/args.sim)
        else:
            run_one(args.sim,plan,resume=args.phase=='resume')
    except BaseException as exc:
        core.state(args.sim or 'SELECTED_PREPARE','Failed',error=str(exc),traceback=traceback.format_exc())
        if args.sim:
            core.registry_status({args.sim},'RerunFailed')
        raise


if __name__=='__main__':
    main()
