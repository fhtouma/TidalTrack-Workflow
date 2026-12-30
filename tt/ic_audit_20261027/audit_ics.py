#!/usr/bin/env python3
"""Audit actual stellar ICs against deprojected Sersic density, including pruning.

Uses the generator's units, origin (0,R_apo,0), and 200 kpc pruning.
Four binomial tail tests each on IC and raw stars; family alpha=0.001.
Also reports KS distance, raw-particle tails, mass/ID/header integrity.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import agama
import h5py
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import binom, kstest

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
TAIL_LEVELS = (1e-4, 1e-6, 1e-8, 1e-12)


def sersic_reference(n):
    r = np.geomspace(1e-7, 1e5, 40000)
    density = agama.Density(type='Sersic', mass=1., scaleRadius=1., sersicIndex=n)
    rho = density.density(np.column_stack((r, r*0, r*0)))
    tail = -cumulative_trapezoid((4*np.pi*r*r*rho)[::-1], r[::-1], initial=0)[::-1]
    tail /= tail[0]
    return r, tail


def audit_one(d, refs, alpha):
    p = json.loads((d/'params.json').read_text())
    rho_c = 2.775e-8 * .7**2 * (.3*(1+p.get('redshift', 0))**3+.7)
    r200 = (p['M200']/(200*rho_c*4*np.pi/3))**(1/3)
    re = r200*p['Re_Rvir']
    grid, tail = refs[p['n_sersic']]
    tail_at_prune = np.interp(200/re, grid, tail)
    row = dict(sim=d.name, n_sersic=p['n_sersic'], Re_Rvir=p['Re_Rvir'],
               f_star=p['f_star'], c2=p['c2'], s_001=p['s_001'], Re_kpc=re,
               ic_mtime=(d/'ics.hdf5').stat().st_mtime)
    errors = []
    with h5py.File(d/'ics.hdf5', 'r') as f:
        counts = np.zeros(6, dtype=np.int64)
        for key in f:
            if not key.startswith('PartType'):
                continue
            g = f[key]; counts[int(key[8:])] = len(g['Coordinates'])
            mass = g['Masses'][:]
            if not np.allclose(mass, p['M200']/p['N_target_M200'], rtol=1e-5):
                errors.append(key+':particle_mass')
            ids = g['ParticleIDs'][:]
            if len(np.unique(ids)) != len(ids):
                errors.append(key+':duplicate_ID')
            if not np.isfinite(g['Velocities'][:]).all():
                errors.append(key+':nonfinite_velocity')
        if not np.array_equal(counts, f['Header'].attrs['NumPart_Total']):
            errors.append('header_counts')
        pos = f['PartType4/Coordinates'][:].astype(float) - [0, p['R_apo'], 0]
        if not np.isfinite(pos).all():
            errors.append('nonfinite_position')
        r = np.linalg.norm(pos, axis=1)/re
        row['N_star'] = len(r)
        row['N_dm'] = int(counts[1])
        row['rmax_over_Re'] = float(r.max())
        row['N_beyond_5Re'] = int(np.sum(r>5))
        row['r50_over_Re'], row['r99_over_Re'] = np.quantile(r, [.5, .99])
        cdf = lambda x: np.clip((1-np.interp(x, grid, tail))/(1-tail_at_prune), 0, 1)
        ks = kstest(r, cdf)
        row['KS_D'], row['KS_p'] = float(ks.statistic), float(ks.pvalue)
        tail_flags = []
        for q in TAIL_LEVELS:
            threshold = float(np.interp(tail_at_prune+q*(1-tail_at_prune), tail[::-1], grid[::-1]))
            count = int(np.sum(r > threshold))
            prob = float(binom.sf(count-1, len(r), q))
            label = f'{q:.0e}'
            row['r_tail_'+label] = threshold
            row['N_tail_'+label] = count
            row['p_tail_'+label] = prob
            if prob < alpha:
                tail_flags.append(label)
        raw = np.load(d/'particles_raw.npy', mmap_mode='r')
        ns = p['N_star_actual']
        raw_r = np.linalg.norm(raw[-ns:, :3], axis=1)/re
        row['raw_rmax_over_Re'] = float(raw_r.max())
        row['raw_N_beyond_5Re'] = int(np.sum(raw_r>5))
        row['raw_N_pruned'] = int(np.sum(raw_r*re>=200))
        if ns-row['raw_N_pruned'] != len(r):
            errors.append('raw_IC_star_count_mismatch')
        raw_tail_flags = []
        for q in TAIL_LEVELS:
            threshold = float(np.interp(q, tail[::-1], grid[::-1]))
            count = int(np.sum(raw_r > threshold))
            prob = float(binom.sf(count-1, ns, q))
            label = f'{q:.0e}'
            row['raw_N_tail_'+label] = count
            row['raw_p_tail_'+label] = prob
            if prob < alpha:
                raw_tail_flags.append(label)
    row['tail_flags'] = ','.join(tail_flags)
    row['raw_tail_flags'] = ','.join(raw_tail_flags)
    row['integrity_errors'] = ','.join(errors)
    row['core_mismatch'] = bool(row['KS_D']>.05 and row['KS_p']<1e-8)
    row['anomalous'] = bool(tail_flags or raw_tail_flags or errors or row['core_mismatch'])
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sims', nargs='*')
    parser.add_argument('--label', default='before')
    args = parser.parse_args()
    dirs = [ROOT/s for s in args.sims] if args.sims else sorted(ROOT.glob('Sim_[0-9][0-9][0-9][0-9]'))
    refs = {n: sersic_reference(n) for n in [.5, 1., 2.5, 4.]}
    alpha = .001/(480*len(TAIL_LEVELS)*2)
    rows = []
    for i, d in enumerate(dirs, 1):
        row = audit_one(d, refs, alpha)
        rows.append(row)
        if row['anomalous']:
            print(d.name, 'n=', row['n_sersic'], 'Re/Rvir=', row['Re_Rvir'],
                  'tails=',row['tail_flags'], 'N>5Re=',row['N_beyond_5Re'],
                  'max/Re=', round(row['rmax_over_Re'], 2), 'errors=',row['integrity_errors'], flush=True)
        if i%40==0:
            print(f'Audited {i}/{len(dirs)}', flush=True)
    with (OUT/f'audit_{args.label}.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    selected = [r['sim'] for r in rows if r['anomalous']]
    report = dict(audited=len(rows), flagged=len(selected), sims=selected,
                  family_alpha=.001, individual_tail_alpha=alpha,
                  counts_by_n_and_Re={str(k):v for k,v in Counter((r['n_sersic'],r['Re_Rvir']) for r in rows if r['anomalous']).items()})
    (OUT/f'summary_{args.label}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
