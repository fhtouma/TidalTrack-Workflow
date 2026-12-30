#!/usr/bin/env python3
"""Plot original candidate ICs and report outer stellar mass fractions.

This report is for review, not an automatic decision to rerun candidates.
The primary boundary encloses 99.99% of the analytic Sersic stellar mass.
"""
import csv
import json
from pathlib import Path

import agama
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from audit_ics import sersic_reference

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
Q_LEVELS = (1e-2, 1e-3, 1e-4, 1e-6)
PRIMARY_Q = 1e-4


def original_dir(sim):
    archived = HERE/'backups'/sim
    return archived if archived.exists() else ROOT/sim


def load(sim):
    path = original_dir(sim)
    p = json.loads((path/'params.json').read_text())
    rho_c = 2.775e-8*.7**2*(.3*(1+p.get('redshift',0))**3+.7)
    r200 = (p['M200']/(200*rho_c*4*np.pi/3))**(1/3)
    re = r200*p['Re_Rvir']
    with h5py.File(path/'ics.hdf5','r') as f:
        pos = f['PartType4/Coordinates'][:].astype(float)-[0,p['R_apo'],0]
        masses = f['PartType4/Masses'][:].astype(float)
    radius = np.linalg.norm(pos, axis=1)
    raw = np.load(path/'particles_raw.npy', mmap_mode='r')[-p['N_star_actual']:]
    raw_r = np.linalg.norm(raw[:,:3], axis=1)
    return p, re, radius, masses, raw_r, np.asarray(raw[:,6])


def measure(sim, refs):
    p, re, r, m, raw_r, raw_m = load(sim)
    grid, survival = refs[p['n_sersic']]
    tail200 = float(np.interp(200/re, grid, survival))
    row = dict(sim=sim,n_sersic=p['n_sersic'],Re_Rvir=p['Re_Rvir'],f_star=p['f_star'],
               c2=p['c2'],s_001=p['s_001'],R_peri=p['R_peri'],Re_kpc=re,
               N_star_IC=len(r),N_star_raw=len(raw_r),
               N_pruned=int(np.sum(raw_r>=200)),
               pruned_mass_percent=float(100*raw_m[raw_r>=200].sum()/raw_m.sum()),
               old_source=str(original_dir(sim)))
    for q in Q_LEVELS:
        cut = re*float(np.interp(q, survival[::-1], grid[::-1]))
        expected_ic = float(np.clip((q-tail200)/(1-tail200),0,1))
        k = int(np.sum(r>cut)); raw_k = int(np.sum(raw_r>cut))
        fraction = float(m[r>cut].sum()/m.sum())
        raw_fraction = float(raw_m[raw_r>cut].sum()/raw_m.sum())
        label = f'{q:.0e}'
        row['r_cut_kpc_q'+label] = cut
        row['N_outer_IC_q'+label] = k
        row['outer_mass_percent_IC_q'+label] = 100*fraction
        row['expected_mass_percent_IC_q'+label] = 100*expected_ic
        row['excess_percent_points_IC_q'+label] = 100*max(0,fraction-expected_ic)
        row['N_outer_raw_q'+label] = raw_k
        row['outer_mass_percent_raw_q'+label] = 100*raw_fraction
    row['outer_mass_percent'] = row['outer_mass_percent_IC_q1e-04']
    row['excess_percent_points'] = row['excess_percent_points_IC_q1e-04']
    row['outer_N'] = row['N_outer_IC_q1e-04']
    row['r_cut_kpc'] = row['r_cut_kpc_q1e-04']
    return row


def profile(ax, row, data, compact=False):
    p,re,r,m,raw_r,raw_m = data
    rmin = min(.005,.02*re)
    rmax = max(50.,float(raw_r.max())*1.15)
    bins = np.unique(np.r_[np.geomspace(rmin,rmax,64),200.])
    bins = bins[bins<=rmax]
    centers = np.sqrt(bins[1:]*bins[:-1])
    vol = 4*np.pi/3*np.diff(bins**3)
    hist,_ = np.histogram(r,bins,weights=m)
    counts,_ = np.histogram(r,bins)
    good = counts>0
    ax.loglog(centers[good],hist[good]/vol[good],'o',color='#cb4335',ms=3 if compact else 4,
              label='Original executed IC')
    pruned = raw_r>=200
    if pruned.any():
        h,_ = np.histogram(raw_r[pruned],bins,weights=raw_m[pruned])
        good_p = h>0
        ax.loglog(centers[good_p],h[good_p]/vol[good_p],'^',mfc='none',mec='#d48a10',
                  ms=4 if compact else 6,label='Raw particles pruned at 200 kpc')
    rg = np.geomspace(rmin,rmax,700)
    density = agama.Density(type='Sersic',mass=p['M200']*p['f_star'],scaleRadius=re,
                           sersicIndex=p['n_sersic'])
    rho = density.density(np.column_stack([rg,rg*0,rg*0]))
    ax.loglog(rg,rho,color='k',lw=1.3,label='Analytic Sersic target')
    ax.axvspan(row['r_cut_kpc'],rmax,color='#e9c46a',alpha=.14)
    ax.axvline(row['r_cut_kpc'],color='#a97700',ls='--',lw=1,label=r'$r_{99.99}$')
    if rmax>200:
        ax.axvline(200,color='.5',ls=':',lw=1,label='IC pruning radius')
    upper = max(float(rho[0])*4,float((hist[good]/vol[good]).max())*2)
    ax.set(xlim=(rmin,rmax),ylim=(1e-16,upper),xlabel='r [kpc]',
           ylabel=r'$\rho_\star\ [10^{10} M_\odot\,\mathrm{kpc}^{-3}]$')
    ax.grid(which='major',alpha=.15)
    ax.set_title(f'{row["sim"]}   n={p["n_sersic"]}, Re/R200={p["Re_Rvir"]}\n'
                 f'Outer: {row["outer_mass_percent"]:.4f}% '
                 f'({row["outer_N"]}/{row["N_star_IC"]} stars)',fontsize=9 if compact else 12)
    if compact:
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)


def fraction_plot(ax,row,data,refs):
    p,re,r,m,raw_r,raw_m = data
    rg = np.geomspace(min(.005,.02*re),max(50,float(raw_r.max())*1.15),800)
    grid,tail = refs[p['n_sersic']]
    expected = np.interp(rg/re,grid,tail)
    tail200 = float(np.interp(200/re,grid,tail))
    expected = np.clip((expected-tail200)/(1-tail200),0,1)
    ax.semilogx(rg,100*expected,'k-',lw=1.5,label='Target remaining mass')
    for rr,mm,col,style,label in [(r,m,'#cb4335','-','Original IC'),
                                (raw_r,raw_m,'#d48a10',':','Raw before pruning')]:
        order=np.argsort(rr);rs=rr[order];cum=np.r_[0,np.cumsum(mm[order])]
        frac=1-cum[np.searchsorted(rs,rg,side='right')]/cum[-1]
        ax.semilogx(rg,100*np.clip(frac,0,1),color=col,ls=style,lw=1.3,label=label)
    ax.axvline(row['r_cut_kpc'],color='#a97700',ls='--',lw=1)
    ax.plot([row['r_cut_kpc']],[row['outer_mass_percent']],'o',color='#cb4335')
    ax.set(xlim=(rg[0],rg[-1]),ylim=(-1,101),xlabel='r [kpc]',ylabel='Stellar mass outside r [%]')
    ax.grid(alpha=.15)
    ax.set_title('Mass fraction shows the size of the effect',fontsize=12)
    ax.text(.04,.56,f'Boundary: r99.99 = {row["r_cut_kpc"]:.3f} kpc\n'
            f'IC outer mass: {row["outer_mass_percent"]:.4f}%\n'
            f'Target outer mass: {row["expected_mass_percent_IC_q1e-04"]:.4f}%\n'
            f'Excess estimate: {row["excess_percent_points"]:.4f} percentage points\n'
            f'Raw pruned: {row["N_pruned"]} stars ({row["pruned_mass_percent"]:.4f}%)',
            transform=ax.transAxes,fontsize=9,va='top',bbox=dict(facecolor='white',alpha=.9,edgecolor='.85'))
    ax.legend(fontsize=8,loc='upper right')


def write_summary(rows):
    text = "# Stellar density review\n\n"
    text += "Outer mass is measured beyond the analytic 99.99% enclosed-mass radius.\n\n"
    text += "| Run | Outer mass (%) | Profile |\n|---|---:|---|\n"
    for row in rows:
        sim = row['sim']
        text += f"| {sim} | {row['outer_mass_percent']:.5f} | [plot](density_profiles/{sim}.png) |\n"
    (HERE/'density_review.md').write_text(text)


def main():
    summary=json.loads((HERE/'summary_before.json').read_text())
    candidates=set(summary['sims'])
    refs={n:sersic_reference(n) for n in [.5,1.,2.5,4.]}
    all_rows=[]
    with (HERE/'audit_before.csv').open() as f:
        for record in csv.DictReader(f):
            all_rows.append(measure(record['sim'],refs))
    rows=sorted((r for r in all_rows if r['sim'] in candidates),
                key=lambda r:r['outer_mass_percent'],reverse=True)
    for filename,data in [('outer_component_fractions.csv',rows),('outer_fractions_all.csv',all_rows)]:
        with (HERE/filename).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(data)
    write_summary(rows)
    if not rows:
        return
    (HERE/'density_profiles').mkdir(exist_ok=True)
    with PdfPages(HERE/'density_details.pdf') as pdf:
        for i,row in enumerate(rows,1):
            data=load(row['sim'])
            fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
            profile(axes[0],row,data)
            fraction_plot(axes[1],row,data,refs)
            axes[0].legend(fontsize=7,loc='lower left')
            fig.suptitle(f'Candidate review {i}/{len(rows)}', fontsize=11)
            fig.savefig(HERE/'density_profiles'/f'{row["sim"]}.png',dpi=145)
            pdf.savefig(fig);plt.close(fig)
            if i%10==0:print(f'Plotted {i}/{len(rows)}',flush=True)
    with PdfPages(HERE/'density_overview.pdf') as pdf:
        for start in range(0,len(rows),6):
            fig,axes=plt.subplots(3,2,figsize=(11.7,14.4),layout='constrained')
            for ax,row in zip(axes.flat,rows[start:start+6]):
                profile(ax,row,load(row['sim']),compact=True)
            for ax in list(axes.flat)[len(rows[start:start+6]):]:ax.axis('off')
            fig.suptitle(f'Original candidate density profiles, ranked by outer mass fraction\n'
                         f'Outer boundary: target r99.99 (expected 0.01%); '
                         f'cases {start+1}-{min(start+6,len(rows))}/{len(rows)}',fontsize=12)
            pdf.savefig(fig);plt.close(fig)
    print('Saved',len(rows),'density plots and fraction tables',flush=True)
    for row in rows[:12]:
        print(row['sim'],row['outer_N'],f'{row["outer_mass_percent"]:.5f}%',flush=True)


if __name__=='__main__':
    main()
