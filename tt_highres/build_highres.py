"""
Build high-resolution (N_target = 1e7) convergence-test ICs.

Adapted from tt/step2_build_sims.py.  Differences vs the fiducial (tt) build:
  * N_target_M200 = 1e7   (fiducial: 1e6)
  * softening is re-scaled:  eps = 0.003 * r_{-2} * (N_target / 1e6)^(-1/3)
    (fiducial used eps = 0.003 * r_{-2}).  This keeps the physical role of the
    softening fixed as N grows, per eps ∝ N^{-1/3}.
  * Folder names are kept IDENTICAL to the fiducial tt/ run (Sim_XXXX) so highres
    and fiducial runs correspond one-to-one for the convergence analysis.
  * Only the sampled subset listed in sim_registry_highres.csv is built.
  * Incremental: a sim whose directory already exists is skipped, so you can
    build/add runs a few at a time.

Usage:
  python build_highres.py                 # build every row in the registry
  python build_highres.py Sim_0353        # build only these IDs
  python build_highres.py --tag pivot     # build only rows with this tag
  python build_highres.py --list          # just print what would be built
Run with the agama-enabled python, e.g.
  python build_highres.py Sim_0353
"""
import os
import sys
import stat
import argparse
import pandas as pd

# owner-only for everything this script creates
os.umask(0o077)

from IC_generate import SubhaloFactory

# --- Global config ---
BASE_OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTRY        = os.path.join(BASE_OUTPUT_DIR, "sim_registry_highres.csv")

HOST_M200 = 100.0   # 1e12 Msun
HOST_C    = 10.0

# --- Resolution / softening ---
N_TARGET      = int(1e7)     # highres target particle count inside R200
N_TARGET_REF  = int(1e6)     # fiducial (tt) reference
SOFT_BASE     = 0.003        # fiducial: eps = 0.003 * r_{-2}
SOFT_SCALE    = (float(N_TARGET) / float(N_TARGET_REF)) ** (-1.0 / 3.0)  # eps ∝ N^{-1/3}


def update_gadget_param(template_path, output_path, softening_length, output_dir_name="snapshots"):
    with open(template_path, 'r') as f:
        lines = f.readlines()
    with open(output_path, 'w') as f:
        for line in lines:
            if line.strip().startswith("OutputDir"):
                f.write(f"OutputDir           {output_dir_name}\n")
            elif "SofteningComovingClass0" in line:
                f.write(f"SofteningComovingClass0     {softening_length:.6f}\n")
            elif "SofteningComovingClass3" in line:
                f.write(f"SofteningComovingClass3     {softening_length:.6f}\n")
            elif "SofteningMaxPhysClass0" in line:
                f.write(f"SofteningMaxPhysClass0      {softening_length:.6f}\n")
            elif "SofteningMaxPhysClass3" in line:
                f.write(f"SofteningMaxPhysClass3      {softening_length:.6f}\n")
            else:
                f.write(line)


def update_hbt_conf(template_path, output_path, run_dir_abs, softening_length):
    snapshot_path = os.path.join(run_dir_abs, "snapshots")
    subhalo_path  = os.path.join(run_dir_abs, "subcat")
    with open(template_path, 'r') as f:
        lines = f.readlines()
    with open(output_path, 'w') as f:
        for line in lines:
            if line.strip().startswith("SnapshotPath"):
                f.write(f"SnapshotPath  {snapshot_path}\n")
            elif line.strip().startswith("SubhaloPath"):
                f.write(f"SubhaloPath   {subhalo_path}\n")
            elif line.strip().startswith("HaloPath"):
                f.write(f"HaloPath      {subhalo_path}\n")
            elif line.strip().startswith("SofteningHalo"):
                f.write(f"SofteningHalo {softening_length:.6f}\n")
            else:
                f.write(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="Sim IDs to build (default: all in registry)")
    ap.add_argument("--tag", type=str, default=None, help="build only rows with this tag")
    ap.add_argument("--list", action="store_true", help="print the build plan and exit")
    args = ap.parse_args()

    df = pd.read_csv(REGISTRY)
    if args.tag:
        df = df[df["tag"] == args.tag]
    if args.ids:
        df = df[df["ID"].isin(args.ids)]

    print(f"N_target = {N_TARGET:.0e}  (fiducial {N_TARGET_REF:.0e})")
    print(f"softening = {SOFT_BASE} * r_-2 * (N/1e6)^(-1/3) = {SOFT_BASE} * r_-2 * {SOFT_SCALE:.5f}")
    print(f"{len(df)} simulation(s) selected.\n")

    templ_param = os.path.join(BASE_OUTPUT_DIR, "param.txt")
    templ_conf  = os.path.join(BASE_OUTPUT_DIR, "tt.conf")

    for index, row in df.iterrows():
        sim_id = str(row['ID']).strip()
        run_dir     = os.path.join(BASE_OUTPUT_DIR, sim_id)
        run_dir_abs = os.path.abspath(run_dir)

        tag = row.get('tag', '')
        if os.path.exists(run_dir):
            print(f"[skip] {sim_id} ({tag}) already exists.")
            continue
        if args.list:
            print(f"[plan] {sim_id} ({tag})  c2={row['c_2']} s001={row['s_001']} "
                  f"f*={row['f_star']} Re/Rv={row['Re_Rvir']} n={row['n_sersic']} Rperi={row['R_peri']}")
            continue

        print(f"\n================ Building {sim_id} ({tag}) ================")
        M_code = 10 ** (row['logM'] - 10.0)
        sim_params = {
            'M200': M_code,
            'c2': row['c_2'],
            's_001': row['s_001'],
            'outer_slope': 3.5,
            'f_star': row['f_star'],
            'Re_Rvir': row['Re_Rvir'],
            'n_sersic': row['n_sersic'],
            'N_target_M200': N_TARGET,
            'Host_M200': HOST_M200,
            'Host_c': HOST_C,
            'R_apo': row['R_apo'],
            'R_peri': row['R_peri'],
            'redshift': row['redshift'],
        }
        try:
            factory = SubhaloFactory(run_dir, sim_params)
            dm_data, star_data = factory.generate_particles()
            factory.check_profile(dm_data, star_data)
            factory.create_gadget_ic(dm_data, star_data)

            if factory.r_minus_2 is None:
                print("  Warning: r_minus_2 is None. Using fallback Rvir/c2.")
                r_minus_2 = factory.r200 / row['c_2']
            else:
                r_minus_2 = factory.r_minus_2

            softening = SOFT_BASE * r_minus_2 * SOFT_SCALE
            softening_fiducial = SOFT_BASE * r_minus_2
            print(f"  r_-2 = {r_minus_2:.4f} kpc")
            print(f"  Softening (highres) = {softening:.6f} kpc "
                  f"(fiducial was {softening_fiducial:.6f}, ratio {SOFT_SCALE:.4f})")

            os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)
            os.makedirs(os.path.join(run_dir, "subcat"), exist_ok=True)

            update_gadget_param(templ_param, os.path.join(run_dir, "param.txt"), softening)
            update_hbt_conf(templ_conf, os.path.join(run_dir, "tt.conf"), run_dir_abs, softening)

            # stamp resolution/softening into params.json for provenance
            factory.params['softening_highres'] = softening
            factory.params['softening_fiducial'] = softening_fiducial
            factory.params['soft_scale_N'] = SOFT_SCALE
            import json
            with open(os.path.join(run_dir, "params.json"), "w") as jf:
                json.dump(factory.params, jf, indent=4)

            print(f"  OK: {sim_id} built.")
        except Exception as e:
            print(f"  ERROR building {sim_id}: {e}")
            import traceback; traceback.print_exc()
            continue

    print("\nDone.")


if __name__ == "__main__":
    main()
