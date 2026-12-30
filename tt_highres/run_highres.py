"""
Orchestrator for the high-resolution (N=1e7) convergence runs.

Scheduling model (matches the intended workflow):
  * Gadget4 runs ONE simulation at a time on 64 MPI ranks (sequential), so we
    never oversubscribe the shared 192-core server.
  * The moment a Gadget run finishes, its post-processing chain
        HBT (single thread)  ->  extract_subhalo_properties.py
    is launched in the BACKGROUND and runs CONCURRENTLY with the next sim's
    Gadget.  HBT is single-threaded, so it overlaps cheaply with the next
    64-core Gadget job.
  * Gadget completion is detected by the FINAL snapshot file
    (snapshots/snap_1000.hdf5, Time=TimeMax=20).  Gadget4 prints
    "endrun called ... bye!" at normal completion (NOT "end of run"), so we do
    NOT key off a log string.  If a run stopped early (TimeLimitCPU hit, kill,
    crash) but wrote restart files, it is automatically resumed with
    `Gadget4 param.txt 1` until the final snapshot appears.

A sim is skipped if it is already complete:
  - Gadget done       : snapshots/snap_1000.hdf5 exists
  - HBT done          : subcat/SubSnap_1000.hdf5 exists
  - extract done      : subhalo_properties.hdf5 exists

Usage:
  python run_highres.py                 # all built sims, registry order
  python run_highres.py Sim_0353 Sim_0357                               # only these
  python run_highres.py --order pivot,cusp,core,reff,nsersic,Nstar      # by tag priority
  python run_highres.py --dry-run
"""
import os
import sys
from shlex import quote
import time
import argparse
import threading
import subprocess
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

_print_lock = threading.Lock()
_post_lock = threading.Lock()

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
REGISTRY   = os.path.join(BASE_DIR, "sim_registry_highres.csv")
GADGET     = os.path.join(BASE_DIR, "Gadget4")
HBT        = os.environ.get("TT_HBT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../HBTplus_tt/HBT")))
EXTRACT    = os.path.join(BASE_DIR, "extract_subhalo_properties.py")
NP_GADGET = int(os.environ.get("TT_RANKS", "64"))                        # MPI ranks per Gadget run
LOGDIR     = os.path.join(BASE_DIR, "logs")

# Inherit the MPI and shared library environment of the calling shell.
def log(msg):
    with _print_lock:
        print(f"[{datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


# Simulation is complete when the FINAL snapshot (Time=TimeMax=20, at
# TimeBetSnapshot=0.02 -> index 1000) has been written.  NOTE: Gadget4 prints
# "endrun called ... bye!" at normal completion, NOT "end of run" -- relying on
# that wrong string previously caused an endless restart-resume loop, so we key
# off the final snapshot file instead (also what HBT's MaxSnapshotIndex expects).
FINAL_SNAP = "snap_1000.hdf5"

def gadget_done(sim_dir):
    return os.path.exists(os.path.join(sim_dir, "snapshots", FINAL_SNAP))


def has_restart(sim_dir):
    # Gadget4 writes restart files under OutputDir/restartfiles/
    rd = os.path.join(sim_dir, "snapshots", "restartfiles")
    return os.path.isdir(rd) and len(os.listdir(rd)) > 0


def hbt_done(sim_dir):
    return os.path.exists(os.path.join(sim_dir, "subcat", "SubSnap_1000.hdf5"))


def extract_done(sim_dir):
    return os.path.exists(os.path.join(sim_dir, "subhalo_properties.hdf5"))


def run_gadget(sim_id, sim_dir, max_resumes=20):
    """Run (and auto-resume) Gadget until gadget.log shows 'end of run'."""
    if gadget_done(sim_dir):
        log(f"{sim_id}: Gadget already complete, skipping.")
        return True
    attempt = 0
    while attempt <= max_resumes:
        resume = has_restart(sim_dir)
        flag = " 1" if resume else ""
        mode = "RESUME" if resume else "START"
        log(f"{sim_id}: Gadget {mode} (attempt {attempt}) on {NP_GADGET} ranks ...")
        with open(os.path.join(sim_dir, "gadget.log"), "a") as glog:
            glog.write(f"\n===== {mode} {datetime.now()} =====\n"); glog.flush()
            rc = subprocess.run(
                f"mpirun -np {NP_GADGET} {quote(GADGET)} param.txt{flag}",
                shell=True, executable="/bin/bash", cwd=sim_dir,
                stdout=glog, stderr=subprocess.STDOUT
            ).returncode
        if gadget_done(sim_dir):
            log(f"{sim_id}: Gadget FINISHED (final snapshot written).")
            return True
        if not has_restart(sim_dir):
            log(f"{sim_id}: Gadget exited rc={rc} with no restart files and no final snapshot -> FAILED.")
            return False
        log(f"{sim_id}: Gadget stopped (rc={rc}); restart files present, will resume.")
        attempt += 1
        time.sleep(2)
    log(f"{sim_id}: exceeded max_resumes -> giving up.")
    return False


def launch_post(sim_id, sim_dir):
    """Launch HBT->extract as a detached background chain. Returns Popen or None."""
    steps = []
    if not hbt_done(sim_dir):
        steps.append(f"OMP_NUM_THREADS=1 {quote(HBT)} tt.conf > hbt.log 2>&1")
    if not extract_done(sim_dir):
        steps.append(f"{quote(EXTRACT_PY)} {quote(EXTRACT)} {quote(sim_id)} --base_dir {quote(BASE_DIR)} > extract.log 2>&1")
    if not steps:
        log(f"{sim_id}: HBT+extract already done, no post-processing needed.")
        return None
    chain = " && ".join(steps)
    log(f"{sim_id}: launching background post-processing (HBT+extract).")
    return subprocess.Popen(chain, shell=True, executable="/bin/bash", cwd=sim_dir)


def process_sim(sim_id, bg):
    """Run Gadget (blocking, with resume) then fire off HBT+extract in background.
    HBT+extract do NOT hold the Gadget slot. `bg` is a shared list of (sim_id, Popen)."""
    sim_dir = os.path.join(BASE_DIR, sim_id)
    ok = run_gadget(sim_id, sim_dir)
    if not ok:
        log(f"{sim_id}: SKIPPING post-processing because Gadget did not complete.")
        return
    p = launch_post(sim_id, sim_dir)
    if p is not None:
        with _post_lock:
            bg.append((sim_id, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="Sim IDs to run (default: all built sims)")
    ap.add_argument("--order", type=str, default=None,
                    help="comma-separated tag priority, e.g. pivot,cusp,core,reff,nsersic,Nstar")
    ap.add_argument("--max-gadget", type=int, default=1,
                    help="how many Gadget runs may execute concurrently (each uses "
                         f"{NP_GADGET} MPI ranks). e.g. 2 -> 128 cores.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(REGISTRY)
    df["_built"] = df["ID"].apply(lambda s: os.path.exists(os.path.join(BASE_DIR, s, "ics.hdf5")))

    if args.ids:
        df = df[df["ID"].isin(args.ids)]
    if args.order:
        pri = {t: i for i, t in enumerate(args.order.split(","))}
        df = df.assign(_p=df["tag"].map(lambda t: pri.get(t, 999))).sort_values(["_p", "ID"])

    todo = df[df["_built"]]["ID"].tolist()
    not_built = df[~df["_built"]]["ID"].tolist()
    if not_built:
        log(f"NOTE: not yet built (skipping): {not_built}")
    if not todo:
        log("Nothing to run (no built sims match selection). Run build_highres.py first.")
        return

    log(f"Will run {len(todo)} sim(s) with max {args.max_gadget} concurrent Gadget "
        f"({args.max_gadget * NP_GADGET} cores): {todo}")
    if args.dry_run:
        return

    bg = []   # shared (sim_id, Popen) for background HBT+extract chains
    with ThreadPoolExecutor(max_workers=max(1, args.max_gadget)) as pool:
        for sim_id in todo:
            pool.submit(process_sim, sim_id, bg)
    # pool context exit waits for all Gadget (+launch) workers to finish

    log("All Gadget runs done. Waiting for background HBT+extract to finish ...")
    for sim_id, p in bg:
        p.wait()
        log(f"{sim_id}: post-processing finished (rc={p.returncode}).")
    log("ALL DONE.")


if __name__ == "__main__":
    main()
