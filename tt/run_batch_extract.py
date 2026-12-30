"""
Batch runner for extract_subhalo_properties.py.

Scans tt/ for Sim_xxxx directories where HBT has completed
(subcat/SubSnap_1000.hdf5 exists), skips those that already have
subhalo_properties.hdf5, and processes the rest with limited parallelism
to avoid overloading the server.
"""
import os
import sys
import subprocess
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT   = os.path.join(BASE_DIR, "extract_subhalo_properties.py")


def find_pending_sims(base_dir, skip_done):
    """Return list of sim_names that need processing."""
    pending = []
    for entry in sorted(os.listdir(base_dir)):
        if not entry.startswith("Sim_"):
            continue
        sim_dir = os.path.join(base_dir, entry)
        marker  = os.path.join(sim_dir, "subcat", "SubSnap_1000.hdf5")
        output  = os.path.join(sim_dir, "subhalo_properties.hdf5")
        if not os.path.exists(marker):
            continue  # HBT not finished
        if skip_done and os.path.exists(output):
            continue  # already extracted
        pending.append(entry)
    return pending


def run_one(sim_name):
    cmd = [sys.executable, SCRIPT, sim_name, "--base_dir", BASE_DIR]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return sim_name, True, result.stdout
    except subprocess.CalledProcessError as e:
        return sim_name, False, e.stderr


def main():
    parser = argparse.ArgumentParser(description="Batch extract subhalo properties for all completed HBT runs")
    parser.add_argument("--workers",   type=int, default=4,
                        help="Parallel worker processes (default: 4, keep low to avoid overload)")
    parser.add_argument("--no-skip",   action="store_true",
                        help="Re-run even if subhalo_properties.hdf5 already exists")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Print which sims would be processed without running")
    args = parser.parse_args()

    pending = find_pending_sims(BASE_DIR, skip_done=not args.no_skip)
    total   = len(pending)

    if total == 0:
        print("Nothing to do — all completed HBT runs already have subhalo_properties.hdf5.")
        return

    print(f"Found {total} simulation(s) to process (workers={args.workers}).")
    if args.dry_run:
        for s in pending:
            print(f"  {s}")
        return

    n_ok = n_fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, sim): sim for sim in pending}
        for fut in as_completed(futures):
            sim = futures[fut]
            try:
                sim_name, ok, output = fut.result()
                done = n_ok + n_fail + 1
                if ok:
                    n_ok += 1
                    # Print last line of stdout (the "-> Saved ..." summary)
                    last = output.strip().splitlines()[-1] if output.strip() else "done"
                    print(f"[{done}/{total}] OK   {sim_name}: {last}")
                else:
                    n_fail += 1
                    print(f"[{done}/{total}] FAIL {sim_name}")
                    # Print first error line to keep output concise
                    first_err = output.strip().splitlines()[0] if output.strip() else "(no stderr)"
                    print(f"       {first_err}")
            except Exception as exc:
                n_fail += 1
                print(f"[??/{total}] EXCEPTION {sim}: {exc}")

    print(f"\nDone. {n_ok} succeeded, {n_fail} failed out of {total}.")


if __name__ == "__main__":
    main()
