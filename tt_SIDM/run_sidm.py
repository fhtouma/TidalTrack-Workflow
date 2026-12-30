#!/usr/bin/env python3
"""Run GIZMO sequentially at 64 ranks; overlap completed HBT -> extract chains."""

import sys
import argparse
import csv
import fcntl
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import h5py

BASE_DIR = Path(__file__).resolve().parent
REGISTRY = BASE_DIR / "sim_registry_sidm.csv"
GIZMO = BASE_DIR / "GIZMO"
MPIEXEC = os.environ.get("TT_GIZMO_MPI", "mpirun")
HBT = Path(os.environ.get("TT_HBT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../HBTplus_tt/HBT"))))
EXTRACT = BASE_DIR / "extract_subhalo_properties.py"
EXTRACT_PY = Path(sys.executable)
NP_GIZMO = int(os.environ.get("TT_RANKS", "64"))
FINAL_SNAP = "snap_1000.hdf5"
LOG_DIR = BASE_DIR / "logs"


def log(message):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def read_registry():
    with REGISTRY.open(newline="") as handle:
        return list(csv.DictReader(handle))


def select_rows(rows, selectors, models):
    if selectors:
        wanted = set(selectors)
        rows = [row for row in rows if row["task_id"] in wanted or row["sim_id"] in wanted]
    if models:
        wanted_models = set(models)
        rows = [row for row in rows if row["model"] in wanted_models]
    return rows


def run_dir(row):
    return BASE_DIR / row["run_relpath"]


def gizmo_done(path):
    final = path / "snapshots" / FINAL_SNAP
    if not final.exists():
        return False
    try:
        with h5py.File(final, "r") as h5:
            return abs(float(h5["Header"].attrs["Time"]) - 20.0) < 1e-8
    except (OSError, KeyError, ValueError):
        return False


def restart_files(path):
    restart_dir = path / "snapshots" / "restartfiles"
    if not restart_dir.is_dir():
        return []
    return sorted(
        item for item in restart_dir.iterdir()
        if re.fullmatch(r"restart\.\d+", item.name)
    )


def has_complete_restart(path):
    files = restart_files(path)
    ranks = {int(item.name.split(".")[1]) for item in files}
    return ranks == set(range(NP_GIZMO))


def has_snapshots(path):
    return any((path / "snapshots").glob("snap_*.hdf5"))


def hbt_done(path):
    return (path / "subcat" / "SubSnap_1000.hdf5").exists()


def extract_done(path):
    return (path / "subhalo_properties.hdf5").exists()


def append_marker(handle, stage):
    handle.write(f"\n===== {stage} {datetime.now().isoformat(timespec='seconds')} =====\n")
    handle.flush()


def run_gizmo(row, max_resumes):
    task = row["task_id"]
    path = run_dir(row)
    if gizmo_done(path):
        log(f"{task}: GIZMO complete; skip")
        return True
    if has_snapshots(path) and not has_complete_restart(path):
        log(f"{task}: partial snapshots exist without a complete {NP_GIZMO}-rank restart set; refusing overwrite")
        return False
    for attempt in range(max_resumes + 1):
        resume = has_complete_restart(path)
        stage = "RESUME" if resume else "START"
        command = [str(MPIEXEC), "-np", str(NP_GIZMO), str(GIZMO), "param.txt"]
        if resume:
            command.append("1")
        log(f"{task}: GIZMO {stage}, attempt {attempt}, {NP_GIZMO} MPI ranks")
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = "1"
        with (path / "gizmo.log").open("a") as output:
            append_marker(output, f"GIZMO {stage}")
            result = subprocess.run(
                command, cwd=path, stdout=output, stderr=subprocess.STDOUT,
                check=False, env=environment,
            )
        if gizmo_done(path):
            log(f"{task}: GIZMO finished")
            return True
        if not has_complete_restart(path):
            log(f"{task}: GIZMO failed rc={result.returncode}; no complete restart set")
            return False
        log(f"{task}: GIZMO stopped rc={result.returncode}; complete restart set found")
        time.sleep(2)
    log(f"{task}: exceeded {max_resumes} resume attempts")
    return False


def run_logged(command, cwd, logfile, stage, environment=None):
    with logfile.open("a") as output:
        append_marker(output, stage)
        return subprocess.run(
            command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
            check=False, env=environment,
        ).returncode


def postprocess(row):
    task = row["task_id"]
    path = run_dir(row)
    if not hbt_done(path):
        log(f"{task}: HBT start")
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = "1"
        rc = run_logged([str(HBT), "tt.conf"], path, path / "hbt.log", "HBT", environment)
        if rc != 0 or not hbt_done(path):
            log(f"{task}: HBT failed rc={rc}")
            return False
        log(f"{task}: HBT finished")
    else:
        log(f"{task}: HBT complete; skip")
    if not extract_done(path):
        log(f"{task}: extract start")
        rc = run_logged(
            [
                str(EXTRACT_PY), str(EXTRACT), row["run_relpath"],
                "--base_dir", str(BASE_DIR),
            ],
            path, path / "extract.log", "EXTRACT",
        )
        if rc != 0 or not extract_done(path):
            log(f"{task}: extract failed rc={rc}")
            return False
        log(f"{task}: extract finished")
    else:
        log(f"{task}: extract complete; skip")
    return True


def status(rows):
    print(f"{'task':20} {'IC':>3} {'GIZMO':>7} {'HBT':>5} {'extract':>7}")
    for row in rows:
        path = run_dir(row)
        print(
            f"{row['task_id']:20} "
            f"{('yes' if (path / 'ics.hdf5').exists() else 'no'):>3} "
            f"{('done' if gizmo_done(path) else 'todo'):>7} "
            f"{('done' if hbt_done(path) else 'todo'):>5} "
            f"{('done' if extract_done(path) else 'todo'):>7}"
        )


def acquire_lock():
    LOG_DIR.mkdir(exist_ok=True, mode=0o700)
    handle = (LOG_DIR / "orchestrator.lock").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("another run_sidm.py orchestrator already holds the lock")
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()) + "\n")
    handle.flush()
    return handle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selectors", nargs="*", help="task IDs or parent Sim_XXXX IDs")
    parser.add_argument("--model", action="append", dest="models", help="SIDM10 or SIDMv")
    parser.add_argument("--max-resumes", type=int, default=20)
    parser.add_argument("--continue-on-gizmo-failure", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = select_rows(read_registry(), args.selectors, args.models)
    if not rows:
        parser.error("selection matched no registry rows")
    if args.status:
        status(rows)
        return
    missing = [row["task_id"] for row in rows if not (run_dir(row) / "ics.hdf5").exists()]
    if missing:
        raise SystemExit(f"not built: {', '.join(missing)}; run build_sidm.py first")
    log("GIZMO order: " + ", ".join(row["task_id"] for row in rows))
    if args.dry_run:
        return

    lock_handle = acquire_lock()
    failures = []
    futures = {}
    with ThreadPoolExecutor(max_workers=len(rows), thread_name_prefix="post") as pool:
        for row in rows:
            if gizmo_done(run_dir(row)):
                log(f"{row['task_id']}: GIZMO complete; queue post-processing")
                futures[pool.submit(postprocess, row)] = row["task_id"]
                continue
            if run_gizmo(row, args.max_resumes):
                futures[pool.submit(postprocess, row)] = row["task_id"]
            else:
                failures.append(row["task_id"] + ":GIZMO")
                if not args.continue_on_gizmo_failure:
                    log("Stopping GIZMO queue after unrecoverable failure")
                    break
        log("All GIZMO tasks handled; waiting for HBT/extract pipelines")
        for future in as_completed(futures):
            task = futures[future]
            try:
                if not future.result():
                    failures.append(task + ":post")
            except Exception as exc:
                log(f"{task}: post-processing exception: {exc}")
                failures.append(task + ":post")
    lock_handle.close()
    if failures:
        log("FAILED stages: " + ", ".join(failures))
        raise SystemExit(1)
    log("ALL DONE")


if __name__ == "__main__":
    main()
