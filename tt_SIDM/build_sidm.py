#!/usr/bin/env python3
"""Build the tt_SIDM run tree from the exact fiducial tt initial conditions."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent
REGISTRY = BASE_DIR / "sim_registry_sidm.csv"
PARAM_TEMPLATE = BASE_DIR / "param.txt"
HBT_TEMPLATE = BASE_DIR / "tt.conf"
GIZMO = BASE_DIR / "GIZMO"
N_SNAPS = 1001
TIME_MAX = 20.0
TIME_STEP = 0.02


def read_registry():
    with REGISTRY.open(newline="") as handle:
        return list(csv.DictReader(handle))


def select_rows(rows, selectors, models):
    if selectors:
        wanted = set(selectors)
        rows = [
            row for row in rows
            if row["task_id"] in wanted or row["sim_id"] in wanted
        ]
    if models:
        wanted_models = set(models)
        rows = [row for row in rows if row["model"] in wanted_models]
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_key(path, key):
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == key:
            return fields[1]
    raise ValueError(f"{key} missing from {path}")


def copy_ic_exact(source, destination):
    source_hash = sha256(source)
    if destination.exists():
        destination_hash = sha256(destination)
        if destination_hash != source_hash:
            raise ValueError(f"existing IC differs from source: {destination}")
        return source_hash
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    if sha256(temporary) != source_hash:
        raise IOError(f"IC copy verification failed: {temporary}")
    os.replace(temporary, destination)
    return source_hash


def write_output_times(path):
    # Explicit decimal times ensure GIZMO writes exactly 000..1000, including
    # one (and only one) output at TimeMax=20.
    lines = [f"{index * TIME_STEP:.2f} 1\n" for index in range(N_SNAPS)]
    path.write_text("".join(lines))


def render_param(path, run_dir, row, softening):
    replacements = {
        "InitCondFile": f"InitCondFile                {run_dir / 'ics'}\n",
        "OutputDir": f"OutputDir                   {run_dir / 'snapshots'}\n",
        "SnapshotFileBase": "SnapshotFileBase            snap\n",
        "TimeMax": f"TimeMax                     {TIME_MAX:.1f}\n",
        "OutputListOn": "OutputListOn                1\n",
        "OutputListFilename": f"OutputListFilename          {run_dir / 'output_times.txt'}\n",
        "TimeBetSnapshot": f"TimeBetSnapshot             {TIME_STEP:.2f}\n",
        "DM_InteractionCrossSection": (
            "DM_InteractionCrossSection  "
            f"{float(row['DM_InteractionCrossSection']):.1f}\n"
        ),
        "DM_InteractionVelocityScale": (
            "DM_InteractionVelocityScale "
            f"{float(row['DM_InteractionVelocityScale']):.1f}\n"
        ),
        "Softening_Type0": f"Softening_Type0             {softening:.6f}\n",
        "Softening_Type1": f"Softening_Type1             {softening:.6f}\n",
        "Softening_Type4": f"Softening_Type4             {softening:.6f}\n",
    }
    rendered = []
    for line in PARAM_TEMPLATE.read_text().splitlines(keepends=True):
        key = line.strip().split(maxsplit=1)[0] if line.strip() else ""
        rendered.append(replacements.get(key, line))
    path.write_text("".join(rendered))


def render_hbt(path, run_dir, softening):
    replacements = {
        "SnapshotPath": f"SnapshotPath  {run_dir / 'snapshots'}\n",
        "HaloPath": f"HaloPath      {run_dir / 'subcat'}\n",
        "SubhaloPath": f"SubhaloPath   {run_dir / 'subcat'}\n",
        "SnapshotFileBase": "SnapshotFileBase snap_\n",
        "MaxSnapshotIndex": "MaxSnapshotIndex 1000\n",
        "SofteningHalo": f"SofteningHalo {softening:.6f}\n",
    }
    rendered = []
    for line in HBT_TEMPLATE.read_text().splitlines(keepends=True):
        key = line.strip().split(maxsplit=1)[0] if line.strip() else ""
        rendered.append(replacements.get(key, line))
    path.write_text("".join(rendered))


def validate_source(row, params):
    expected = {
        "c2": row["c_2"],
        "s_001": row["s_001"],
        "f_star": row["f_star"],
        "Re_Rvir": row["Re_Rvir"],
        "n_sersic": row["n_sersic"],
        "R_peri": row["R_peri"],
        "R_apo": row["R_apo"],
        "N_target_M200": 1_000_000,
    }
    for key, value in expected.items():
        actual = params.get(key)
        if actual is None or not np.isclose(float(actual), float(value)):
            raise ValueError(
                f"{row['task_id']}: source {key}={actual}, registry expects {value}"
            )


def parse_generated_param(path):
    values = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 2 and not fields[0].startswith("%"):
            values[fields[0]] = fields[1]
    return values


def verify_row(row, full_hash=True):
    run_dir = BASE_DIR / row["run_relpath"]
    source_dir = (BASE_DIR / row["source_run"]).resolve()
    required = [
        run_dir / "ics.hdf5", run_dir / "params.json", run_dir / "param.txt",
        run_dir / "tt.conf", run_dir / "output_times.txt",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return False, "missing: " + ", ".join(missing)
    if full_hash and sha256(run_dir / "ics.hdf5") != sha256(source_dir / "ics.hdf5"):
        return False, "IC hash mismatch"
    values = parse_generated_param(run_dir / "param.txt")
    checks = {
        "TimeMax": TIME_MAX,
        "OutputListOn": 1,
        "DM_InteractionCrossSection": float(row["DM_InteractionCrossSection"]),
        "DM_InteractionVelocityScale": float(row["DM_InteractionVelocityScale"]),
    }
    for key, expected in checks.items():
        if key not in values or not np.isclose(float(values[key]), expected):
            return False, f"param mismatch: {key}={values.get(key)} expected {expected}"
    times = [line.split()[0] for line in (run_dir / "output_times.txt").read_text().splitlines()]
    if len(times) != N_SNAPS or times[0] != "0.00" or times[-1] != "20.00":
        return False, "output_times.txt is not the expected 1001-entry 0..20 list"
    hbt = (run_dir / "tt.conf").read_text()
    if "MaxSnapshotIndex 1000" not in hbt or str(run_dir / "snapshots") not in hbt:
        return False, "HBT config mismatch"
    with h5py.File(run_dir / "ics.hdf5", "r") as h5:
        counts = h5["Header"].attrs["NumPart_Total"]
        detail = f"Ndm={int(counts[1])} Nstar={int(counts[4])}"
    return True, detail


def build_row(row):
    source_dir = (BASE_DIR / row["source_run"]).resolve()
    run_dir = (BASE_DIR / row["run_relpath"]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    (run_dir / "snapshots").mkdir(exist_ok=True, mode=0o700)
    (run_dir / "subcat").mkdir(exist_ok=True, mode=0o700)

    with (source_dir / "params.json").open() as handle:
        source_params = json.load(handle)
    validate_source(row, source_params)
    source_ic = source_dir / "ics.hdf5"
    ic_hash = copy_ic_exact(source_ic, run_dir / "ics.hdf5")
    softening = float(read_key(source_dir / "param.txt", "SofteningComovingClass0"))
    write_output_times(run_dir / "output_times.txt")
    render_param(run_dir / "param.txt", run_dir, row, softening)
    render_hbt(run_dir / "tt.conf", run_dir, softening)

    params = dict(source_params)
    params.update({
        "sidm_model": row["model"],
        "DM_InteractionCrossSection": float(row["DM_InteractionCrossSection"]),
        "DM_InteractionVelocityScale": float(row["DM_InteractionVelocityScale"]),
        "softening_fiducial": softening,
        "source_sim": row["sim_id"],
        "source_ics": str(source_ic),
        "source_ics_sha256": ic_hash,
        "gizmo_executable": str(GIZMO),
        "gizmo_sha256": sha256(GIZMO),
        "gizmo_compile_options": ["GRAVITY_ANALYTIC", "DM_SIDM=2"],
        "N_snapshots": N_SNAPS,
        "TimeMax": TIME_MAX,
    })
    (run_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    ok, detail = verify_row(row, full_hash=False)
    if not ok:
        raise RuntimeError(detail)
    return softening, detail, ic_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selectors", nargs="*", help="task IDs or parent Sim_XXXX IDs")
    parser.add_argument("--model", action="append", dest="models", help="SIDM10 or SIDMv")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    rows = select_rows(read_registry(), args.selectors, args.models)
    if not rows:
        parser.error("selection matched no registry rows")
    print(f"Selected {len(rows)} SIDM run(s).")
    failures = 0
    for row in rows:
        label = f"{row['task_id']} ({row['run_relpath']})"
        if args.list:
            print(
                f"[plan] {label}: sigma={row['DM_InteractionCrossSection']} "
                f"vscale={row['DM_InteractionVelocityScale']}"
            )
            continue
        try:
            if args.verify_only:
                ok, detail = verify_row(row)
                print(f"[{'ok' if ok else 'FAIL'}] {label}: {detail}")
                failures += int(not ok)
            else:
                softening, detail, ic_hash = build_row(row)
                print(
                    f"[ok] {label}: eps={softening:.6f}; {detail}; "
                    f"IC sha256={ic_hash[:12]}..."
                )
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {label}: {exc}")
    if failures:
        raise SystemExit(f"{failures} task(s) failed")


if __name__ == "__main__":
    main()
