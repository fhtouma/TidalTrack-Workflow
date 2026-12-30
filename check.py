"""Check TT registries and dependency locations without building ICs or submitting jobs."""
import argparse
import csv
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent


def rows(name, key):
    with (ROOT / name).open(newline="") as handle:
        records = list(csv.DictReader(handle))
    index = {record[key]: record for record in records}
    if len(index) != len(records):
        raise ValueError(f"Duplicate {key} in {name}")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", choices=["tt", "tt_highres", "tt_SIDM", "all"],
                        help="Fail if runtime dependencies are missing for this suite")
    args = parser.parse_args()
    fid = rows("tt/sim_registry.csv", "ID")
    hr = rows("tt_highres/sim_registry_highres.csv", "ID")
    sidm = rows("tt_SIDM/sim_registry_sidm.csv", "task_id")
    for record in list(hr.values()) + list(sidm.values()):
        parent = fid[record.get("ID") or record["sim_id"]]
        for field in parent.keys() & record.keys() - {"status", "ID"}:
            if float(record[field]) != float(parent[field]):
                raise ValueError(f"{parent['ID']} mismatch in {field}")
    for task, record in sidm.items():
        sim = record["sim_id"]
        if record["source_run"] != f"../tt/{sim}" or record["run_relpath"] != f"{sim}/{record['model']}":
            raise ValueError(f"Incorrect SIDM paths for {task}")
    for batch in (ROOT / "tt/batches").glob("*.txt"):
        unknown = set(batch.read_text().splitlines()) - fid.keys()
        if unknown:
            raise ValueError(f"Unknown IDs in {batch.name}: {unknown}")
    print(f"Registry checks passed for {len(fid)} fiducial, {len(hr)} high-res and {len(sidm)} SIDM runs.")
    if not args.require:
        return
    import h5py, numpy, scipy
    if args.require != "tt_SIDM":
        import agama, matplotlib, pandas
        if not hasattr(agama, "GalaxyModel"):
            raise ImportError("Install the Galactic Dynamics Agama library")
    programs = {"HBT": os.environ.get("TT_HBT", str(ROOT.parent / "HBTplus_tt/HBT"))}
    for suite in ("tt", "tt_highres", "tt_SIDM"):
        if args.require in (suite, "all"):
            binary = "GIZMO" if suite == "tt_SIDM" else "Gadget4"
            programs[suite] = str(ROOT / suite / binary)
            programs[suite + " MPI"] = os.environ.get("TT_GIZMO_MPI", "mpirun") if suite == "tt_SIDM" else "mpirun"
    missing = []
    for name, path in programs.items():
        found = shutil.which(path)
        print(f"{name}: {found or 'missing'}")
        if not found:
            missing.append(path)
    if missing:
        raise SystemExit("Missing executables: " + ", ".join(missing))


if __name__ == "__main__":
    main()
