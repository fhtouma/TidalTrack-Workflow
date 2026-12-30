#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --job-name=tt
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the tt directory}"
sim=${1:?Pass a Sim_XXXX ID}
[[ "$sim" =~ ^Sim_[0-9]{4}$ ]] || exit 2
hbt=${TT_HBT:-"$PWD/../../HBTplus_tt/HBT"}
[[ -x "$hbt" && -x Gadget4 && -s "$sim/ics.hdf5" && -s "$sim/param.txt" && -s "$sim/tt.conf" ]] || {
    echo "Check binaries and build $sim first" >&2
    exit 1
}
cd "$sim"
if compgen -G 'snapshots/snap_*.hdf5' >/dev/null || [[ -d snapshots/restartfiles ]]; then
    echo "Fresh runs only. Inspect existing snapshots or restart files." >&2
    exit 1
fi
export OMP_NUM_THREADS=1
mpirun -np "${SLURM_NTASKS:?}" ../Gadget4 param.txt > gadget.log 2>&1
test -s snapshots/snap_1000.hdf5
"$hbt" tt.conf > hbt.log 2>&1
test -s subcat/SubSnap_1000.hdf5
python ../extract_subhalo_properties.py "$sim" > extract.log 2>&1
tail -1 extract.log
