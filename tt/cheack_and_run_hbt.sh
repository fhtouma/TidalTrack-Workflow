#!/bin/bash
BASE=$(cd "$(dirname "$0")" && pwd)
HBT=${TT_HBT:-"$BASE/../../HBTplus_tt/HBT"}
export OMP_NUM_THREADS=1
for d in "$BASE"/Sim_*/; do
  sim=$(basename "$d")
  if [ -f "$d/snapshots/snap_1000.hdf5" ] && [ ! -f "$d/subcat/SubSnap_1000.hdf5" ]; then
    echo "启动 $sim ..."
    (cd "$d" && nohup "$HBT" tt.conf >>hbt.log 2>&1 &)
  fi
done
echo "全部已后台启动"
