#!/bin/bash
# Watcher: wait until the pivot (Sim_0353) has finished its FULL chain
# (Gadget 'end of run' + HBT SubSnap_1000 + extract subhalo_properties.hdf5),
# then launch the remaining 15 highres runs at 2 concurrent Gadget (128 cores).
# Self-detaches, logs to logs/watcher.log, and exits after launching once.

set -u
HR=$(cd "$(dirname "$0")" && pwd)
PY=$(command -v python)
mkdir -p "$HR/logs"
PIVOT=Sim_0353
POLL=300                       # seconds between checks
HEARTBEAT=3600                 # log an "alive" line at most this often
LOG="$HR/logs/watcher.log"
REST_LOG="$HR/logs/orchestrator_rest.log"
REST=(Sim_0012 Sim_0260 Sim_0261 Sim_0341 Sim_0356 Sim_0357 Sim_0358 Sim_0359 \
      Sim_0361 Sim_0365 Sim_0373 Sim_0452 Sim_0453 Sim_0454 Sim_0455)

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

pivot_done(){
  [ -f "$HR/$PIVOT/snapshots/snap_1000.hdf5" ] \
    && [ -f "$HR/$PIVOT/subcat/SubSnap_1000.hdf5" ] \
    && [ -f "$HR/$PIVOT/subhalo_properties.hdf5" ]
}

log "watcher started (pid $$); waiting for $PIVOT full chain to complete."
last_hb=0
while true; do
  if pivot_done; then
    log "PIVOT $PIVOT fully complete (Gadget+HBT+extract). Launching remaining 15 (max-gadget 2)."
    # guard: don't relaunch if a rest-orchestrator is already running
    if pgrep -f "run_highres.py .*Sim_0012" >/dev/null 2>&1; then
      log "a rest-orchestrator already appears to be running; not relaunching. Exiting."
      exit 0
    fi
    cd "$HR" || { log "cd $HR failed"; exit 1; }
    setsid nohup "$PY" run_highres.py "${REST[@]}" \
        --order pivot,cusp,core,reff,nsersic,Nstar --max-gadget 2 \
        > "$REST_LOG" 2>&1 < /dev/null &
    log "launched rest orchestrator (shell pid $!). Log: $REST_LOG. Watcher exiting."
    exit 0
  fi
  now=$(date +%s)
  if [ $((now - last_hb)) -ge "$HEARTBEAT" ]; then
    # brief status: how far has the pivot progressed?
    nsnap=$(ls "$HR/$PIVOT/snapshots"/snap_*.hdf5 2>/dev/null | wc -l)
    gproc=$(pgrep -c Gadget4 2>/dev/null || echo 0)
    log "alive; pivot snapshots=$nsnap, Gadget4 procs=$gproc, still waiting."
    last_hb=$now
  fi
  sleep "$POLL"
done
