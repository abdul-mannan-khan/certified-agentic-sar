#!/bin/bash
# LAPTOP. Pull results of the re-run from the box every 15 min; destroy the box on DONE (checksum-verified).
D=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname $D); ID=$1; L=$REPO/results/vast_20261205d; LOG=$D/vast.log; mkdir -p $L
say() { echo "$(date -u +%F_%T) [rerun3] $*" | tee -a $LOG; }
last=$(date +%s)
while true; do
  sleep 900
  ~/bin/vast-rsync $ID -az :/work/results/ $L/ >> $LOG 2>&1 && last=$(date +%s)
  say "pulled: $(tail -1 $L/run.log 2>/dev/null)"
  if [ -f $L/DONE ]; then
    ~/bin/vast-rsync $ID -az :/work/results/ $L/ >> $LOG 2>&1
    n=$(~/bin/vast-rsync $ID -azc --dry-run -i :/work/results/ $L/ 2>/dev/null | grep -vc '^\.d')
    if [ "$n" = "0" ]; then vastai destroy instance $ID -y >> $LOG; kill $(cat $D/hardstop_diag.pid) 2>/dev/null; say "DONE: checksum 0 differences, destroyed $ID"; exit 0; fi
  fi
  if [ $(( $(date +%s) - last )) -gt 5400 ]; then say "stall: no pull for 90 min, destroying"; vastai destroy instance $ID -y; exit 1; fi
done
