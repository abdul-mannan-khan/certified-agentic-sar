#!/bin/bash
# LAPTOP. Rent the box, start extend_ddqn_box.sh, pull every 20 min with vast-rsync, destroy on DONE (checksum-verified). Hard stop H hours.
set -u
D=$(cd "$(dirname "$0")" && pwd); OFFER=$1; H=$2; LABEL=cas-a43870-ddqn460k; LOG=$D/vast.log
L=$HOME/kfupm_ws/certified-agentic-sar/results/ddqn_460k; mkdir -p $L
say() { echo "$(date -u +%F_%T) $*" | tee -a $LOG; }
ID=$(vastai create instance $OFFER --image python:3.12-bookworm --disk 30 --ssh --direct --label $LABEL \
  --onstart-cmd 'apt-get update -qq && apt-get install -y -qq openssh-server rsync git >/dev/null; mkdir -p /run/sshd; /usr/sbin/sshd; touch /root/.no_auto_tmux; touch /root/READY' \
  --raw 2>&1 | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['new_contract'] if d.get('success') else '')")
[ -z "$ID" ] && { say "ddqn460k: create failed"; exit 1; }
echo $ID > $D/instance_ddqn460k.txt; say "ddqn460k: created $ID (offer $OFFER), hard stop $H h"
nohup bash -c "sleep $((H*3600)); vastai destroy instance $ID -y; echo \"\$(date -u +%F_%T) ddqn460k hard stop destroyed $ID\" >> $LOG" >/dev/null 2>&1 &
echo $! > $D/hardstop_ddqn460k.pid
ok=""; for t in $(seq 1 60); do ~/bin/vast-ssh $ID 'test -f /root/READY' >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done
[ -z "$ok" ] && { say "ddqn460k: never ready, destroying"; vastai destroy instance $ID -y; exit 1; }
~/bin/vast-rsync $ID -a $D/extend_ddqn_box.sh :/root/ >> $LOG 2>&1
~/bin/vast-ssh $ID 'setsid nohup bash /root/extend_ddqn_box.sh > /root/box.out 2>&1 < /dev/null &' >> $LOG 2>&1
say "ddqn460k: job started on $ID"
while true; do
  sleep 1200
  ~/bin/vast-rsync $ID -az :/work/out/ $L/ >> $LOG 2>&1
  say "ddqn460k pulled: $(tail -1 $L/run.log 2>/dev/null) | $(for s in 1 2 3 4; do python3 -c "import json;c=json.load(open('$L/seed$s/curve.json'))['curve'];print(c[-1]['step'],end=' ')" 2>/dev/null; done)"
  if [ -f $L/DONE ]; then
    ~/bin/vast-rsync $ID -az :/work/out/ $L/ >> $LOG 2>&1
    n=$(~/bin/vast-rsync $ID -azc --dry-run -i :/work/out/ $L/ 2>/dev/null | grep -vc '^\.d')
    if [ "$n" = "0" ]; then vastai destroy instance $ID -y >> $LOG; kill $(cat $D/hardstop_ddqn460k.pid) 2>/dev/null; say "ddqn460k DONE: checksum 0 differences, destroyed $ID"; exit 0; fi
  fi
done
