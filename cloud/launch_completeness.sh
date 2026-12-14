#!/bin/bash
# LAPTOP. Rent a box, copy this working tree to it, start the box script, pull every 20 min, destroy on DONE (checksum-verified).
# Usage: cloud/launch2.sh cpu|city <offer_id> <hard_stop_hours>      (works on eduroam: vast-ssh / vast-rsync)
set -u
D=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname $D); KIND=$1; OFFER=$2; H=$3; LOG=$D/vast.log; TAG=$(date -u +%Y%m%d)
say() { echo "$(date -u +%F_%T) [$KIND] $*" | tee -a $LOG; }
if [ $KIND = cpu ]; then
  LABEL=cas-a43870-completeness; L=$REPO/results/completeness_$TAG; BOX=cloud/run_completeness.sh; IMG="--image python:3.12-bookworm --disk 40"
  ONSTART='apt-get update -qq && apt-get install -y -qq openssh-server rsync git >/dev/null; mkdir -p /run/sshd; /usr/sbin/sshd; touch /root/.no_auto_tmux; touch /root/READY'
  SETUP='mkdir -p /work && cd /work && python3 -m venv venv && . venv/bin/activate && pip -q install numpy scipy osqp matplotlib pytest pymavlink && pip -q install torch --index-url https://download.pytorch.org/whl/cpu && echo setup-ok'
else
  LABEL=cas-a43870-smooth-city; L=$REPO/results/city_$TAG; BOX=cloud/airsim_city/run_city.sh
  IMG="--image abdulmannan617/airsim-city-wine:1.8.1-wine11-dxvk3.1.1 --disk 60"
  ONSTART='ssh-keygen -A; mkdir -p /run/sshd; /usr/sbin/sshd; touch /root/.no_auto_tmux; touch /root/READY'
  SETUP='mkdir -p /work && cd /work && python3 -m venv --system-site-packages venv && . venv/bin/activate && pip -q install numpy scipy osqp matplotlib pymavlink airsim msgpack-rpc-python && echo setup-ok'
fi
mkdir -p $L
if [ $KIND = cpu ]; then
  ID=$(vastai create instance $OFFER $IMG --ssh --direct --label $LABEL --onstart-cmd "$ONSTART" --raw 2>&1 | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['new_contract'] if d.get('success') else '')")
else
  ID=$(vastai create instance $OFFER $IMG --env "-e NVIDIA_DRIVER_CAPABILITIES=all -e NVIDIA_VISIBLE_DEVICES=all" --ssh --direct --label $LABEL --onstart-cmd "$ONSTART" --raw 2>&1 | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['new_contract'] if d.get('success') else '')")
fi
[ -z "$ID" ] && { say "create failed"; exit 1; }
echo $ID > $D/instance_completeness_$KIND.txt; say "created $ID (offer $OFFER), hard stop $H h"
nohup bash -c "sleep $((H*3600)); vastai destroy instance $ID -y; echo \"\$(date -u +%F_%T) [$KIND] hard stop destroyed $ID\" >> $LOG" >/dev/null 2>&1 &
echo $! > $D/hardstop_completeness_$KIND.pid
ok=""; for t in $(seq 1 90); do ~/bin/vast-ssh $ID 'test -f /root/READY' >/dev/null 2>&1 && { ok=1; break; }; sleep 20; done
[ -z "$ok" ] && { say "never ready, destroying"; vastai destroy instance $ID -y; exit 1; }
say "ready"
~/bin/vast-ssh $ID "$SETUP" >> $LOG 2>&1
~/bin/vast-rsync $ID -az --exclude results --exclude .git --exclude __pycache__ --exclude '*.log' --exclude '*.out' --exclude hil_x500_local $REPO/ :/work/certified-agentic-sar/ >> $LOG 2>&1 || { say "code copy failed, destroying"; vastai destroy instance $ID -y; exit 1; }
timeout 90 ~/bin/vast-ssh $ID "cd /work && NC_EFF=${NC_EFF:-32} setsid nohup bash certified-agentic-sar/$BOX > /work/run_all.out 2>&1 < /dev/null &" >> $LOG 2>&1
say "job started on $ID"
last=$(date +%s)
while true; do
  sleep 900
  ~/bin/vast-rsync $ID -az :/work/results/ $L/ >> $LOG 2>&1 && last=$(date +%s)
  say "pulled: $(tail -1 $L/run.log 2>/dev/null)"
  if [ -f $L/DONE ]; then
    ~/bin/vast-rsync $ID -az :/work/results/ $L/ >> $LOG 2>&1
    n=$(~/bin/vast-rsync $ID -azc --dry-run -i :/work/results/ $L/ 2>/dev/null | grep -vc '^\.d')
    if [ "$n" = "0" ]; then vastai destroy instance $ID -y >> $LOG; kill $(cat $D/hardstop_completeness_$KIND.pid) 2>/dev/null; say "DONE: checksum 0 differences, destroyed $ID"; exit 0; fi
  fi
  if [ $(( $(date +%s) - last )) -gt 5400 ]; then say "stall: no pull for 90 min, destroying"; vastai destroy instance $ID -y; exit 1; fi
done
