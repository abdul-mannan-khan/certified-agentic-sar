#!/bin/bash
# ON THE VAST CPU BOX. Every simulation experiment of the revision with turn-limited moves and the smooth reference (code rsynced to /work/certified-agentic-sar).
# Writes /work/results/DONE at the end. Resumable: campaign runners skip finished (policy, seed) pairs.
set -u
cd /work/certified-agentic-sar; R=/work/results; mkdir -p $R
. /work/venv/bin/activate
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NC=${NC_EFF:-$(nproc)}; W=$((NC - 13))      # 10 training cores (5 seeds x 2 threads), 1 MILP, 1 timing (core 0), 1 spare
log() { echo "$(date -u +%F_%T) $*" | tee -a $R/run.log; }
camp() { n=$1; shift; taskset -c 1-$((NC - 1)) python experiments/run_campaign.py --name $n --workers $W "$@" > $R/$n.log 2>&1; }
log "start: $NC cores, $W campaign workers"
[ -f $R/tests.txt ] || { python -m pytest -q -p no:warnings tests > $R/tests.txt 2>&1; }; log "tests: $(tail -1 $R/tests.txt)"
[ -f $R/train.done ] || { (TORCH_THREADS=2 taskset -c 1-$((NC - 1)) python experiments/train_ddqn.py --seeds 0-4 --out $R/ddqn > $R/train.log 2>&1; touch $R/train.done) & }
[ -f $R/milp.done ] || { (taskset -c 1-$((NC - 1)) python experiments/milp_gap.py --instances 30 --grid 7 --uavs 2 --epochs 8 --out $R/milp > $R/milp.log 2>&1; touch $R/milp.done) & }
camp main --policies best_of greedy hungarian frontier lawnmower random --seeds 1000-1099 --out $R/main; log "main done"
camp safety --policies best_of --seeds 2000-2499 --out $R/safety; log "safety done"
camp popup --policies best_of --seeds 3000-3199 --set popup=True --out $R/popup; log "popup done"
for q in 0.8 1.2; do camp mm$q --policies best_of --seeds 4000-4099 --set q_mismatch=$q --out $R/mismatch; done; log "mismatch done"
for n in 2 8; do camp uav$n --policies best_of lawnmower --seeds 6000-6049 --set n_uav=$n --out $R/scale; done; log "scale done"
taskset -c 1-$((NC - 1)) python experiments/popup_exit.py --seeds 3000-3199 --workers $W --out $R/popup_exit > $R/popup_exit.log 2>&1; log "popup_exit done"
taskset -c 1-$((NC - 1)) python experiments/calibration.py --seeds 8000-8029 --out $R/calibration > $R/calibration.log 2>&1; log "calibration done"
mkdir -p $R/audit; for k in 0 1 2 3; do taskset -c 1-$((NC - 1)) python cloud/audit.py best_of $((1000 + 25 * k)) $((1025 + 25 * k)) $R/audit/best_of_$k.jsonl > $R/audit/b$k.log 2>&1 & done
for k in 1 2 3; do taskset -c 1-$((NC - 1)) python cloud/audit.py greedy $((1000 + 34 * (k - 1))) $((k == 3 ? 1100 : 1000 + 34 * k)) $R/audit/greedy_$k.jsonl > $R/audit/g$k.log 2>&1 & done
taskset -c 0 python experiments/timing.py --seeds 1000-1004 --out $R/timing > $R/timing.log 2>&1; log "timing done"
while pgrep -f cloud/audit.py > /dev/null; do sleep 30; done; log "audit done"
while [ ! -f $R/milp.done ]; do sleep 60; done; log "milp done"
while [ ! -f $R/train.done ]; do sleep 120; done; log "training done: $(grep -c 'stopping rule met' $R/train.log) of 5 seeds met the stopping rule"
taskset -c 1-$((NC - 1)) python experiments/eval_learned.py --models $R/ddqn --seeds 1000-1099 --workers $((NC - 4)) --out $R/main > $R/eval.log 2>&1; log "learned eval done"
touch $R/CAMPAIGNS_DONE
log "each seed trained to its own stopping point (10-evaluation rule); no extension"
touch $R/DONE
