#!/bin/bash
# ON THE VAST CPU BOX. Retrain the DDQN (5 seeds, same pre-registered stopping rule) with the final code, then evaluate gated and ungated on seeds 1000-1099.
set -u
cd /work/certified-agentic-sar; R=/work/results; mkdir -p $R
. /work/venv/bin/activate
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NC=${NC_EFF:-$(nproc)}
log() { echo "$(date -u +%F_%T) $*" | tee -a $R/run.log; }
log "start: $NC cores"
python -m pytest -q -p no:warnings tests > $R/tests.txt 2>&1; log "tests: $(tail -1 $R/tests.txt)"
[ -f $R/train.done ] || { TORCH_THREADS=2 python experiments/train_ddqn.py --seeds 0-4 --out $R/ddqn > $R/train.log 2>&1; touch $R/train.done; }
log "training done: $(grep -c 'stopping rule met' $R/train.log) of 5 seeds met the stopping rule"
python experiments/eval_learned.py --models $R/ddqn --seeds 1000-1099 --workers $((NC - 2)) --out $R/main > $R/eval.log 2>&1; log "learned eval done"
touch $R/DONE
