#!/bin/bash
# ON THE VAST CPU BOX. Test of Theorem 6: zones static from t0, no endurance limit, search until every reachable cell is below epsilon / q0.
set -u
cd /work/certified-agentic-sar; R=/work/results; mkdir -p $R
. /work/venv/bin/activate
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NC=${NC_EFF:-$(nproc)}
log() { echo "$(date -u +%F_%T) $*" | tee -a $R/run.log; }
log "start: $NC cores"
python -m pytest -q -p no:warnings tests > $R/tests.txt 2>&1; log "tests: $(tail -1 $R/tests.txt)"
python experiments/completeness.py --seeds 8000-8099 --t0 0 300 --eps 0.0005 --workers $((NC - 1)) --out $R/completeness > $R/c1.log 2>&1; log "main done"
python experiments/completeness.py --seeds 8000-8049 --t0 0 --eps 0.002 0.005 --workers $((NC - 1)) --out $R/completeness > $R/c2.log 2>&1; log "epsilon sweep done"
touch $R/DONE
