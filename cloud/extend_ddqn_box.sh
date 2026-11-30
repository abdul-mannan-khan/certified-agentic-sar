#!/bin/bash
# BOX. Re-train DDQN seeds 1-4 to a fixed 460k steps (seed 0 already reached 460k) with the code of the Nov 17 campaign (989f522),
# so every learning curve in Fig. 5 runs to the same step count. The deployed checkpoints are NOT replaced.
set -e
mkdir -p /work/out && cd /work
[ -d certified-agentic-sar ] || git clone -q https://github.com/abdul-mannan-khan/certified-agentic-sar.git
cd certified-agentic-sar && git checkout -q 989f522
python3 -m venv /work/venv && . /work/venv/bin/activate
pip -q install numpy scipy osqp && pip -q install torch --index-url https://download.pytorch.org/whl/cpu
echo "$(date -u +%F_%T) setup ok" >> /work/out/run.log
TORCH_THREADS=3 python - <<'PY' >> /work/out/run.log 2>&1
import sys; sys.path.insert(0, '.')
from concurrent.futures import ProcessPoolExecutor
def one(s):
    from sar.learn import TrainConfig, train
    from sar.sim import SimConfig
    c = train(TrainConfig(seed=s, min_steps=460_000, max_steps=460_000), SimConfig(), f'/work/out/seed{s}')
    return s, c[-1]['step']
with ProcessPoolExecutor(4) as ex:
    for s, st in ex.map(one, [1, 2, 3, 4]): print('seed', s, 'finished at', st, flush=True)
PY
echo "$(date -u +%F_%T) done" >> /work/out/run.log; touch /work/out/DONE
