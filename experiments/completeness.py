"""Test of Theorem 6 (finite-time epsilon-completeness) under its own conditions.

The zones stop moving at t0 (the free space is static afterwards), the UAVs have no endurance limit, every waypoint
command is delivered, and the search continues after the last survivor is found. For each mission the script records
tau - k0, the number of epochs after t0 until every reachable cell has p_c < epsilon / q0, and the bound
K = (1 + H) (2 R_k0 / epsilon + 1), with R_k0 the expected number of undetected survivors at k0 and H the largest
number of epochs a UAV needs between two free cells under the turn rule.

  python experiments/completeness.py --seeds 8000-8099 --t0 0 300 --eps 0.0005 --workers 30 --out results/completeness
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def hop_diameter(tg, free):
    """Largest number of moves (one per epoch; a stop counts as one) from any state in a free cell to any free cell."""
    import numpy as np
    from scipy.sparse.csgraph import dijkstra
    g = tg.g.copy(); g.data[:] = 1.0
    src = np.concatenate([free * 9 + h for h in range(9)])
    H = 0
    for k in range(0, len(src), 400):
        d = dijkstra(g, directed=True, indices=src[k:k + 400])
        D = d.reshape(len(d), -1, 9).min(axis=2)[:, free]
        H = max(H, int(D[np.isfinite(D)].max()))
    return H


def work(policy, seed, t0, eps, t_cap):
    import numpy as np
    from sar.sim import Mission, SimConfig
    from sar.reachable import TurnGraph

    class M(Mission):
        k = 0; k0 = None; tau = None; R0 = None; H = None; open0 = None; rtb_seen = 0

        def move_nfz(self, dt):
            if self.t >= t0:
                return                                   # the zones stand still from t0 on
            super().move_nfz(dt)

        def action_sets(self, blocked):                  # called once per epoch while the search runs
            sets, d_home = super().action_sets(blocked)
            c = self.cfg
            if self.t >= t0:
                ok = ~blocked & np.isfinite(d_home)
                if self.d_far is not None:
                    ok &= np.isfinite(self.d_far)
                n_open = int(np.sum(ok & (self.p >= c.epsilon / c.q0)))
                if self.k0 is None:
                    self.k0, self.R0, self.open0 = self.k, float(self.p.sum()), n_open
                    self.H = hop_diameter(TurnGraph(self.n, self.n, c.cell, blocked), np.flatnonzero(ok))
                if n_open == 0 and self.tau is None:
                    self.tau = self.k
                    c.t_max = self.t                     # end the search
            self.k += 1
            return sets, d_home

    cfg = SimConfig(epsilon=eps, endurance=1e9, t_max=t_cap, p_cmd_loss=0.0, stop_when_found=False, return_cap=0.0)
    w0 = time.time()
    m = M(cfg, seed); r = m.run(policy)
    K = (1 + m.H) * (2 * m.R0 / eps + 1) if m.H is not None else None
    return dict(policy=policy, seed=seed, t0=t0, eps=eps, k0=m.k0, tau=m.tau, epochs=None if m.tau is None else m.tau - m.k0,
                censored=m.tau is None, R_k0=m.R0, open_k0=m.open0, H=m.H, K_bound=K, rtb=r.rtb, incursion=r.incursion,
                min_clearance=r.min_clearance, fallback_rate=r.fallback_rate, found=r.found, n_survivors=r.n_survivors,
                t_end=r.t_end, wall_s=time.time() - w0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="8000-8099"); ap.add_argument("--t0", type=float, nargs="+", default=[0.0, 300.0])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0005]); ap.add_argument("--policies", nargs="+", default=["best_of"])
    ap.add_argument("--t_cap", type=float, default=70000.0); ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/completeness")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-"); seeds = range(int(lo), int(hi or lo) + 1)
    os.makedirs(a.out, exist_ok=True); path = os.path.join(a.out, "completeness.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(e["policy"], e["seed"], e["t0"], e["eps"]) for e in map(json.loads, open(path))}
    jobs = [(p, s, t0, e, a.t_cap) for e in a.eps for t0 in a.t0 for p in a.policies for s in seeds if (p, s, t0, e) not in done]
    print(len(jobs), "missions", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(path, "a") as f:
        for n, fu in enumerate(as_completed([ex.submit(work, *j) for j in jobs]), 1):
            r = fu.result(); f.write(json.dumps(r) + "\n"); f.flush()
            print(n, "/", len(jobs), r["policy"], r["seed"], r["t0"], r["eps"], "epochs", r["epochs"], "K", r["K_bound"], f"{r['wall_s']:.0f}s", flush=True)
