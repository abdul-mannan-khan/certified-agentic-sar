"""Audit re-run: why missions end, and per-epoch certificate details. Usage: audit.py policy seed0 seed1 out.jsonl"""
import sys, json, numpy as np
sys.path.insert(0,'.')
from sar.sim import Mission, SimConfig
import sar.sim as sim
import sar.planner as planner
pol, s0, s1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
for seed in range(s0, s1):
    m = Mission(SimConfig(), seed)
    orig = m.action_sets; recalls = []; epochs = []
    def wrapped(blocked, m=m, orig=orig, recalls=recalls):
        sets, d_home = orig(blocked)
        c = m.cfg
        for i, s in enumerate(sets):
            if s is None and not m.home[i]:
                cur = m.cell_of(m.x[i, :2])
                reach = (sim.turn_reachable(cur, m.hdg[i], m.n, m.n, c.cell, blocked) if c.turn_limit
                         else sim.reachable_cells(cur, m.n, m.n, c.cell, blocked, c.reach))
                cut = not any(np.isfinite(d_home[a]) for a in reach)
                recalls.append(dict(t=round(m.t, 1), uav=i, cut_off=bool(cut), base_blocked=bool(blocked[m.cell_of(c.base)]),
                                    found=int(m.found.sum())))
        return sets, d_home
    m.action_sets = wrapped
    pe = planner.plan_epoch
    def pe_wrapped(obj, A, **kw):
        d = pe(obj, A, **kw)
        epochs.append((d.method, int(sum(d.fallback)), len(A), float(d.value), float(d.upper_bound)))
        return d
    sim.plan_epoch = pe_wrapped
    r = m.run(pol)
    json.dump(dict(policy=pol, seed=seed, t_end=r.t_end, found=r.found, n=r.n_survivors, recalls=recalls, epochs=epochs,
                   reached=r.reached_rate, stops=r.stops, detected_mass=r.detected_mass, planned_mass=r.planned_mass), open(out, 'a')); open(out, 'a').write('\n')
