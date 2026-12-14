"""Multi-UAV search-and-rescue mission simulator (revision experiments).

What it models (each item answers a reviewer point):
* imperfect, range-dependent detection and an exact Bayesian posterior over
  survivor locations (R2.5); ground truth is drawn from the prior, so the
  belief is calibrated by construction, and a mismatch option tests it;
* no-fly zones that move continuously with speed <= vbar (A1), plus a
  separate pop-up stress mode that violates A1 on purpose (R2.3, R1.2);
* battery endurance with a return-to-base constraint encoded in the
  reachable sets (still a partition matroid);
* command loss on the radio link;
* a large area (default 2 km x 2 km) and several UAVs;
* a two-level loop: the certified tactical planner every epoch (sar/planner.py)
  and the safe MPC at 5 Hz (sar/nmpc.py), with an imperfect plant
  (acceleration lag and bounded gusts).

Policies: "greedy", "hungarian" (v1-style assignment alone), "frontier", "best_of"
(greedy + Hungarian, keep the better), "certified" (learned proposer behind the
beta gate; any callable), "lawnmower" and "random".
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict, replace
from typing import Callable, Optional

import numpy as np

from .nmpc import MPCParams, SafeMPC
from .objective import DetectionModel, EpochObjective, bayes_update
from .planner import plan_epoch, sequential_greedy, upper_bound
from .reachable import NFZ, REST, TurnGraph, blocked_mask, free_distances, grid_path, move_dir, reachable_cells, turn_moves, turn_reachable, _free_move
from .plants import ModelPlant


@dataclass
class SimConfig:
    size: float = 2000.0          # m, square area
    cell: float = 50.0            # m
    n_uav: int = 4
    base: tuple = (25.0, 25.0)    # m, launch/recovery point
    v_cruise: float = 10.0        # m/s, cruise speed (return-time estimate)
    reach_cells: float = 1.5      # reachable sets: path length of at most 1.5 cells per epoch, i.e. the 8 neighbours
    v_ref: float = 12.0           # m/s, largest reference speed for the MPC (0 = v_cruise)
    smooth_ref: bool = True       # reference that respects a_ref and passes the waypoint at the epoch end without stopping
    a_ref: float = 4.0            # m/s^2, acceleration bound of the reference (0.8 a_max)
    ref_lookahead: float = 20.0   # m, look-ahead distance of the reference along the grid path
    ref_tau: float = 2.5          # s, velocity time constant of the reference (tuned on seeds 1-8: rounds the 45 deg turns)
    turn_limit: bool = True       # per epoch a moving UAV continues straight, turns by 45 deg or stops; it leaves a stop in any direction
    epoch: float = 7.0            # s, tactical epoch Delta: one diagonal cell (70.7 m) at the cruise speed
    t_max: float = 1800.0         # s, mission limit
    endurance: float = 1500.0     # s, battery
    reserve: float = 60.0         # s, kept for landing
    return_cap: float = 300.0     # s, longest simulated return flight after the search has ended
    exit_horizon: float = 30.0    # s, a cell is offered only if it keeps a free route to the base after the zones have moved this long (0 = off)
    wait_clear: float = 150.0     # m, distance from every moving zone at which a recalled UAV waits for a route home
    q0: float = 0.9
    sigma: float = 70.0           # m
    radius: float = 100.0         # m, footprint
    q_mismatch: float = 1.0       # true q = q_mismatch * modelled q (1 = matched)
    n_survivor_expected: float = 8.0
    n_clusters: int = 3
    n_nfz: int = 4
    nfz_r: tuple = (100.0, 180.0)
    vbar: float = 3.0             # m/s, NFZ speed bound (A1)
    popup: bool = False           # stress mode: NFZs appear without warning
    p_cmd_loss: float = 0.05
    acc_lag: float = 0.15         # s, plant acceleration time constant
    gust: float = 0.3             # m/s^2, bounded disturbance
    beta: float = 0.9
    epsilon: float = 0.0005       # tuned on seeds 1-3 only (fallback 1.3 %); evaluation seeds >= 1000
    stop_when_found: bool = True  # the search ends when every survivor is found (False: completeness test of Theorem 6)
    static_obstacles: tuple = ()  # (x, y, r): e.g. buildings above the flight altitude (speed bound 0)
    mpc: MPCParams = field(default_factory=MPCParams)

    @property
    def reach(self) -> float:
        """Largest path length (m) of one move."""
        return self.reach_cells * self.cell


@dataclass
class EpisodeResult:
    policy: str
    seed: int
    n_survivors: int
    found_times: list
    found: int
    t_end: float
    incursion: bool
    min_clearance: float
    certified_ratio: list
    accept_rate: float
    fallback_rate: float
    mpc_modes: dict
    plan_ms: list
    mpc_ms_p95: float
    rtb: int
    prior_mass: float
    detected_mass: float          # expected detections of the looks actually taken: sum_c p_c(0)(1 - prod(1 - q))
    min_static_clearance: float = float('inf')   # to static obstacles (buildings), if any
    planned_mass: float = 0.0     # sum of F_k at the planned waypoints (diagnostic)
    reached_rate: float = float('nan')   # fraction of looks taken at the planned waypoint
    exits: int = 0                # epochs in which a UAV left a region that the zones were about to cut off
    escapes: int = 0              # epochs in which a UAV had to escape a blocked cell
    landed: int = 0               # UAVs that reached the base after being recalled
    t_return: float = 0.0         # s simulated after the end of the search (return flights)
    stops: int = 0                # epochs in which a moving UAV stopped in its cell
    a3_violation_steps: int = 0   # backup-law steps with >= 2 zones within the influence distance (A3 fails)


class Mission:
    def __init__(self, cfg: SimConfig, seed: int, plant=None, record: bool = False):
        self.cfg, self.rng = cfg, np.random.default_rng(seed)
        self.record, self.trace, self.nfz_trace = record, [], []
        self.looks, self.planned = [], {}
        self.escapes = 0
        self.exits = 0
        self.d_far = None
        self.seen = None
        self.seed = seed
        c = cfg
        self.n = int(round(c.size / c.cell))
        self.model = DetectionModel(self.n, self.n, c.cell, q0=c.q0, sigma=c.sigma, radius=c.radius)
        self.true_model = DetectionModel(self.n, self.n, c.cell, q0=min(1.0, c.q0 * c.q_mismatch),
                                         sigma=c.sigma, radius=c.radius)
        cx, cy = self.model.centres.T
        # Prior: mixture of clusters (last-known positions), Bernoulli occupancy per cell.
        w = np.full(self.n * self.n, 0.05)
        for _ in range(c.n_clusters):
            mx, my = self.rng.uniform(0.15, 0.95, 2) * c.size
            s = self.rng.uniform(0.06, 0.15) * c.size
            w += self.rng.uniform(0.5, 1.5) * np.exp(-((cx - mx) ** 2 + (cy - my) ** 2) / (2 * s * s))
        p = c.n_survivor_expected * w / w.sum()
        self.p = np.clip(p, 0, 0.6)
        if c.static_obstacles:            # survivors are at street level: no prior mass inside obstacles
            inside = np.zeros(self.p.size, bool)
            for (ox, oy, orad) in c.static_obstacles:
                inside |= np.hypot(cx - ox, cy - oy) <= orad
            self.p[inside] = 0.0
            self.p *= c.n_survivor_expected / max(1e-9, self.p.sum()); self.p = np.clip(self.p, 0, 0.6)
        self.truth = self.rng.random(self.p.size) < self.p      # ground truth drawn from the prior
        self.found = np.zeros_like(self.truth)
        self.seen = np.zeros(self.p.size, bool)   # cells inside any footprint so far (frontier baseline)
        # NFZs
        self.nfz = []
        for _ in range(c.n_nfz):
            r = self.rng.uniform(*c.nfz_r)
            while True:
                x, y = self.rng.uniform(0.2, 0.95, 2) * c.size
                if np.hypot(x - c.base[0], y - c.base[1]) > r + 0.2 * c.size:
                    break
            hd = self.rng.uniform(0, 2 * np.pi); sp_ = self.rng.uniform(0.5, 1.0) * c.vbar
            self.nfz.append(NFZ(x, y, r, sp_ * np.cos(hd), sp_ * np.sin(hd)))
        self.static = [NFZ(x, y, r) for (x, y, r) in c.static_obstacles]
        self.popup_t = sorted(self.rng.uniform(200, 900, c.n_nfz)) if c.popup else None
        self.active = [not c.popup] * c.n_nfz
        # UAVs: state [px, py, vx, vy], plant acceleration state
        x0 = np.array([[c.base[0] + 15 * i, c.base[1], 0, 0] for i in range(c.n_uav)], float)
        # plant: internal model by default; PX4 SITL / HIL / AirSim plants live in sar/plants.py
        self.plant = plant if plant is not None else ModelPlant(x0, c.mpc.dt, c.acc_lag, c.gust, np.random.default_rng(seed + 7))
        self.x = self.plant.states()
        self.mpc = [SafeMPC(c.mpc) for _ in range(c.n_uav)]
        self.home = [False] * c.n_uav
        self.landed = [False] * c.n_uav     # recalled and back at the base: no longer flying
        self.hdg = [REST] * c.n_uav       # direction of each UAV's last move (REST: at rest)
        self.moves = [set() for _ in range(c.n_uav)]   # every move each UAV can make this epoch (turn rule, battery)
        self.stops = 0                    # epochs in which a moving UAV stopped in its cell
        self.t = 0.0

    # ----- environment pieces -----
    def cell_of(self, xy):
        c = self.cfg
        col = int(np.clip(xy[0] // c.cell, 0, self.n - 1)); row = int(np.clip(xy[1] // c.cell, 0, self.n - 1))
        return row * self.n + col

    def nfz_now(self):
        return [z for z, a in zip(self.nfz, self.active) if a]

    def move_nfz(self, dt):
        c = self.cfg
        for k, z in enumerate(self.nfz):
            if self.popup_t is not None and not self.active[k] and self.t >= self.popup_t[k]:
                self.active[k] = True
            # slow heading random walk, speed kept <= vbar
            hd = np.arctan2(z.vy, z.vx) + self.rng.normal(0, 0.02)
            sp_ = min(c.vbar, z.speed)
            z.vx, z.vy = sp_ * np.cos(hd), sp_ * np.sin(hd)
            z.x += z.vx * dt; z.y += z.vy * dt
            if not (0 < z.x < c.size):
                z.vx *= -1
            if not (0 < z.y < c.size):
                z.vy *= -1

    def sense(self, i):
        """Look from UAV i's current cell; returns detected cells."""
        s = self.cell_of(self.x[i, :2])
        self.looks.append(s)
        self.seen[self.model.footprint(s)[0]] = True
        cells, q = self.true_model.footprint(s)
        hit = cells[(self.truth[cells] & ~self.found[cells]) & (self.rng.random(len(cells)) < q)]
        self.found[hit] = True
        self.p = bayes_update(self.model, self.p, s, detected_cells=hit)
        return hit

    # ----- tactical level -----
    def action_sets(self, blocked):
        c = self.cfg
        base_cell = self.cell_of(c.base)
        d_home = free_distances(base_cell, self.n, self.n, c.cell, blocked)
        sets = []
        d_far = self.d_far = None
        if c.exit_horizon > 0:
            far = blocked_mask(self.model.centres, self.nfz_now() + self.static, c.mpc.margin, horizon=c.exit_horizon)
            if not far[base_cell]:
                d_far = self.d_far = free_distances(base_cell, self.n, self.n, c.cell, far)
        for i in range(c.n_uav):
            cur = self.cell_of(self.x[i, :2])
            if self.home[i]:
                sets.append(None); continue
            remaining = c.endurance - self.t - c.reserve - c.epoch
            if c.turn_limit:
                reach = turn_reachable(cur, self.hdg[i], self.n, self.n, c.cell, blocked)
                self.moves[i] = {a for a in turn_moves(cur, self.hdg[i], self.n, self.n, c.cell, blocked)
                                 if d_home[a] / c.v_cruise <= remaining}
            else:
                reach = reachable_cells(cur, self.n, self.n, c.cell, blocked, c.reach)
            A = [a for a, d in reach.items() if d_home[a] / c.v_cruise <= remaining]
            if c.turn_limit and not A and self.moves[i]:
                A = sorted(self.moves[i])                  # the offered cells are out of range for the battery: any feasible move
            if d_far is not None and A:
                # early exit: cells that the zones could cut off from the base within exit_horizon are not offered;
                # a UAV left with none of its cells moves one cell along the free route to the base.
                keep = [k for k in A if np.isfinite(d_far[k])]
                if not keep:
                    path = grid_path(cur, base_cell, self.n, self.n, blocked)
                    keep = [path[1]] if len(path) > 1 else A
                    self.exits += len(path) > 1
                if len(keep) < len(A):
                    A = keep
                    if c.turn_limit:
                        self.moves[i] = (self.moves[i] & set(A)) or set(A)
            if not A and len(reach) == 1 and blocked[cur]:
                # trapped: the UAV's estimated cell and all its neighbours are blocked (e.g. after an estimator
                # jump). Escape towards the nearest free cell instead of ending the UAV's mission.
                free = np.flatnonzero(~blocked)
                if len(free):
                    cx, cy = self.model.centres.T
                    A = [int(free[np.argmin(np.hypot(cx[free] - cx[cur], cy[free] - cy[cur]))])]
                    self.escapes += 1
            sets.append(A if A else None)
        return sets, d_home

    def run(self, policy: str = "best_of", proposer: Optional[Callable] = None) -> EpisodeResult:
        c, m = self.cfg, self.cfg.mpc
        steps_per_epoch = int(round(c.epoch / m.dt))
        cx, cy = self.model.centres.T
        refs = [None] * c.n_uav
        found_times, ratios, plan_ms, mpc_ms = [], [], [], []
        acc_n = acc_k = fb_n = 0
        min_clear, incursion, rtb, det_mass, min_static = np.inf, False, 0, 0.0, np.inf
        reach_n = reach_k = 0
        a3_viol = 0
        p0 = self.p.copy()
        prior_mass = float(self.p.sum())
        lawn = self._lawnmower_routes() if policy == "lawnmower" else None
        t_stop, base_cell = None, self.cell_of(c.base)
        while True:
            if t_stop is None and not (self.t < c.t_max and not all(self.home)):
                t_stop = self.t                      # the search has ended
            returning = [i for i in range(c.n_uav) if self.home[i] and not self.landed[i]]
            if t_stop is not None and (not returning or self.t - t_stop >= c.return_cap):
                break
            blocked = blocked_mask(self.model.centres, self.nfz_now() + self.static, m.margin, horizon=c.epoch + m.N * m.dt)
            for i in returning:                      # a recalled UAV flies home; its route is renewed every epoch
                refs[i] = self._home_ref(i, base_cell, blocked)
            live = []
            if t_stop is None:
                sets, d_home = self.action_sets(blocked)
                live = [i for i in range(c.n_uav) if sets[i] is not None]
                for i in range(c.n_uav):
                    if sets[i] is None and not self.home[i]:
                        refs[i] = self._home_ref(i, base_cell, blocked); rtb += 1
                        self.home[i] = True
            if live:
                obj = EpochObjective(self.model, self.p)
                A = [sets[i] for i in live]
                t0 = time.perf_counter()
                tg = TurnGraph(self.n, self.n, c.cell, blocked) if c.turn_limit else None

                def steer(i, cands):
                    """(nearest of the candidate cells by free path, the cell of sets[i] that leads to it)."""
                    cur = self.cell_of(self.x[i, :2])
                    if self.d_far is not None:          # targets are cells that the early-exit rule can offer
                        cands = [k for k in cands if np.isfinite(self.d_far[k])]
                    if tg is None:
                        dfree = free_distances(cur, self.n, self.n, c.cell, blocked)
                        cands = [k for k in cands if np.isfinite(dfree[k])]
                        if not cands:
                            return None, None
                        tgt = int(min(cands, key=lambda k: dfree[k]))
                        return tgt, min(sets[i], key=lambda a: np.hypot(cx[a] - cx[tgt], cy[a] - cy[tgt]))
                    dist, first_hop = tg.from_state(cur, self.hdg[i])
                    cands = [k for k in cands if np.isfinite(dist[k])]
                    if not cands:
                        return None, None
                    tgt = int(min(cands, key=lambda k: dist[k]))
                    hop = first_hop(tgt)
                    if hop is None or hop not in self.moves[i]:
                        hop = min(sets[i], key=lambda a: np.hypot(cx[a] - cx[tgt], cy[a] - cy[tgt]))
                    return tgt, hop
                if policy in ("greedy", "best_of", "certified", "ungated"):
                    # Fallback target (Theorem 4): nearest cell, by free-space path, with residual >= eps / q0;
                    # if none is left, the cell of largest residual. One hop = the reachable cell closest to it.
                    resid = np.where(blocked if self.d_far is None else blocked | ~np.isfinite(self.d_far), 0.0, self.p)
                    fb = []
                    for i in live:
                        tgt, hop = steer(i, np.flatnonzero(resid >= c.epsilon / c.q0))
                        if tgt is None:
                            tgt, hop = steer(i, [int(np.argmax(resid))])
                        if tgt is None:
                            hop = min(sets[i], key=lambda a: np.hypot(cx[a] - cx[int(np.argmax(resid))], cy[a] - cy[int(np.argmax(resid))]))
                        fb.append(hop)
                    if proposer is not None and hasattr(proposer, "bind"):
                        proposer.bind(self, live, sets, blocked)
                    d = plan_epoch(obj, A, proposer=proposer if policy in ("certified", "ungated") else None,
                                   beta=(0.0 if policy == "ungated" else c.beta), use_hungarian=(policy == "best_of"),
                                   epsilon=c.epsilon, fallback_targets=fb)
                    acts = d.actions; ratios.append(d.certified_ratio)
                    acc_n += sum(d.accepted); acc_k += len(d.accepted); fb_n += sum(d.fallback)
                    det_mass += d.value
                elif policy == "hungarian":
                    from .planner import hungarian
                    acts, o = hungarian(obj, A)
                    if acts is None:
                        acts, o = sequential_greedy(obj, A)
                    ub = upper_bound(o, A); ratios.append(o.value() / ub if ub > 0 else 1.0); det_mass += o.value()
                elif policy == "random":
                    acts = [int(self.rng.choice(a)) for a in A]
                    o = obj.copy(); [o.add(a) for a in acts]
                    ub = upper_bound(o, A); ratios.append(o.value() / ub if ub > 0 else 1.0); det_mass += o.value()
                elif policy == "frontier":
                    # frontier exploration (Yamauchi 1997), multi-UAV: each UAV claims the nearest (free-path) cell
                    # that no look has covered yet; one hop per epoch towards it
                    acts, claimed = [], set()
                    for i in live:
                        cur = self.cell_of(self.x[i, :2])
                        tgt, hop = steer(i, [k for k in np.flatnonzero(~self.seen & ~blocked) if k not in claimed])
                        if tgt is None:
                            tgt, hop = cur, min(sets[i], key=lambda a: np.hypot(cx[a] - cx[cur], cy[a] - cy[cur]))
                        claimed.add(tgt)
                        acts.append(hop)
                    o = obj.copy(); [o.add(a) for a in acts]
                    ub = upper_bound(o, A); ratios.append(o.value() / ub if ub > 0 else 1.0); det_mass += o.value()
                elif policy == "lawnmower":
                    acts = [self._lawn_next(lawn, i, sets[i], steer) for i in live]
                    o = obj.copy(); [o.add(a) for a in acts]
                    ub = upper_bound(o, A); ratios.append(o.value() / ub if ub > 0 else 1.0); det_mass += o.value()
                else:
                    raise ValueError(policy)
                plan_ms.append(1e3 * (time.perf_counter() - t0))
                for i, a in zip(live, acts):
                    if refs[i] is None or self.rng.random() >= c.p_cmd_loss:   # command delivered
                        refs[i] = self._path_ref(i, a, blocked)
                        self.planned[i] = a
                        cur = self.cell_of(self.x[i, :2])
                        self.stops += int(a == cur and self.hdg[i] != REST)
                        self.hdg[i] = move_dir(cur, a, self.n)
                    else:                                                       # command lost
                        cur = self.cell_of(self.x[i, :2]); r_, c_ = divmod(cur, self.n)
                        ahead = _free_move(r_, c_, self.hdg[i], self.n, self.n, blocked) if (c.turn_limit and self.hdg[i] != REST) else None
                        if ahead is not None and ahead in self.moves[i]:
                            refs[i] = self._path_ref(i, ahead, blocked)         # default on board: keep the course for one cell
                            self.planned[i] = ahead
                        else:
                            self.hdg[i] = REST                                  # no free cell ahead: settle on the last waypoint
            # ----- MPC loop for one epoch -----
            for _ in range(steps_per_epoch):
                zs = [(z.x, z.y, z.r, c.vbar) for z in self.nfz_now()] + [(z.x, z.y, z.r, 0.0) for z in self.static]
                for i in range(c.n_uav):
                    if refs[i] is None:
                        continue
                    if self.landed[i]:               # on the ground at the base
                        hold = np.clip(0.5 * (self.model.centres[base_cell] - self.x[i, :2]) - 1.5 * self.x[i, 2:4], -m.a_max / 2, m.a_max / 2)
                        self.plant.apply(i, hold, self.x[i], None)
                        continue
                    ref = refs[i][:m.N]
                    if len(ref) < m.N:
                        ref = np.vstack([ref, np.tile(ref[-1], (m.N - len(ref), 1))]) if len(ref) else np.tile(np.r_[self.x[i, :2], 0, 0], (m.N, 1))
                    t0 = time.perf_counter()
                    a, info = self.mpc[i].step(self.x[i], ref, zs)
                    if info["mode"] == "backup":
                        mp = self.mpc[i].p
                        infl = mp.margin + mp.backup_clearance + mp.vbar * mp.N * mp.dt + 20.0
                        close = sum(np.hypot(self.x[i, 0] - z[0], self.x[i, 1] - z[1]) - z[2] < infl for z in zs)
                        a3_viol += int(close >= 2)
                    mpc_ms.append(time.perf_counter() - t0)
                    refs[i] = refs[i][1:] if len(refs[i]) > 1 else refs[i]
                    self.plant.apply(i, a, self.x[i], info["plan"][0] if info.get("plan") is not None else None)
                    if self.record:
                        self.trace.append((self.t, i, *self.x[i], *a, *ref[0], info["mode"]))
                self.plant.advance(m.dt)          # real plants block until simulated/real time has advanced
                self.x = self.plant.states()
                self.move_nfz(m.dt)
                self.t += m.dt
                if self.record:
                    self.nfz_trace.append((self.t, [(z.x, z.y, z.r) for z in self.nfz_now()]))
                for i in range(c.n_uav):
                    if self.landed[i]:
                        continue
                    for z in self.nfz_now():
                        dcl = np.hypot(self.x[i, 0] - z.x, self.x[i, 1] - z.y) - z.r
                        min_clear = min(min_clear, dcl)
                        incursion |= dcl < 0
                    for z in self.static:
                        dcl = np.hypot(self.x[i, 0] - z.x, self.x[i, 1] - z.y) - z.r
                        min_static = min(min_static, dcl)
            for i in range(c.n_uav):
                if self.home[i] and not self.landed[i]:
                    self.landed[i] = bool(np.linalg.norm(self.x[i, :2] - self.model.centres[base_cell]) < 10.0 and np.linalg.norm(self.x[i, 2:4]) < 1.5)
                if not self.home[i] and t_stop is None:
                    reach_n += 1; reach_k += int(self.cell_of(self.x[i, :2]) == self.planned.get(i, -1))
                    for _ in self.sense(i):
                        found_times.append(self.t)
            if c.stop_when_found and t_stop is None and self.found.sum() == self.truth.sum() and self.truth.sum() > 0:
                t_stop = self.t                      # every survivor found: the search ends; recalled UAVs finish their return
        t_end = t_stop if t_stop is not None else self.t
        modes = {k: sum(mp.stats[k] for mp in self.mpc) for k in ("solved", "stored", "backup")}
        return EpisodeResult(policy=policy, seed=self.seed, n_survivors=int(self.truth.sum()),
                             found_times=found_times, found=int(self.found.sum()), t_end=t_end,
                             incursion=bool(incursion), min_clearance=float(min_clear),
                             certified_ratio=ratios, accept_rate=acc_n / acc_k if acc_k else float("nan"),
                             fallback_rate=fb_n / acc_k if acc_k else float("nan"), mpc_modes=modes,
                             plan_ms=plan_ms, mpc_ms_p95=float(1e3 * np.percentile(mpc_ms, 95)) if mpc_ms else 0.0,
                             rtb=rtb, prior_mass=prior_mass, detected_mass=self._realised(p0),
                             planned_mass=det_mass, reached_rate=reach_k / reach_n if reach_n else float("nan"),
                             min_static_clearance=float(min_static), escapes=self.escapes, exits=self.exits, a3_violation_steps=a3_viol, stops=self.stops,
                             landed=int(sum(self.landed)), t_return=float(self.t - t_end))

    # ----- helpers -----
    def _realised(self, p0):
        miss = np.ones(self.model.n_cells)
        for s in self.looks:
            cells, q = self.model.footprint(s)
            miss[cells] *= 1 - q
        return float(np.sum(p0 * (1 - miss)))

    def _home_ref(self, i, base_cell, blocked):
        """Reference of a recalled UAV: the free route to the base. While the zones cut that route, the UAV does not
        hover where it is: it waits in the nearest reachable free cell that is at least wait_clear from every moving
        zone, or, if there is none, in the reachable free cell farthest from the zones."""
        c = self.cfg
        cur = self.cell_of(self.x[i, :2])
        d = free_distances(cur, self.n, self.n, c.cell, blocked)
        if np.isfinite(d[base_cell]):
            return self._path_ref(i, base_cell, blocked, land=True)
        cand = np.flatnonzero(np.isfinite(d) & ~blocked)
        zones = self.nfz_now()
        if len(cand) == 0 or not zones:
            return self._path_ref(i, cur, blocked, land=True)
        P = self.model.centres[cand]
        clr = np.min([np.hypot(P[:, 0] - z.x, P[:, 1] - z.y) - z.r for z in zones], axis=0)
        ok = clr >= c.wait_clear
        k = cand[ok][np.argmin(d[cand[ok]])] if ok.any() else cand[np.argmax(clr - 1e-6 * d[cand])]
        return self._path_ref(i, int(k), blocked, land=True)

    def _path_ref(self, i, target, blocked, land=False):
        """Reference for one epoch along the free grid path to the waypoint."""
        if self.cfg.smooth_ref:
            return self._smooth_ref(i, target, blocked, land)
        return self._stop_go_ref(i, target, blocked, land)

    def _smooth_ref(self, i, target, blocked, land=False):
        """Reference that a point mass with |a| <= a_ref can fly. It starts from the UAV's present position and
        velocity, follows the grid path with a look-ahead point, and sets its speed so that the waypoint is passed
        at the end of the epoch (no stop). After the epoch end it keeps its velocity for 1 s and then settles on
        the waypoint; this tail is used only by the MPC horizon and when the next command is lost."""
        c, m = self.cfg, self.cfg.mpc
        cur = self.cell_of(self.x[i, :2])
        path = grid_path(cur, target, self.n, self.n, blocked)
        pts = [self.x[i, :2].copy()] + [self.model.centres[k] for k in path[1:]]
        if len(pts) == 1:
            pts.append(self.model.centres[target])
        pts = np.array(pts, float)
        L = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        pts = np.vstack([pts[0], pts[1:][L > 1e-6]]) if (L > 1e-6).any() else np.vstack([pts[0], pts[0]])
        seg = np.diff(pts, axis=0); L = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
        cum = np.r_[0, np.cumsum(L)]; s_tot = cum[-1]
        vcap = c.v_ref or c.v_cruise
        ld, T = c.ref_lookahead, c.epoch

        def at(s):
            s = min(max(s, 0.0), s_tot)
            j = min(int(np.searchsorted(cum, s, side="right")) - 1, len(L) - 1)
            return pts[j] + seg[j] / L[j] * (s - cum[j])

        p, v = self.x[i, :2].copy(), self.x[i, 2:4].copy()
        s, v_end, t_end, out = 0.0, None, 0.0, []
        for k in range(int(round(T / m.dt)) + m.N):
            t = k * m.dt
            cand = np.linspace(s, min(s + 30.0, s_tot), 31)          # progress along the path (never backwards)
            s = float(cand[np.argmin(np.linalg.norm(np.array([at(q) for q in cand]) - p, axis=1))])
            last = s_tot - s < ld
            rem = np.linalg.norm(pts[-1] - p) if last else s_tot - s
            if t < T and rem > 1.0:
                spd = min(vcap, rem / max(T - t, 1.0))
                if land:
                    spd = min(spd, np.sqrt(1.6 * c.a_ref * rem))
                d = (pts[-1] if last else at(s + ld)) - p
                vdes = d / max(np.linalg.norm(d), 1e-9) * spd
            else:
                if v_end is None:
                    v_end, t_end = v.copy(), t
                vdes = v_end if (not land and t - t_end < 1.0) else np.clip(0.5 * (pts[-1] - p), -vcap, vcap)
            a = (vdes - v) / c.ref_tau
            na = np.linalg.norm(a)
            if na > c.a_ref:
                a *= c.a_ref / na
            p = p + v * m.dt + 0.5 * a * m.dt ** 2
            v = v + a * m.dt
            out.append(np.r_[p, v])
        return np.array(out)

    def _stop_go_ref(self, i, target, blocked, land=False):
        """Time-parametrised reference along the free grid path at constant speed, stopping at the waypoint."""
        c, m = self.cfg, self.cfg.mpc
        cur = self.cell_of(self.x[i, :2])
        path = grid_path(cur, target, self.n, self.n, blocked)
        pts = [self.x[i, :2].copy()] + [self.model.centres[k] for k in path[1:]]
        if len(pts) == 1:
            pts.append(self.model.centres[target])
        pts = np.array(pts)
        seg = np.diff(pts, axis=0); L = np.linalg.norm(seg, axis=1); s_tot = L.sum()
        vr = c.v_ref or c.v_cruise
        n_steps = max(1, int(np.ceil(s_tot / (vr * m.dt))))
        s = np.minimum(np.arange(1, n_steps + 1) * vr * m.dt, s_tot)
        cum = np.r_[0, np.cumsum(L)]
        out = []
        for sk in s:
            j = min(int(np.searchsorted(cum, sk, side="right")) - 1, len(L) - 1)
            u = seg[j] / max(L[j], 1e-9)
            pos = pts[j] + u * (sk - cum[j])
            vel = u * vr if sk < s_tot - 1e-6 else np.zeros(2)
            out.append(np.r_[pos, vel])
        return np.array(out)

    def _lawnmower_routes(self):
        """Boustrophedon strips split across UAVs (classical baseline)."""
        n, routes = self.n, []
        rows_per = int(np.ceil(n / self.cfg.n_uav))
        for i in range(self.cfg.n_uav):
            seq = []
            for r in range(i * rows_per, min(n, (i + 1) * rows_per), 2):   # every second row (footprint ~2 cells)
                cols = range(n) if ((r // 2) % 2 == 0) else range(n - 1, -1, -1)
                seq += [r * n + col for col in cols]
            routes.append(seq)
        return {"routes": routes, "idx": [0] * self.cfg.n_uav}

    def _lawn_next(self, lawn, i, A, steer=None):
        cx, cy = self.model.centres.T
        route, Aset = lawn["routes"][i], set(A)
        k = lawn["idx"][i]
        while k < len(route) - 1 and route[k + 1] in Aset:   # go as far along the strip as one epoch allows
            k += 1
        if route[k] == self.cell_of(self.x[i, :2]) and k < len(route) - 1:
            k += 1                                            # next strip is more than one move away: head for it
        lawn["idx"][i] = k
        tgt = route[k]
        if steer is not None and self.cfg.turn_limit:
            _, hop = steer(i, [tgt])
            if hop is not None:
                return hop
        return min(A, key=lambda a: np.hypot(cx[a] - cx[tgt], cy[a] - cy[tgt]))


def city_config(path: str, n_uav: int = 4, t_max: float = 600.0, **kw) -> SimConfig:
    """Mission settings for the AirSim CityEnviron runs (static obstacles from hil/city_obstacles.py)."""
    import json
    d = json.load(open(path))
    off = d["offset"]
    kw.setdefault("mpc", MPCParams(margin=10.0, v_max=10.0, vbar=2.0, v_evade=4.0, max_nfz=12))
    kw.setdefault("v_cruise", 8.0)
    kw.setdefault("v_ref", 10.0)
    kw.setdefault("epoch", 7.0)
    return SimConfig(size=d["size"], cell=d["cell"], n_uav=n_uav, base=(off, off),
                     t_max=t_max, endurance=1e9, sigma=55.0, radius=80.0, n_survivor_expected=5.0, n_clusters=2,
                     n_nfz=2, nfz_r=(40.0, 70.0), vbar=2.0, static_obstacles=tuple(map(tuple, d["obstacles"])), **kw)


def policy_config(cfg: SimConfig, policy: str) -> SimConfig:
    """Settings a policy flies with. The lawnmower baseline flies straight strips, so it need not slow down for
    turns: it moves one cell per epoch at the cruise speed (epoch = cell / v_cruise) and looks from every cell."""
    if policy == "lawnmower":
        return replace(cfg, epoch=cfg.cell / cfg.v_cruise, reach_cells=1.0)
    return cfg


def run_episode(policy: str, seed: int, cfg: Optional[SimConfig] = None, proposer=None) -> dict:
    r = Mission(policy_config(cfg or SimConfig(), policy), seed).run(policy, proposer)
    return asdict(r)
