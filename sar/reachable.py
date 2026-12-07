"""Reachable waypoint sets under no-fly-zone constraints.

A_i(k) is the set of grid cells that UAV i can reach within one tactical
epoch (duration dt_epoch at cruise speed v) along a path that stays outside
every no-fly zone (NFZ) inflated by a safety margin. Encoding travel here is
what makes the per-epoch choice a partition-matroid problem: each UAV picks
one element of its own reachable set.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass
class NFZ:
    """Circular no-fly zone moving with constant velocity (bounded speed)."""
    x: float
    y: float
    r: float
    vx: float = 0.0
    vy: float = 0.0

    def at(self, t: float) -> "NFZ":
        return NFZ(self.x + self.vx * t, self.y + self.vy * t, self.r, self.vx, self.vy)

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))


def blocked_mask(centres: np.ndarray, nfzs, margin: float, horizon: float = 0.0) -> np.ndarray:
    """Cells whose centre lies within r + margin + v_max * horizon of any NFZ.

    The extra v * horizon term is the constraint tightening of Theorem 5: a
    cell that is free now stays free for the whole epoch if the NFZ cannot
    move further than v * horizon in that time.
    """
    blocked = np.zeros(len(centres), dtype=bool)
    for z in nfzs:
        d = np.hypot(centres[:, 0] - z.x, centres[:, 1] - z.y)
        blocked |= d <= z.r + margin + z.speed * horizon
    return blocked


def reachable_cells(start: int, n_rows: int, n_cols: int, cell_size: float,
                    blocked: np.ndarray, max_dist: float) -> dict[int, float]:
    """Dijkstra over the 8-connected free grid; returns {cell: path length}.

    The start cell is always included (hovering is always feasible), even if a
    moving NFZ has just reached it, so that the action set is never empty.
    """
    dist = {start: 0.0}
    heap = [(0.0, start)]
    steps = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, np.inf):
            continue
        r, c = divmod(u, n_cols)
        for dr, dc in steps:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < n_rows and 0 <= cc < n_cols):
                continue
            v = rr * n_cols + cc
            if blocked[v]:
                continue
            # No corner cutting past a blocked cell (same rule as grid_path, so that the
            # path flown to a reachable cell is never longer than its reachable-set length).
            if dr and dc and (blocked[r * n_cols + cc] or blocked[rr * n_cols + c]):
                continue
            nd = d + cell_size * (1.4142135623730951 if dr and dc else 1.0)
            if nd <= max_dist + 1e-9 and nd < dist.get(v, np.inf):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def grid_path(a: int, b: int, n_rows: int, n_cols: int, blocked: np.ndarray) -> list[int]:
    """Shortest 8-connected free path of cells from a to b (no corner cutting).
    Cell a may be blocked (a UAV caught by a moving NFZ must be able to leave).
    Returns [a] if b is unreachable."""
    dist, prev, h = {a: 0.0}, {}, [(0.0, a)]
    while h:
        d, u = heapq.heappop(h)
        if u == b:
            break
        if d > dist[u]:
            continue
        r, c = divmod(u, n_cols)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr or dc) and 0 <= rr < n_rows and 0 <= cc < n_cols:
                    v = rr * n_cols + cc
                    if blocked[v] or (dr and dc and (blocked[r * n_cols + cc] or blocked[rr * n_cols + c])):
                        continue
                    nd = d + (1.4142135623730951 if dr and dc else 1.0)
                    if nd < dist.get(v, np.inf):
                        dist[v], prev[v] = nd, u
                        heapq.heappush(h, (nd, v))
    if b not in dist:
        return [a]
    path = [b]
    while path[-1] != a:
        path.append(prev[path[-1]])
    return path[::-1]


def free_distances(src: int, n_rows: int, n_cols: int, cell_size: float, blocked: np.ndarray) -> np.ndarray:
    """Free-space path length (m) from src to every cell (inf if unreachable)."""
    d = reachable_cells(src, n_rows, n_cols, cell_size, blocked, np.inf)
    out = np.full(n_rows * n_cols, np.inf)
    for k, v in d.items():
        out[k] = v
    return out


# ----------------------------------------------------------------------------------------------------------
# Turn-limited moves. A UAV that arrived in its cell by a move in direction h (one of eight) may continue in
# direction h or turn by 45 degrees to either side; a UAV at rest may leave in any direction. The planner is
# offered a stop only when no forward cell leads on (turn_reachable); the fallback route of the strategic layer may
# also stop (TurnGraph), at a high cost, so every free cell stays reachable. The sets stay finite and each UAV
# picks one element of its own set, so the choice is still a partition-matroid problem.
DIRS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))      # (d_row, d_col), 45 deg apart
REST = 8                                                                            # heading index of a UAV at rest


def move_dir(a: int, b: int, n_cols: int):
    """Direction index of the one-cell move a -> b, or REST if it is not a one-cell move."""
    ra, ca = divmod(a, n_cols); rb, cb = divmod(b, n_cols)
    d = (rb - ra, cb - ca)
    return DIRS.index(d) if d in DIRS else REST


def _free_move(r, c, k, n_rows, n_cols, blocked):
    dr, dc = DIRS[k]; rr, cc = r + dr, c + dc
    if not (0 <= rr < n_rows and 0 <= cc < n_cols) or blocked[rr * n_cols + cc]:
        return None
    if dr and dc and (blocked[r * n_cols + cc] or blocked[rr * n_cols + c]):      # no corner cutting
        return None
    return rr * n_cols + cc


def _forward(h):
    return range(8) if h == REST else ((h - 1) % 8, h, (h + 1) % 8)


def turn_moves(cur: int, h: int, n_rows: int, n_cols: int, cell_size: float, blocked: np.ndarray) -> dict[int, float]:
    """{cell: path length} of every move the vehicle can make in one epoch from cell cur with heading h:
    the free cells straight ahead and 45 deg to either side (any free neighbour from rest), and a stop."""
    r, c = divmod(cur, n_cols)
    out = {}
    for k in _forward(h):
        v = _free_move(r, c, k, n_rows, n_cols, blocked)
        if v is not None:
            out[v] = cell_size * (1.4142135623730951 if k % 2 else 1.0)
    out[cur] = 0.0
    return out


def turn_reachable(cur: int, h: int, n_rows: int, n_cols: int, cell_size: float, blocked: np.ndarray) -> dict[int, float]:
    """{cell: path length} of the waypoints offered to the planner for a UAV in cell cur with heading h.
    A moving UAV is offered the forward cells from which it can again move forward (so that it turns along the
    area boundary or a zone instead of flying into a dead end). It is offered a stop only if no such cell exists;
    a UAV at rest is offered every such neighbour and its own cell."""
    r, c = divmod(cur, n_cols)
    out, dead = {}, {}
    for k in _forward(h):
        v = _free_move(r, c, k, n_rows, n_cols, blocked)
        if v is None:
            continue
        rv, cv = divmod(v, n_cols)
        ok = any(_free_move(rv, cv, j, n_rows, n_cols, blocked) is not None for j in ((k - 1) % 8, k, (k + 1) % 8))
        (out if ok else dead)[v] = cell_size * (1.4142135623730951 if k % 2 else 1.0)
    if not out:
        out = dead
        out[cur] = 0.0                                   # stop (always feasible)
    elif h == REST:
        out[cur] = 0.0
    return out


class TurnGraph:
    """Shortest turn-limited paths on the free grid. State = (cell, heading), heading in 0..7 or REST.
    A stop costs stop_cells cell lengths, so a route loops round rather than stops unless the loop is much longer."""

    def __init__(self, n_rows: int, n_cols: int, cell_size: float, blocked: np.ndarray, stop_cells: float = 8.0):
        from scipy.sparse import csr_matrix
        self.nr, self.nc, self.cell = n_rows, n_cols, cell_size
        N = n_rows * n_cols
        R, C = np.divmod(np.arange(N), n_cols)
        rows, cols, w = [], [], []
        ok = {}
        for k, (dr, dc) in enumerate(DIRS):
            rr, cc = R + dr, C + dc
            m = (rr >= 0) & (rr < n_rows) & (cc >= 0) & (cc < n_cols)
            tgt = np.where(m, rr * n_cols + cc, 0)
            m &= ~blocked[tgt]
            if dr and dc:
                m &= ~blocked[R * n_cols + np.clip(cc, 0, n_cols - 1)] & ~blocked[np.clip(rr, 0, n_rows - 1) * n_cols + C]
            ok[k] = (m, tgt)
        for h in range(9):
            for k in (range(8) if h == REST else ((h - 1) % 8, h, (h + 1) % 8)):
                m, tgt = ok[k]
                src = np.flatnonzero(m)
                rows.append(src * 9 + h); cols.append(tgt[src] * 9 + k)
                w.append(np.full(len(src), cell_size * (1.4142135623730951 if k % 2 else 1.0)))
        for h in range(8):                                # stop
            src = np.arange(N)
            rows.append(src * 9 + h); cols.append(src * 9 + REST); w.append(np.full(N, stop_cells * cell_size))
        self.g = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(N * 9, N * 9))

    def from_state(self, cur: int, h: int):
        """Returns (dist per cell, first_hop(target) -> cell or None)."""
        from scipy.sparse.csgraph import dijkstra
        src = cur * 9 + h
        d, pred = dijkstra(self.g, directed=True, indices=src, return_predecessors=True)
        D = d.reshape(-1, 9)
        dist = D.min(axis=1)

        def first_hop(target: int):
            s = target * 9 + int(np.argmin(D[target]))
            if not np.isfinite(d[s]) or s == src:
                return None
            while pred[s] != src:
                s = pred[s]
                if s < 0:
                    return None
            return int(s // 9)
        return dist, first_hop
