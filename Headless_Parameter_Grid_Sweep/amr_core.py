"""Headless core of the AMR A* parameter sweep: warehouse model, A* (no event log) and the sense-replan-move loop.
Shares MOVES8, ORTHO, DIAG and the octile heuristic with warehouse_amr.py (imported; the GUI is never started)."""
import heapq, os, sys, time
_d = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_d, os.path.dirname(_d), os.getcwd()]      # find warehouse_amr.py next to / above this folder
import warehouse_amr as W0
from warehouse_amr import MOVES8, ORTHO, DIAG, heuristic
INF = float("inf")

def can_step(b, u, v):
    """v in bounds, free, and (for diagonals) no corner cutting."""
    return (0 <= v[0] < len(b) and 0 <= v[1] < len(b[0]) and not b[v[0]][v[1]]
            and (u[0] == v[0] or u[1] == v[1] or not (b[u[0]][v[1]] or b[v[0]][u[1]])))

def step_cost(a, b): return DIAG if a[0] != b[0] and a[1] != b[1] else ORTHO
def path_cost(p): return sum(map(step_cost, p, p[1:]))

def build_walls(H, Wd):
    nrr, ncc = (H - 4) // 4, (Wd - 6) // 7               # rack rows / columns tiled over the floor (2x5 racks, 2-cell aisles)
    return [[r in (0, H - 1) or c in (0, Wd - 1) or
             (3 <= r <= 4 * nrr and (r - 3) % 4 < 2 and 3 <= c <= 7 * ncc and (c - 3) % 7 < 5)
             for c in range(Wd)] for r in range(H)]

def stations(H, Wd):
    """Charger S, dock D and pick-ups P scaled from the 20x34 baseline and snapped to aisle rows."""
    aisles = [r for r in range(3, (H - 4) // 4 * 4 + 1) if (r - 3) % 4 >= 2]
    P = [(min(aisles, key=lambda r: (abs(r - a * H), r)), max(1, min(Wd - 2, round(b * Wd))))
         for a, b in [(6 / 20, 12 / 34), (6 / 20, 26 / 34), (10 / 20, 5 / 34)]]
    return (H - 2, 1), (H - 3, Wd - 3), P

def astar_nolog(blocked, start, goal):
    """Same expansion order / tie-breaking as warehouse_amr.astar. Returns (path, nodes popped)."""
    h0 = heuristic(start, goal)
    heap, g, parent, closed, n = [(h0, h0, 0, start)], {start: 0}, {start: None}, set(), 0
    while heap:
        u = heapq.heappop(heap)[3]
        if u in closed: continue
        closed.add(u)
        if u == goal:
            path = []
            while u: path.append(u); u = parent[u]
            return path[::-1], len(closed)
        gu = g[u]
        for dr, dc, cost in MOVES8:
            v = (u[0] + dr, u[1] + dc)
            if v not in closed and can_step(blocked, u, v) and gu + cost < g.get(v, INF):
                g[v], parent[v], n = gu + cost, u, n + 1
                heapq.heappush(heap, (gu + cost + (h := heuristic(v, goal)), h, n, v))
    return [], len(closed)

class World:
    def __init__(self, H, Wd):
        self.H, self.W, self.walls = H, Wd, build_walls(H, Wd)
        self.S, self.D, self.P = stations(H, Wd)
        self.free = [(r, c) for r in range(H) for c in range(Wd) if not self.walls[r][c]]
        nodes = [self.S] + [x for p in self.P for x in (p, self.D)]      # S -> P1 -> D -> P2 -> D -> P3 -> D
        self.legs = list(zip(nodes, nodes[1:]))
        self.N_base = sum(astar_nolog(self.walls, a, b)[1] for a, b in self.legs)   # kappa denominator

    def truth(self, hidden):
        t = [row[:] for row in self.walls]
        for r, c in hidden: t[r][c] = True
        return t

    def omniscient(self, hidden):
        """C_opt = sum of optimal leg costs on static + hidden obstacles, or None if some leg is unsolvable."""
        t, tot = self.truth(hidden), 0
        for a, b in self.legs:
            p = astar_nolog(t, a, b)[0]
            if not p: return None
            tot += path_cost(p)
        return tot

    def sample_hidden(self, rho, rng, max_try=200):
        banned = {self.S, self.D, *self.P}
        cand, k = [x for x in self.free if x not in banned], round(rho * len(self.free))
        for _ in range(max_try):
            hid = set(rng.sample(cand, k))
            if (c := self.omniscient(hid)) is not None: return hid, c
        raise RuntimeError("no solvable layout")

def los(b, src, dst):
    """Line of sight, same rule as Sim.los in warehouse_amr.py (dst itself may be blocked)."""
    r, c = src
    nr, nc = abs(dst[0] - r), abs(dst[1] - c)
    if max(nr, nc) <= 1: return True
    sr, sc, ir, ic = 1 if dst[0] > r else -1, 1 if dst[1] > c else -1, 0, 0
    while ir < nr or ic < nc:
        d = (1 + 2 * ic) * nr - (1 + 2 * ir) * nc
        if d == 0:
            if b[r + sr][c] and b[r][c + sc]: return False
            r, c, ir, ic = r + sr, c + sc, ir + 1, ic + 1
        elif d < 0: c, ic = c + sc, ic + 1
        else: r, ir = r + sr, ir + 1
        if (r, c) != dst and b[r][c]: return False
    return True

def run_mission(world, hidden, radius, t_mem, c_opt, max_ticks=None):
    """Sense-replan-move loop; returns the metric dict (eta, kappa, R, planning times, ...)."""
    if not isinstance(c_opt, (int, float)) or c_opt <= 0:
        raise ValueError("c_opt must be a positive numeric cost; check that World.omniscient(hidden) found a route "
                         "before calling run_mission.")
    truth, known = world.truth(hidden), [row[:] for row in world.walls]     # M_known := M_static
    hid, seen, log = list(hidden), {}, []      # seen: tick each hidden cell was last observed; log: (seconds, pops) per A* call
    cap = max_ticks or 30 * c_opt // ORTHO + 500
    pos, t, R, c_act, ok = world.S, 0, 0, 0, True

    def sense():                               # square Chebyshev window of radius `radius`, gated by line of sight
        new = False
        for r, c in hid:
            if abs(r - pos[0]) <= radius and abs(c - pos[1]) <= radius and los(truth, pos, (r, c)):
                seen[r, c] = t
                new, known[r][c] = new or not known[r][c], True
        return new

    def plan(goal):
        t0 = time.perf_counter()
        p, n = astar_nolog(known, pos, goal)
        log.append((time.perf_counter() - t0, n))
        return p

    sense()
    for _, goal in world.legs:
        path = plan(goal)                      # initial plan of the leg (not counted in R)
        while ok and pos != goal:
            t += 1
            if not (ok := t <= cap): break
            if t_mem > 0:                      # 1) forget obstacles not re-observed for more than T_mem ticks
                for (r, c), s in seen.items():
                    if known[r][c] and t - s > t_mem: known[r][c] = False
            if sense() and not all(can_step(known, u, v) for u, v in zip(path, path[1:])):   # 2) sense, 3) validate
                R += 1
                if not (path := plan(goal)): ok = False; break      # from-scratch replan
            c_act += step_cost(pos, path[1])
            pos, path = path[1], path[1:]
            if pos == goal: sense()
        if not ok: break
    t_plan, n_exp = 1e3 * sum(s for s, _ in log), sum(n for _, n in log)
    return dict(ok=ok, R=R, eta=100.0 * (c_act - c_opt) / c_opt, kappa=n_exp / world.N_base, t_total_ms=t_plan,
                t_mean_ms=t_plan / len(log), ticks=t, c_act=c_act, c_opt=c_opt, n_exp=n_exp)
