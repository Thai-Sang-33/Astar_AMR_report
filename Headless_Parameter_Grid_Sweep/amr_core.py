"""Headless core for the AMR A* parameter sweep.
Shares heuristic / can_step / MOVES / costs / the baseline layout with warehouse_amr.py (pygame is stubbed,
the GUI is never started).  astar_nolog() is the same search as warehouse_amr.astar() minus the event log;
equivalence is verified in validate.py."""
import sys, types, heapq, random, time
sys.modules.setdefault("pygame", types.ModuleType("pygame"))
import os
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.getcwd()]  # find warehouse_amr.py next to / above this folder
import warehouse_amr as W0
from warehouse_amr import MOVES, ORTHO, DIAG, heuristic, can_step

# ---------------------------------------------------------------- world construction
def build_walls(H, Wd):
    nrr, ncc = (H - 4) // 4, (Wd - 6) // 7          # rack rows / rack columns that tile the floor
    return [[r in (0, H - 1) or c in (0, Wd - 1) or
             (3 <= r <= 4 * nrr and (r - 3) % 4 < 2 and 3 <= c <= 7 * ncc and (c - 3) % 7 < 5)
             for c in range(Wd)] for r in range(H)]

def stations(H, Wd):
    nrr = (H - 4) // 4
    aisles = [r for r in range(3, 4 * nrr + 1) if (r - 3) % 4 >= 2]
    snap = lambda fr: min(aisles, key=lambda r: (abs(r - fr * H), r))
    fr = [(6 / 20, 12 / 34), (6 / 20, 26 / 34), (10 / 20, 5 / 34)]
    P = [(snap(a), max(1, min(Wd - 2, round(b * Wd)))) for a, b in fr]
    return (H - 2, 1), (H - 3, Wd - 3), P

def astar_nolog(blocked, start, goal):
    """Identical expansion order / tie-breaking to warehouse_amr.astar. Returns (path, n_popped)."""
    h0 = heuristic(start, goal)
    heap, g_cost, parent, closed, n, pops = [(h0, h0, 0, start)], {start: 0}, {start: None}, set(), 0, 0
    while heap:
        _, h, _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u); pops += 1
        if u == goal:
            path = [u]
            while parent[path[-1]]:
                path.append(parent[path[-1]])
            return path[::-1], pops
        gu = g_cost[u]
        for dr, dc, cost in MOVES:
            v = (u[0] + dr, u[1] + dc)
            if v in closed or not can_step(blocked, u, v):
                continue
            g, old = gu + cost, g_cost.get(v)
            if old is None or g < old:
                hv = heuristic(v, goal)
                g_cost[v], parent[v] = g, u
                n += 1
                heapq.heappush(heap, (g + hv, hv, n, v))
    return [], pops

def path_cost(p):
    return sum(DIAG if (a[0] != b[0] and a[1] != b[1]) else ORTHO for a, b in zip(p, p[1:]))

class World:
    def __init__(self, H, Wd):
        self.H, self.W = H, Wd
        self.walls = build_walls(H, Wd)
        self.S, self.D, self.P = stations(H, Wd)
        self.free = [(r, c) for r in range(H) for c in range(Wd) if not self.walls[r][c]]
        self.legs = [(self.S, self.P[0]), (self.P[0], self.D), (self.D, self.P[1]),
                     (self.P[1], self.D), (self.D, self.P[2]), (self.P[2], self.D)]
        # obstacle-free baseline expansions (denominator of kappa)
        self.N_base = sum(astar_nolog(self.walls, a, b)[1] for a, b in self.legs)

    def truth(self, hidden):
        t = [row[:] for row in self.walls]
        for r, c in hidden: t[r][c] = True
        return t

    def omniscient(self, hidden):
        """Return C_opt (sum of optimal leg costs on static+hidden) or None if any leg is unsolvable."""
        t, tot = self.truth(hidden), 0
        for a, b in self.legs:
            p, _ = astar_nolog(t, a, b)
            if not p: return None
            tot += path_cost(p)
        return tot

    def sample_hidden(self, rho, rng, max_try=200):
        banned = {self.S, self.D, *self.P}
        cand = [x for x in self.free if x not in banned]
        k = round(rho * len(self.free))
        for _ in range(max_try):
            hid = set(rng.sample(cand, k))
            c = self.omniscient(hid)
            if c is not None: return hid, c
        raise RuntimeError("no solvable layout")

# ---------------------------------------------------------------- closed-loop mission
def los(blocked, src, dst):
    """Same line-of-sight rule as Sim.los in warehouse_amr.py (dst itself may be blocked)."""
    r, c = src
    dr, dc = dst[0] - r, dst[1] - c
    nr, nc = abs(dr), abs(dc)
    if max(nr, nc) <= 1: return True
    sr, sc, ir, ic = (1 if dr > 0 else -1), (1 if dc > 0 else -1), 0, 0
    while ir < nr or ic < nc:
        d = (1 + 2 * ic) * nr - (1 + 2 * ir) * nc
        if d == 0:
            if blocked[r + sr][c] and blocked[r][c + sc]: return False
            r += sr; c += sc; ir += 1; ic += 1
        elif d < 0:
            c += sc; ic += 1
        else:
            r += sr; ir += 1
        if (r, c) != dst and blocked[r][c]: return False
    return True

def run_mission(world, hidden, radius, t_mem, c_opt, max_ticks=None):
    """Sense-replan-move loop of Sec. 'Closed-Loop Sense-Replan-Move Execution'. Returns metric dict."""
    truth = world.truth(hidden)
    known = [row[:] for row in world.walls]          # M_known := M_static
    last_seen, known_h = {}, set()
    pos, t = world.S, 0
    n_exp = R = 0
    t_plan = 0.0
    n_calls = 0
    c_act = 0
    cap = max_ticks or (30 * c_opt // ORTHO + 500)
    hid = list(hidden)

    def sense():
        r0, c0 = pos
        found = False
        for (r, c) in hid:
            if abs(r - r0) <= radius and abs(c - c0) <= radius and los(truth, pos, (r, c)):
                last_seen[(r, c)] = t
                if not known[r][c]:
                    known[r][c] = True; known_h.add((r, c)); found = True
        return found

    def plan(goal):
        nonlocal n_exp, t_plan, n_calls
        t0 = time.perf_counter()
        p, n = astar_nolog(known, pos, goal)
        t_plan += time.perf_counter() - t0
        n_exp += n; n_calls += 1
        return p

    sense()
    ok = True
    for a, goal in world.legs:
        assert pos == a
        path = plan(goal)                                 # initial plan of the leg (not counted in R)
        while pos != goal:
            t += 1
            if t > cap: ok = False; break
            if t_mem > 0:                                 # 1) memory decay
                for x in [x for x in known_h if t - last_seen[x] > t_mem]:
                    known[x[0]][x[1]] = False; known_h.discard(x)
            changed = sense()                             # 2) local perception
            if changed and not all(can_step(known, u, v) for u, v in zip(path, path[1:])):
                R += 1                                    # 3) from-scratch replan
                path = plan(goal)
                if not path: ok = False; break
            nxt = path[1]
            c_act += DIAG if (nxt[0] != pos[0] and nxt[1] != pos[1]) else ORTHO
            pos, path = nxt, path[1:]
            if pos == goal: sense()
        if not ok: break
    return dict(ok=ok, R=R, eta=100.0 * (c_act - c_opt) / c_opt, kappa=n_exp / world.N_base,
                t_total_ms=1e3 * t_plan, t_mean_ms=1e3 * t_plan / max(1, n_calls), ticks=t,
                c_act=c_act, c_opt=c_opt, n_exp=n_exp)
