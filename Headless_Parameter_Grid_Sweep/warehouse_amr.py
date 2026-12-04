"""
Warehouse AMR simulator (8-direction A*, 20x34 grid). Needs: pygame

    1-3       queue pick-up shelf (or select P1..P3 in Edit mode)
    G/Enter   go (repeats last order if none queued)      H  send home to charger
    X         clear order        E  edit pick-ups (click/drag)      A  A* visualization
    [ / ]     slower / faster A* playback      Space  pause      N  one step
    R         reset (Shift+R also resets pick-ups)             Esc  quit
"""
import argparse, heapq, math
from dataclasses import dataclass
from functools import lru_cache
import pygame

ORTHO, DIAG = 10, 14
MOVES = [(-1, 0, ORTHO), (1, 0, ORTHO), (0, -1, ORTHO), (0, 1, ORTHO),
         (-1, -1, DIAG), (-1, 1, DIAG), (1, -1, DIAG), (1, 1, DIAG)]
ROWS, COLS, DOCK_COLS = 20, 34, (29, 32)
WALLS = [[r in (0, ROWS - 1) or c in (0, COLS - 1) or
          (3 <= r <= 16 and (r - 3) % 4 < 2 and 3 <= c <= 28 and (c - 3) % 7 < 5)
          for c in range(COLS)] for r in range(ROWS)]


@dataclass(eq=False)
class Station:
    key: str; cell: tuple; kind: str


DEFAULT_PICKUPS = [(6, 12), (6, 26), (10, 5)]
CHARGER, DOCK = Station("S", (18, 1), "charge"), Station("D", (17, 31), "dock")
PICKUPS = [Station(f"P{i + 1}", c, "pickup") for i, c in enumerate(DEFAULT_PICKUPS)]
STATIONS = [CHARGER, *PICKUPS, DOCK]
SURPRISE_OBSTACLES = [(14, 2), (9, 5), (8, 16), (12, 23), (5, 15), (6, 15)]
SPEED, MAX_STEPS = 5, 10
VIZ_SPEEDS = [1, 2, 4, 8, 12, 20, 40, 80, 160, 400]

BG, BORDER, TEXT, DIM, FLOOR, GRID, WALL = (236,) * 3, (140,) * 3, (20,) * 3, (105,) * 3, (255,) * 3, (222,) * 3, (80,) * 3
DOCK_FLOOR, SHELF, OBST, OBST_EDGE = (222, 238, 246), (184, 140, 92), (225, 30, 30), (120, 10, 10)
AMR_COL, PATH_COL, TRAIL_COL, GOAL_COL = (30, 100, 220), (0, 170, 60), (150, 185, 240), (230, 120, 0)
OPEN_COL, CLOSED_COL, BACK_COL = (60, 190, 90), (110, 130, 240), (255, 165, 40)
BTN, BTN_HOVER, BTN_ACTIVE, EDIT_ACTIVE = (226,) * 3, (208, 220, 238), (165, 205, 255), (255, 210, 130)
MARK = {"charge": (60, 160, 90), "pickup": (150, 80, 200), "dock": (0, 150, 150)}
LEGEND = [("AMR", "sq", AMR_COL), ("Path", "line", PATH_COL), ("Trail", "line", TRAIL_COL),
          ("Open", "box", OPEN_COL), ("Closed", "box", CLOSED_COL), ("Backtrack", "sq", BACK_COL),
          ("A* explored", "sq", (250, 225, 100)), ("Sensor", "box", (60, 120, 255)), ("Shelf", "sq", SHELF),
          ("Surprise obstacle (found by sensor)", "sq", OBST), ("Pick-up P1-P3", "sq", MARK["pickup"]),
          ("Charger S", "sq", MARK["charge"]), ("Dock D", "sq", MARK["dock"])]
M, HEADER_H, CTRL_H, BOTTOM_H = 12, 34, 32, 154


def heuristic(a, b):
    """Octile distance."""
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return ORTHO * (dx + dy) - (2 * ORTHO - DIAG) * min(dx, dy)


def can_step(blocked, u, v):
    """Diagonals can't cut corners (the border is always a wall, so no bounds check is needed)."""
    return not blocked[v[0]][v[1]] and (u[0] == v[0] or u[1] == v[1] or
                                        not (blocked[u[0]][v[1]] or blocked[v[0]][u[1]]))


def astar(blocked, start, goal):
    """Returns (path, events). Event = (kind, cell, parent, g, h), kind: init/pop/new/better/worse/goal/fail."""
    h0 = heuristic(start, goal)
    heap, g_cost, parent, closed, n = [(h0, h0, 0, start)], {start: 0}, {start: None}, set(), 0
    ev = [("init", start, None, 0, h0)]
    while heap:
        _, h, _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        ev.append(("pop", u, parent[u], g_cost[u], h))
        if u == goal:
            path = [u]
            while parent[path[-1]]:
                path.append(parent[path[-1]])
            return path[::-1], ev + [("goal", u, None, 0, 0)]
        for dr, dc, cost in MOVES:
            v = (u[0] + dr, u[1] + dc)
            if v in closed or not can_step(blocked, u, v):
                continue
            g, hv, old = g_cost[u] + cost, heuristic(v, goal), g_cost.get(v)
            if old is None or g < old:
                ev.append(("new" if old is None else "better", v, u, g, hv))
                g_cost[v], parent[v] = g, u
                n += 1
                heapq.heappush(heap, (g + hv, hv, n, v))
            else:
                ev.append(("worse", v, u, g, hv))
    return [], ev + [("fail", None, None, 0, 0)]


class Sim:
    """The AMR's brain. It only knows the static map; hidden obstacles are learned when the sensor passes
    over them, and a blocked route is replanned. queue = shelves waiting, cycle = whole order (progress/repeat),
    tasks = stops of the current job (tasks[0] is the A* goal). With nothing to do the AMR stays put."""

    def __init__(self, radius, max_ticks=0):
        self.R, self.max_ticks = radius, max_ticks
        self.hidden = set(SURPRISE_OBSTACLES)
        self.known = [row[:] for row in WALLS]
        self.t, self.pos, self.carrying, self.done = 0, CHARGER.cell, False, False
        self.trail, self.path = [self.pos], []
        self.queue, self.cycle, self.tasks, self.active = [], [], [], None
        self.exp, self.trace, self.serial = [], [], 0
        self.hold = self.pending_move = self.replan_due = self.arrive_due = False
        self.found = []
        self.sense()

    target = property(lambda self: self.tasks[0] if self.tasks else None)
    goal = property(lambda self: self.target and self.target.cell)

    def blocked(self, r, c):
        return WALLS[r][c] or (r, c) in self.hidden

    def los(self, src, dst):
        """True if dst can be sensed from src: nothing blocked strictly between (dst itself may be blocked)."""
        r, c = src
        dr, dc = dst[0] - r, dst[1] - c
        nr, nc = abs(dr), abs(dc)
        if max(nr, nc) <= 1:
            return True
        sr, sc, ir, ic = (1 if dr > 0 else -1), (1 if dc > 0 else -1), 0, 0
        while ir < nr or ic < nc:
            d = (1 + 2 * ic) * nr - (1 + 2 * ir) * nc
            if d == 0:                       # ray passes exactly through a cell corner
                if self.blocked(r + sr, c) and self.blocked(r, c + sc):
                    return False
                r += sr; c += sc; ir += 1; ic += 1
            elif d < 0:
                c += sc; ic += 1
            else:
                r += sr; ir += 1
            if (r, c) != dst and self.blocked(r, c):
                return False
        return True

    def sense(self):
        r0, c0, R = *self.pos, self.R
        cells = [(r, c) for r in range(max(0, r0 - R), min(ROWS, r0 + R + 1))
                 for c in range(max(0, c0 - R), min(COLS, c0 + R + 1)) if self.los(self.pos, (r, c))]
        self.visible = [x for x in cells if not self.blocked(*x)]
        for r, c in cells:
            if (r, c) in self.hidden and not self.known[r][c]:
                self.known[r][c] = True
                self.found.append((r, c))

    def path_ok(self):
        p = self.path
        return len(p) > 1 and all(can_step(self.known, a, b) for a, b in zip(p, p[1:]))

    def _plan(self):
        self.path, self.trace = astar(self.known, self.pos, self.goal)
        self.exp = [e[1] for e in self.trace if e[0] == "pop"]
        self.serial += 1

    def order_status(self):
        """The order as chosen, each shelf marked done / active / pending."""
        n = len(self.cycle) - len(self.queue)
        return [(st, "pending" if i >= n else "active" if self.active and i == n - 1 else "done")
                for i, st in enumerate(self.cycle)]

    def add_pickup(self, st):
        if not self.tasks and not self.queue:
            self.cycle = []
        self.queue.append(st)
        self.cycle.append(st)

    def on_station_moved(self, st):
        if self.target is st and not self.done:
            self._begin_task()

    def start(self):
        if not (self.done or self.tasks):
            self.queue = self.queue or list(self.cycle)
            self._next_job()

    def clear_order(self):
        self.queue, self.cycle = [], []

    def go_charge(self):
        """Cancel pending orders and go home (a carried load is delivered to the dock first)."""
        if self.done:
            return
        self.queue, self.cycle = [], []
        if self.carrying:
            keep = self.target and self.target.kind == "dock"
            self.tasks = [DOCK, CHARGER]
            if not keep:
                self._begin_task()
            return
        self.active = None
        if self.tasks and self.tasks[0].kind == "charge":
            return
        if self.pos == CHARGER.cell:
            self.tasks, self.path = [], []
            return
        self.tasks = [CHARGER]
        self._begin_task()

    def _next_job(self):
        if self.queue:
            self.active = self.queue.pop(0)
            self.tasks = [self.active, DOCK]
            self._begin_task()
        else:
            self.path, self.active = [], None

    def _begin_task(self):
        self._arrive() if self.pos == self.goal else self._plan()

    def _arrive(self):
        st = self.tasks.pop(0)
        if st.kind != "charge":
            self.carrying = st.kind == "pickup"
        self._begin_task() if self.tasks else self._next_job()

    def step(self):
        if self.done or not self.tasks:
            return
        self.found = []
        if self.pending_move:
            self.pending_move = False
            return self._move()
        if self.max_ticks and self.t >= self.max_ticks:
            self.done = True
            return
        self.t += 1
        self.sense()
        if self.arrive_due:                  # obstacle shown on arrival last tick -> plan next leg now
            self.arrive_due = False
            if self.pos == self.goal:
                self._arrive()
            if self.tasks:
                if self.hold:
                    self.pending_move = True
                else:
                    self._move()
            return
        if self.found or self.replan_due:
            if self.path_ok():
                self.replan_due = False
            elif not self.replan_due:        # first tick: only SHOW what the sensor found
                self.replan_due = True
                return
            else:                            # next tick: replan
                self.replan_due = False
                self._plan()
                if self.hold:
                    self.pending_move = True
                    return
        self._move()

    def _move(self):
        if len(self.path) > 1:
            self.path = self.path[1:]
            self.pos = self.path[0]
            self.trail.append(self.pos)
        self.sense()
        if self.pos == self.goal:
            if self.found:                   # show new obstacles first, plan next leg on the next tick
                self.arrive_due = True
            else:
                self._arrive()
        elif not self.path_ok():
            self.replan_due = True


class VizSession:
    """Replays an A* trace: search -> backtrack -> done."""

    def __init__(self, events, path):
        self.events, self.path = events, path
        self.idx, self.info, self.cur, self.nb = 0, {}, None, None
        self.phase, self.back, self.finished = "search", [], False
        self.hold = 1.0 if path else 1.6

    def advance(self):
        if self.phase == "search":
            k, c, p, g, h = self.events[self.idx]
            self.idx += 1
            if k in ("init", "new"):
                self.info[c] = dict(g=g, h=h, parent=p, state="open")
            elif k == "better":
                self.info[c].update(g=g, parent=p)
            elif k == "pop":
                self.info[c]["state"] = "closed"
            if k in ("new", "better", "worse"):
                self.nb = c
            else:
                self.cur, self.nb = (c if k in ("pop", "goal") else None), None
            if self.idx >= len(self.events):
                self.back = self.path[-1:]
                self.phase = "back" if len(self.path) > 1 else "done"
        elif self.phase == "back":
            self.back = self.path[::-1][:len(self.back) + 1]
            if len(self.back) >= len(self.path):
                self.phase = "done"
        else:
            self.finished = True


class Button:
    def __init__(self, rect, label, on_click, font, active=None, color=BTN_ACTIVE):
        self.rect, self.label, self.on_click, self.font = pygame.Rect(*rect), label, on_click, font
        self.active, self.color, self.hover, self.pressed = active, color, False, False

    def handle(self, ev):
        if ev.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            self.pressed = self.rect.collidepoint(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            if self.pressed and self.rect.collidepoint(ev.pos):
                self.on_click()
            self.pressed = False

    def draw(self, surf):
        bg = self.color if self.active and self.active() else BTN_HOVER if self.hover else BTN
        if self.pressed:
            bg = tuple(max(0, v - 25) for v in bg)
        pygame.draw.rect(surf, bg, self.rect, border_radius=1)
        pygame.draw.rect(surf, BORDER, self.rect, 1, border_radius=1)
        text = self.label() if callable(self.label) else self.label
        img = self.font.render(text, True, TEXT)
        surf.blit(img, img.get_rect(center=self.rect.center))


@lru_cache(maxsize=1500)
def render(font, s, color):
    return font.render(s, True, color)


class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption("Warehouse AMR Simulator")
        self.args = args
        self.cell = cs = args.cell or self._pick_cell_size()
        font = lambda n, b=False: pygame.font.SysFont("arial,helvetica,dejavusans,liberationsans", n, bold=b)
        self.f_title, self.f_head, self.f_btn, self.f_small = font(20, True), font(15, True), font(14), font(12)
        self.f_marker, self.f_marker2 = font(max(10, int(cs * .55)), True), font(max(9, int(cs * .42)), True)
        self.f_cell, self.f_cellb = font(max(8, int(cs * .30))), font(max(9, int(cs * .36)), True)

        self.map_rect = pygame.Rect(M, HEADER_H, COLS * cs, ROWS * cs)
        self.win_w = self.map_rect.right + M
        pos, x, row = [], 0, 0                               # legend layout (wraps on narrow windows)
        for label, *_ in LEGEND:
            w = 38 + self.f_small.size(label)[0]
            x, row = (0, row + 1) if x + w > self.win_w - 2 * M else (x, row)
            pos.append((x, row))
            x += w
        self.legend_pos = pos
        self.ctrl_y = self.map_rect.bottom + 10
        self.ctrl2_y = self.ctrl_y + CTRL_H + 6
        self.legend_y = self.ctrl2_y + CTRL_H + 6
        self.win_h = self.legend_y + max(46, 24 + 22 * row) + M
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        self.clock = pygame.time.Clock()

        self.running, self.paused, self.acc = True, False, 0.0
        self.viz_on, self.viz, self.viz_acc = bool(args.viz), None, 0.0
        self.viz_idx = min(range(len(VIZ_SPEEDS)), key=lambda i: abs(VIZ_SPEEDS[i] - args.viz_speed))
        self.edit, self.sel, self.drag = False, 0, None      # Edit Pick-ups mode
        tile = lambda rgba, border=None: self._tile(rgba, border)
        self.t_exp = tile((255, 235, 120, 110))
        self.t_open, self.t_closed = tile((*OPEN_COL, 90), (*OPEN_COL, 220)), tile((*CLOSED_COL, 90), (*CLOSED_COL, 220))
        self.t_back, self.t_sensor = tile((*BACK_COL, 170), (*BACK_COL, 255)), tile((60, 120, 255, 35))

        go = lambda: self.cmd("start")
        self.keys = {pygame.K_ESCAPE: lambda: setattr(self, "running", False), pygame.K_SPACE: self.toggle_pause,
                     pygame.K_a: self.toggle_viz, pygame.K_e: self.toggle_edit, pygame.K_n: self.do_step,
                     pygame.K_g: go, pygame.K_RETURN: go, pygame.K_KP_ENTER: go,
                     pygame.K_h: lambda: self.cmd("go_charge"), pygame.K_x: lambda: self.cmd("clear_order"),
                     pygame.K_LEFTBRACKET: lambda: self.speed(-1), pygame.K_RIGHTBRACKET: lambda: self.speed(1),
                     pygame.K_r: lambda: self.reset(bool(pygame.key.get_mods() & pygame.KMOD_SHIFT))}
        for i in range(len(PICKUPS)):
            for p in ("", "KP"):
                self.keys[getattr(pygame, f"K_{p}{i + 1}")] = lambda i=i: self.on_pickup(i)
        self.reset()
        self._build_widgets()

    def _pick_cell_size(self):
        try:
            dw, dh = pygame.display.get_desktop_sizes()[0]
        except Exception:
            dw, dh = 1366, 768
        dw, dh = dw or 1366, dh or 768
        return max(18, min(32, (dw - 40 - 2 * M) // COLS, (dh - 100 - HEADER_H - BOTTOM_H - M) // ROWS))

    def _tile(self, rgba, border=None):
        s = pygame.Surface((self.cell, self.cell), pygame.SRCALPHA)
        s.fill(rgba)
        if border:
            pygame.draw.rect(s, border, s.get_rect(), 1)
        return s

    def _btn(self, x, y, label, cb, act=None, col=BTN_ACTIVE, probe=None):
        w = self.f_btn.size(probe or label)[0] + 22
        self.widgets.append(Button((x, y, w, CTRL_H), label, cb, self.f_btn, act, col))
        return x + w + 8

    def _build_widgets(self):
        self.widgets, x = [], M
        for a in [(lambda: "Resume [Space]" if self.paused else "Pause [Space]", self.toggle_pause,
                   lambda: self.paused, BTN_ACTIVE, "Resume [Space]"),
                  ("A* Viz [A]", self.toggle_viz, lambda: self.viz_on),
                  ("Edit Pick-ups [E]", self.toggle_edit, lambda: self.edit, EDIT_ACTIVE),
                  ("Step [N]", self.do_step), ("Reset [R]", self.reset)]:
            x = self._btn(x, self.ctrl_y, *a)
        x = M + self.f_head.size("Pick-up order:")[0] + 12
        for i, st in enumerate(PICKUPS):
            x = self._btn(x, self.ctrl2_y, st.key, lambda i=i: self.on_pickup(i),
                          lambda i=i, st=st: self.sel == i if self.edit else self.is_queued(st),
                          EDIT_ACTIVE if self.edit else BTN_ACTIVE)
        x += 14
        for a in [("Go [G]", lambda: self.cmd("start")),
                  ("Charge [H]", lambda: self.cmd("go_charge"),
                   lambda: self.sim.target and self.sim.target.kind == "charge"),
                  ("Clear [X]", lambda: self.cmd("clear_order"))]:
            x = self._btn(x, self.ctrl2_y, *a)

    def reset(self, restore=False):
        if restore:
            for st, c in zip(PICKUPS, DEFAULT_PICKUPS):
                st.cell = c
        self.static_surf = None
        self.sim = Sim(self.args.radius, self.args.max_ticks)
        self.sim.hold = self.viz_on
        self.acc = self.viz_acc = 0.0
        self.viz, self.paused, self.drag = None, False, None
        self.plan_seen = self.sim.serial

    def cmd(self, name, *a):
        """Run a command on the sim; drop the running A* replay if it made a new plan."""
        before = self.sim.serial
        getattr(self.sim, name)(*a)
        if self.sim.serial != before:
            self.viz = None

    def on_pickup(self, i):
        if self.edit:
            self.sel = i
        else:
            self.cmd("add_pickup", PICKUPS[i])

    def is_queued(self, st):
        return any(s is st and state != "done" for s, state in self.sim.order_status())

    def toggle_pause(self):
        self.paused = not self.paused

    def toggle_edit(self):
        self.edit, self.drag = not self.edit, None
        self._build_widgets()

    def valid_cell(self, cell, idx):
        return (not WALLS[cell[0]][cell[1]] and cell not in (CHARGER.cell, DOCK.cell)
                and all(p.cell != cell for i, p in enumerate(PICKUPS) if i != idx))

    def move_pickup(self, idx, cell):
        if not self.valid_cell(cell, idx):
            return False
        st = PICKUPS[idx]
        if st.cell != cell:
            st.cell = cell
            self.sim.hidden.discard(cell)            # avoid a pick-up buried under a hidden obstacle
            self.sim.known[cell[0]][cell[1]] = False
            self.static_surf = None
            self.cmd("on_station_moved", st)
        return True

    def start_viz(self):
        self.plan_seen = self.sim.serial
        self.viz, self.viz_acc = VizSession(self.sim.trace, list(self.sim.path)), 0.0

    def toggle_viz(self):
        self.viz_on = not self.viz_on
        self.sim.hold = self.viz_on
        if not self.viz_on:
            self.viz, self.plan_seen = None, self.sim.serial
        elif self.sim.tasks and self.sim.t == 0 and not self.sim.done:
            self.start_viz()
            self.paused = False

    def speed(self, d):
        self.viz_idx = max(0, min(len(VIZ_SPEEDS) - 1, self.viz_idx + d))

    def sync_viz(self):
        if not self.viz_on:
            self.plan_seen = self.sim.serial
        elif not self.viz and self.sim.serial != self.plan_seen:
            self.start_viz()

    def do_step(self):
        """Advance one tick, or one A* event if a replay is running."""
        self.paused = True
        if self.viz:
            self.viz.advance()
            if self.viz.finished:
                self.viz = None
        elif not self.sim.done:
            self.sim.hold = self.viz_on
            self.sim.step()
            self.sync_viz()
            self.acc = 0.0

    def handle_event(self, ev):
        t = ev.type
        if t == pygame.QUIT:
            self.running = False
            return
        if t == pygame.KEYDOWN:
            if (f := self.keys.get(ev.key)):
                f()
            return
        if self.edit:
            cell = self.cell_at(ev.pos) if t in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION) else None
            if t == pygame.MOUSEBUTTONDOWN and ev.button == 1 and cell:
                hit = next((i for i, p in enumerate(PICKUPS) if p.cell == cell), None)
                if hit is not None:
                    self.sel = self.drag = hit
                    return
                if self.move_pickup(self.sel, cell):
                    return
            elif t == pygame.MOUSEMOTION and self.drag is not None:
                if cell:
                    self.move_pickup(self.drag, cell)
                return
            elif t == pygame.MOUSEBUTTONUP and ev.button == 1 and self.drag is not None:
                self.drag = None
                return
        for w in self.widgets:
            w.handle(ev)

    def _viz_tick(self, dt):
        v = self.viz
        if v.phase == "done":
            v.hold -= dt
            v.finished = v.hold <= 0
        else:
            self.viz_acc += dt * VIZ_SPEEDS[self.viz_idx]
            n = 0
            while self.viz_acc >= 1 and n < 400 and v.phase != "done":
                v.advance()
                self.viz_acc -= 1
                n += 1
            if n >= 400:
                self.viz_acc = 0
        if v.finished:
            self.viz = None

    def update(self, dt):
        sim = self.sim
        sim.hold = self.viz_on
        self.sync_viz()
        if self.viz:
            if not self.paused:
                self._viz_tick(dt)
        elif not (self.paused or sim.done):
            self.acc += dt * SPEED
            n = 0
            while self.acc >= 1 and n < MAX_STEPS and not sim.done:
                sim.step()
                self.acc -= 1
                n += 1
                self.sync_viz()
                if self.viz or sim.replan_due or sim.arrive_due:   # draw what was found before replanning
                    self.acc = 0
                    break
            if n >= MAX_STEPS:
                self.acc = min(self.acc, 1.0)

    # ---------------------------------------------------------------- drawing helpers
    def cell_at(self, pos):
        if not self.map_rect.collidepoint(pos):
            return None
        return (pos[1] - self.map_rect.y) // self.cell, (pos[0] - self.map_rect.x) // self.cell

    def xy(self, r, c):
        return self.map_rect.x + c * self.cell, self.map_rect.y + r * self.cell

    def rect(self, cell):
        return pygame.Rect(*self.xy(*cell), self.cell, self.cell)

    def cpx(self, r, c):
        return self.map_rect.x + int((c + .5) * self.cell), self.map_rect.y + int((r + .5) * self.cell)

    def text(self, font, s, color, pos, anchor="topleft"):
        img = render(font, s, color)
        rc = img.get_rect(**{anchor: pos})
        self.screen.blit(img, rc)
        return rc

    def polyline(self, pts, color, width):
        if len(pts) > 1:
            pygame.draw.lines(self.screen, color, False, pts, width)
            if width > 2:
                for p in pts:
                    pygame.draw.circle(self.screen, color, p, width // 2)

    def _render_static(self):
        """Background layer: floor, grid, walls, shelves, dock zone, stations."""
        cs = self.cell
        surf = pygame.Surface(self.map_rect.size)
        surf.fill(FLOOR)
        dock = pygame.Rect(DOCK_COLS[0] * cs, cs, (DOCK_COLS[1] - DOCK_COLS[0] + 1) * cs, (ROWS - 2) * cs)
        pygame.draw.rect(surf, DOCK_FLOOR, dock)
        for i in range(ROWS + 1):
            pygame.draw.line(surf, GRID, (0, i * cs), (COLS * cs, i * cs))
        for i in range(COLS + 1):
            pygame.draw.line(surf, GRID, (i * cs, 0), (i * cs, ROWS * cs))
        lab = self.f_small.render("DOCK ZONE", True, (60, 120, 150))
        surf.blit(lab, lab.get_rect(center=(dock.centerx, int(1.5 * cs))))
        for r, row in enumerate(WALLS):
            for c, wall in enumerate(row):
                if wall:
                    rc = pygame.Rect(c * cs, r * cs, cs, cs)
                    if r in (0, ROWS - 1) or c in (0, COLS - 1):
                        pygame.draw.rect(surf, WALL, rc)
                    else:
                        pygame.draw.rect(surf, SHELF, rc)
                        pygame.draw.rect(surf, (140, 100, 60), rc, 1)
        for st in STATIONS:
            rc = pygame.Rect(st.cell[1] * cs + 2, st.cell[0] * cs + 2, cs - 4, cs - 4)
            pygame.draw.rect(surf, MARK[st.kind], rc)
            img = (self.f_marker if len(st.key) == 1 else self.f_marker2).render(st.key, True, (255, 255, 255))
            surf.blit(img, img.get_rect(center=rc.center))
        return surf

    def draw_viz(self):
        s, v, cs = self.screen, self.viz, self.cell
        for cell, inf in v.info.items():
            s.blit(self.t_open if inf["state"] == "open" else self.t_closed, self.xy(*cell))
        for cell in v.back:
            s.blit(self.t_back, self.xy(*cell))
        for (r, c), inf in v.info.items():
            x, y = self.xy(r, c)
            g, h, p = inf["g"], inf["h"], inf["parent"]
            if p:                                           # short arrow towards the parent
                a, b = self.cpx(r, c), self.cpx(*p)
                n = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
                e = (int(a[0] + (b[0] - a[0]) / n * cs * .3), int(a[1] + (b[1] - a[1]) / n * cs * .3))
                pygame.draw.line(s, (70, 70, 70), a, e, 2)
                pygame.draw.circle(s, (70, 70, 70), e, 2)
            if cs >= 28:
                self.text(self.f_cell, str(g), (30, 30, 30), (x + 2, y + 1))
                self.text(self.f_cell, str(h), (20, 70, 200), (x + cs - 2, y + 1), "topright")
                self.text(self.f_cellb, str(g + h), (200, 30, 30), (x + cs // 2, y + cs - 1), "midbottom")
            else:
                self.text(self.f_cellb, str(g + h), (200, 30, 30), (x + cs // 2, y + cs // 2), "center")
        self.polyline([self.cpx(*c) for c in v.back], PATH_COL, 4)
        if v.cur:
            pygame.draw.rect(s, (230, 160, 0), self.rect(v.cur), 3)
        if v.nb:
            pygame.draw.rect(s, (0, 0, 0), self.rect(v.nb), 2)

    def draw_obstacles(self):
        """Only hidden obstacles the AMR has already sensed, plus a ring around those found this tick."""
        for cell in self.sim.hidden:
            if self.sim.known[cell[0]][cell[1]]:
                rc = self.rect(cell).inflate(-4, -4)
                pygame.draw.rect(self.screen, OBST, rc)
                pygame.draw.rect(self.screen, OBST_EDGE, rc, 2)
        for cell in self.sim.found:
            pygame.draw.rect(self.screen, (255, 200, 0), self.rect(cell).inflate(6, 6), 3)

    def draw_orders(self):
        """Ring + order number on every shelf still waiting in the order."""
        marks = {}
        for k, (st, state) in enumerate(self.sim.order_status(), 1):
            if state != "done":
                marks.setdefault(st.cell, []).append((k, state))
        for cell, items in marks.items():
            active, rc = any(state == "active" for _, state in items), self.rect(cell)
            pygame.draw.rect(self.screen, GOAL_COL if active else MARK["pickup"], rc, 3 if active else 2)
            img = render(self.f_cellb, ",".join(str(k) for k, _ in items), TEXT)
            badge = img.get_rect(topright=(rc.right + 2, rc.top - 2)).inflate(4, 2)
            pygame.draw.rect(self.screen, (255, 255, 255), badge)
            pygame.draw.rect(self.screen, BORDER, badge, 1)
            self.screen.blit(img, img.get_rect(center=badge.center))

    def draw_edit_overlay(self):
        if not self.edit:
            return
        for i, st in enumerate(PICKUPS):
            pygame.draw.rect(self.screen, (255, 140, 0) if i == self.sel else MARK["pickup"], self.rect(st.cell), 3)
        hover = self.cell_at(pygame.mouse.get_pos())
        if hover:
            pygame.draw.rect(self.screen, (0, 180, 70) if self.valid_cell(hover, self.sel) else (220, 40, 40),
                             self.rect(hover), 2)

    def draw_map(self):
        s, sim, cs, mr = self.screen, self.sim, self.cell, self.map_rect
        if self.static_surf is None:
            self.static_surf = self._render_static()
        s.blit(self.static_surf, mr.topleft)
        s.set_clip(mr)
        if not self.viz:
            for cell in sim.exp:
                s.blit(self.t_exp, self.xy(*cell))
        self.draw_obstacles()
        self.draw_orders()
        amr = self.cpx(*sim.pos)
        self.polyline([self.cpx(*c) for c in sim.trail[-400:]], TRAIL_COL, 3)
        if self.viz:
            self.draw_viz()
        else:
            self.polyline([amr] + [self.cpx(*c) for c in sim.path], PATH_COL, 3)
        if sim.goal:
            pygame.draw.circle(s, GOAL_COL, self.cpx(*sim.goal), cs // 2, 2)

        R, (pr, pc) = sim.R, sim.pos                        # sensor frame, always (2R+1)^2 cells around the AMR
        pygame.draw.rect(s, (150, 185, 255), pygame.Rect(*self.xy(pr - R, pc - R), (2 * R + 1) * cs, (2 * R + 1) * cs), 1)
        vis = set(sim.visible)
        for cell in vis:
            s.blit(self.t_sensor, self.xy(*cell))
        for r, c in vis:                                    # outline only where the sensor shape is cut or ends
            x, y = self.xy(r, c)
            for dr, dc, a, b in ((-1, 0, (0, 0), (cs, 0)), (1, 0, (0, cs), (cs, cs)),
                                 (0, -1, (0, 0), (0, cs)), (0, 1, (cs, 0), (cs, cs))):
                if (r + dr, c + dc) not in vis:
                    pygame.draw.line(s, (60, 120, 255), (x + a[0], y + a[1]), (x + b[0], y + b[1]), 2)

        size = int(cs * .74)
        body = pygame.Rect(amr[0] - size // 2, amr[1] - size // 2, size, size)
        pygame.draw.rect(s, AMR_COL, body)
        pygame.draw.rect(s, (255, 255, 255), body, 2)
        if sim.carrying:
            pygame.draw.rect(s, (255, 205, 60), body.inflate(-int(size * .6), -int(size * .6)))
        self.draw_edit_overlay()
        s.set_clip(None)
        pygame.draw.rect(s, BORDER, mr.inflate(2, 2), 1)
        if sim.done and not self.viz:
            img = self.f_head.render("TIME LIMIT  -  press R to restart", True, TEXT)
            box = img.get_rect(midbottom=(mr.centerx, mr.bottom - 12)).inflate(24, 12)
            pygame.draw.rect(s, (255, 255, 255), box)
            pygame.draw.rect(s, BORDER, box, 1)
            s.blit(img, img.get_rect(center=box.center))

    def draw_header(self):
        self.text(self.f_title, "AMR Warehouse Simulator", TEXT, (M, 6))
        n = 2 * self.args.radius + 1
        self.text(self.f_small, f"8-direction A*, sensor: {n}x{n} cells", DIM, (M + 232, 13))
        x = self.text(self.f_small, f"{self.clock.get_fps():.0f} FPS", DIM, (self.win_w - M, 13), "topright").left - 16
        for on, label, col in ((self.paused, "PAUSED", (200, 30, 30)), (self.viz_on, "A* VIZ ON", (0, 140, 50)),
                               (self.edit, f"EDITING {PICKUPS[self.sel].key}", (210, 110, 0))):
            if on:
                x = self.text(self.f_head, label, col, (x, 8), "topright").left - 16

    def draw_legend(self):
        for (label, kind, col), (x, row) in zip(LEGEND, self.legend_pos):
            x, y = M + x, self.legend_y + 10 + 22 * row
            if kind == "line":
                pygame.draw.line(self.screen, col, (x, y), (x + 14, y), 3)
            else:
                pygame.draw.rect(self.screen, col, (x, y - 6, 12, 12), 0 if kind == "sq" else 2)
            self.text(self.f_small, label, TEXT, (x + 20, y), "midleft")

    def draw(self):
        self.screen.fill(BG)
        self.draw_header()
        self.draw_map()
        for w in self.widgets:
            w.draw(self.screen)
        self.text(self.f_head, "Select P1-P3:" if self.edit else "Pick-up order:", TEXT,
                  (M, self.ctrl2_y + CTRL_H // 2), "midleft")
        self.draw_legend()

    def run(self):
        while self.running:
            dt = min(self.clock.tick(60) / 1000.0, 0.1)
            for ev in pygame.event.get():
                self.handle_event(ev)
            self.update(dt)
            self.draw()
            pygame.display.flip()
        pygame.quit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Warehouse AMR simulator with 8-direction A* and a visualizer")
    ap.add_argument("--radius", type=int, default=1, help="sensor radius in cells (1 = the 8 neighbours)")
    ap.add_argument("--max-ticks", type=int, default=0, help="stop after this many ticks (0 = no limit)")
    ap.add_argument("--cell", type=int, default=0, help="cell size in pixels (0 = fit to screen)")
    ap.add_argument("--viz", action="store_true", help="start with the A* visualization on")
    ap.add_argument("--viz-speed", type=int, default=12, help="A* playback speed (events/s)")
    App(ap.parse_args()).run()
