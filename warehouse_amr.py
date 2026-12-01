"""Warehouse AMR simulator using 8-direction A* (needs: pygame)."""
from __future__ import annotations

import argparse
import heapq
import math
from dataclasses import dataclass

import pygame

ORTHO, DIAG = 10, 14
MOVES8 = [(-1, 0, 10), (1, 0, 10), (0, -1, 10), (0, 1, 10), (-1, -1, 14), (-1, 1, 14), (1, -1, 14), (1, 1, 14)]
ROWS, COLS, DOCK_COLS = 20, 34, (29, 32)
SENSOR_RADIUS, OBSTACLE_MEMORY, DEFAULT_SPEED, MAX_STEPS_PER_FRAME = 3, 0, 5, 10
VIZ_SPEEDS, DEFAULT_VIZ_SPEED = [1, 2, 4, 8, 12, 20, 40, 80, 160, 400], 12
SURPRISE_OBSTACLES = [(14, 2), (9, 5), (8, 16), (12, 23), (5, 15), (6, 15)]
DEFAULT_PICKUP_CELLS = [(6, 12), (6, 26), (10, 5)]
M, HEADER_H, CTRL_H, LEGEND_H, BOTTOM_H = 12, 34, 32, 46, 154
ORDER_LABEL = "Pick-up order:"

C = dict(
    bg=(236, 236, 236), border=(140, 140, 140), text=(20, 20, 20), dim=(105, 105, 105),
    floor=(255, 255, 255), dock_floor=(222, 238, 246), grid=(222, 222, 222), wall=(80, 80, 80),
    shelf=(184, 140, 92), obst=(225, 30, 30), obst_edge=(120, 10, 10), amr=(30, 100, 220),
    path=(0, 170, 60), trail=(150, 185, 240), goal=(230, 120, 0), open=(60, 190, 90),
    closed=(110, 130, 240), back=(255, 165, 40), btn=(226, 226, 226), hover=(208, 220, 238),
    active=(165, 205, 255), edit=(255, 210, 130),
    charge=(60, 160, 90), pickup=(150, 80, 200), dock=(0, 150, 150),
)


@dataclass
class Station:
    key: str
    cell: tuple[int, int]
    kind: str


CHARGER, DOCK = Station("S", (18, 1), "charge"), Station("D", (17, 31), "dock")
PICKUPS = [Station(f"P{i + 1}", c, "pickup") for i, c in enumerate(DEFAULT_PICKUP_CELLS)]
STATIONS = [CHARGER, *PICKUPS, DOCK]
PICK_KEYS = {getattr(pygame, f"{p}{i + 1}"): i for i in range(len(PICKUPS)) for p in ("K_", "K_KP")}
ip = lambda p: (int(round(p[0])), int(round(p[1])))


def heuristic(a, b):
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return ORTHO * (dx + dy) - (2 * ORTHO - DIAG) * min(dx, dy)


def can_step(b, u, v):
    r, c = v
    return (0 <= r < ROWS and 0 <= c < COLS and not b[r][c]
            and (u[0] == r or u[1] == c or not (b[u[0]][c] or b[r][u[1]])))


def astar(blocked, start, goal):
    h0 = heuristic(start, goal)
    heap, g_cost, parent, closed, expanded = [(h0, h0, 0, start)], {start: 0}, {start: None}, set(), []
    ev, cnt = [("init", start, 0, h0, h0)], 0
    while heap:
        f, h, _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        expanded.append(u)
        gu = g_cost[u]
        ev.append(("pop", u, gu, h, f))
        if u == goal:
            path = [u]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            ev.append(("goal", u))
            return path[::-1], expanded, ev
        for dr, dc, cost in MOVES8:
            v = (u[0] + dr, u[1] + dc)
            if v in closed or not can_step(blocked, u, v):
                continue
            ng, hv, old = gu + cost, heuristic(v, goal), g_cost.get(v)
            kind = "new" if old is None else ("better" if ng < old else "worse")
            ev.append(("nb", u, v, cost, kind, ng, hv, ng + hv, old))
            if kind != "worse":
                g_cost[v], parent[v], cnt = ng, u, cnt + 1
                heapq.heappush(heap, (ng + hv, hv, cnt, v))
    ev.append(("fail",))
    return [], expanded, ev


def build_warehouse():
    return [[r in (0, ROWS - 1) or c in (0, COLS - 1)
             or (3 <= r < 17 and (r - 3) % 4 < 2 and 3 <= c < 29 and (c - 3) % 7 < 5)
             for c in range(COLS)] for r in range(ROWS)]


class World:
    def __init__(self, static):
        self.static, self.hidden = static, set(SURPRISE_OBSTACLES)

    def is_blocked(self, r, c):
        return self.static[r][c] or (r, c) in self.hidden


class Simulation:
    def __init__(self, world: World, radius: int, max_ticks: int = 0, memory: int = OBSTACLE_MEMORY):
        self.world, self.radius, self.memory, self.max_ticks = world, radius, memory, max_ticks
        self.known = [row[:] for row in world.static]
        self.seen_at, self.t, self.pos, self.carrying, self.done = {}, 0, CHARGER.cell, False, False
        self.trail, self.path, self.queue, self.cycle, self.tasks = [self.pos], [], [], [], []
        self.active, self.exp_cells, self.plan_serial, self.trace = None, [], 0, []
        self.plan_start = self.plan_goal = self.pos
        self.hold = self.pending_move = False
        self.sense()

    @property
    def target(self):
        return self.tasks[0] if self.tasks else None

    @property
    def goal(self):
        return self.tasks[0].cell if self.tasks else None

    def sense(self):
        r0, c0, rad, changed = *self.pos, self.radius, False
        for r in range(max(0, r0 - rad), min(ROWS, r0 + rad + 1)):
            for c in range(max(0, c0 - rad), min(COLS, c0 + rad + 1)):
                real = self.world.is_blocked(r, c)
                if real and (r, c) in self.world.hidden:
                    self.seen_at[(r, c)] = self.t
                if self.known[r][c] != real:
                    self.known[r][c], changed = real, True
        return changed

    def forget(self):
        if not self.memory:
            return False
        gone = [cell for cell, seen in self.seen_at.items() if self.t - seen >= self.memory]
        for r, c in gone:
            del self.seen_at[(r, c)]
            self.known[r][c] = False
        return bool(gone)

    def _plan(self):
        self.path, self.exp_cells, self.trace = astar(self.known, self.pos, self.goal)
        self.plan_start, self.plan_goal = self.pos, self.goal
        self.plan_serial += 1

    def order_status(self):
        started = len(self.cycle) - len(self.queue)
        return [(st, "pending" if i >= started else ("active" if self.active and i == started - 1 else "done"))
                for i, st in enumerate(self.cycle)]

    def add_pickup(self, st):
        if not self.tasks and not self.queue:
            self.cycle = []
        self.queue.append(st)
        self.cycle.append(st)

    def on_station_moved(self, st):
        if self.target and self.target.key == st.key and not self.done:
            self._begin_task()

    def start(self):
        if self.done or self.tasks:
            return
        if not self.queue and self.cycle:
            self.queue = list(self.cycle)
        if self.queue:
            self._next_job()

    def clear_order(self):
        self.queue, self.cycle = [], []

    def go_charge(self):
        if self.done:
            return
        self.queue, self.cycle = [], []
        if self.carrying:
            keep = bool(self.target and self.target.kind == "dock")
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
        if st.kind in ("pickup", "dock"):
            self.carrying = st.kind == "pickup"
        (self._begin_task if self.tasks else self._next_job)()

    def step(self):
        if self.done or not self.tasks:
            return
        if self.pending_move:
            self.pending_move = False
            return self._move_phase()
        if self.max_ticks and self.t >= self.max_ticks:
            self.done = True
            return
        self.t += 1
        if self.forget() | self.sense():
            path_ok = len(self.path) > 1 and all(can_step(self.known, a, b) for a, b in zip(self.path, self.path[1:]))
            if (self.pos != self.goal and len(self.path) <= 1) or (len(self.path) > 1 and not path_ok):
                self._plan()
                if self.hold:
                    self.pending_move = True
                    return
        self._move_phase()

    def _move_phase(self):
        if len(self.path) > 1:
            self.pos, self.path = self.path[1], self.path[1:]
            self.trail.append(self.pos)
        if self.pos == self.goal:
            self._arrive()


class VizSession:
    def __init__(self, events, path):
        self.events, self.path, self.ok = events, path, bool(path)
        self.idx, self.info, self.cur, self.nb = 0, {}, None, None
        self.phase, self.back, self.back_i = "search", [], len(path) - 1
        self.hold, self.finished = (1.0 if self.ok else 1.6), False

    def _apply(self, ev):
        k = ev[0]
        if k == "init":
            _, c, g, h, f = ev
            self.info[c], self.cur, self.nb = dict(g=g, h=h, f=f, parent=None, state="open"), None, None
        elif k == "pop":
            self.info[ev[1]]["state"], self.cur, self.nb = "closed", ev[1], None
        elif k == "nb":
            _, u, v, _, how, ng, hv, f, _ = ev
            self.nb = v
            if how == "new":
                self.info[v] = dict(g=ng, h=hv, f=f, parent=u, state="open")
            elif how == "better":
                self.info[v].update(g=ng, f=f, parent=u)
        elif k in ("goal", "fail"):
            self.cur, self.nb = (ev[1] if k == "goal" else None), None

    def advance(self):
        if self.finished:
            return
        if self.phase == "search":
            if self.idx < len(self.events):
                self._apply(self.events[self.idx])
                self.idx += 1
            if self.idx >= len(self.events):
                self.back = [self.path[-1]] if self.ok else []
                self.back_i = len(self.path) - 1
                self.phase = "back" if self.ok and self.back_i > 0 else "done"
        elif self.phase == "back":
            self.back_i -= 1
            self.back.append(self.path[self.back_i])
            if self.back_i <= 0:
                self.phase = "done"
        else:
            self.finished = True


class Button:
    def __init__(self, rect, label, on_click, font, active=None, active_color=C["active"]):
        self.rect, self.label, self.on_click, self.font = pygame.Rect(*rect), label, on_click, font
        self.active, self.active_color, self.hover, self.pressed = active, active_color, False, False

    def handle(self, ev):
        if ev.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.pressed = True
            return True
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            was, self.pressed = self.pressed, False
            if was and self.rect.collidepoint(ev.pos):
                self.on_click()
                return True
        return False

    def draw(self, surf):
        ac = self.active_color() if callable(self.active_color) else self.active_color
        bg = ac if (self.active and self.active()) else (C["hover"] if self.hover else C["btn"])
        if self.pressed:
            bg = tuple(max(0, v - 25) for v in bg)
        pygame.draw.rect(surf, bg, self.rect, border_radius=3)
        pygame.draw.rect(surf, C["border"], self.rect, 1, border_radius=3)
        img = self.font.render(self.label() if callable(self.label) else self.label, True, C["text"])
        surf.blit(img, img.get_rect(center=self.rect.center))


class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption("Warehouse AMR Simulator")
        self.args = args
        self.cell = args.cell if args.cell > 0 else self._pick_cell_size()
        names, sf, cs = "arial,helvetica,dejavusans,liberationsans", pygame.font.SysFont, self.cell
        self.f_title, self.f_head = sf(names, 20, bold=True), sf(names, 15, bold=True)
        self.f_btn, self.f_small = sf(names, 14), sf(names, 12)
        self.f_marker, self.f_marker2 = sf(names, max(10, int(cs * 0.55)), bold=True), sf(names, max(9, int(cs * 0.42)), bold=True)
        self.f_cell, self.f_cellb = sf(names, max(8, int(cs * 0.30))), sf(names, max(9, int(cs * 0.36)), bold=True)

        self.map_rect = pygame.Rect(M, HEADER_H, COLS * cs, ROWS * cs)
        self.win_w = self.map_rect.right + M
        full_w = self.win_w - 2 * M
        self.ctrl_rect = pygame.Rect(M, self.map_rect.bottom + 10, full_w, CTRL_H)
        self.ctrl2_rect = pygame.Rect(M, self.ctrl_rect.bottom + 6, full_w, CTRL_H)
        self.legend_rect = pygame.Rect(M, self.ctrl2_rect.bottom + 6, full_w,
                                       max(LEGEND_H, 24 + 22 * (self._legend_rows(full_w) - 1)))
        self.win_h = self.legend_rect.bottom + M

        self.screen, self.clock = pygame.display.set_mode((self.win_w, self.win_h)), pygame.time.Clock()
        self.running, self.paused, self.acc, self._txt_cache = True, False, 0.0, {}
        self.viz_on = bool(args.viz)
        self.viz_idx = min(range(len(VIZ_SPEEDS)), key=lambda i: abs(VIZ_SPEEDS[i] - args.viz_speed))
        self.viz, self.viz_acc, self.plan_seen = None, 0.0, -1
        self.edit_pickups, self.selected_pickup_idx, self.dragging_pickup_idx = False, 0, None

        self.exp_tile = self._tile((255, 235, 120, 110))
        self.tile_known = self._tile((255, 90, 90, 90), (220, 40, 40, 220))
        self.open_tile = self._tile((*C["open"], 90), (*C["open"], 220))
        self.closed_tile = self._tile((*C["closed"], 90), (*C["closed"], 220))
        self.back_tile = self._tile((*C["back"], 170), (*C["back"], 255))
        side = (2 * args.radius + 1) * cs
        self.sensor_base = pygame.Surface((side, side), pygame.SRCALPHA)
        self.sensor_base.fill((60, 120, 255, 35))
        pygame.draw.rect(self.sensor_base, (60, 120, 255, 220), self.sensor_base.get_rect(), 2)
        self.static_surf = None

        self.reset()
        self._build_widgets()

    def _pick_cell_size(self):
        try:
            dw, dh = pygame.display.get_desktop_sizes()[0]
        except Exception:
            i = pygame.display.Info()
            dw, dh = i.current_w, i.current_h
        dw, dh = (dw, dh) if dw > 0 and dh > 0 else (1366, 768)
        return max(18, min(32, (dw - 40 - 2 * M) // COLS, (dh - 100 - HEADER_H - BOTTOM_H - M) // ROWS))

    def _tile(self, rgba, border=None):
        s = pygame.Surface((self.cell, self.cell), pygame.SRCALPHA)
        s.fill(rgba)
        if border:
            pygame.draw.rect(s, border, s.get_rect(), 1)
        return s

    def _legend_rows(self, width):
        rows, x = 1, 0
        for label, _ in self._legend_items(None):
            w = 20 + self.f_small.size(label)[0] + 18
            rows, x = (rows + 1, w) if x + w > width else (rows, x + w)
        return rows

    def _build_widgets(self):
        self.widgets = []
        x, y = self.ctrl_rect.x, self.ctrl_rect.y
        for label, probe, cb, act, acol in [
            (lambda: "Resume [Space]" if self.paused else "Pause [Space]", "Resume [Space]", self.toggle_pause, lambda: self.paused, C["active"]),
            ("A* Viz [A]", None, self.toggle_viz, lambda: self.viz_on, C["active"]),
            ("Edit Pick-ups [E]", None, self.toggle_edit_pickups, lambda: self.edit_pickups, C["edit"]),
            ("Step [N]", None, self.do_step, None, C["active"]),
            ("Reset [R]", None, self.reset, None, C["active"]),
        ]:
            w = self.f_btn.size(probe or label)[0] + 22
            self.widgets.append(Button((x, y, w, CTRL_H), label, cb, self.f_btn, act, acol))
            x += w + 8

        x, y = self.ctrl2_rect.x + self.f_head.size(ORDER_LABEL)[0] + 12, self.ctrl2_rect.y
        for i, st in enumerate(PICKUPS):
            w = self.f_btn.size(st.key)[0] + 22
            self.widgets.append(Button(
                (x, y, w, CTRL_H), st.key, lambda i=i: self.on_pickup_btn(i), self.f_btn,
                lambda st=st, i=i: (self.selected_pickup_idx == i) if self.edit_pickups else self.is_queued(st),
                lambda: C["edit"] if self.edit_pickups else C["active"],
            ))
            x += w + 8
        x += 14
        for label, cb, act in [
            ("Go [G]", lambda: self._cmd(self.sim.start), None),
            ("Charge [H]", lambda: self._cmd(self.sim.go_charge), lambda: bool(self.sim.target and self.sim.target.kind == "charge")),
            ("Clear [X]", lambda: self._cmd(self.sim.clear_order), None),
        ]:
            w = self.f_btn.size(label)[0] + 22
            self.widgets.append(Button((x, y, w, CTRL_H), label, cb, self.f_btn, act))
            x += w + 8

    def reset(self, restore_default_pickups=False):
        if restore_default_pickups:
            for st, cell in zip(PICKUPS, DEFAULT_PICKUP_CELLS):
                st.cell = cell
            self.static_surf = None
        self.world = World(build_warehouse())
        self.sim = Simulation(self.world, self.args.radius, self.args.max_ticks, self.args.memory)
        self.acc, self.viz, self.viz_acc = 0.0, None, 0.0
        self.sim.hold, self.paused, self.dragging_pickup_idx, self.plan_seen = self.viz_on, False, None, self.sim.plan_serial

    def toggle_edit_pickups(self):
        self.edit_pickups, self.dragging_pickup_idx = not self.edit_pickups, None

    def is_valid_pickup_cell(self, cell, moving_idx):
        r, c = cell
        return (1 <= r < ROWS - 1 and 1 <= c < COLS - 1 and not self.world.static[r][c]
                and cell not in (CHARGER.cell, DOCK.cell)
                and all(i == moving_idx or st.cell != cell for i, st in enumerate(PICKUPS)))

    def move_pickup_to(self, idx, cell):
        if not self.is_valid_pickup_cell(cell, idx):
            return False
        st = PICKUPS[idx]
        if st.cell != cell:
            st.cell = cell
            self.world.hidden.discard(cell)
            self.sim.known[cell[0]][cell[1]] = False
            self.static_surf = None
            self._cmd(self.sim.on_station_moved, st)
        return True

    def on_pickup_btn(self, i):
        if self.edit_pickups:
            self.selected_pickup_idx = i
        else:
            self._cmd(self.sim.add_pickup, PICKUPS[i])

    def toggle_pause(self):
        self.paused = not self.paused

    def _cmd(self, fn, *args):
        before = self.sim.plan_serial
        fn(*args)
        if self.sim.plan_serial != before:
            self.viz = None

    def is_queued(self, st):
        return any(s.key == st.key and state != "done" for s, state in self.sim.order_status())

    def start_viz(self):
        self.plan_seen = self.sim.plan_serial
        self.viz, self.viz_acc = VizSession(self.sim.trace, list(self.sim.path)), 0.0

    def toggle_viz(self):
        self.viz_on = not self.viz_on
        self.sim.hold = self.viz_on
        if self.viz_on:
            if self.sim.tasks and self.sim.t == 0 and not self.sim.done:
                self.start_viz()
                self.paused = False
        else:
            self.viz, self.plan_seen = None, self.sim.plan_serial

    def do_step(self):
        self.paused = True
        if self.viz:
            self.viz.advance()
            if self.viz.finished:
                self.viz = None
        elif not self.sim.done:
            self.sim.hold = self.viz_on
            self.sim.step()
            if self.viz_on and not self.viz and self.sim.plan_serial != self.plan_seen:
                self.start_viz()
            self.acc = 0.0

    def handle_event(self, ev):
        if ev.type == pygame.QUIT:
            self.running = False
            return
        if ev.type == pygame.KEYDOWN:
            return self.on_key(ev)
        if self.edit_pickups:
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                cell = self.cell_at(ev.pos)
                if cell is not None:
                    hit = next((i for i, st in enumerate(PICKUPS) if st.cell == cell), None)
                    if hit is not None:
                        self.selected_pickup_idx = self.dragging_pickup_idx = hit
                        return
                    if self.move_pickup_to(self.selected_pickup_idx, cell):
                        return
            elif ev.type == pygame.MOUSEMOTION and self.dragging_pickup_idx is not None:
                if (cell := self.cell_at(ev.pos)) is not None:
                    self.move_pickup_to(self.dragging_pickup_idx, cell)
                return
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.dragging_pickup_idx is not None:
                self.dragging_pickup_idx = None
                return
        for w in self.widgets:
            w.handle(ev)

    def on_key(self, ev):
        k = ev.key
        if k in PICK_KEYS:
            return self.on_pickup_btn(PICK_KEYS[k])
        actions = {
            pygame.K_ESCAPE: lambda: setattr(self, "running", False),
            pygame.K_SPACE: self.toggle_pause,
            pygame.K_a: self.toggle_viz,
            pygame.K_e: self.toggle_edit_pickups,
            pygame.K_r: lambda: self.reset(bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)),
            pygame.K_n: self.do_step,
            pygame.K_g: lambda: self._cmd(self.sim.start),
            pygame.K_RETURN: lambda: self._cmd(self.sim.start),
            pygame.K_KP_ENTER: lambda: self._cmd(self.sim.start),
            pygame.K_h: lambda: self._cmd(self.sim.go_charge),
            pygame.K_x: lambda: self._cmd(self.sim.clear_order),
            pygame.K_LEFTBRACKET: lambda: setattr(self, "viz_idx", max(0, self.viz_idx - 1)),
            pygame.K_RIGHTBRACKET: lambda: setattr(self, "viz_idx", min(len(VIZ_SPEEDS) - 1, self.viz_idx + 1)),
        }
        if k in actions:
            actions[k]()

    def update(self, dt):
        sim = self.sim
        sim.hold = self.viz_on
        if not self.viz_on:
            self.plan_seen = sim.plan_serial
        elif not self.viz and sim.plan_serial != self.plan_seen:
            self.start_viz()

        if self.viz:
            if not self.paused:
                v = self.viz
                if v.phase == "done":
                    v.hold -= dt
                    if v.hold <= 0:
                        v.finished = True
                else:
                    self.viz_acc += dt * VIZ_SPEEDS[self.viz_idx]
                    n = 0
                    while self.viz_acc >= 1.0 and n < 400 and v.phase != "done":
                        v.advance()
                        self.viz_acc -= 1.0
                        n += 1
                    if n >= 400:
                        self.viz_acc = 0.0
                if v.finished:
                    self.viz = None
        elif not self.paused and not sim.done:
            self.acc += dt * DEFAULT_SPEED
            stepped = 0
            while self.acc >= 1.0 and stepped < MAX_STEPS_PER_FRAME and not sim.done:
                sim.step()
                self.acc -= 1.0
                stepped += 1
                if self.viz_on and sim.plan_serial != self.plan_seen:
                    self.start_viz()
                    self.acc = 0.0
                    break
            if stepped >= MAX_STEPS_PER_FRAME:
                self.acc = min(self.acc, 1.0)

    def cell_at(self, pos):
        if not self.map_rect.collidepoint(pos):
            return None
        return (pos[1] - self.map_rect.y) // self.cell, (pos[0] - self.map_rect.x) // self.cell

    def txt(self, font, s, color):
        key = (id(font), s, color)
        if key not in self._txt_cache:
            if len(self._txt_cache) > 1500:
                self._txt_cache.clear()
            self._txt_cache[key] = font.render(s, True, color)
        return self._txt_cache[key]

    def text(self, font, s, color, pos, anchor="topleft"):
        img = self.txt(font, s, color)
        rect = img.get_rect(**{anchor: pos})
        self.screen.blit(img, rect)
        return rect

    def cpx(self, r, c):
        return self.map_rect.x + (c + 0.5) * self.cell, self.map_rect.y + (r + 0.5) * self.cell

    def draw_polyline(self, pts, color, width):
        if len(pts) < 2:
            return
        ipts = [ip(p) for p in pts]
        pygame.draw.lines(self.screen, color, False, ipts, width)
        if width > 2:
            for p in ipts:
                pygame.draw.circle(self.screen, color, p, width // 2)

    def _render_static(self):
        cs, surf = self.cell, pygame.Surface(self.map_rect.size)
        surf.fill(C["floor"])
        dock = pygame.Rect(DOCK_COLS[0] * cs, cs, (DOCK_COLS[1] - DOCK_COLS[0] + 1) * cs, (ROWS - 2) * cs)
        pygame.draw.rect(surf, C["dock_floor"], dock)
        for i in range(ROWS + 1):
            pygame.draw.line(surf, C["grid"], (0, i * cs), (COLS * cs, i * cs))
        for i in range(COLS + 1):
            pygame.draw.line(surf, C["grid"], (i * cs, 0), (i * cs, ROWS * cs))
        lab = self.f_small.render("DOCK ZONE", True, (60, 120, 150))
        surf.blit(lab, lab.get_rect(center=(dock.centerx, int(1.5 * cs))))
        for r in range(ROWS):
            for c in range(COLS):
                if self.world.static[r][c]:
                    rect = pygame.Rect(c * cs, r * cs, cs, cs)
                    border = r in (0, ROWS - 1) or c in (0, COLS - 1)
                    pygame.draw.rect(surf, C["wall"] if border else C["shelf"], rect)
                    if not border:
                        pygame.draw.rect(surf, (140, 100, 60), rect, 1)
        for st in STATIONS:
            r, c = st.cell
            rect = pygame.Rect(c * cs + 2, r * cs + 2, cs - 4, cs - 4)
            pygame.draw.rect(surf, C[st.kind], rect)
            img = (self.f_marker if len(st.key) == 1 else self.f_marker2).render(st.key, True, (255, 255, 255))
            surf.blit(img, img.get_rect(center=rect.center))
        return surf

    def draw_viz(self):
        s, v, cs, mr = self.screen, self.viz, self.cell, self.map_rect
        for (r, c), inf in v.info.items():
            s.blit(self.open_tile if inf["state"] == "open" else self.closed_tile, (mr.x + c * cs, mr.y + r * cs))
        for r, c in v.back:
            s.blit(self.back_tile, (mr.x + c * cs, mr.y + r * cs))
        for (r, c), inf in v.info.items():
            x, y = mr.x + c * cs, mr.y + r * cs
            if inf["parent"] is not None:
                a, b = self.cpx(r, c), self.cpx(*inf["parent"])
                dx, dy = b[0] - a[0], b[1] - a[1]
                n = math.hypot(dx, dy) or 1.0
                e = ip((a[0] + dx / n * cs * 0.30, a[1] + dy / n * cs * 0.30))
                pygame.draw.line(s, (70, 70, 70), ip(a), e, 2)
                pygame.draw.circle(s, (70, 70, 70), e, 2)
            if cs >= 28:
                self.text(self.f_cell, str(inf["g"]), (30, 30, 30), (x + 2, y + 1), "topleft")
                self.text(self.f_cell, str(inf["h"]), (20, 70, 200), (x + cs - 2, y + 1), "topright")
                self.text(self.f_cellb, str(inf["f"]), (200, 30, 30), (x + cs // 2, y + cs - 1), "midbottom")
            else:
                self.text(self.f_cellb, str(inf["f"]), (200, 30, 30), (x + cs // 2, y + cs // 2), "center")
        if len(v.back) > 1:
            self.draw_polyline([self.cpx(r, c) for r, c in v.back], C["path"], 4)
        if v.cur:
            pygame.draw.rect(s, (230, 160, 0), (mr.x + v.cur[1] * cs, mr.y + v.cur[0] * cs, cs, cs), 3)
        if v.nb:
            pygame.draw.rect(s, (0, 0, 0), (mr.x + v.nb[1] * cs, mr.y + v.nb[0] * cs, cs, cs), 2)

    def draw_map(self):
        s, sim, cs, mr = self.screen, self.sim, self.cell, self.map_rect
        if self.static_surf is None:
            self.static_surf = self._render_static()
        s.blit(self.static_surf, mr.topleft)
        s.set_clip(mr)

        if not self.viz:
            for r, c in sim.exp_cells:
                s.blit(self.exp_tile, (mr.x + c * cs, mr.y + r * cs))
        for r in range(1, ROWS - 1):
            for c in range(1, COLS - 1):
                if sim.known[r][c] and not self.world.is_blocked(r, c):
                    s.blit(self.tile_known, (mr.x + c * cs, mr.y + r * cs))
        for r, c in self.world.hidden:
            if sim.known[r][c]:
                rect = pygame.Rect(mr.x + c * cs + 2, mr.y + r * cs + 2, cs - 4, cs - 4)
                pygame.draw.rect(s, C["obst"], rect)
                pygame.draw.rect(s, C["obst_edge"], rect, 2)

        marks = {}
        for k, (st, state) in enumerate(sim.order_status(), 1):
            if state != "done":
                marks.setdefault(st.cell, []).append((k, state))
        for (r, c), items in marks.items():
            active = any(st == "active" for _, st in items)
            rect = pygame.Rect(mr.x + c * cs, mr.y + r * cs, cs, cs)
            pygame.draw.rect(s, C["goal"] if active else C["pickup"], rect, 3 if active else 2)
            img = self.txt(self.f_cellb, ",".join(str(k) for k, _ in items), C["text"])
            badge = img.get_rect(topright=(rect.right + 2, rect.top - 2)).inflate(4, 2)
            pygame.draw.rect(s, (255, 255, 255), badge)
            pygame.draw.rect(s, C["border"], badge, 1)
            s.blit(img, img.get_rect(center=badge.center))

        amr_px = self.cpx(*sim.pos)
        self.draw_polyline([self.cpx(r, c) for r, c in sim.trail[-400:]], C["trail"], 3)
        if self.viz:
            self.draw_viz()
        elif len(sim.path) > 1:
            self.draw_polyline([amr_px] + [self.cpx(r, c) for r, c in sim.path], C["path"], 3)
        if sim.goal is not None:
            pygame.draw.circle(s, C["goal"], ip(self.cpx(*sim.goal)), int(cs * 0.5), 2)

        s.blit(self.sensor_base, (mr.x + (sim.pos[1] - self.args.radius) * cs, mr.y + (sim.pos[0] - self.args.radius) * cs))
        size = int(cs * 0.74)
        body = pygame.Rect(0, 0, size, size)
        body.center = ip(amr_px)
        pygame.draw.rect(s, C["amr"], body)
        pygame.draw.rect(s, (255, 255, 255), body, 2)
        if sim.carrying:
            box = pygame.Rect(0, 0, int(size * 0.4), int(size * 0.4))
            box.center = body.center
            pygame.draw.rect(s, (255, 205, 60), box)

        if self.edit_pickups:
            for i, st in enumerate(PICKUPS):
                r, c = st.cell
                pygame.draw.rect(s, (255, 140, 0) if i == self.selected_pickup_idx else C["pickup"],
                                 (mr.x + c * cs, mr.y + r * cs, cs, cs), 3)
            if (hc := self.cell_at(pygame.mouse.get_pos())) is not None:
                valid = self.is_valid_pickup_cell(hc, self.selected_pickup_idx)
                pygame.draw.rect(s, (0, 180, 70) if valid else (220, 40, 40),
                                 (mr.x + hc[1] * cs, mr.y + hc[0] * cs, cs, cs), 2)

        s.set_clip(None)
        pygame.draw.rect(s, C["border"], mr.inflate(2, 2), 1)
        if sim.done and not self.viz:
            img = self.f_head.render("TIME LIMIT  -  press R to restart", True, C["text"])
            box = img.get_rect(midbottom=(mr.centerx, mr.bottom - 12)).inflate(24, 12)
            pygame.draw.rect(s, (255, 255, 255), box)
            pygame.draw.rect(s, C["border"], box, 1)
            s.blit(img, img.get_rect(center=box.center))

    def _legend_items(self, s):
        sq = lambda col: (lambda x, y: pygame.draw.rect(s, col, (x, y - 6, 12, 12)))
        box = lambda col: (lambda x, y: pygame.draw.rect(s, col, (x, y - 6, 12, 12), 2))
        line = lambda col: (lambda x, y: pygame.draw.line(s, col, (x, y), (x + 14, y), 3))
        return [
            ("AMR", sq(C["amr"])), ("Path", line(C["path"])), ("Trail", line(C["trail"])),
            ("Open", box(C["open"])), ("Closed", box(C["closed"])), ("Backtrack", sq(C["back"])),
            ("A* explored", sq((250, 225, 100))), ("Sensor (8 cells)", box((60, 120, 255))), ("Shelf", sq(C["shelf"])),
            ("Surprise obstacle (found by sensor)", sq(C["obst"])), ("Remembered wall (AMR believes)", box((220, 40, 40))),
            ("Pick-up P1-P3", sq(C["pickup"])), ("Charger S", sq(C["charge"])), ("Dock D", sq(C["dock"])),
        ]

    def draw(self):
        self.screen.fill(C["bg"])
        self.text(self.f_title, "AMR Warehouse Simulator", C["text"], (M, 6))
        sub = "8 neighbouring cells" if self.args.radius == 1 else f"{2 * self.args.radius + 1}x{2 * self.args.radius + 1} cells"
        self.text(self.f_small, f"8-direction A*, sensor: {sub}", C["dim"], (M + 232, 13))
        x = self.text(self.f_small, f"{self.clock.get_fps():.0f} FPS", C["dim"], (self.win_w - M, 13), "topright").left - 16
        for on, label, col in (
            (self.paused, "PAUSED", (200, 30, 30)),
            (self.viz_on, "A* VIZ ON", (0, 140, 50)),
            (self.edit_pickups, f"EDITING {PICKUPS[self.selected_pickup_idx].key}", (210, 110, 0)),
        ):
            if on:
                x = self.text(self.f_head, label, col, (x, 8), "topright").left - 16

        self.draw_map()
        for w in self.widgets:
            w.draw(self.screen)
        self.text(self.f_head, "Select P1-P3:" if self.edit_pickups else ORDER_LABEL, C["text"],
                  (self.ctrl2_rect.x, self.ctrl2_rect.centery), "midleft")

        x0 = x = self.legend_rect.x
        y = self.legend_rect.y + 10
        for label, icon in self._legend_items(self.screen):
            w = 20 + self.f_small.size(label)[0] + 18
            if x + w > self.legend_rect.right:
                x, y = x0, y + 22
            icon(x, y)
            self.text(self.f_small, label, C["text"], (x + 20, y), "midleft")
            x += w

    def run(self):
        while self.running:
            dt = min(self.clock.tick(60) / 1000.0, 0.1)
            for ev in pygame.event.get():
                self.handle_event(ev)
            self.update(dt)
            self.draw()
            pygame.display.flip()
        pygame.quit()


def main():
    ap = argparse.ArgumentParser(description="Warehouse AMR simulator with 8-direction A* and a visualizer")
    ap.add_argument("--radius", type=int, default=SENSOR_RADIUS)
    ap.add_argument("--memory", type=int, default=OBSTACLE_MEMORY)
    ap.add_argument("--max-ticks", type=int, default=0)
    ap.add_argument("--cell", type=int, default=0)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--viz-speed", type=int, default=DEFAULT_VIZ_SPEED)
    App(ap.parse_args()).run()


if __name__ == "__main__":
    main()