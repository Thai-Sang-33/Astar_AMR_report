"""
FILE DUY NHẤT HOÀN CHỈNH (MAP 50x50, START=(0,0), END=(49,49)):
- Vision Range: Raycasting kiểm tra Line-of-Sight, không nhìn xuyên tường.
- Step History: Khắc phục trễ 1 nhịp hướng (Dir và [PICK] thể hiện đúng quyết định từ ô hiện tại sang ô tiếp theo).
- Nút T: Chuyển đổi giữa chế độ vẽ bản đồ (EDIT) và xem/trích xuất lịch sử (RUN + xuất file CSV).
- Tự động xuất lịch sử bước đi ra file `robot_path_history.csv` khi chuyển chế độ qua phím T.
- Giữ nguyên hiển thị đường mong muốn màu vàng (planned path) và vệt di chuyển.
- Bản đồ tĩnh BAR2 (--map bar2, mặc định): mê cung chéo 50x50 dựng từ hình "Blind alley region 2" (có ngõ cụt dài).
- Thoát ngõ cụt: khi đường A* kế tiếp bắt robot quay lại ô đã đi (đã đi hết ngõ cụt), robot dùng A* trên bản đồ đã
  biết tìm đường NGẮN NHẤT ra khỏi ngõ cụt tới ô biên (frontier) tốt nhất, rồi đi thẳng theo đường đó (màu cam).
  Đường thoát luôn không dài hơn đường đã đi vào. Tắt bằng --no-escape để so sánh.
- Phím R: Chạy lại từ đầu (Restart) trên bản đồ hiện tại.
"""
import argparse
import csv
import heapq
import math
import sys
import pygame

FREE, WALL = 0, 1
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

# Bản đồ tĩnh 50x50 dựng từ hình "blind alley region 2": '#' = tường, '.' = trống, 'S' = Start, 'E' = End.
BAR2_ROWS = [
    "..................................................",
    "..................................................",
    "..............................#################...",
    "........#######################################...",
    "........##############################...######...",
    "........#############################...####......",
    "........................###########...#######.....",
    "........................##########...##########...",
    "..........#######################...#####.#####...",
    "..........######################...#####...####...",
    "..........####################...######....####...",
    "..........###################...#####.......###...",
    "........................####...#####.........##...",
    "..........#############..##...#####.....##........",
    ".........##############.....######....####........",
    ".........###############...######....######.......",
    "...................#####..#####....########.......",
    "..................############....##########......",
    ".........####################....#####...###......",
    ".........###################...######....####.....",
    "..........#################...#####....######.....",
    "..............########..####.#####....#######.....",
    ".............########...#####.###....######.......",
    "............########.....#####......######........",
    "...........#######........#####...#######.........",
    "..........#######.....##...####...######..........",
    ".........#######....#####...####...#####..........",
    ".........######....#######.######...####E.........",
    ".........#####....################..#####.........",
    ".........###.....#################...#####........",
    ".........##.....#####..##########....####.........",
    "..............######....########....#####.........",
    ".............#####.....#######.....######.........",
    "............#####.....#######.....#######.........",
    "...........#####.....#######.....########.........",
    "..........####.....########....#########..........",
    "...........##.....#######.....#########...........",
    ".................#######.....#########............",
    "................#######.....#########.............",
    "..............########.....#########..............",
    "..............#######.....########................",
    "...............#####.....########.................",
    "................##................................",
    "..................................................",
    "......S...........................................",
    "..................................................",
    "..................................................",
    "..................................................",
    "..................................................",
    "..................................................",
]

# ==================== ENVIRONMENT ====================
class Environment:
    def __init__(self, n=50, start=None, end=None):
        self.n = n
        self.grid = [[FREE] * n for _ in range(n)]
        self.start = start or (0, 0)
        self.end = end or (n - 1, n - 1)

    def in_bounds(self, x, y):
        return 0 <= x < self.n and 0 <= y < self.n

    def is_wall(self, x, y):
        return self.grid[y][x] == WALL

    def set_wall(self, x, y, value=True):
        if (x, y) not in (self.start, self.end) and self.in_bounds(x, y):
            self.grid[y][x] = WALL if value else FREE

    def clear(self):
        self.grid = [[FREE] * self.n for _ in range(self.n)]
        return self

    def from_text(self, rows):
        """Nạp bản đồ tĩnh từ danh sách chuỗi ('#' tường, '.' trống, 'S' Start, 'E' End)."""
        self.n = len(rows)
        self.clear()
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch == '#':
                    self.grid[y][x] = WALL
                elif ch == 'S':
                    self.start = (x, y)
                elif ch == 'E':
                    self.end = (x, y)
        return self

    def trap(self):
        n = self.n
        self.clear()
        a, b = int(n * 0.3), int(n * 0.5)
        y0, y1 = int(n * 0.25), int(n * 0.75)
        for y in range(y0, y1 + 1):
            self.set_wall(b, y)
        for x in range(a, b + 1):
            self.set_wall(x, y0)
            self.set_wall(x, y1)
        return self

    def _line_points(self, x0, y0, x1, y1):
        """Bresenham lấy danh sách tọa độ trên đường nối hai ô."""
        points = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0
        sx = 1 if x1 > x0 else -1
        sy = 1 if y1 > y0 else -1

        if dx > dy:
            err = dx / 2.0
            while x != x1:
                points.append((x, y))
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy / 2.0
            while y != y1:
                points.append((x, y))
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy
        points.append((x1, y1))
        return points

    def _visible(self, px, py, x, y):
        """Line of sight from the centre of (px,py) to the centre of (x,y), walking every cell the segment crosses.
        The target cell itself may be a wall (its face is seen), but the sight line is blocked when
          - any cell strictly between the two cells is a wall, or
          - the line squeezes through a corner where BOTH neighbouring cells are walls
            (diagonal gap between two walls that only touch at a corner)."""
        dx, dy = abs(x - px), abs(y - py)
        sx = 1 if x > px else -1
        sy = 1 if y > py else -1
        cx, cy = px, py
        err = dx - dy
        dx2, dy2 = dx * 2, dy * 2
        for _ in range(1 + dx + dy):
            if (cx, cy) != (px, py) and (cx, cy) != (x, y) and self.grid[cy][cx] == WALL:
                return False                       # an intermediate wall blocks the view
            if (cx, cy) == (x, y):
                return True
            if err > 0:                            # step in x
                cx += sx
                err -= dy2
            elif err < 0:                          # step in y
                cy += sy
                err += dx2
            else:                                  # exactly through a corner: diagonal step
                if self.grid[cy][cx + sx] == WALL and self.grid[cy + sy][cx] == WALL:
                    return False                   # squeezing between two walls: blocked
                cx += sx
                cy += sy
                err -= dy2
                err += dx2
        return True

    def scan(self, pos, radius):
        """Scan with line of sight: the robot cannot see through walls (cells behind a wall stay unknown)."""
        px, py = pos
        seen = {pos: self.grid[py][px]}

        for y in range(py - radius, py + radius + 1):
            for x in range(px - radius, px + radius + 1):
                if not self.in_bounds(x, y) or (x, y) == pos:
                    continue
                if (x - px) ** 2 + (y - py) ** 2 > radius ** 2 and max(abs(x - px), abs(y - py)) > 1:
                    continue
                if self._visible(px, py, x, y):
                    seen[(x, y)] = self.grid[y][x]

        return seen


# ==================== ROBOT & A* ====================
def path_length(path):
    """Độ dài đường đi: 1 cho bước thẳng, sqrt(2) cho bước chéo."""
    return sum(math.sqrt(2) if p[0] != q[0] and p[1] != q[1] else 1.0 for p, q in zip(path, path[1:]))


def heuristic(a, b):
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)


def astar(start, goal, n, blocked, extra=None, weight=1.0, stats=None):
    open_heap = [(weight * heuristic(start, goal), 0.0, start)]
    g_cost, parent, closed = {start: 0.0}, {}, set()
    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        if stats is not None:
            stats["expanded"] = stats.get("expanded", 0) + 1
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        for dx, dy in DIRS:
            x, y = cur[0] + dx, cur[1] + dy
            if not (0 <= x < n and 0 <= y < n) or blocked(x, y):
                continue
            if dx and dy and (blocked(cur[0] + dx, cur[1]) or blocked(cur[0], cur[1] + dy)):
                continue
            ng = g + (math.sqrt(2) if dx and dy else 1.0) + (extra(x, y) if extra else 0.0)
            if ng < g_cost.get((x, y), float("inf")):
                g_cost[(x, y)] = ng
                parent[(x, y)] = cur
                heapq.heappush(open_heap, (ng + weight * heuristic((x, y), goal), ng, (x, y)))
    return None


class RobotConfig:
    def __init__(self, radius=3, max_steps=10000, visit_penalty=1.0,
                 fallback_steps=None, max_visits=10, lazy=False, weight=1.0, escape=True):
        self.radius = max(1, radius)
        self.max_steps = max_steps
        self.visit_penalty = visit_penalty
        self.fallback_steps = fallback_steps
        self.max_visits = max_visits
        self.lazy = lazy
        self.weight = weight
        self.escape = escape          # True: gặp ngõ cụt thì dùng A* tìm đường ngắn nhất để thoát ra


class Robot:
    def __init__(self, env, config=None):
        self.env = env
        self.cfg = config or RobotConfig()
        self.cfg.radius = max(1, self.cfg.radius)
        self.n = env.n
        self.goal = env.end
        self.pos = env.start
        self.path = [self.pos]
        self.known = {}
        self.visits = {}
        self.stats = {"expanded": 0}
        self.safe = False
        self.escapes = []          # thống kê mỗi lần thoát ngõ cụt
        self._visited = {self.pos}
        self._tried = set()        # các ô biên đã dùng làm đích thoát (không chọn lại)
        self.frames = []
        self.log = []
        self._new = {}
        self._scan()
        self._frame('start', planned_route=[self.pos])

    def _scan(self):
        seen = self.env.scan(self.pos, self.cfg.radius)
        for c, v in seen.items():
            if c not in self.known:
                self._new[c] = v
        self.known.update(seen)

    def _frame(self, mode, planned_route=None):
        self.frames.append(dict(
            pos=self.pos,
            mode=mode,
            new=self._new,
            step=len(self.path) - 1,
            known_snapshot=dict(self.known),
            planned_route=list(planned_route) if planned_route else []
        ))
        self._new = {}

    def _wall(self, x, y):
        return self.known.get((x, y)) == WALL

    def _move(self, p):
        self.pos = p
        self.path.append(p)
        self.visits[p] = self.visits.get(p, 0) + 1
        self._visited.add(p)
        self._scan()

    def _step_ok(self, a, b):
        if self._wall(*b):
            return False
        dx, dy = b[0] - a[0], b[1] - a[1]
        return not (dx and dy and (self._wall(a[0] + dx, a[1]) or self._wall(a[0], a[1] + dy)))

    # ---------- THOÁT NGÕ CỤT BẰNG A* ----------
    def _is_frontier(self, c):
        """Ô trống đã biết có ít nhất một ô kề chưa được quét (còn chỗ để khám phá)."""
        if self.known.get(c) != FREE or c in self._tried:
            return False
        for dx, dy in DIRS:
            nx, ny = c[0] + dx, c[1] + dy
            if not (0 <= nx < self.n and 0 <= ny < self.n) or (nx, ny) in self.known:
                continue
            if dx and dy and self._wall(c[0] + dx, c[1]) and self._wall(c[0], c[1] + dy):
                continue                       # ô chéo bị hai bức tường kẹp: không thể vào, bỏ qua
            return True
        return False

    def _known_free(self, x, y):
        return self.known.get((x, y)) == FREE

    def _is_backtrack(self, route):
        """Đường A* kế tiếp bắt robot quay lại ô đã đi => phía trước đã hết đường (đã tới đáy ngõ cụt)."""
        return len(self.path) > 3 and len(route) > 1 and route[1] in self._visited

    def _escape_dead_end(self):
        """Dùng A* (thuần, w=1) trên các ô ĐÃ BIẾT là trống để tìm đường ngắn nhất ra khỏi ngõ cụt.
        Đích thoát = ô biên có g + h nhỏ nhất (g: độ dài đường thoát, h: ước lượng tới đích).
        Vì mọi ô đi qua đều đã biết là trống nên robot đi thẳng theo đường đó, không cần tính lại."""
        # 1) Dijkstra trên bản đồ đã biết để chọn ô biên tốt nhất
        dist, parent, heap = {self.pos: 0.0}, {}, [(0.0, self.pos)]
        while heap:
            d, c = heapq.heappop(heap)
            if d > dist.get(c, float("inf")):
                continue
            for dx, dy in DIRS:
                p = (c[0] + dx, c[1] + dy)
                if not (0 <= p[0] < self.n and 0 <= p[1] < self.n) or not self._known_free(*p):
                    continue
                if dx and dy and not (self._known_free(c[0] + dx, c[1]) and self._known_free(c[0], c[1] + dy)):
                    continue
                nd = d + (math.sqrt(2) if dx and dy else 1.0)
                if nd < dist.get(p, float("inf")):
                    dist[p] = nd
                    parent[p] = c
                    heapq.heappush(heap, (nd, p))
        best = None
        for c, d in dist.items():
            if c != self.pos and self._is_frontier(c):
                score = d + heuristic(c, self.goal)
                if best is None or score < best[0]:
                    best = (score, c)
        if best is None:
            return False
        target = best[1]

        # 2) A* chỉ đi qua ô đã biết là trống: đường ngắn nhất từ đáy ngõ cụt tới ô biên
        route = astar(self.pos, target, self.n, lambda x, y: not self._known_free(x, y), stats=self.stats)
        if not route or len(route) < 2:
            return False

        # 3) Thống kê: đường thoát không dài hơn đường đã đi vào
        on_route = {c: i for i, c in enumerate(route)}
        j = min(i for i, c in enumerate(self.path) if c in on_route)
        join = self.path[j]
        entry_len = path_length(self.path[j:])
        escape_len = path_length(route[:on_route[join] + 1])
        self.escapes.append(dict(step=len(self.path) - 1, frm=self.pos, to=target,
                                 escape_len=escape_len, entry_len=entry_len, route_len=path_length(route)))
        self.log.append(f"Dead end at step {len(self.path) - 1} {self.pos}: A* escape to {target} "
                        f"(escape {escape_len:.1f} <= entry {entry_len:.1f}, total route {path_length(route):.1f})")

        # 4) Đi thẳng theo đường thoát (mọi ô đã biết là trống nên không cần tính lại)
        self.escapes[-1]["tip_frame"] = len(self.frames) - 1          # khung hình tại đáy ngõ cụt
        for i in range(1, len(route)):
            self._move(route[i])
            self._frame('escape', planned_route=route[i:])
        self._tried.add(target)
        self.escapes[-1]["exit_frame"] = len(self.frames) - 1         # khung hình vừa thoát khỏi ngõ cụt
        return True

    def _safe_explore(self):
        self.safe = True
        self.log.append(f"Fallback at step {len(self.path) - 1}: A* with replanning (guaranteed mode).")
        route = None
        while self.pos != self.goal and len(self.path) < self.cfg.max_steps:
            if route is None or len(route) < 2 or not all(self._step_ok(a, b) for a, b in zip(route, route[1:])):
                route = astar(self.pos, self.goal, self.n, lambda x, y: self._wall(x, y),
                              weight=self.cfg.weight, stats=self.stats)
                if route is None:
                    self.log.append("No path exists from here to the goal.")
                    return False
            self._move(route[1])
            self._frame('safe', planned_route=route)
            route = route[1:]
        return self.pos == self.goal

    def _should_fallback(self):
        limit = self.cfg.fallback_steps or 8 * self.n
        return len(self.path) - 1 > limit or self.visits.get(self.pos, 0) > self.cfg.max_visits

    def run(self):
        route = None
        while self.pos != self.goal and len(self.path) < self.cfg.max_steps:
            if self._should_fallback():
                return self._safe_explore()
            if not (self.cfg.lazy and route and len(route) > 1
                    and all(self._step_ok(a, b) for a, b in zip(route, route[1:]))):
                route = astar(self.pos, self.goal, self.n, lambda x, y: self._wall(x, y),
                              lambda x, y: self.cfg.visit_penalty * self.visits.get((x, y), 0),
                              weight=self.cfg.weight, stats=self.stats)
                if not route:
                    return self._safe_explore()
            if self.cfg.escape and self._is_backtrack(route):
                if self._escape_dead_end():
                    route = None
                    continue
            self._move(route[1])
            self._frame('explore', planned_route=route)
            route = route[1:]
        return self.pos == self.goal


# ==================== GIAO DIỆN HỢP NHẤT ====================
DIR_NAMES = {
    (1, 0): 'E', (-1, 0): 'W', (0, 1): 'S', (0, -1): 'N',
    (1, 1): 'SE', (1, -1): 'NE', (-1, 1): 'SW', (-1, -1): 'NW'
}

def build_step_history(robot, goal):
    history = []
    g_acc = 0.0
    total_frames = len(robot.frames)

    for idx, f in enumerate(robot.frames):
        p = f["pos"]

        # Hướng di chuyển từ ô hiện tại sang ô tiếp theo
        if idx < total_frames - 1:
            next_p = robot.frames[idx + 1]["pos"]
            dx, dy = next_p[0] - p[0], next_p[1] - p[1]
            d_name = DIR_NAMES.get((dx, dy), "--")
        else:
            d_name = "GOAL" if p == goal else "--"

        h_val = heuristic(p, goal)
        snapshot = f.get("known_snapshot", robot.known)

        neighbors_eval = []
        best_dir = None
        min_f = float("inf")

        for dx, dy in DIRS:
            nx, ny = p[0] + dx, p[1] + dy
            dir_code = DIR_NAMES.get((dx, dy), "??")
            step_cost = math.sqrt(2) if dx and dy else 1.0

            if not (0 <= nx < robot.n and 0 <= ny < robot.n):
                neighbors_eval.append((dir_code, (nx, ny), None, None, None, "OUT_OF_BOUNDS"))
                continue

            is_w = snapshot.get((nx, ny)) == WALL
            corner_blocked = False
            if dx and dy:
                if snapshot.get((p[0] + dx, p[1])) == WALL or snapshot.get((p[0], p[1] + dy)) == WALL:
                    corner_blocked = True

            if is_w or corner_blocked:
                neighbors_eval.append((dir_code, (nx, ny), None, None, None, "BLOCKED"))
            else:
                ng = g_acc + step_cost
                nh = heuristic((nx, ny), goal)
                nf = ng + robot.cfg.weight * nh
                neighbors_eval.append((dir_code, (nx, ny), ng, nh, nf, "FREE"))
                if nf < min_f:
                    min_f = nf
                    best_dir = dir_code

        history.append({
            "step": f["step"],
            "p": p,
            "d": d_name,
            "g": g_acc,
            "h": h_val,
            "f": g_acc + h_val,
            "mode": f["mode"],
            "neighbors": neighbors_eval,
            "best_dir": best_dir
        })

        if idx < total_frames - 1:
            next_p = robot.frames[idx + 1]["pos"]
            dx, dy = next_p[0] - p[0], next_p[1] - p[1]
            g_acc += math.sqrt(2) if dx and dy else 1.0

    return history


def export_history_to_csv(history, filename="robot_path_history.csv"):
    try:
        with open(filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Step", "Position_X", "Position_Y", "Next_Direction", "g_cost", "h_cost", "f_cost", "Mode", "Best_Direction"])
            for r in history:
                writer.writerow([
                    r["step"],
                    r["p"][0],
                    r["p"][1],
                    r["d"],
                    f"{r['g']:.3f}",
                    f"{r['h']:.3f}",
                    f"{r['f']:.3f}",
                    r["mode"],
                    r.get("best_dir", "")
                ])
        print(f"[EXPORT] Đã trích xuất {len(history)} bước đi ra file: {filename}")
        return True
    except Exception as err:
        print(f"[EXPORT ERROR] Không thể xuất file CSV: {err}")
        return False


class MainSimulator:
    def __init__(self, env, cfg, fps=15):
        self.env = env
        self.cfg = cfg
        self.fps = fps
        self.speed = float(fps)

        pygame.init()
        self.cell = max(10, 650 // env.n)
        self.map_size = env.n * self.cell
        self.left_w = 340
        self.right_w = 410
        self.h_screen = max(self.map_size, 650)
        self.w_screen = self.left_w + self.map_size + self.right_w

        self.screen = pygame.display.set_mode((self.w_screen, self.h_screen))
        pygame.display.set_caption(f"A* Robot Simulation (Grid {env.n}x{env.n} | S:{env.start} -> E:{env.end})")

        self.font = pygame.font.SysFont("consolas", 14)
        self.font_bold = pygame.font.SysFont("consolas", 15, bold=True)
        self.small_font = pygame.font.SysFont("consolas", 12)
        self.clock = pygame.time.Clock()

        self.show_hidden = False
        self.mode = "EDIT"
        self.playing = False
        self.robot = None
        self.frames = []
        self.history = []
        self.known = {}
        self.idx = 0
        self.scroll = 0
        self.selected = None
        self.acc = 0.0
        self.drag_button = None
        self.export_msg = ""
        self.export_timer = 0.0

        self._prepare_run(auto_play=False)

    def _prepare_run(self, auto_play=True):
        self.robot = Robot(self.env, self.cfg)
        self.robot.run()
        self.frames = self.robot.frames
        self.history = build_step_history(self.robot, self.env.end)
        self.idx = 0
        self.known = dict(self.frames[0]["new"])
        self.acc = 0.0
        self.selected = None
        self.playing = auto_play
        self.mode = "RUN" if auto_play else "EDIT"

    def toggle_mode_and_export(self):
        if self.mode == "EDIT":
            self._prepare_run(auto_play=False)
            ok = export_history_to_csv(self.history)
            self.export_msg = "EXPORTED TO robot_path_history.csv" if ok else "EXPORT FAILED"
            self.export_timer = 3.0
        else:
            self.mode = "EDIT"
            self.playing = False
            self.export_msg = "MODE: EDIT MAP (Paint Walls)"
            self.export_timer = 2.0

    def center(self, p):
        return self.left_w + int((p[0] + 0.5) * self.cell), int((p[1] + 0.5) * self.cell)

    def cell_at(self, pos):
        mx, my = pos
        if self.left_w <= mx < self.left_w + self.map_size and 0 <= my < self.map_size:
            return (mx - self.left_w) // self.cell, my // self.cell
        return None

    def advance(self):
        if self.idx < len(self.frames) - 1:
            self.idx += 1
            self.known.update(self.frames[self.idx]["new"])

    def paint_wall(self, c, is_wall):
        if c and c not in (self.env.start, self.env.end):
            self.env.set_wall(c[0], c[1], is_wall)

    def run(self):
        while True:
            dt = self.clock.tick(60) / 1000.0

            if self.export_timer > 0:
                self.export_timer -= dt

            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit()
                    return

                elif e.type == pygame.MOUSEWHEEL:
                    self.scroll = max(0, self.scroll - e.y * 3)

                elif e.type == pygame.MOUSEBUTTONUP:
                    self.drag_button = None

                elif e.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = e.pos
                    if mx < self.left_w and e.button == 1:
                        clicked_i = self.scroll + (my - 58) // 18
                        if 0 <= clicked_i < len(self.history):
                            self.selected = clicked_i

                    elif self.left_w <= mx < self.left_w + self.map_size and my < self.map_size:
                        c = self.cell_at(e.pos)
                        if self.mode == "EDIT":
                            if e.button in (1, 3):
                                self.drag_button = e.button
                                self.paint_wall(c, e.button == 1)
                        else:
                            if e.button == 1 and c:
                                matches = [i for i, r in enumerate(self.history[:self.idx + 1]) if r["p"] == c]
                                if matches:
                                    self.selected = matches[-1]
                                    self.scroll = max(0, min(self.selected - 10, max(0, len(self.history) - 28)))

                elif e.type == pygame.MOUSEMOTION:
                    if self.drag_button and self.mode == "EDIT":
                        c = self.cell_at(e.pos)
                        if c:
                            self.paint_wall(c, self.drag_button == 1)

                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        pygame.quit()
                        return
                    elif e.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
                        if self.mode == "EDIT":
                            self._prepare_run(auto_play=True)
                        else:
                            self.playing = not self.playing
                    elif e.key == pygame.K_RIGHT:
                        if self.mode == "EDIT":
                            self._prepare_run(auto_play=False)
                        self.playing = False
                        self.advance()
                    elif e.key == pygame.K_UP:
                        self.speed = min(300.0, self.speed * 2)
                    elif e.key == pygame.K_DOWN:
                        self.speed = max(1.0, self.speed / 2)
                    elif e.key in (pygame.K_h, pygame.K_v):
                        self.show_hidden = not self.show_hidden
                    elif e.key == pygame.K_r:
                        self._prepare_run(auto_play=True)
                    elif e.key == pygame.K_t:
                        self.toggle_mode_and_export()
                    elif e.key == pygame.K_c and self.mode == "EDIT":
                        self.env.clear()

            last_idx = len(self.frames) - 1
            if self.playing and self.idx < last_idx:
                self.acc += self.speed * dt
                while self.acc >= 1.0 and self.idx < last_idx:
                    self.acc -= 1.0
                    self.advance()

            self.draw()

    def draw(self):
        s = self.screen
        s.fill((28, 33, 43))

        pygame.draw.rect(s, (22, 27, 35), (0, 0, self.left_w, self.h_screen))
        pygame.draw.rect(s, (22, 27, 35), (self.left_w + self.map_size, 0, self.right_w, self.h_screen))
        pygame.draw.line(s, (55, 65, 80), (self.left_w, 0), (self.left_w, self.h_screen), 2)
        pygame.draw.line(s, (55, 65, 80), (self.left_w + self.map_size, 0), (self.left_w + self.map_size, self.h_screen), 2)

        # ------------------ BẢNG STEP INSPECTOR (TRÁI) ------------------
        s.blit(self.font_bold.render("STEP HISTORY (g, h, f)", True, (245, 205, 65)), (12, 10))

        col_left_x = {'no': 8, 'cell': 46, 'dir': 125, 'g': 165, 'h': 215, 'f': 270}
        for name, xp in [('No.', col_left_x['no']), ('Cell', col_left_x['cell']), ('NextDir', col_left_x['dir']),
                         ('g', col_left_x['g']), ('h', col_left_x['h']), ('f', col_left_x['f'])]:
            s.blit(self.small_font.render(name, True, (160, 170, 185)), (xp, 36))

        pygame.draw.line(s, (50, 60, 75), (8, 52), (self.left_w - 8, 52), 1)

        visible_rows = max(10, (self.h_screen - 65) // 18)
        max_scroll = max(0, len(self.history) - visible_rows)
        self.scroll = min(self.scroll, max_scroll)

        exit_rows = {esc["exit_frame"]: k for k, esc in enumerate(self.robot.escapes, start=1)}   # chỉ số bước -> số thứ tự lần thoát
        for row_i, r in enumerate(self.history[self.scroll:self.scroll + visible_rows]):
            cur_i = self.scroll + row_i
            y_row = 58 + row_i * 18
            if cur_i == self.selected:
                pygame.draw.rect(s, (55, 70, 90), (4, y_row - 1, self.left_w - 8, 17))
            elif cur_i == self.idx and self.mode == "RUN":
                pygame.draw.rect(s, (40, 50, 65), (4, y_row - 1, self.left_w - 8, 17))

            txt_col = (245, 150, 65) if r["mode"] == "safe" else ((255, 140, 0) if r["mode"] == "escape" else (225, 230, 240))
            if cur_i > self.idx and self.mode == "RUN":
                txt_col = (100, 110, 125)

            row_data = [
                (str(r['step']), col_left_x['no']),
                (str(r['p']), col_left_x['cell']),
                (r['d'], col_left_x['dir']),
                (f"{r['g']:.1f}", col_left_x['g']),
                (f"{r['h']:.1f}", col_left_x['h']),
                (f"{r['f']:.1f}", col_left_x['f'])
            ]
            for text, xp in row_data:
                s.blit(self.small_font.render(text, True, txt_col), (xp, y_row))
            if cur_i in exit_rows:
                s.blit(self.small_font.render(f"EXIT#{exit_rows[cur_i]}", True, (60, 220, 235)), (self.left_w - 62, y_row))

        # ------------------ BẢN ĐỒ & SƯƠNG MÙ (GIỮA) ------------------
        grid_border_color = (160, 160, 160)

        for y in range(self.env.n):
            for x in range(self.env.n):
                rx = self.left_w + x * self.cell
                ry = y * self.cell
                r_rect = pygame.Rect(rx, ry, self.cell, self.cell)
                is_w = self.env.is_wall(x, y)
                v = self.known.get((x, y))

                if self.mode == "EDIT" or self.show_hidden:
                    col = (35, 40, 48) if is_w else (235, 238, 242)
                else:
                    if v is None:
                        col = (16, 20, 26)
                    else:
                        col = (35, 40, 48) if is_w else (235, 238, 242)

                pygame.draw.rect(s, col, r_rect)
                pygame.draw.rect(s, grid_border_color, r_rect, 1)

        if self.mode == "RUN":
            target_step_idx = self.selected if (self.selected is not None and self.selected < len(self.frames)) else self.idx
            active_frame = self.frames[target_step_idx]

            # 1. Đường mong muốn màu vàng
            planned_route = active_frame.get("planned_route", [])
            if not planned_route or len(planned_route) < 2:
                cur_pos = active_frame["pos"]
                snapshot_blocked = active_frame.get("known_snapshot", self.known)
                planned_route = astar(cur_pos, self.env.end, self.env.n,
                                      lambda x, y: snapshot_blocked.get((x, y)) == WALL,
                                      weight=self.cfg.weight)

            if planned_route and len(planned_route) > 1:
                pygame.draw.lines(s, (245, 205, 65), False, [self.center(p) for p in planned_route], 2)

            # 2. Vệt robot đã đi
            for i in range(1, self.idx + 1):
                col = (168, 85, 247) if self.frames[i]["mode"] == "safe" else ((255, 140, 0) if self.frames[i]["mode"] == "escape" else (55, 150, 235))
                pygame.draw.line(s, col, self.center(self.frames[i - 1]["pos"]), self.center(self.frames[i]["pos"]), 2)

            for k in range(self.idx + 1):
                pt = self.frames[k]["pos"]
                if self.show_hidden or pt in self.known:
                    pygame.draw.circle(s, (140, 185, 220), self.center(pt), 1)

            # 3. Vòng biểu thị bán kính tối đa của cảm biến
            scan_surf = pygame.Surface((self.map_size, self.map_size), pygame.SRCALPHA)
            curr_pos = self.frames[self.idx]["pos"]
            rel_cx = int((curr_pos[0] + 0.5) * self.cell)
            rel_cy = int((curr_pos[1] + 0.5) * self.cell)
            rad_px = int((self.cfg.radius + 0.5) * self.cell)
            pygame.draw.circle(scan_surf, (245, 197, 68, 30), (rel_cx, rel_cy), rad_px)
            pygame.draw.circle(scan_surf, (255, 180, 0, 150), (rel_cx, rel_cy), rad_px, 1)
            s.blit(scan_surf, (self.left_w, 0))

            # Đánh dấu ngõ cụt: X đỏ = đáy ngõ cụt, hình thoi xanh lơ + số = vị trí vừa thoát ra
            mr = max(5, int(self.cell * 0.7))
            for k, esc in enumerate(self.robot.escapes, start=1):
                if esc["tip_frame"] <= self.idx:
                    tx, ty = self.center(esc["frm"])
                    pygame.draw.line(s, (240, 70, 70), (tx - mr, ty - mr), (tx + mr, ty + mr), 3)
                    pygame.draw.line(s, (240, 70, 70), (tx - mr, ty + mr), (tx + mr, ty - mr), 3)
                if esc["exit_frame"] <= self.idx:
                    ex, ey = self.center(esc["to"])
                    pygame.draw.polygon(s, (60, 220, 235), [(ex, ey - mr), (ex + mr, ey), (ex, ey + mr), (ex - mr, ey)])
                    pygame.draw.polygon(s, (255, 255, 255), [(ex, ey - mr), (ex + mr, ey), (ex, ey + mr), (ex - mr, ey)], 2)
                    num = self.small_font.render(str(k), True, (10, 20, 30))
                    s.blit(num, num.get_rect(center=(ex, ey)))
                    if esc["exit_frame"] <= self.idx <= esc["exit_frame"] + 10:      # vừa thoát: vòng sáng + nhãn
                        pygame.draw.circle(s, (60, 220, 235), (ex, ey), int(mr * 1.9), 2)
                        lab = self.font_bold.render(f"EXIT #{k}", True, (60, 220, 235))
                        s.blit(lab, (ex + mr + 4, ey - mr - 14))

            # Robot
            pygame.draw.circle(s, (55, 150, 235), self.center(curr_pos), max(3, int(self.cell * 0.45)))
            pygame.draw.circle(s, (255, 255, 255), self.center(curr_pos), max(3, int(self.cell * 0.45)), 1)

        st_r = max(4, int(self.cell * 0.45))
        pygame.draw.circle(s, (22, 163, 74), self.center(self.env.start), st_r)
        pygame.draw.circle(s, (220, 38, 38), self.center(self.env.end), st_r)

        if self.selected is not None and self.selected < len(self.history):
            sel_pt = self.history[self.selected]["p"]
            pygame.draw.circle(s, (245, 205, 65), self.center(sel_pt), max(5, self.cell), 2)

        # ------------------ BẢNG THÔNG TIN (PHẢI) ------------------
        rx = self.left_w + self.map_size + 16
        ry = 12

        def blit_r(txt, color=(230, 236, 242), is_bold=False, dy=20):
            nonlocal ry
            fnt = self.font_bold if is_bold else self.font
            s.blit(fnt.render(txt, True, color), (rx, ry))
            ry += dy

        blit_r(f"MAP {self.env.n}x{self.env.n} MONITOR", (245, 205, 65), is_bold=True, dy=22)
        blit_r("T: Toggle Edit / Export History", (60, 220, 140), is_bold=True, dy=18)
        blit_r("Left/Right Click: Draw/Erase Wall", (180, 190, 205), dy=18)
        blit_r("SPACE: Run/Pause | R: Restart | C: Clear", (180, 190, 205), dy=20)
        pygame.draw.line(s, (55, 65, 80), (rx, ry), (self.w_screen - 14, ry), 1)
        ry += 8

        if self.export_timer > 0 and self.export_msg:
            blit_r(f">> {self.export_msg}", (245, 205, 65), is_bold=True, dy=20)
            pygame.draw.line(s, (55, 65, 80), (rx, ry), (self.w_screen - 14, ry), 1)
            ry += 8

        if self.mode == "EDIT":
            status_text = "EDITING MAP (Draw mode)"
            st_col = (245, 205, 65)
            step_str = "0 / -"
            cur_g, cur_h, cur_f = 0.0, heuristic(self.env.start, self.env.end), heuristic(self.env.start, self.env.end)
        else:
            done = self.idx == len(self.frames) - 1
            status_text = ("GOAL REACHED" if done and self.robot.pos == self.robot.goal else
                           "STUCK: No path" if done else
                           "FALLBACK: Safe A*" if self.frames[self.idx]["mode"] == "safe" else
                           "ESCAPING DEAD END (A*)" if self.frames[self.idx]["mode"] == "escape" else "NORMAL: Exploring")
            for k, esc in enumerate(self.robot.escapes, start=1):
                if esc["exit_frame"] == self.idx:
                    status_text = f"EXITED DEAD END #{k} at {esc['to']}"
            st_col = (48, 170, 111) if "REACHED" in status_text else ((60, 220, 235) if "EXITED" in status_text else ((245, 150, 65) if ("FALLBACK" in status_text or "ESCAPING" in status_text) else (55, 150, 235)))
            step_str = f"{self.idx} / {len(self.frames) - 1}"
            cur_g = self.history[self.idx]["g"]
            cur_h = self.history[self.idx]["h"]
            cur_f = self.history[self.idx]["f"]

        blit_r(f"Status : {status_text}", st_col, is_bold=True, dy=19)
        blit_r(f"Step   : {step_str} | Speed: {self.speed:g} steps/s", dy=19)
        blit_r(f"Cost   : g={cur_g:.1f} | h={cur_h:.1f} | f={cur_f:.1f}", dy=19)
        view_str = "FULL MAP" if (self.show_hidden or self.mode == "EDIT") else "FOG OF WAR"
        blit_r(f"View   : {view_str} | Mode: {'FAST' if self.cfg.lazy else 'EXACT'}", (245, 205, 65), dy=19)
        blit_r("Yellow : Planned route to Goal", (245, 205, 65), dy=20)
        blit_r("Orange : Escape route (A*)   X red : dead-end tip", (255, 140, 0), dy=18)
        blit_r("Cyan diamond #k : exit point just left the dead end", (60, 220, 235), dy=18)

        pygame.draw.line(s, (55, 65, 80), (rx, ry), (self.w_screen - 14, ry), 1)
        ry += 8

        # --- BẢNG PHÂN TÍCH 8 HƯỚNG ---
        blit_r("8-NEIGHBOR EVALUATION (INSPECTOR)", (245, 205, 65), is_bold=True, dy=20)
        target_step_idx = self.selected if (self.selected is not None and self.selected < len(self.history)) else (self.idx if self.mode == "RUN" else 0)

        if target_step_idx < len(self.history):
            sr = self.history[target_step_idx]
            best_dir = sr.get("best_dir")
            actual_chosen = sr.get("d")

            action_desc = f"Robot Chose: {actual_chosen}" if actual_chosen not in ("GOAL", "--") else f"State: {actual_chosen}"
            blit_r(f"Step {sr['step']} at {sr['p']} | {action_desc}", (220, 230, 245), dy=19)
            
            col_x = {
                'dir':    rx,
                'target': rx + 36,
                'g':      rx + 130,
                'h':      rx + 185,
                'f':      rx + 240,
                'status': rx + 295
            }

            header_items = [
                ('Dir', col_x['dir']),
                ('Target', col_x['target']),
                ('g', col_x['g']),
                ('h', col_x['h']),
                ('f', col_x['f']),
                ('Status', col_x['status'])
            ]
            for text, xp in header_items:
                s.blit(self.small_font.render(text, True, (160, 170, 185)), (xp, ry))
            ry += 16
            pygame.draw.line(s, (45, 55, 70), (rx, ry), (self.w_screen - 14, ry), 1)
            ry += 6

            for d_name, n_pt, ng, nh, nf, status in sr["neighbors"]:
                is_best = (d_name == best_dir and status == "FREE")
                is_chosen = (d_name == actual_chosen)

                if is_best:
                    tag = "[BEST]"
                    row_color = (48, 220, 111)
                elif is_chosen:
                    tag = "[PICK]"
                    row_color = (245, 197, 68)
                elif status == "FREE":
                    tag = ""
                    row_color = (210, 218, 230)
                else:
                    tag = status[:6]
                    row_color = (120, 125, 135)

                g_str = f"{ng:.1f}" if ng is not None else "--"
                h_str = f"{nh:.1f}" if nh is not None else "--"
                f_str = f"{nf:.1f}" if nf is not None else "--"

                row_items = [
                    (d_name, col_x['dir']),
                    (str(n_pt), col_x['target']),
                    (g_str, col_x['g']),
                    (h_str, col_x['h']),
                    (f_str, col_x['f']),
                    (tag, col_x['status'])
                ]

                for text, xp in row_items:
                    s.blit(self.small_font.render(text, True, row_color), (xp, ry))
                ry += 18

            ry += 4
            if best_dir:
                blit_r(f">> Min-f chosen: {best_dir} (f-optimal)", (48, 220, 111), is_bold=True, dy=18)
            else:
                blit_r(">> No valid move (Corner/Walls)", (235, 80, 80), is_bold=True, dy=18)
        else:
            blit_r("Click any row in step history to inspect.", (140, 150, 165))

        pygame.display.flip()


# ==================== ENTRY POINT ====================
def main():
    ap = argparse.ArgumentParser(description="A* Robot Escape with Map Painting & Step Inspector")
    ap.add_argument("--n", type=int, default=50, help="Kích thước ma trận n x n (mặc định: 50)")
    ap.add_argument("--start", type=int, nargs=2, default=[0, 0], metavar=('X', 'Y'), help="Tọa độ Start")
    ap.add_argument("--end", type=int, nargs=2, default=[49, 49], metavar=('X', 'Y'), help="Tọa độ End")
    ap.add_argument("--radius", type=int, default=None, help="Bán kính quét cảm biến (mặc định: 5 với bar2, 3 với bản đồ khác)")
    ap.add_argument("--map", choices=["bar2", "trap", "empty"], default="bar2",
                    help="bar2: bản đồ tĩnh có ngõ cụt dựng từ hình (mặc định)")
    ap.add_argument("--no-escape", action="store_true", help="Tắt cơ chế thoát ngõ cụt bằng A* (để so sánh)")
    ap.add_argument("--fast", action="store_true", help="Chế độ Weighted A* (w=2) + replan lười")
    ap.add_argument("--weight", type=float, default=None, help="Trọng số A* heuristic")
    ap.add_argument("--fps", type=int, default=15, help="Tốc độ bước đi")
    a = ap.parse_args()

    start_pos = tuple(a.start)
    end_pos = tuple(a.end)

    if a.map == "bar2":
        env = Environment(n=50).from_text(BAR2_ROWS)      # Start/End lấy từ bản đồ
    else:
        env = Environment(n=a.n, start=start_pos, end=end_pos)
        if a.map == "trap":
            env.trap()
    radius = a.radius if a.radius is not None else (5 if a.map == "bar2" else 3)

    weight = a.weight if a.weight is not None else (2.0 if a.fast else 1.0)
    cfg = RobotConfig(radius=radius, weight=max(1.0, weight), lazy=a.fast, escape=not a.no_escape)

    sim = MainSimulator(env, cfg, fps=a.fps)
    sim.run()


if __name__ == "__main__":
    main()