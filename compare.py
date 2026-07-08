import pygame
import math
import random
import sys
import time

import astar
import rrt

# PARAMETERS
GRID_SIZE = 5000        # grid resolution
NUM_OBSTACLES = 8      # number of random circular obstacles
RRT_MAX_ITERS = 4000   # rrt sample cap
SEED = 139587           # none = random
# =====================================================================

# shared map environment for both planners
WORLD = 800
CELL = WORLD / GRID_SIZE
START_XY = (40, 40)
GOAL_XY = (WORLD - 40, WORLD - 40)

# colors
WHITE = (255, 255, 255)
BLACK = (30, 30, 30)
YELLOW = (255, 215, 0)
DARK = (40, 40, 40)
ASTAR_EXPLORED = (255, 200, 200)   # red showing open and closed sets
ASTAR_PATH = (30, 144, 255)        # blue shows A* final path
RRT_TREE = (170, 215, 170)         # green shows rrt tree
RRT_PATH = (255, 140, 0)           # orange shows rrt final path

def generate_obstacles(n):
    """Randomly place n circular obstacles, keeping start/goal clear."""
    obs = []
    attempts = 0
    while len(obs) < n and attempts < 2000:
        attempts += 1
        r = random.randint(int(WORLD * 0.05), int(WORLD * 0.11))
        x = random.randint(r, WORLD - r)
        y = random.randint(r, WORLD - r)
        if math.dist((x, y), START_XY) < r + 40:
            continue
        if math.dist((x, y), GOAL_XY) < r + 40:
            continue
        obs.append((x, y, r))
    return obs

def build_grid(obstacles):
    """Discretize the continuous obstacles into A*'s HASHMAP grid."""
    grid = {}
    for gx in range(GRID_SIZE):
        for gy in range(GRID_SIZE):
            cx = gx * CELL + CELL / 2
            cy = gy * CELL + CELL / 2
            state = 'free'
            for (ox, oy, r) in obstacles:
                if math.dist((cx, cy), (ox, oy)) <= r:
                    state = 'obstacle'
                    break
            grid[(gx, gy)] = state
    return grid

def to_grid(xy):
    return (int(xy[0] // CELL), int(xy[1] // CELL))

def grid_to_px(node):
    return (node[0] * CELL + CELL / 2, node[1] * CELL + CELL / 2)

def path_len_px(points):
    return sum(math.dist(points[i], points[i + 1]) for i in range(len(points) - 1))

def run_experiment(seed):
    # Seeding the global RNG makes BOTH the map (obstacles) and the RRT run
    # reproducible, since both draw from the `random` module.
    random.seed(seed)

    obstacles = generate_obstacles(NUM_OBSTACLES)
    grid = build_grid(obstacles)

    a_start = to_grid(START_XY)
    a_goal = to_grid(GOAL_XY)
    grid[a_start] = 'free'
    grid[a_goal] = 'free'

    # --- A* (deterministic, optimal for the grid) ---
    t0 = time.perf_counter()
    a_path, _a_cost, a_closed = astar.solve(grid, a_start, a_goal)
    a_time = time.perf_counter() - t0
    a_path_px = [grid_to_px(n) for n in a_path] if a_path else None
    a_len = path_len_px(a_path_px) if a_path_px else float('inf')

    # --- RRT (probabilistic): SAME obstacles + same bounds ---
    rrt.obstacles = obstacles
    rrt.WIDTH = WORLD
    rrt.HEIGHT = WORLD
    t0 = time.perf_counter()
    r_path, r_len, r_tree, r_iters, r_success = rrt.solve(START_XY, GOAL_XY, RRT_MAX_ITERS)
    r_time = time.perf_counter() - t0

    return {
        "obstacles": obstacles, "grid": grid,
        "a_path_px": a_path_px, "a_closed": a_closed, "a_time": a_time,
        "a_len": a_len, "a_success": a_path is not None,
        "r_path": r_path, "r_tree": r_tree, "r_time": r_time,
        "r_len": r_len, "r_iters": r_iters, "r_success": r_success,
    }

# ---------------------------------------------------------------------
# Rendering: BOTH algorithms overlaid on ONE shared map
# ---------------------------------------------------------------------
MARGIN = 25
HEADER = 55
FOOTER = 140

def build_scene(res):
    """Pre-render everything to one surface (fast even with many nodes)."""
    scene = pygame.Surface((WORLD, WORLD))
    scene.fill(WHITE)

    # Layer 1: A* explored cells (shows why A* is expensive)
    r_dot = max(1, int(CELL / 2))
    for node in res["a_closed"]:
        cx, cy = grid_to_px(node)
        pygame.draw.circle(scene, ASTAR_EXPLORED, (int(cx), int(cy)), r_dot)

    # Layer 2: RRT tree branches
    for node in res["r_tree"]:
        if node.parent:
            pygame.draw.line(scene, RRT_TREE, (node.parent.x, node.parent.y), (node.x, node.y), 1)

    # Layer 3: shared obstacles (continuous circles)
    for (ox, oy, r) in res["obstacles"]:
        pygame.draw.circle(scene, BLACK, (int(ox), int(oy)), r)

    # Layer 4: the two final paths on top
    if res["a_path_px"] and len(res["a_path_px"]) > 1:
        pygame.draw.lines(scene, ASTAR_PATH, False, res["a_path_px"], 5)
    if res["r_path"] and len(res["r_path"]) > 1:
        pygame.draw.lines(scene, RRT_PATH, False, res["r_path"], 4)

    # Layer 5: start / goal
    for pt in (START_XY, GOAL_XY):
        pygame.draw.circle(scene, YELLOW, (int(pt[0]), int(pt[1])), 10)
        pygame.draw.circle(scene, DARK, (int(pt[0]), int(pt[1])), 10, 2)

    return scene

def draw_legend(screen, font, x, y):
    items = [
        (ASTAR_EXPLORED, "A* explored cells"),
        (ASTAR_PATH, "A* path"),
        (RRT_TREE, "RRT tree"),
        (RRT_PATH, "RRT path"),
        (YELLOW, "start / goal"),
    ]
    cx = x
    for color, label in items:
        pygame.draw.rect(screen, color, (cx, y, 16, 16))
        pygame.draw.rect(screen, DARK, (cx, y, 16, 16), 1)
        text = font.render(label, True, DARK)
        screen.blit(text, (cx + 22, y - 1))
        cx += 22 + text.get_width() + 24

def main():
    # If SEED is None, make a random one; either way print it so you can
    # paste it into SEED at the top of this file to recover this exact run.
    seed = SEED if SEED is not None else random.randrange(1_000_000)
    print(f"Seed: {seed}   (set SEED = {seed} at the top to recover this run)")
    res = run_experiment(seed)

    pygame.init()
    win_w = MARGIN * 2 + WORLD
    win_h = HEADER + WORLD + FOOTER
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("A* vs RRT - Single Shared Map")

    title_font = pygame.font.SysFont(None, 32)
    text_font = pygame.font.SysFont(None, 24)
    small_font = pygame.font.SysFont(None, 22)

    scene = build_scene(res)
    map_x, map_y = MARGIN, HEADER

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        screen.fill(WHITE)

        # Title (includes the seed so screenshots are reproducible)
        title = title_font.render(
            f"A* vs RRT on one map  (grid {GRID_SIZE}x{GRID_SIZE}, {NUM_OBSTACLES} obstacles, seed {seed})",
            True, DARK)
        screen.blit(title, (MARGIN, 16))

        # The shared map
        screen.blit(scene, (map_x, map_y))
        pygame.draw.rect(screen, DARK, (map_x, map_y, WORLD, WORLD), 2)

        # Legend
        draw_legend(screen, small_font, map_x, map_y + WORLD + 12)

        # Metrics
        fy = map_y + WORLD + 42
        a_ok = "reached" if res["a_success"] else "NO PATH"
        r_ok = "reached" if res["r_success"] else f"FAILED (cap {RRT_MAX_ITERS})"
        a_line = (f"A*  (deterministic):  time {res['a_time']*1000:8.1f} ms   "
                  f"length {res['a_len']:.0f} px   nodes expanded {len(res['a_closed'])}   [{a_ok}]")
        r_line = (f"RRT (probabilistic):  time {res['r_time']*1000:8.1f} ms   "
                  f"length {res['r_len']:.0f} px   samples used {res['r_iters']}   [{r_ok}]")
        screen.blit(text_font.render(a_line, True, ASTAR_PATH), (MARGIN, fy))
        screen.blit(text_font.render(r_line, True, RRT_PATH), (MARGIN, fy + 26))

        if res["a_success"] and res["r_success"] and res["r_time"] > 0:
            factor = res["a_time"] / res["r_time"]
            ratio = res["r_len"] / res["a_len"]
            summary = f"A* took {factor:.1f}x longer than RRT   |   RRT path is {ratio:.2f}x the A* optimal length"
            screen.blit(text_font.render(summary, True, DARK), (MARGIN, fy + 54))

        pygame.display.flip()
        pygame.time.delay(50)

if __name__ == "__main__":
    main()
