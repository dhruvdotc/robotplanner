import pygame
import math
import sys

# --- Config ---
WIDTH, HEIGHT = 600, 600
GRID_SIZE = 25
CELL_SIZE = WIDTH // GRID_SIZE

# Colors
WHITE = (255, 255, 255)
BLACK = (30, 30, 30)      # Obstacles
GREEN = (50, 205, 50)     # Open Set
RED = (220, 20, 60)       # Closed Set
BLUE = (30, 144, 255)     # Final Path
YELLOW = (255, 215, 0)    # Start/Goal
GREY = (220, 220, 220)    # Grid points

# 8-connected moves: (dx, dy, cost). Straight = 1, diagonal = sqrt(2).
MOVES = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, 1.414), (-1, -1, 1.414), (1, -1, 1.414), (-1, 1, 1.414),
]

# HASHMAP = DISCRETIZING MAP
# Dictionary acting as a hashmap. Key: (x, y), Value: 'free' or 'obstacle'
discretized_map = {}
for x in range(GRID_SIZE):
    for y in range(GRID_SIZE):
        discretized_map[(x, y)] = 'free'

# Add an L-shaped obstacle to test the pathfinding (used when run standalone)
for i in range(5, 18):
    discretized_map[(12, i)] = 'obstacle'
    discretized_map[(i, 12)] = 'obstacle'

def heuristic(a, b):
    # Euclidean distance heuristic
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

def solve(grid, start, goal):
    """Headless A* (no drawing). Returns (path, cost, closed_set).

    Same data structures as the visualization:
      PYDICT = OPEN, DICTIONARY = GRAPH, HASHMAP = grid.
    path is a list of grid nodes (or None if unreachable).
    """
    open_set = {start: heuristic(start, goal)}   # PYDICT = OPEN
    closed_set = set()
    came_from = {}                               # DICTIONARY = GRAPH
    g_score = {start: 0}

    while open_set:
        current = min(open_set, key=open_set.get)

        if current == goal:
            path = []
            temp = current
            while temp in came_from:
                path.append(temp)
                temp = came_from[temp]
            path.append(start)
            path.reverse()
            return path, g_score[goal], closed_set

        del open_set[current]
        closed_set.add(current)

        for dx, dy, move_cost in MOVES:
            neighbor = (current[0] + dx, current[1] + dy)
            # Hashmap lookup
            if neighbor in grid and grid[neighbor] != 'obstacle' and neighbor not in closed_set:
                tentative_g = g_score[current] + move_cost
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    open_set[neighbor] = tentative_g + heuristic(neighbor, goal)

    return None, float('inf'), closed_set

def draw_environment(open_set, closed_set, path, start, goal):
    """ CREATING CIRCLES IN PYTHON """
    screen.fill(WHITE)

    # Draw discretizing map (obstacles and empty space)
    for (x, y), state in discretized_map.items():
        cx = x * CELL_SIZE + CELL_SIZE // 2
        cy = y * CELL_SIZE + CELL_SIZE // 2
        if state == 'obstacle':
            pygame.draw.circle(screen, BLACK, (cx, cy), CELL_SIZE // 2 - 2)
        else:
            pygame.draw.circle(screen, GREY, (cx, cy), 2)

    # Draw closed set (evaluated nodes)
    for node in closed_set:
        cx = node[0] * CELL_SIZE + CELL_SIZE // 2
        cy = node[1] * CELL_SIZE + CELL_SIZE // 2
        pygame.draw.circle(screen, RED, (cx, cy), CELL_SIZE // 2 - 4)

    # Draw open set (discovered, unevaluated nodes)
    for node in open_set:
        cx = node[0] * CELL_SIZE + CELL_SIZE // 2
        cy = node[1] * CELL_SIZE + CELL_SIZE // 2
        pygame.draw.circle(screen, GREEN, (cx, cy), CELL_SIZE // 2 - 4)

    # Draw final path
    for node in path:
        cx = node[0] * CELL_SIZE + CELL_SIZE // 2
        cy = node[1] * CELL_SIZE + CELL_SIZE // 2
        pygame.draw.circle(screen, BLUE, (cx, cy), CELL_SIZE // 2 - 2)

    # Draw start and goal nodes
    pygame.draw.circle(screen, YELLOW, (start[0] * CELL_SIZE + CELL_SIZE // 2, start[1] * CELL_SIZE + CELL_SIZE // 2), CELL_SIZE // 2)
    pygame.draw.circle(screen, YELLOW, (goal[0] * CELL_SIZE + CELL_SIZE // 2, goal[1] * CELL_SIZE + CELL_SIZE // 2), CELL_SIZE // 2)

    pygame.display.flip()

def main():
    start = (2, 2)
    goal = (22, 22)

    # PYDICT = OPEN (key: node, value: f_score)
    open_set = {start: heuristic(start, goal)}
    closed_set = set()

    # DICTIONARY = GRAPH
    came_from = {}
    g_score = {start: 0}

    path = []
    algorithm_complete = False

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # Run one A* iteration per frame (auto, no keyboard input)
        if not algorithm_complete and open_set:
            current = min(open_set, key=open_set.get)

            if current == goal:
                temp = current
                while temp in came_from:
                    path.append(temp)
                    temp = came_from[temp]
                path.append(start)
                path.reverse()
                algorithm_complete = True
                print("Goal Reached!")
            else:
                del open_set[current]
                closed_set.add(current)

                # 8-connected neighbors (straight cost 1, diagonal cost sqrt(2))
                for dx, dy, move_cost in MOVES:
                    neighbor = (current[0] + dx, current[1] + dy)
                    if neighbor in discretized_map and discretized_map[neighbor] != 'obstacle' and neighbor not in closed_set:
                        tentative_g = g_score[current] + move_cost
                        if neighbor not in g_score or tentative_g < g_score[neighbor]:
                            came_from[neighbor] = current
                            g_score[neighbor] = tentative_g
                            open_set[neighbor] = tentative_g + heuristic(neighbor, goal)

        elif not algorithm_complete:
            print("No valid path found.")
            algorithm_complete = True

        draw_environment(open_set, closed_set, path, start, goal)
        pygame.time.delay(30)

if __name__ == "__main__":
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("A* Algorithm - Pygame Visualization")
    main()
