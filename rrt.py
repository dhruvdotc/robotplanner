import pygame
import math
import random
import sys
from scipy.spatial import cKDTree

# --- Config ---
WIDTH, HEIGHT = 600, 600

# Colors
WHITE = (255, 255, 255)
BLACK = (30, 30, 30)      # Obstacles
GREEN = (50, 205, 50)     # Tree branches
RED = (220, 20, 60)       # Sample points
BLUE = (30, 144, 255)     # Final Path
YELLOW = (255, 215, 0)    # Start/Goal

# RRT Parameters
STEP_SIZE = 20
GOAL_RADIUS = 25

class Node:
    """Tree structure: each node points back to its parent."""
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None

# Obstacles for the map (x, y, radius). compare.py overrides this for the shared map.
obstacles = [
    (300, 300, 80),
    (150, 450, 60),
    (450, 150, 60)
]

def sample():
    """SAMPLE: random point on the map."""
    return (random.randint(0, WIDTH), random.randint(0, HEIGHT))

def nearest(tree, point):
    """NEAREST: use a KD-tree for nearest neighbor search."""
    points = [(node.x, node.y) for node in tree]
    kd_tree = cKDTree(points)
    dist, index = kd_tree.query(point)
    return tree[index]

def steer(from_node, to_point):
    """STEER: step from the nearest node toward the random point."""
    theta = math.atan2(to_point[1] - from_node.y, to_point[0] - from_node.x)
    new_node = Node(from_node.x + STEP_SIZE * math.cos(theta),
                    from_node.y + STEP_SIZE * math.sin(theta))
    new_node.parent = from_node
    return new_node

def collision_free(node):
    """COLLISION CHECKING: True if the node is outside every obstacle."""
    for (ox, oy, radius) in obstacles:
        if math.dist((node.x, node.y), (ox, oy)) <= radius:
            return False
    return True

def solve(start_xy, goal_xy, max_iters):
    """Headless RRT (no drawing). Returns (path, cost, tree, iters, success).

    Same routine as the visualization: SAMPLE -> NEAREST (KD-tree) -> STEER
    -> COLLISION CHECK. path is a list of (x, y) points (or None on failure).
    """
    start = Node(*start_xy)
    goal = Node(*goal_xy)
    tree = [start]

    for i in range(max_iters):
        rand_point = sample()
        nearest_node = nearest(tree, rand_point)
        new_node = steer(nearest_node, rand_point)

        if collision_free(new_node):
            tree.append(new_node)

            if math.dist((new_node.x, new_node.y), (goal.x, goal.y)) <= GOAL_RADIUS:
                path = []
                current = new_node
                while current is not None:
                    path.append((current.x, current.y))
                    current = current.parent
                path.reverse()
                cost = sum(math.dist(path[j], path[j + 1]) for j in range(len(path) - 1))
                return path, cost, tree, i + 1, True

    return None, float('inf'), tree, max_iters, False

def draw_environment(tree, path, start, goal):
    screen.fill(WHITE)

    # Obstacles (creating circles in Python)
    for (ox, oy, radius) in obstacles:
        pygame.draw.circle(screen, BLACK, (ox, oy), radius)

    # Tree branches
    for node in tree:
        if node.parent:
            pygame.draw.line(screen, GREEN, (node.parent.x, node.parent.y), (node.x, node.y), 2)
            pygame.draw.circle(screen, GREEN, (int(node.x), int(node.y)), 3)

    # Final path
    if path:
        for i in range(len(path) - 1):
            pygame.draw.line(screen, BLUE, (path[i].x, path[i].y), (path[i+1].x, path[i+1].y), 4)

    # Start and goal
    pygame.draw.circle(screen, YELLOW, (start.x, start.y), 10)
    pygame.draw.circle(screen, YELLOW, (goal.x, goal.y), GOAL_RADIUS, 2)

    pygame.display.flip()

def main():
    start = Node(50, 50)
    goal = Node(550, 550)

    tree = [start]
    path = []
    algorithm_complete = False

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # Grow the tree one step per frame (auto, no keyboard input)
        if not algorithm_complete:
            rand_point = sample()
            nearest_node = nearest(tree, rand_point)
            new_node = steer(nearest_node, rand_point)

            if collision_free(new_node):
                tree.append(new_node)

                if math.dist((new_node.x, new_node.y), (goal.x, goal.y)) <= GOAL_RADIUS:
                    current = new_node
                    while current is not None:
                        path.append(current)
                        current = current.parent
                    path.reverse()
                    algorithm_complete = True
                    print("Goal Reached!")

        draw_environment(tree, path, start, goal)
        pygame.time.delay(20)

if __name__ == "__main__":
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("RRT Algorithm - Pygame Visualization")
    main()
