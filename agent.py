import heapq
import math
import random
from collections import deque

from logic_engine import KnowledgeBase


class GreedyGridAgent:
    """A simple agent that tries to move around systematically to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        return random.choice(self.actions_pool)


class SimpleReflexAgent:
    """
    Practical 02 - Step 1.2: Simple Reflex Agent
    Acts strictly on immediate sensory inputs (Condition-Action rules) with NO internal memory.
    """

    def sense_and_act(self, percept: dict) -> str:
        # Rule 1: IF standing on food, THEN stay
        if percept.get('food_here'):
            return 'Stay'

        # Rule 2: IF wall is ahead, THEN turn Right
        if percept.get('wall_ahead'):
            return 'Right'

        # Default Action: Move Up
        return 'Up'


class ModelBasedAgent:
    """
    Practical 02 - Step 1.3: Model-Based Agent
    Maintains internal state (memory of visited cells & position) to escape infinite loops.
    """

    def __init__(self):
        self.visited_cells = set()
        self.current_pos = [0, 0]
        self.last_action = None

    def sense_and_act(self, percept: dict) -> str:
        # 1. Transition Model: Update estimated internal position based on last action taken
        if self.last_action == 'Up':
            self.current_pos[1] += 1
        elif self.last_action == 'Right':
            self.current_pos[0] += 1
        elif self.last_action == 'Left':
            self.current_pos[0] -= 1
        elif self.last_action == 'Down':
            self.current_pos[1] -= 1

        # 2. Sensor Model: Record current estimated tile in visited history
        self.visited_cells.add(tuple(self.current_pos))

        # 3. Condition-Action Rules querying internal memory
        actions = ['Up', 'Right', 'Left', 'Down']

        if percept.get('wall_ahead'):
            action = random.choice(['Right', 'Left', 'Down'])
        else:
            action = 'Up' if tuple(self.current_pos) not in self.visited_cells else random.choice(actions)

        self.last_action = action
        return action


class SearchAgent:
    """
    Practical 03 - Goal-Based Planning Agent
    Uses BFS, DFS, or UCS graph search algorithms to plan paths to food.
    """

    def __init__(self, active_algo='BFS'):
        self.plan = []
        self.active_algo = active_algo  # Can be set to 'BFS', 'DFS', or 'UCS'

        # Lab 05 - Step 3.1: Knowledge Base and safety rules
        self.kb = KnowledgeBase()
        self.kb.tell_rule(['TargetVisible', 'HasDust'], 'SafeToEngage')
        self.kb.tell_rule(['SafeToEngage', 'BloodseekerMissing'], 'Retreat')
        self.percept = {}  # latest percept, used to build per-tile facts

    def get_neighbors(self, pos, grid_size, walls):
        """Generates valid adjacent coordinate moves from the current position."""
        x, y = pos
        w, h = grid_size
        neighbors = []

        # Order: Up, Down, Left, Right
        if y + 1 < h and (x, y + 1) not in walls:
            neighbors.append(('Up', (x, y + 1)))
        if y - 1 >= 0 and (x, y - 1) not in walls:
            neighbors.append(('Down', (x, y - 1)))
        if x - 1 >= 0 and (x - 1, y) not in walls:
            neighbors.append(('Left', (x - 1, y)))
        if x + 1 < w and (x + 1, y) not in walls:
            neighbors.append(('Right', (x + 1, y)))

        return neighbors

    def tile_percepts(self, tile):
        """Lab 05: converts raw game data for ONE tile into KB fact strings."""
        facts = []
        opponents = self.percept.get('opponents', [])
        # TargetVisible: an enemy is within vision range (2 tiles) of this tile
        if any(abs(o[0] - tile[0]) + abs(o[1] - tile[1]) <= 2 for o in opponents):
            facts.append('TargetVisible')
        # HasDust: this tile is a toxic trap
        if tile in self.percept.get('toxic_traps', []):
            facts.append('HasDust')
        # BloodseekerMissing: no food reward on this tile
        if tile not in [tuple(f) for f in self.percept.get('all_food', [])]:
            facts.append('BloodseekerMissing')
        return facts

    def manhattan_distance(self, pos, goal):
        """h(n) = |x1 - x2| + |y1 - y2|"""
        x1, y1 = pos
        x2, y2 = goal
        return abs(x1 - x2) + abs(y1 - y2)

    def euclidean_distance(self, pos, goal):
        """h(n) = sqrt((x1 - x2)^2 + (y1 - y2)^2)"""
        x1, y1 = pos
        x2, y2 = goal
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def bfs_search(self, start, goal, grid_size, walls):
        """Breadth-First Search using a FIFO Queue (deque.popleft)."""
        frontier = deque([(start, [])])
        reached = {start}

        while frontier:
            current_pos, path = frontier.popleft()
            if current_pos == goal:
                return path

            for action, next_pos in self.get_neighbors(current_pos, grid_size, walls):
                if next_pos not in reached:
                    reached.add(next_pos)
                    frontier.append((next_pos, path + [action]))
        return ['Stay']

    def dfs_search(self, start, goal, grid_size, walls):
        """Depth-First Search using a LIFO Stack (list.pop)."""
        frontier = [(start, [])]
        reached = {start}

        while frontier:
            current_pos, path = frontier.pop()
            if current_pos == goal:
                return path

            for action, next_pos in self.get_neighbors(current_pos, grid_size, walls):
                if next_pos not in reached:
                    reached.add(next_pos)
                    frontier.append((next_pos, path + [action]))
        return ['Stay']

    def ucs_search(self, start, goal, grid_size, walls):
        """Uniform-Cost Search using a Priority Queue ordered by path cost g(n)."""
        frontier = []
        counter = 0
        heapq.heappush(frontier, (0, counter, start, []))
        reached = {start: 0}

        while frontier:
            cost, _, current_pos, path = heapq.heappop(frontier)
            if current_pos == goal:
                return path

            for action, next_pos in self.get_neighbors(current_pos, grid_size, walls):
                new_cost = cost + 1
                if next_pos not in reached or new_cost < reached[next_pos]:
                    reached[next_pos] = new_cost
                    counter += 1
                    heapq.heappush(frontier, (new_cost, counter, next_pos, path + [action]))
        return ['Stay']

    def astar_search(self, start_pos, goal_pos, walls, grid_size, heuristic_type='manhattan'):
        """A* Search using f(n) = g(n) + h(n)."""
        heuristic_fn = self.manhattan_distance if heuristic_type == 'manhattan' else self.euclidean_distance

        frontier = []
        counter = 0
        g_start = 0
        h_start = heuristic_fn(start_pos, goal_pos)
        f_start = g_start + h_start
        heapq.heappush(frontier, (f_start, g_start, counter, start_pos, []))
        reached_states = set()

        while frontier:
            f_cost, g_cost, _, current_pos, path_taken = heapq.heappop(frontier)

            if current_pos == goal_pos:
                return path_taken

            if current_pos in reached_states:
                continue
            reached_states.add(current_pos)

            for action, next_pos in self.get_neighbors(current_pos, grid_size, walls):
                if next_pos not in reached_states:
                    # Lab 05 - Step 3.2: feasibility check via Knowledge Base
                    self.kb.clear_facts()
                    for fact in self.tile_percepts(next_pos):
                        self.kb.tell_fact(fact)
                    self.kb.forward_chain()
                    if 'Retreat' in self.kb.facts:
                        continue  # Infeasible: skip even though physically reachable

                    g_new = g_cost + 1
                    h_new = heuristic_fn(next_pos, goal_pos)
                    f_new = g_new + h_new
                    counter += 1
                    heapq.heappush(frontier, (f_new, g_new, counter, next_pos, path_taken + [action]))

        return ['Stay']

    def sense_and_act(self, percept: dict) -> str:
        # Step 1.3: Form a complete plan if current plan is empty and food remains
        if not self.plan and percept.get('all_food'):
            self.percept = percept
            start = tuple(percept['agent_pos'])
            grid_size = percept['grid_size']
            walls = set(tuple(w) for w in percept['walls'])
            
            # Select the nearest food pellet based on Manhattan distance
            all_food = [tuple(f) for f in percept['all_food']]
            goal = min(all_food, key=lambda f: abs(f[0] - start[0]) + abs(f[1] - start[1]))

            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(start, goal, grid_size, walls)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(start, goal, grid_size, walls)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(start, goal, grid_size, walls)
            elif self.active_algo == 'AStar':
                self.plan = self.astar_search(start, goal, walls, grid_size, heuristic_type='manhattan')

        # Step 1.3: Return the first action from the plan
        if self.plan:
            return self.plan.pop(0)

        return 'Stay'

#if __name__ == "__main__":
    #a = SearchAgent()
    #print(a.manhattan_distance((0, 0), (3, 4)))  # expect 7
    #print(a.euclidean_distance((0, 0), (3, 4)))  # expect 5.0