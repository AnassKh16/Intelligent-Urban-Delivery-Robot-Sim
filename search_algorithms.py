"""
Module 1 - Search Algorithms
This file implements BFS, DFS, UCS, and Greedy Best First Search to plan
robot paths in the urban grid environment.
"""

from collections import deque
import heapq
from math import sqrt
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from environment import GridPosition, UrbanGrid


def manhattan_distance(current_cell: GridPosition, goal_cell: GridPosition) -> float:
    """Calculate Manhattan distance heuristic between two cells."""
    return abs(current_cell[0] - goal_cell[0]) + abs(current_cell[1] - goal_cell[1])


def euclidean_distance(current_cell: GridPosition, goal_cell: GridPosition) -> float:
    """Calculate Euclidean distance heuristic between two cells."""
    row_difference = current_cell[0] - goal_cell[0]
    column_difference = current_cell[1] - goal_cell[1]
    return sqrt(row_difference * row_difference + column_difference * column_difference)


def reconstruct_path(
    parent_map: Dict[GridPosition, Optional[GridPosition]],
    goal_cell: GridPosition,
) -> List[GridPosition]:
    """Build final path from parent links after search reaches goal."""
    final_path: List[GridPosition] = []
    current_cell: Optional[GridPosition] = goal_cell
    while current_cell is not None:
        final_path.append(current_cell)
        current_cell = parent_map[current_cell]
    final_path.reverse()
    return final_path


def compute_path_cost(urban_grid: UrbanGrid, path: List[GridPosition]) -> int:
    """Compute total path traversal cost excluding initial start cell."""
    if len(path) <= 1:
        return 0
    return sum(urban_grid.get_cost(cell_position) for cell_position in path[1:])


def breadth_first_search(
    urban_grid: UrbanGrid,
    start_cell: GridPosition,
    goal_cell: GridPosition,
) -> Tuple[List[GridPosition], int, float, int]:
    """Search shortest-step path using BFS and return path metrics."""
    start_time = time.perf_counter()
    frontier_queue = deque([start_cell])
    visited_cells: Set[GridPosition] = {start_cell}
    parent_map: Dict[GridPosition, Optional[GridPosition]] = {start_cell: None}
    explored_nodes = 0

    while frontier_queue:
        current_cell = frontier_queue.popleft()
        explored_nodes += 1
        if current_cell == goal_cell:
            path = reconstruct_path(parent_map, goal_cell)
            return path, compute_path_cost(urban_grid, path), time.perf_counter() - start_time, explored_nodes

        for neighbor_cell in urban_grid.get_neighbors(current_cell):
            if neighbor_cell not in visited_cells:
                visited_cells.add(neighbor_cell)
                parent_map[neighbor_cell] = current_cell
                frontier_queue.append(neighbor_cell)

    return [], 0, time.perf_counter() - start_time, explored_nodes


def depth_first_search(
    urban_grid: UrbanGrid,
    start_cell: GridPosition,
    goal_cell: GridPosition,
) -> Tuple[List[GridPosition], int, float, int]:
    """Search a path using DFS and return path metrics."""
    start_time = time.perf_counter()
    frontier_stack = [start_cell]
    visited_cells: Set[GridPosition] = {start_cell}
    parent_map: Dict[GridPosition, Optional[GridPosition]] = {start_cell: None}
    explored_nodes = 0

    while frontier_stack:
        current_cell = frontier_stack.pop()
        explored_nodes += 1
        if current_cell == goal_cell:
            path = reconstruct_path(parent_map, goal_cell)
            return path, compute_path_cost(urban_grid, path), time.perf_counter() - start_time, explored_nodes

        for neighbor_cell in reversed(urban_grid.get_neighbors(current_cell)):
            if neighbor_cell not in visited_cells:
                visited_cells.add(neighbor_cell)
                parent_map[neighbor_cell] = current_cell
                frontier_stack.append(neighbor_cell)

    return [], 0, time.perf_counter() - start_time, explored_nodes


def uniform_cost_search(
    urban_grid: UrbanGrid,
    start_cell: GridPosition,
    goal_cell: GridPosition,
) -> Tuple[List[GridPosition], int, float, int]:
    """Search minimum-cost path using UCS and return path metrics."""
    start_time = time.perf_counter()
    frontier_heap: List[Tuple[int, GridPosition]] = [(0, start_cell)]
    parent_map: Dict[GridPosition, Optional[GridPosition]] = {start_cell: None}
    best_known_cost: Dict[GridPosition, int] = {start_cell: 0}
    explored_nodes = 0

    while frontier_heap:
        current_cost, current_cell = heapq.heappop(frontier_heap)
        if current_cost > best_known_cost.get(current_cell, float("inf")):
            continue
        explored_nodes += 1
        if current_cell == goal_cell:
            path = reconstruct_path(parent_map, goal_cell)
            return path, current_cost, time.perf_counter() - start_time, explored_nodes

        for neighbor_cell in urban_grid.get_neighbors(current_cell):
            new_cost = current_cost + urban_grid.get_cost(neighbor_cell)
            if new_cost < best_known_cost.get(neighbor_cell, float("inf")):
                best_known_cost[neighbor_cell] = new_cost
                parent_map[neighbor_cell] = current_cell
                heapq.heappush(frontier_heap, (new_cost, neighbor_cell))

    return [], 0, time.perf_counter() - start_time, explored_nodes


def greedy_best_first_search(
    urban_grid: UrbanGrid,
    start_cell: GridPosition,
    goal_cell: GridPosition,
    heuristic_function: Callable[[GridPosition, GridPosition], float],
) -> Tuple[List[GridPosition], int, float, int]:
    """Search path guided by heuristic using Greedy Best First Search."""
    start_time = time.perf_counter()
    frontier_heap: List[Tuple[float, GridPosition]] = [(heuristic_function(start_cell, goal_cell), start_cell)]
    parent_map: Dict[GridPosition, Optional[GridPosition]] = {start_cell: None}
    visited_cells: Set[GridPosition] = {start_cell}
    explored_nodes = 0

    while frontier_heap:
        _, current_cell = heapq.heappop(frontier_heap)
        explored_nodes += 1
        if current_cell == goal_cell:
            path = reconstruct_path(parent_map, goal_cell)
            return path, compute_path_cost(urban_grid, path), time.perf_counter() - start_time, explored_nodes

        for neighbor_cell in urban_grid.get_neighbors(current_cell):
            if neighbor_cell not in visited_cells:
                visited_cells.add(neighbor_cell)
                parent_map[neighbor_cell] = current_cell
                priority_value = heuristic_function(neighbor_cell, goal_cell)
                heapq.heappush(frontier_heap, (priority_value, neighbor_cell))

    return [], 0, time.perf_counter() - start_time, explored_nodes


def a_star_search(
    urban_grid: UrbanGrid,
    start_cell: GridPosition,
    goal_cell: GridPosition,
    heuristic_function: Callable[[GridPosition, GridPosition], float],
) -> Tuple[List[GridPosition], int, float, int]:
    """Search minimum-cost path with A* using actual and heuristic costs."""
    start_time = time.perf_counter()
    frontier_heap: List[Tuple[float, int, GridPosition]] = [
        (heuristic_function(start_cell, goal_cell), 0, start_cell)
    ]
    parent_map: Dict[GridPosition, Optional[GridPosition]] = {start_cell: None}
    best_known_cost: Dict[GridPosition, int] = {start_cell: 0}
    explored_nodes = 0

    while frontier_heap:
        _, current_cost, current_cell = heapq.heappop(frontier_heap)
        if current_cost > best_known_cost.get(current_cell, float("inf")):
            continue
        explored_nodes += 1

        if current_cell == goal_cell:
            path = reconstruct_path(parent_map, goal_cell)
            return path, current_cost, time.perf_counter() - start_time, explored_nodes

        for neighbor_cell in urban_grid.get_neighbors(current_cell):
            new_cost = current_cost + urban_grid.get_cost(neighbor_cell)
            if new_cost < best_known_cost.get(neighbor_cell, float("inf")):
                best_known_cost[neighbor_cell] = new_cost
                parent_map[neighbor_cell] = current_cell
                estimated_total_cost = new_cost + heuristic_function(neighbor_cell, goal_cell)
                heapq.heappush(frontier_heap, (estimated_total_cost, new_cost, neighbor_cell))

    return [], 0, time.perf_counter() - start_time, explored_nodes


def depth_limited_search(
    urban_grid: UrbanGrid,
    start_cell: GridPosition,
    goal_cell: GridPosition,
    depth_limit: int = 40,
) -> Tuple[List[GridPosition], int, float, int]:
    """Search path using DFS with a maximum depth limit."""
    start_time = time.perf_counter()
    frontier_stack: List[Tuple[GridPosition, int]] = [(start_cell, 0)]
    parent_map: Dict[GridPosition, Optional[GridPosition]] = {start_cell: None}
    best_depth: Dict[GridPosition, int] = {start_cell: 0}
    explored_nodes = 0

    while frontier_stack:
        current_cell, current_depth = frontier_stack.pop()
        explored_nodes += 1

        if current_cell == goal_cell:
            path = reconstruct_path(parent_map, goal_cell)
            return path, compute_path_cost(urban_grid, path), time.perf_counter() - start_time, explored_nodes

        if current_depth >= depth_limit:
            continue

        for neighbor_cell in reversed(urban_grid.get_neighbors(current_cell)):
            next_depth = current_depth + 1
            if next_depth < best_depth.get(neighbor_cell, float("inf")):
                best_depth[neighbor_cell] = next_depth
                parent_map[neighbor_cell] = current_cell
                frontier_stack.append((neighbor_cell, next_depth))

    return [], 0, time.perf_counter() - start_time, explored_nodes
