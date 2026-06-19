"""
Module 1 - Intelligent Urban Delivery Robot Environment
This file creates a 15x15 city grid with roads, obstacles, traffic zones,
base station, and random delivery locations with traversal costs.
"""

from dataclasses import dataclass
import random
from typing import Dict, List, Set, Tuple

GridPosition = Tuple[int, int]


@dataclass
class UrbanGrid:
    """Store grid data and expose helper methods for navigation."""

    rows: int
    cols: int
    base_station: GridPosition
    delivery_locations: List[GridPosition]
    obstacles: Set[GridPosition]
    traffic_zones: Set[GridPosition]
    movement_costs: Dict[GridPosition, int]

    def in_bounds(self, cell_position: GridPosition) -> bool:
        """Check if a cell is inside the grid limits."""
        row_index, column_index = cell_position
        return 0 <= row_index < self.rows and 0 <= column_index < self.cols

    def is_traversable(self, cell_position: GridPosition) -> bool:
        """Check if a cell can be visited by the robot."""
        return cell_position not in self.obstacles

    def get_neighbors(self, cell_position: GridPosition) -> List[GridPosition]:
        """Return all valid four-directional neighboring cells."""
        row_index, column_index = cell_position
        candidate_cells = [
            (row_index - 1, column_index),
            (row_index + 1, column_index),
            (row_index, column_index - 1),
            (row_index, column_index + 1),
        ]
        valid_neighbors: List[GridPosition] = []
        for candidate_cell in candidate_cells:
            if self.in_bounds(candidate_cell) and self.is_traversable(candidate_cell):
                valid_neighbors.append(candidate_cell)
        return valid_neighbors

    def get_cost(self, cell_position: GridPosition) -> int:
        """Return traversal cost of entering a traversable cell."""
        return self.movement_costs[cell_position]


def create_urban_grid(
    rows: int = 15,
    cols: int = 15,
    obstacle_ratio: float = 0.20,
    traffic_ratio: float = 0.15,
    total_deliveries: int = 5,
    random_seed: int | None = 7,
) -> UrbanGrid:
    """Generate the complete urban environment used in the simulation."""
    random_generator = random.Random(random_seed)
    all_cells = [(row_index, column_index) for row_index in range(rows) for column_index in range(cols)]
    base_station = (0, 0)

    obstacle_count = int(rows * cols * obstacle_ratio)
    obstacle_candidates = [cell for cell in all_cells if cell != base_station]
    obstacles = set(random_generator.sample(obstacle_candidates, obstacle_count))

    traversable_cells = [cell for cell in all_cells if cell not in obstacles]

    traffic_count = int(len(traversable_cells) * traffic_ratio)
    traffic_candidates = [cell for cell in traversable_cells if cell != base_station]
    traffic_zones = set(random_generator.sample(traffic_candidates, min(traffic_count, len(traffic_candidates))))

    movement_costs: Dict[GridPosition, int] = {}
    for cell in traversable_cells:
        if cell in traffic_zones:
            movement_costs[cell] = random_generator.randint(10, 20)
        else:
            movement_costs[cell] = random_generator.randint(1, 5)

    delivery_candidates = [cell for cell in traversable_cells if cell != base_station]
    if len(delivery_candidates) < total_deliveries:
        raise ValueError("Not enough traversable cells to place delivery locations.")
    delivery_locations = random_generator.sample(delivery_candidates, total_deliveries)

    return UrbanGrid(
        rows=rows,
        cols=cols,
        base_station=base_station,
        delivery_locations=delivery_locations,
        obstacles=obstacles,
        traffic_zones=traffic_zones,
        movement_costs=movement_costs,
    )
