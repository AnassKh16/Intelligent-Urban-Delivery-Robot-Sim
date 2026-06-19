"""
Module 1 - Delivery Simulation
This file controls the complete five-delivery execution process and evaluates
algorithm performance using path cost, execution time, and explored nodes.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

from environment import GridPosition, UrbanGrid
from search_algorithms import (
    a_star_search,
    breadth_first_search,
    depth_limited_search,
    depth_first_search,
    euclidean_distance,
    greedy_best_first_search,
    manhattan_distance,
    uniform_cost_search,
)


@dataclass
class DeliveryResult:
    """Store results for one delivery attempt."""

    destination: GridPosition
    path: List[GridPosition]
    path_cost: int
    execution_time: float
    explored_nodes: int


@dataclass
class AlgorithmSummary:
    """Store aggregate metrics for one search algorithm."""

    algorithm_name: str
    successful_deliveries: int
    total_cost: int
    total_time: float
    total_explored_nodes: int
    delivery_details: List[DeliveryResult]


def run_deliveries_for_algorithm(
    urban_grid: UrbanGrid,
    algorithm_name: str,
    search_function: Callable[..., Tuple[List[GridPosition], int, float, int]],
    heuristic_name: str | None = None,
) -> AlgorithmSummary:
    """Execute five deliveries sequentially for one algorithm configuration."""
    current_position = urban_grid.base_station
    total_cost = 0
    total_time = 0.0
    total_explored_nodes = 0
    successful_deliveries = 0
    delivery_details: List[DeliveryResult] = []

    heuristic_function = None
    if heuristic_name == "manhattan":
        heuristic_function = manhattan_distance
    elif heuristic_name == "euclidean":
        heuristic_function = euclidean_distance

    for destination in urban_grid.delivery_locations:
        # Block traversal through other delivery cells; only current destination is allowed.
        restricted_delivery_cells = set(urban_grid.delivery_locations) - {destination, current_position}
        temporary_blocked_cells = restricted_delivery_cells - urban_grid.obstacles
        urban_grid.obstacles.update(temporary_blocked_cells)
        try:
            if heuristic_function is not None:
                path, path_cost, execution_time, explored_nodes = search_function(
                    urban_grid, current_position, destination, heuristic_function
                )
            else:
                path, path_cost, execution_time, explored_nodes = search_function(
                    urban_grid, current_position, destination
                )
        finally:
            urban_grid.obstacles.difference_update(temporary_blocked_cells)

        delivery_details.append(
            DeliveryResult(
                destination=destination,
                path=path,
                path_cost=path_cost,
                execution_time=execution_time,
                explored_nodes=explored_nodes,
            )
        )

        if path:
            successful_deliveries += 1
            total_cost += path_cost
            total_time += execution_time
            total_explored_nodes += explored_nodes
            current_position = destination

    return AlgorithmSummary(
        algorithm_name=algorithm_name,
        successful_deliveries=successful_deliveries,
        total_cost=total_cost,
        total_time=total_time,
        total_explored_nodes=total_explored_nodes,
        delivery_details=delivery_details,
    )


def run_all_algorithm_simulations(urban_grid: UrbanGrid) -> Dict[str, AlgorithmSummary]:
    """Run all required algorithms and return their comparative summaries."""
    algorithms_to_run = {
        "BFS": (breadth_first_search, None),
        "DFS": (depth_first_search, None),
        "DLS": (depth_limited_search, None),
        "UCS": (uniform_cost_search, None),
        "Greedy (Manhattan)": (greedy_best_first_search, "manhattan"),
        "Greedy (Euclidean)": (greedy_best_first_search, "euclidean"),
        "A* (Manhattan)": (a_star_search, "manhattan"),
        "A* (Euclidean)": (a_star_search, "euclidean"),
    }
    results: Dict[str, AlgorithmSummary] = {}

    for algorithm_name, (search_function, heuristic_name) in algorithms_to_run.items():
        results[algorithm_name] = run_deliveries_for_algorithm(
            urban_grid=urban_grid,
            algorithm_name=algorithm_name,
            search_function=search_function,
            heuristic_name=heuristic_name,
        )

    return results


def print_performance_report(results: Dict[str, AlgorithmSummary]) -> None:
    """Print formatted performance metrics for all algorithms."""
    print("\n===== MODULE 1 PERFORMANCE REPORT =====")
    for algorithm_name, summary in results.items():
        print(f"\nAlgorithm: {algorithm_name}")
        print(f"Successful Deliveries: {summary.successful_deliveries}/5")
        print(f"Total Traversal Cost: {summary.total_cost}")
        print(f"Total Execution Time: {summary.total_time:.6f} seconds")
        print(f"Total Explored Nodes: {summary.total_explored_nodes}")
