"""
Module 1 - Intelligent Urban Delivery Robot (Entry Point)
This file runs the complete simulation:
1) create urban environment
2) execute all required search algorithms for five deliveries
3) print performance comparison
4) visualize environment and selected algorithm path
"""

from environment import create_urban_grid
from visualization import run_single_window_simulation


def run_module_one_simulation() -> None:
    """Run Module 1 workflow from environment creation to visualization."""
    urban_grid = create_urban_grid(
        rows=15,
        cols=15,
        obstacle_ratio=0.20,
        traffic_ratio=0.15,
        total_deliveries=5,
        random_seed=7,
    )

    # Setup and full simulation run in one interactive grid window.
    run_single_window_simulation(urban_grid=urban_grid, frame_delay=0.18)


if __name__ == "__main__":
    run_module_one_simulation()
