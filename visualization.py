"""
Module 1 - Visualization
This file provides a single-window UI for setup and simulation visualization.
"""

from dataclasses import dataclass, field
import copy
import random
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np

from environment import GridPosition, UrbanGrid
from simulator import AlgorithmSummary, run_all_algorithm_simulations


_ICON_CACHE: Dict[str, np.ndarray] = {}
_ICON_NAMES = [
    "robot",
    "base",
    "delivery_pending",
    "delivery_done",
    "obstacle",
    "traffic",
    "path_active",
    "path_done",
    "unreachable",
]


@dataclass
class _UiState:
    """Store runtime state for setup and simulation interactions."""

    mode: str = "setup"
    drag_item: str | None = None
    drag_source: GridPosition | None = None
    message: str = "Setup mode: drag base/traffic and click cells to toggle obstacles."
    start_requested: bool = False
    next_requested: bool = False
    reset_requested: bool = False
    paused: bool = False
    waiting_choice: bool = False
    wait_manual_next: bool = False
    speed_factor: float = 1.5
    robot_cell: GridPosition = (0, 0)
    current_target: GridPosition | None = None
    completed_targets: List[GridPosition] = field(default_factory=list)
    completed_paths: List[List[GridPosition]] = field(default_factory=list)
    current_path: List[GridPosition] = field(default_factory=list)
    path_labels: Dict[GridPosition, List[int]] = field(default_factory=dict)
    summary_lines: List[str] = field(default_factory=list)
    summary_scroll_offset: int = 0
    completed_algorithm_names: List[str] = field(default_factory=list)
    force_panel_redraw: bool = False
    widgets: List[Button] = field(default_factory=list)
    button_map: Dict[str, Button] = field(default_factory=dict)
    failed_targets: List[GridPosition] = field(default_factory=list)
    simulation_results: Dict[str, AlgorithmSummary] | None = None


def _load_icons() -> Dict[str, np.ndarray]:
    """Load icon PNG files once and cache them."""
    if _ICON_CACHE:
        return _ICON_CACHE

    icons_path = Path(__file__).resolve().parent / "assets" / "icons"
    for icon_name in _ICON_NAMES:
        icon_file = icons_path / f"{icon_name}.png"
        if icon_file.exists():
            _ICON_CACHE[icon_name] = plt.imread(icon_file)
    return _ICON_CACHE


def _place_icon(axis, icon_image: np.ndarray, row_index: int, col_index: int, zoom: float = 0.19) -> None:
    """Place one icon image centered on a grid cell."""
    image_box = OffsetImage(icon_image, zoom=zoom)
    annotation = AnnotationBbox(image_box, (col_index, row_index), frameon=False, pad=0.0)
    axis.add_artist(annotation)


def _cell_from_event(urban_grid: UrbanGrid, event) -> GridPosition | None:
    """Convert mouse event coordinates to a valid grid cell."""
    if event.xdata is None or event.ydata is None:
        return None
    cell = (int(round(event.ydata)), int(round(event.xdata)))
    return cell if urban_grid.in_bounds(cell) else None


def _randomize_obstacles_and_deliveries(urban_grid: UrbanGrid) -> None:
    """Randomize delivery and obstacle placement while preserving counts."""
    random_generator = random.Random()
    all_cells = [(row_index, col_index) for row_index in range(urban_grid.rows) for col_index in range(urban_grid.cols)]

    forbidden_cells = {urban_grid.base_station, *urban_grid.traffic_zones}
    obstacle_count = len(urban_grid.obstacles)
    obstacle_candidates = [cell for cell in all_cells if cell not in forbidden_cells]
    urban_grid.obstacles = set(random_generator.sample(obstacle_candidates, min(obstacle_count, len(obstacle_candidates))))

    traversable_cells = [cell for cell in all_cells if cell not in urban_grid.obstacles and cell != urban_grid.base_station]
    # Always keep deliveries away from base and traffic cells.
    delivery_candidates = [cell for cell in traversable_cells if cell not in urban_grid.traffic_zones]
    urban_grid.delivery_locations = random_generator.sample(delivery_candidates, min(5, len(delivery_candidates)))

    for cell in all_cells:
        if cell in urban_grid.obstacles:
            urban_grid.movement_costs.pop(cell, None)
        elif cell in urban_grid.traffic_zones:
            urban_grid.movement_costs[cell] = random_generator.randint(10, 20)
        else:
            urban_grid.movement_costs[cell] = random_generator.randint(1, 5)


def _draw_legend(legend_axis) -> None:
    """Draw mixed legend: icons for symbol cells and colors for color-only cells."""
    legend_axis.clear()
    legend_axis.axis("off")
    legend_axis.text(0.5, 0.98, "Legend", fontsize=9, fontweight="bold", va="top", ha="center")
    icon_map = _load_icons()
    legend_items = [
        ("color", "#F5F7FA", "Road"),
        ("icon", "obstacle", "Obstacle"),
        ("icon", "traffic", "Traffic"),
        ("color", "#EF4444", "Pending delivery (D1,D2...)"),
        ("icon", "delivery_done", "Delivered point"),
        ("color", "#86EFAC", "Completed segment"),
        ("color", "#2563EB", "Current moving path"),
        ("icon", "base", "Base"),
        ("icon", "robot", "Robot"),
        ("icon", "unreachable", "Blocked delivery"),
    ]
    y_value = 0.91
    for item_type, marker, label in legend_items:
        if item_type == "icon":
            icon_img = icon_map.get(marker)
            if icon_img is not None:
                zoom_value = 0.20 if marker == "obstacle" else 0.15
                image_box = OffsetImage(icon_img, zoom=zoom_value)
                annotation = AnnotationBbox(
                    image_box,
                    (0.07, y_value - 0.004),
                    xycoords=legend_axis.transAxes,
                    frameon=False,
                    pad=0.0,
                )
                legend_axis.add_artist(annotation)
        else:
            legend_axis.add_patch(
                plt.Rectangle(
                    (0.03, y_value - 0.018),
                    0.06,
                    0.027,
                    color=marker,
                    transform=legend_axis.transAxes,
                )
            )
        legend_axis.text(
            0.13,
            y_value - 0.006,
            label,
            transform=legend_axis.transAxes,
            fontsize=6.7,
            va="center",
        )
        y_value -= 0.055


def _draw_grid(grid_axis, urban_grid: UrbanGrid, state: _UiState, algorithm_name: str) -> None:
    """Draw the 15x15 grid with current simulation overlays."""
    icon_map = _load_icons()
    matrix = np.zeros((urban_grid.rows, urban_grid.cols), dtype=int)
    for obstacle_cell in urban_grid.obstacles:
        if "obstacle" not in icon_map:
            matrix[obstacle_cell] = 1
    for traffic_cell in urban_grid.traffic_zones:
        matrix[traffic_cell] = 2
    for delivery_cell in urban_grid.delivery_locations:
        matrix[delivery_cell] = 3
    for delivered_cell in state.completed_targets:
        matrix[delivered_cell] = 4
    for completed_segment in state.completed_paths:
        for path_cell in completed_segment:
            if matrix[path_cell] == 0:
                matrix[path_cell] = 5
    for active_path_cell in state.current_path:
        if matrix[active_path_cell] == 0:
            matrix[active_path_cell] = 6
    matrix[urban_grid.base_station] = 7

    # Unreachable delivery points become dark red.
    for failed_cell in state.failed_targets:
        matrix[failed_cell] = 8

    color_map = plt.cm.colors.ListedColormap(
        [
            "#F5F7FA",  # 0 road
            "#1F2937",  # 1 obstacle
            "#F59E0B",  # 2 traffic zone
            "#EF4444",  # 3 pending delivery
            "#166534",  # 4 delivered point
            "#86EFAC",  # 5 completed segment (light green)
            "#2563EB",  # 6 current planned path (blue)
            "#0EA5A4",  # 7 base
            "#991B1B",  # 8 unreachable delivery
        ]
    )

    grid_axis.clear()
    grid_axis.imshow(matrix, cmap=color_map, vmin=0, vmax=8, interpolation="nearest")
    grid_axis.set_xticks(np.arange(-0.5, urban_grid.cols, 1), minor=True)
    grid_axis.set_yticks(np.arange(-0.5, urban_grid.rows, 1), minor=True)
    grid_axis.grid(which="minor", color="#D1D5DB", linestyle="-", linewidth=0.8)
    grid_axis.set_xlim(-0.5, urban_grid.cols - 0.5)
    grid_axis.set_ylim(urban_grid.rows - 0.5, -0.5)
    grid_axis.set_xticks(range(urban_grid.cols))
    grid_axis.set_yticks(range(urban_grid.rows))
    grid_axis.set_title(f"Urban Delivery Robot | {algorithm_name}", fontsize=12, fontweight="bold")

    for delivery_index, delivery_cell in enumerate(urban_grid.delivery_locations, start=1):
        # Show D labels only for pending deliveries.
        if delivery_cell in state.completed_targets or delivery_cell in state.failed_targets:
            continue
        grid_axis.text(
            delivery_cell[1],
            delivery_cell[0],
            f"D{delivery_index}",
            ha="center",
            va="center",
            fontsize=6.2,
            color="white",
            fontweight="bold",
            zorder=8,
            bbox=dict(facecolor="black", alpha=0.25, edgecolor="none", boxstyle="round,pad=0.08"),
        )

    for path_cell, labels in state.path_labels.items():
        if (
            path_cell in urban_grid.obstacles
            or path_cell == urban_grid.base_station
            or path_cell in urban_grid.delivery_locations
        ):
            continue
        text_lines = [f"D{label_id}" for label_id in labels[:5]]
        grid_axis.text(
            path_cell[1],
            path_cell[0],
            "\n".join(text_lines),
            ha="center",
            va="center",
            fontsize=4.8,
            color="#111827",
        )

    # Overlay PNG icons for themed UI visuals.
    for obstacle_cell in urban_grid.obstacles:
        if "obstacle" in icon_map:
            _place_icon(grid_axis, icon_map["obstacle"], obstacle_cell[0], obstacle_cell[1], zoom=0.34)
    for traffic_cell in urban_grid.traffic_zones:
        if "traffic" in icon_map:
            _place_icon(grid_axis, icon_map["traffic"], traffic_cell[0], traffic_cell[1], zoom=0.16)
    # Completed and blocked deliveries use icons; pending deliveries remain labeled D1/D2.
    for delivery_cell in urban_grid.delivery_locations:
        if delivery_cell in state.failed_targets and "unreachable" in icon_map:
            _place_icon(grid_axis, icon_map["unreachable"], delivery_cell[0], delivery_cell[1], zoom=0.18)
        elif delivery_cell in state.completed_targets and "delivery_done" in icon_map:
            _place_icon(grid_axis, icon_map["delivery_done"], delivery_cell[0], delivery_cell[1], zoom=0.18)
    # User requested plain color-only visualization for path states.
    # So we intentionally skip icon overlays for active/completed path cells.
    if "base" in icon_map:
        _place_icon(grid_axis, icon_map["base"], urban_grid.base_station[0], urban_grid.base_station[1], zoom=0.16)
    if "robot" in icon_map:
        _place_icon(grid_axis, icon_map["robot"], state.robot_cell[0], state.robot_cell[1], zoom=0.22)
    else:
        # Fallback only if icon is missing.
        grid_axis.scatter(state.robot_cell[1], state.robot_cell[0], c="#FDE047", s=120, edgecolors="black", marker="o", zorder=6)


def _draw_right_panel(panel_axis, state: _UiState, algorithm_name: str, delivery_number: int, total_cost: int, total_nodes: int, total_time: float) -> None:
    """Draw current status and cumulative summary on right side."""
    def _wrap_text(text_value: str, max_chars: int) -> List[str]:
        """Wrap text to fit inside the panel width."""
        words = text_value.split()
        if not words:
            return [""]
        lines: List[str] = []
        current = words[0]
        for word in words[1:]:
            if len(current) + 1 + len(word) <= max_chars:
                current = f"{current} {word}"
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines

    panel_axis.clear()
    panel_axis.axis("off")

    x_heading = 0.02
    x_value = 0.30
    y_top = 0.96
    line_step = 0.055
    font_value = 8.2
    font_heading = 8.8

    panel_axis.text(x_heading, y_top, "Mode:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    panel_axis.text(x_value, y_top, state.mode.upper(), fontsize=font_value, ha="left", va="top", transform=panel_axis.transAxes)
    y = y_top - line_step

    panel_axis.text(x_heading, y, "Algorithm:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    panel_axis.text(x_value, y, algorithm_name, fontsize=font_value, ha="left", va="top", transform=panel_axis.transAxes)
    y -= line_step

    panel_axis.text(x_heading, y, "Delivery:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    panel_axis.text(x_value, y, f"{delivery_number}/5", fontsize=font_value, ha="left", va="top", transform=panel_axis.transAxes)
    y -= line_step

    panel_axis.text(x_heading, y, "Cost:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    panel_axis.text(x_value, y, str(total_cost), fontsize=font_value, ha="left", va="top", transform=panel_axis.transAxes)
    y -= line_step

    panel_axis.text(x_heading, y, "Nodes:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    panel_axis.text(x_value, y, str(total_nodes), fontsize=font_value, ha="left", va="top", transform=panel_axis.transAxes)
    y -= line_step

    panel_axis.text(x_heading, y, "Time:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    panel_axis.text(x_value, y, f"{total_time:.6f}s", fontsize=font_value, ha="left", va="top", transform=panel_axis.transAxes)
    y -= line_step

    panel_axis.text(x_heading, y, "Speed:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    panel_axis.text(x_value, y, f"{state.speed_factor:.1f}x", fontsize=font_value, ha="left", va="top", transform=panel_axis.transAxes)
    y -= line_step

    panel_axis.text(x_heading, y, "Status:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    status_lines = _wrap_text(state.message, max_chars=22)
    if not status_lines:
        status_lines = [state.message]
    for idx, status_line in enumerate(status_lines[:3]):
        panel_axis.text(x_value, y - (idx * line_step), status_line, fontsize=font_value, ha="left", va="top", transform=panel_axis.transAxes)
    y = y - (max(1, min(len(status_lines), 3)) * line_step)

    y -= 0.01
    panel_axis.text(x_heading, y, "Completed:", fontweight="bold", fontsize=font_heading, ha="left", va="top", transform=panel_axis.transAxes)
    y -= line_step

    # Scrollable completed algorithms area.
    completed_box_top = y
    completed_box_height = 0.34
    completed_box_bottom = completed_box_top - completed_box_height
    panel_axis.add_patch(
        plt.Rectangle(
            (0.015, completed_box_bottom),
            0.97,
            completed_box_height,
            fill=False,
            edgecolor="#111827",
            linewidth=0.8,
            transform=panel_axis.transAxes,
        )
    )
    window_size = 8
    total_items = len(state.summary_lines)
    max_offset = max(0, total_items - window_size)
    state.summary_scroll_offset = max(0, min(state.summary_scroll_offset, max_offset))
    start_index = state.summary_scroll_offset
    visible_items = state.summary_lines[start_index : start_index + window_size]

    content_y = completed_box_top - 0.02
    for summary_line in visible_items:
        if content_y <= completed_box_bottom + 0.02:
            break
        compact_line = summary_line
        if len(compact_line) > 42:
            compact_line = f"{compact_line[:39]}..."
        panel_axis.text(
            0.03,
            content_y,
            compact_line,
            fontsize=7.6,
            ha="left",
            va="top",
            transform=panel_axis.transAxes,
        )
        content_y -= 0.038

    # Removed scroll range indicator to keep UI clean.


def _pause_until_resumed(fig, state: _UiState) -> None:
    """Pause animation loop until resume or reset is requested."""
    while plt.fignum_exists(fig.number) and state.paused and not state.reset_requested:
        plt.pause(0.05)


def _setup_controls(fig, urban_grid: UrbanGrid, state: _UiState) -> None:
    """Create and register all control buttons."""
    axes = {
        "setup": fig.add_axes([0.76, 0.30, 0.095, 0.045]),
        "run": fig.add_axes([0.865, 0.30, 0.095, 0.045]),
        "pause": fig.add_axes([0.76, 0.245, 0.095, 0.045]),
        "reset": fig.add_axes([0.865, 0.245, 0.095, 0.045]),
        "randomize": fig.add_axes([0.76, 0.19, 0.20, 0.045]),
        "next": fig.add_axes([0.76, 0.135, 0.20, 0.045]),
        "yes": fig.add_axes([0.76, 0.08, 0.095, 0.045]),
        "no": fig.add_axes([0.865, 0.08, 0.095, 0.045]),
        "quit": fig.add_axes([0.76, 0.03, 0.20, 0.045]),
        "sum_up": fig.add_axes([0.948, 0.569, 0.018, 0.026]),
        "sum_down": fig.add_axes([0.948, 0.538, 0.018, 0.026]),
        "slow": fig.add_axes([0.03, 0.20, 0.045, 0.04]),
        "normal": fig.add_axes([0.082, 0.20, 0.045, 0.04]),
        "fast": fig.add_axes([0.134, 0.20, 0.045, 0.04]),
    }
    buttons = {
        name: Button(button_axis, name.capitalize())
        for name, button_axis in axes.items()
    }
    buttons["normal"].label.set_text("Norm")
    buttons["sum_up"].label.set_text("▲")
    buttons["sum_down"].label.set_text("▼")
    buttons["sum_up"].label.set_fontsize(7)
    buttons["sum_down"].label.set_fontsize(7)

    def on_setup(_event) -> None:
        if state.mode != "setup" or state.start_requested:
            state.message = "Reset to setup mode first."
            return
        if state.waiting_choice or state.wait_manual_next:
            state.message = "Finish algorithm transition first."
            return
        state.mode = "setup"
        state.start_requested = False
        state.paused = False
        state.message = "Setup mode enabled for next run."

    def on_run(_event) -> None:
        if state.mode != "setup":
            state.message = "Use Setup first, then Run."
            return
        state.start_requested = True
        state.mode = "simulation"
        state.paused = False
        state.reset_requested = False
        state.message = "Simulation started. Editing disabled."

    def on_pause(_event) -> None:
        if state.mode != "simulation" or state.waiting_choice or state.wait_manual_next:
            return
        state.paused = not state.paused
        state.message = "Paused." if state.paused else "Resumed."
        if "pause" in state.button_map:
            state.button_map["pause"].label.set_text("Resume" if state.paused else "Pause")

    def on_reset(_event) -> None:
        state.reset_requested = True
        state.mode = "setup"
        state.start_requested = False
        state.paused = False
        state.waiting_choice = False
        state.wait_manual_next = False
        state.next_requested = False
        state.message = "Reset requested. Grid returned to initial setup."
        if "pause" in state.button_map:
            state.button_map["pause"].label.set_text("Pause")

    def on_randomize(_event) -> None:
        if state.mode != "setup":
            state.message = "Randomize works in setup only."
            return
        _randomize_obstacles_and_deliveries(urban_grid)
        state.message = "Randomized delivery and obstacle layout."

    def on_next(_event) -> None:
        if state.wait_manual_next:
            state.next_requested = True
            state.message = "Moving to next algorithm."
        else:
            state.message = "Next is available after algorithm completion."

    def on_yes(_event) -> None:
        if state.waiting_choice:
            state.next_requested = True
            state.waiting_choice = False
            state.wait_manual_next = False
            state.message = "YES selected. Continuing."

    def on_no(_event) -> None:
        if state.waiting_choice:
            state.waiting_choice = False
            state.wait_manual_next = True
            state.next_requested = False
            state.message = "NO selected. Click Next when ready."

    def on_slow(_event) -> None:
        state.speed_factor = 1.0
        state.message = "Speed set to slow."

    def on_normal(_event) -> None:
        state.speed_factor = 1.5
        state.message = "Speed set to normal."

    def on_fast(_event) -> None:
        state.speed_factor = 2.0
        state.message = "Speed set to fast."

    def on_quit(_event) -> None:
        """Print comparative summary to terminal and close the window."""
        if state.simulation_results is not None:
            print("\n===== MODULE 1 COMPARATIVE SUMMARY =====")
            all_algorithm_names = list(state.simulation_results.keys())
            for algorithm_name in all_algorithm_names:
                if algorithm_name in state.completed_algorithm_names:
                    summary = state.simulation_results[algorithm_name]
                    skipped_delivery_numbers = [
                        index + 1
                        for index, delivery_result in enumerate(summary.delivery_details)
                        if not delivery_result.path
                    ]
                    skipped_text = ""
                    if skipped_delivery_numbers:
                        skipped_text = f" [skipped {', '.join(f'D{n}' for n in skipped_delivery_numbers)}]"
                    print(
                        f"\nAlgorithm: {algorithm_name}\n"
                        f"Status: Completed\n"
                        f"Successful Deliveries: {summary.successful_deliveries}/5\n"
                        f"Total Traversal Cost: {summary.total_cost}\n"
                        f"Total Execution Time: {summary.total_time:.6f} seconds\n"
                        f"Total Explored Nodes: {summary.total_explored_nodes}"
                        f"{skipped_text}"
                    )
                else:
                    print(
                        f"\nAlgorithm: {algorithm_name}\n"
                        f"Status: Not simulated (quit before execution)"
                    )
            print("===== END OF SUMMARY =====\n")
        plt.close(fig)

    def on_summary_up(_event) -> None:
        """Scroll completed summary area up by one item."""
        state.summary_scroll_offset = max(0, state.summary_scroll_offset - 1)
        state.message = f"Completed summary scroll: {state.summary_scroll_offset}"
        state.force_panel_redraw = True

    def on_summary_down(_event) -> None:
        """Scroll completed summary area down by one item."""
        max_offset = max(0, len(state.summary_lines) - 6)
        state.summary_scroll_offset = min(max_offset, state.summary_scroll_offset + 1)
        state.message = f"Completed summary scroll: {state.summary_scroll_offset}"
        state.force_panel_redraw = True

    buttons["setup"].on_clicked(on_setup)
    buttons["run"].on_clicked(on_run)
    buttons["pause"].on_clicked(on_pause)
    buttons["reset"].on_clicked(on_reset)
    buttons["randomize"].on_clicked(on_randomize)
    buttons["next"].on_clicked(on_next)
    buttons["yes"].on_clicked(on_yes)
    buttons["no"].on_clicked(on_no)
    buttons["quit"].on_clicked(on_quit)
    buttons["sum_up"].on_clicked(on_summary_up)
    buttons["sum_down"].on_clicked(on_summary_down)
    buttons["slow"].on_clicked(on_slow)
    buttons["normal"].on_clicked(on_normal)
    buttons["fast"].on_clicked(on_fast)
    state.widgets = list(buttons.values())
    state.button_map = buttons


def _setup_grid_edit_handlers(fig, grid_axis, urban_grid: UrbanGrid, state: _UiState) -> None:
    """Enable grid editing only during setup mode."""
    random_generator = random.Random()

    def on_press(event) -> None:
        if state.mode != "setup" or event.inaxes != grid_axis:
            return
        clicked_cell = _cell_from_event(urban_grid, event)
        if clicked_cell is None:
            return
        if clicked_cell == urban_grid.base_station:
            state.drag_item = "base"
            state.drag_source = clicked_cell
            state.message = "Dragging base..."
        elif clicked_cell in urban_grid.traffic_zones:
            state.drag_item = "traffic"
            state.drag_source = clicked_cell
            state.message = "Dragging traffic..."
        elif event.button == 1:
            if clicked_cell in urban_grid.obstacles:
                urban_grid.obstacles.remove(clicked_cell)
                urban_grid.movement_costs[clicked_cell] = random_generator.randint(1, 5)
                state.message = f"Removed obstacle at {clicked_cell}."
            elif (
                clicked_cell != urban_grid.base_station
                and clicked_cell not in urban_grid.delivery_locations
                and clicked_cell not in urban_grid.traffic_zones
            ):
                urban_grid.obstacles.add(clicked_cell)
                urban_grid.movement_costs.pop(clicked_cell, None)
                state.message = f"Placed obstacle at {clicked_cell}."

    def on_release(event) -> None:
        if state.mode != "setup" or state.drag_item is None or state.drag_source is None:
            return
        drop_cell = _cell_from_event(urban_grid, event)
        source_cell = state.drag_source
        state.drag_item = None
        state.drag_source = None
        if drop_cell is None:
            return
        if drop_cell in urban_grid.obstacles or drop_cell in urban_grid.delivery_locations:
            state.message = "Invalid drop."
            return
        if source_cell == urban_grid.base_station:
            if drop_cell in urban_grid.traffic_zones:
                state.message = "Base cannot move onto traffic."
                return
            urban_grid.base_station = drop_cell
            state.robot_cell = drop_cell
            state.message = f"Base moved to {drop_cell}."
            return
        if source_cell in urban_grid.traffic_zones:
            if drop_cell in urban_grid.traffic_zones or drop_cell == urban_grid.base_station:
                state.message = "Traffic drop invalid."
                return
            urban_grid.traffic_zones.remove(source_cell)
            urban_grid.traffic_zones.add(drop_cell)
            urban_grid.movement_costs[source_cell] = random_generator.randint(1, 5)
            urban_grid.movement_costs[drop_cell] = random_generator.randint(10, 20)
            state.message = f"Traffic moved: {source_cell} -> {drop_cell}."

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("button_release_event", on_release)


def _draw_all(fig, grid_axis, left_axis, right_axis, urban_grid: UrbanGrid, state: _UiState, algorithm_name: str, delivery_number: int, cost: int, nodes: int, elapsed: float) -> None:
    """Render full UI frame in one call."""
    _draw_legend(left_axis)
    _draw_grid(grid_axis, urban_grid, state, algorithm_name)
    _draw_right_panel(right_axis, state, algorithm_name, delivery_number, cost, nodes, elapsed)
    fig.canvas.draw_idle()


def run_single_window_simulation(urban_grid: UrbanGrid, frame_delay: float = 0.18) -> None:
    """Run setup and algorithm visualizations in one optimized window."""
    fig = plt.figure(figsize=(14, 9))
    # Left panel is reserved for legend only (speed controls are below it).
    left_axis = fig.add_axes([0.03, 0.30, 0.12, 0.62])
    grid_axis = fig.add_axes([0.17, 0.08, 0.55, 0.86])
    right_axis = fig.add_axes([0.75, 0.38, 0.22, 0.56])

    state = _UiState(robot_cell=urban_grid.base_station)
    original_grid = copy.deepcopy(urban_grid)

    # Cosmetic borders around UI sections (draw once).
    left_pos = left_axis.get_position()
    right_pos = right_axis.get_position()
    fig.patches.extend(
        [
            plt.Rectangle((left_pos.x0, left_pos.y0), left_pos.width, left_pos.height, fill=False, edgecolor="#111827", linewidth=1.2, transform=fig.transFigure, zorder=-10),
            plt.Rectangle((right_pos.x0, right_pos.y0), right_pos.width, right_pos.height, fill=False, edgecolor="#111827", linewidth=1.2, transform=fig.transFigure, zorder=-10),
        ]
    )
    # Buttons group border.
    fig.patches.append(
        plt.Rectangle((0.73, 0.01), 0.25, 0.35, fill=False, edgecolor="#111827", linewidth=1.2, transform=fig.transFigure, zorder=-10)
    )
    # Speed control border.
    fig.patches.append(
        plt.Rectangle((0.03, 0.18), 0.16, 0.10, fill=False, edgecolor="#111827", linewidth=1.2, transform=fig.transFigure, zorder=-10)
    )
    fig.text(0.065, 0.255, "Sim Speed", fontsize=11, fontweight="bold")
    _setup_controls(fig, urban_grid, state)
    _setup_grid_edit_handlers(fig, grid_axis, urban_grid, state)

    while plt.fignum_exists(fig.number):
        if state.reset_requested:
            urban_grid.base_station = original_grid.base_station
            urban_grid.delivery_locations = list(original_grid.delivery_locations)
            urban_grid.obstacles = set(original_grid.obstacles)
            urban_grid.traffic_zones = set(original_grid.traffic_zones)
            urban_grid.movement_costs = dict(original_grid.movement_costs)
            state.robot_cell = urban_grid.base_station
            state.current_target = None
            state.completed_targets = []
            state.completed_paths = []
            state.failed_targets = []
            state.current_path = []
            state.path_labels = {}
            state.reset_requested = False
            state.summary_lines = []
            state.summary_scroll_offset = 0
            state.completed_algorithm_names = []
            state.simulation_results = None

        while plt.fignum_exists(fig.number) and not state.start_requested:
            _draw_all(fig, grid_axis, left_axis, right_axis, urban_grid, state, "SETUP", 0, 0, 0, 0.0)
            plt.pause(0.05)
            if state.reset_requested:
                break

        if not plt.fignum_exists(fig.number):
            break
        if state.reset_requested:
            continue

        simulation_results = run_all_algorithm_simulations(urban_grid)
        state.simulation_results = simulation_results
        for algorithm_name, summary in simulation_results.items():
            if state.mode == "setup" or state.reset_requested:
                break

            cumulative_cost = 0
            cumulative_nodes = 0
            cumulative_time = 0.0
            state.robot_cell = urban_grid.base_station
            state.current_target = None
            state.current_path = []
            state.completed_paths = []
            state.completed_targets = []
            state.failed_targets = []
            state.path_labels = {}
            skipped_delivery_numbers: List[int] = []

            for delivery_index, delivery_result in enumerate(summary.delivery_details, start=1):
                if state.mode == "setup" or state.reset_requested:
                    break
                _pause_until_resumed(fig, state)
                state.completed_paths = []
                state.current_path = []
                state.current_target = delivery_result.destination
                state.message = f"Delivery {delivery_index} assigned."
                _draw_all(fig, grid_axis, left_axis, right_axis, urban_grid, state, algorithm_name, delivery_index, cumulative_cost, cumulative_nodes, cumulative_time)
                plt.pause(frame_delay / state.speed_factor)

                state.message = f"Searching path for delivery {delivery_index}..."
                revealed_path: List[GridPosition] = []
                path_stride = max(1, len(delivery_result.path) // 12) if delivery_result.path else 1
                for path_step_index, path_cell in enumerate(delivery_result.path):
                    if path_step_index % path_stride != 0 and path_step_index != len(delivery_result.path) - 1:
                        continue
                    _pause_until_resumed(fig, state)
                    revealed_path.append(path_cell)
                    state.current_path = revealed_path.copy()
                    _draw_grid(grid_axis, urban_grid, state, algorithm_name)
                    if state.force_panel_redraw:
                        _draw_all(
                            fig,
                            grid_axis,
                            left_axis,
                            right_axis,
                            urban_grid,
                            state,
                            algorithm_name,
                            delivery_index,
                            cumulative_cost,
                            cumulative_nodes,
                            cumulative_time,
                        )
                        state.force_panel_redraw = False
                    fig.canvas.draw_idle()
                    plt.pause((frame_delay / 2) / state.speed_factor)

                if not delivery_result.path:
                    state.failed_targets.append(delivery_result.destination)
                    skipped_delivery_numbers.append(delivery_index)
                    state.current_path = []
                    state.message = f"Cannot reach delivery D{delivery_index}. Skipped."
                    _draw_all(fig, grid_axis, left_axis, right_axis, urban_grid, state, algorithm_name, delivery_index, cumulative_cost, cumulative_nodes, cumulative_time)
                    plt.pause(frame_delay / state.speed_factor)
                    continue

                for step_index, step_cell in enumerate(delivery_result.path[1:], start=1):
                    _pause_until_resumed(fig, state)
                    state.robot_cell = step_cell
                    state.current_path = delivery_result.path
                    state.message = f"Moving to delivery {delivery_index}."
                    # Optimization: throttle redraws for long movement segments.
                    movement_stride = max(1, len(delivery_result.path) // 18)
                    should_draw = (
                        step_index % movement_stride == 0
                        or step_index == len(delivery_result.path) - 1
                        or state.force_panel_redraw
                    )
                    if should_draw:
                        _draw_grid(grid_axis, urban_grid, state, algorithm_name)
                        if state.force_panel_redraw:
                            _draw_all(
                                fig,
                                grid_axis,
                                left_axis,
                                right_axis,
                                urban_grid,
                                state,
                                algorithm_name,
                                delivery_index,
                                cumulative_cost,
                                cumulative_nodes,
                                cumulative_time,
                            )
                            state.force_panel_redraw = False
                        fig.canvas.draw_idle()
                        plt.pause(frame_delay / state.speed_factor)

                state.completed_targets.append(delivery_result.destination)
                state.completed_paths = [delivery_result.path]
                state.current_path = []
                for used_cell in delivery_result.path:
                    if used_cell in urban_grid.obstacles:
                        continue
                    labels = state.path_labels.setdefault(used_cell, [])
                    if delivery_index not in labels:
                        labels.append(delivery_index)
                cumulative_cost += delivery_result.path_cost
                cumulative_nodes += delivery_result.explored_nodes
                cumulative_time += delivery_result.execution_time
                state.message = f"Delivery {delivery_index} completed."
                _draw_all(fig, grid_axis, left_axis, right_axis, urban_grid, state, algorithm_name, delivery_index, cumulative_cost, cumulative_nodes, cumulative_time)
                plt.pause((frame_delay * 1.2) / state.speed_factor)

            if state.mode == "setup" or state.reset_requested:
                break

            state.summary_lines.append(
                (
                    f"{algorithm_name} | n={cumulative_nodes} t={cumulative_time:.6f}s c={cumulative_cost}"
                    + (
                        f" [sk:{','.join(f'D{n}' for n in skipped_delivery_numbers)}]"
                        if skipped_delivery_numbers
                        else ""
                    )
                )
            )
            if algorithm_name not in state.completed_algorithm_names:
                state.completed_algorithm_names.append(algorithm_name)
            state.summary_scroll_offset = max(0, len(state.summary_lines) - 6)
            if len(skipped_delivery_numbers) == 5:
                state.message = "Algorithm could not reach any delivery point (all skipped)."
            state.waiting_choice = True
            state.wait_manual_next = False
            state.next_requested = False
            if len(skipped_delivery_numbers) != 5:
                state.message = "Algorithm complete. Click Yes or No."
            _draw_all(fig, grid_axis, left_axis, right_axis, urban_grid, state, algorithm_name, 5, cumulative_cost, cumulative_nodes, cumulative_time)

            while plt.fignum_exists(fig.number) and state.waiting_choice and not state.reset_requested:
                plt.pause(0.05)
            if state.reset_requested:
                break
            if state.next_requested:
                state.next_requested = False
                continue

            state.wait_manual_next = True
            state.message = "Waiting. Click Next Algorithm."
            _draw_all(fig, grid_axis, left_axis, right_axis, urban_grid, state, algorithm_name, 5, cumulative_cost, cumulative_nodes, cumulative_time)
            while plt.fignum_exists(fig.number) and not state.next_requested and not state.reset_requested and state.mode == "simulation":
                plt.pause(0.05)
            state.next_requested = False
            state.wait_manual_next = False

        if state.mode == "simulation" and not state.reset_requested:
            state.mode = "setup"
            state.start_requested = False
            state.message = "Run finished. You can edit grid and run again."

    plt.show()
