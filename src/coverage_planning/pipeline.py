from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from shapely.geometry import LineString, mapping

from rotating_calipers import minimum_width_direction

from .costs import CostModel
from .decomposition import decompose
from .geometry import load_map
from .metrics import evaluate
from .planners import solve_aco, solve_exact, solve_gtsp, solve_tsp
from .sweeps import generate_states
from .transitions import VisibilityRouter


@dataclass
class Config:
    algorithm: str = "gtsp"
    decomposition_angle: float = 90.0
    angles: tuple[float, ...] | None = None
    swath: float | None = None
    spacing: float | None = None
    first_turn: str = "any"
    boundary_pass: bool = False
    closed: bool = True
    start: tuple[float, float] | None = None
    start_heading: float | None = None
    turn_weight: float = 0.0
    seed: int = 0
    restarts: int = 2
    aco_ants: int = 12
    aco_iterations: int = 20
    gtsp_max_rounds: int = 20
    gtsp_max_scans: int | None = None

    aco_alpha: float = 1.0
    aco_beta: float = 1.0
    aco_evaporation: float = 0.2

    cell_calipers: bool = False

    def sweep_angles(self, data: dict) -> tuple[float, ...]:
        if self.angles is not None:
            return self.angles
        if "angles" not in data:
            return (self.decomposition_angle, 0.0)
        angles = data["angles"]
        if not isinstance(angles, list) or not angles or not all(
            type(a) in (int, float) and math.isfinite(a) for a in angles
        ):
            raise ValueError("Map angles must be a nonempty array of finite numbers in degrees")
        return tuple(angles)


@dataclass
class Run:
    region: object
    decomposition: object
    model: CostModel
    solution: object
    metrics: dict
    config: Config
    map_data: dict


def plan(map_path: str | Path, config: Config | None = None) -> Run:
    config = config or Config()
    if not math.isfinite(config.decomposition_angle):
        raise ValueError("decomposition_angle must be finite")
    started = time.perf_counter()
    region, data = load_map(map_path)
    swath = float(config.swath if config.swath is not None else data.get("swath", 1.0))
    spacing = float(config.spacing if config.spacing is not None else swath)
    if not math.isfinite(swath) or swath <= 0:
        raise ValueError("swath must be finite and positive")
    if not math.isfinite(spacing) or spacing <= 0 or spacing > swath:
        raise ValueError("spacing must be positive and no greater than swath")
    angles = config.sweep_angles(data)
    before_decomposition = time.perf_counter()
    decomposition = decompose(region, config.decomposition_angle)
    after_decomposition = time.perf_counter()
    clusters = []
    offset = 0
    cell_angles = {}
    for cell in decomposition.cells:
        candidates = angles
        if config.cell_calipers:
            angle, _ = minimum_width_direction(cell.polygon)
            if all(abs((angle - a + 90) % 180 - 90) > 1e-8 for a in angles):
                candidates = (*angles, angle)
            cell_angles[cell.id] = candidates
        cluster = generate_states(
            cell, spacing, candidates, config.first_turn, config.boundary_pass, offset,
        )
        clusters.append(cluster)
        offset += len(cluster)
    default_start = tuple(region.representative_point().coords[0])
    start = tuple(config.start if config.start is not None else data.get("start", default_start))
    before_visibility = time.perf_counter()
    router = VisibilityRouter(region)
    after_visibility = time.perf_counter()
    model = CostModel(
        clusters, router, start, config.closed, config.turn_weight, config.start_heading,
    )
    edge_before = model.edge.cache_info()
    paths_before = router.path.cache_info()
    preprocessed = time.perf_counter()
    if config.algorithm == "tsp-greedy":
        solution = solve_tsp(model, improve=False)
    elif config.algorithm == "tsp-2opt":
        solution = solve_tsp(model)
    elif config.algorithm == "gtsp":
        solution = solve_gtsp(model, seed=config.seed, restarts=config.restarts,
                              max_rounds=config.gtsp_max_rounds, max_scans=config.gtsp_max_scans)
    elif config.algorithm == "gtsp-exact":
        solution = solve_exact(model)
    elif config.algorithm == "aco":
        solution = solve_aco(model, seed=config.seed, ants=config.aco_ants,
                             iterations=config.aco_iterations, alpha=config.aco_alpha,
                             beta=config.aco_beta, evaporation=config.aco_evaporation)
    else:
        raise ValueError(f"Unknown algorithm: {config.algorithm}")
    solved = time.perf_counter()
    edge_after = model.edge.cache_info()
    paths_after = router.path.cache_info()
    metrics = evaluate(solution, model, region, swath)
    metrics.update({
        **solution.diagnostics,
        "bcd_method": "balanced_tree",
        "bcd_event_count": len(decomposition.events),
        "bcd_peak_active_edges": 2 * max(e["components_after"] for e in decomposition.events),
        "bcd_sections_examined": decomposition.sections_examined,
        "max_states_per_cell": max(map(len, clusters)),
        "visibility_edges": sum(map(len, router.graph)) // 2,
        "decomposition_seconds": after_decomposition - before_decomposition,
        "visibility_graph_seconds": after_visibility - before_visibility,
        "solver_edge_misses": edge_after.misses - edge_before.misses,
        "solver_edge_calls": edge_after.hits + edge_after.misses - edge_before.hits - edge_before.misses,
        "solver_path_misses": paths_after.misses - paths_before.misses,
        "preprocessing_seconds": preprocessed - started,
        "solver_seconds": solved - preprocessed,
        "planning_seconds": solved - started,
        "swath": swath,
        "spacing": spacing,
        "start": start,
        "closed": config.closed,
        "boundary_pass": config.boundary_pass,
        "seed": config.seed,
    })
    if config.cell_calipers:
        metrics['cell_candidate_angles_deg'] = cell_angles
    if not metrics["collision_free_within_tolerance"]:
        raise ValueError("Final path failed collision validation.")
    return Run(region, decomposition, model, solution, metrics, replace(config, angles=angles), data)


def save_run(run: Run, output: str | Path, make_plot: bool = True) -> None:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "config": asdict(run.config),
        "metrics": run.metrics,
        "states": [asdict(s) for s in run.solution.states],
        "trajectory": run.model.trajectory(run.solution.states),
        "accepted_objectives": run.solution.accepted_objectives,
        "decomposition_events": run.decomposition.events,
        "cell_adjacency": {str(k): sorted(v) for k, v in run.decomposition.adjacency.items()},
    }
    (output / "plan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(run.metrics, indent=2), encoding="utf-8")
    features = [{
        "type": "Feature", "geometry": mapping(run.region), "properties": {"kind": "region"},
    }]
    features += [{
        "type": "Feature", "geometry": mapping(c.polygon),
        "properties": {"kind": "cell", "cell_id": c.id},
    } for c in run.decomposition.cells]
    features.append({
        "type": "Feature",
        "geometry": mapping(LineString(run.model.trajectory(run.solution.states))),
        "properties": {"kind": "trajectory", "algorithm": run.solution.algorithm},
    })
    # Coordinates are LOCAL PLANAR, not geographic longitude/latitude.
    (output / "geometry.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2),
        encoding="utf-8",
    )
    if make_plot:
        from .visualization import plot_run
        plot_run(run, output / "trajectory.png")
