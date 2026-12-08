from __future__ import annotations

from ..costs import CostModel
from ..models import Solution, SweepState
from .noon_bean import solve_noon_bean


def optimize_states(order: list[int], model: CostModel) -> tuple[list[SweepState], float]:
    """Exact layered DP for state choice conditional on a FIXED cell order."""
    by_cell = {c[0].cell_id: c for c in model.clusters}
    if not order:
        return [], 0.0
    previous = by_cell[order[0]]
    costs = {s.id: model.edge(None, s.id) + model.service(s) for s in previous}
    parents: list[dict[int, int]] = []
    for cell_id in order[1:]:
        current = by_cell[cell_id]
        next_costs = {}
        parent = {}
        for state in current:
            best = min(previous, key=lambda p: costs[p.id] + model.edge(p.id, state.id))
            next_costs[state.id] = costs[best.id] + model.edge(best.id, state.id) + model.service(state)
            parent[state.id] = best.id
        parents.append(parent)
        costs, previous = next_costs, current
    last = min(previous, key=lambda s: costs[s.id] + model.edge(s.id, None))
    value = costs[last.id] + model.edge(last.id, None)
    ids = [last.id]
    for parent in reversed(parents):
        ids.append(parent[ids[-1]])
    return [model.by_id[i] for i in reversed(ids)], value


def solve_gtsp(
    model: CostModel, seed: int = 0, restarts: int = 2, max_rounds: int = 20,
    max_scans: int | None = None,
) -> Solution:
    """Solve the Noon–Bean ATSP by deterministic cluster insertion.

    Legacy search arguments are accepted for existing Python callers.
    """
    if restarts < 0 or max_rounds < 0 or (max_scans is not None and max_scans < 0):
        raise ValueError("Search budgets must be nonnegative")
    return solve_noon_bean(model)
