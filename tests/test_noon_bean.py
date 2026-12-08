import itertools
import math

import pytest

from coverage_planning.costs import CostModel
from coverage_planning.pipeline import Config, plan
from coverage_planning.planners import solve_exact, solve_gtsp
from coverage_planning.planners.noon_bean import transform_noon_bean

from .conftest import ROOT


@pytest.mark.parametrize("closed", [True, False])
def test_transformed_hamiltonian_cycles(closed):
    run = plan(ROOT / "examples/one_obstacle.json", Config(algorithm="tsp-greedy"))
    groups = [g[:size] for g, size in zip(run.model.clusters, [2, 1, 2, 1], strict=True)]
    model = CostModel(groups, run.model.router, run.model.start, closed, 0.7, 33)
    graph = transform_noon_bean(model)
    offset = (len(groups) + 1) * graph.penalty
    best = math.inf
    split = math.inf
    legal = 0
    for perm in itertools.permutations(model.by_id):
        cost = sum(graph.costs.get(arc, math.inf) for arc in zip((None, *perm), (*perm, None)))
        if math.isinf(cost):
            continue
        try:
            entries = graph.decode([*perm, None])  # Depot can occur anywhere.
        except ValueError as exc:
            assert "more than once" in str(exc)
            split = min(split, cost)
            continue
        legal += 1
        assert cost == pytest.approx(offset + model.evaluate([model.by_id[i] for i in entries]))
        best = min(best, cost)
    assert legal == math.factorial(len(groups)) * math.prod(map(len, groups))
    assert best < split < math.inf
    exact = solve_exact(model).objective
    assert best == pytest.approx(offset + exact)
    solution = solve_gtsp(model)
    assert solution.algorithm == "gtsp"
    assert solution.objective >= exact - 1e-8
    assert solution.objective == pytest.approx(model.evaluate(solution.states))
