import pytest
from shapely.geometry import box

from coverage_planning.costs import CostModel
from coverage_planning.models import Cell
from coverage_planning.planners.tsp import solve_tsp
from coverage_planning.sweeps import generate_states
from coverage_planning.transitions import VisibilityRouter


@pytest.fixture
def tiny_model():
    clusters = []
    offset = 0
    for i, x in enumerate([1, 8, 15]):
        states = generate_states(Cell(i, box(x, 2, x + 3, 8)), 2, (90,), id_offset=offset)
        clusters.append(states)
        offset += len(states)
    return CostModel(clusters, VisibilityRouter(box(0, 0, 20, 12)), (1.0, 1.0), turn_weight=0.4)


def test_tsp_greedy_and_2opt(tiny_model):
    greedy = solve_tsp(tiny_model, improve=False)
    improved = solve_tsp(tiny_model)
    assert improved.objective <= greedy.objective + 1e-8
    for solution in [greedy, improved]:
        assert sorted(s.cell_id for s in solution.states) == [0, 1, 2]
        assert solution.objective == pytest.approx(tiny_model.evaluate(solution.states))
