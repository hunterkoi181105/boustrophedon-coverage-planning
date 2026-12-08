"""Noon--Bean reduction of sweep-state GTSP to a directed Hamiltonian cycle."""
from __future__ import annotations

import math
from time import perf_counter
from dataclasses import dataclass

from ..costs import CostModel
from ..models import Solution

Node = int | None  # None is the singleton depot.


@dataclass
class NoonBeanGraph:
    clusters: list[list[int]]
    predecessor: dict[Node, Node]
    costs: dict[tuple[Node, Node], float]  # Missing arcs are forbidden.
    penalty: float

    def decode(self, cycle: list[Node]) -> list[int]:
        """Read cell entries from a Hamiltonian cycle (omit the repeated last node)."""
        if len(cycle) != len(self.predecessor) or set(cycle) != self.predecessor.keys():
            raise ValueError("Expected a Hamiltonian cycle over all states and the depot")
        start = cycle.index(None)
        cycle = cycle[start:] + cycle[:start]
        entries = []
        for source, target in zip(cycle, cycle[1:] + [None]):
            if (source, target) not in self.costs:
                raise ValueError("Cycle contains a forbidden arc")
            if target is not None and source != self.predecessor[target]:
                entries.append(target)
        if len(entries) != len(self.clusters):
            raise ValueError("Cycle enters a cell more than once")
        return entries


def transform_noon_bean(model: CostModel) -> NoonBeanGraph:
    clusters = [[s.id for s in group] for group in model.clusters]
    # A feasible physical tour bounds the optimum. One extra crossing costs
    # more than this entire tour, since all physical costs are nonnegative.
    bound = model.evaluate([group[0] for group in model.clusters])
    penalty = 2.0 * max(1.0, bound)
    if not math.isfinite(penalty):
        raise ValueError("Tour costs exceed the supported Noon-Bean penalty range")

    predecessor = {None: None}
    costs = {}
    for group in clusters:
        for idx, entry in enumerate(group):
            pred = group[idx - 1]
            predecessor[entry] = pred
            if len(group) > 1:
                costs[pred, entry] = 0.0
            costs[None, entry] = penalty + model.edge(None, entry) + model.service(model.by_id[entry])
            costs[pred, None] = penalty + model.edge(entry, None)

    for source_group in clusters:
        for target_group in clusters:
            if source_group is target_group:
                continue
            for source in source_group:
                for target in target_group:
                    physical = model.edge(source, target) + model.service(model.by_id[target])
                    costs[predecessor[source], target] = penalty + physical
    return NoonBeanGraph(clusters, predecessor, costs, penalty)


def solve_noon_bean(model: CostModel) -> Solution:
    """Cheapest directed insertion of a complete cell cycle, trying every rotation."""
    started = perf_counter()
    graph = transform_noon_bean(model)
    transformed = perf_counter()
    candidates = 0
    remaining = graph.clusters.copy()
    cycle = [None]
    while remaining:
        # Insert only between blocks. Each admissible insertion replaces one
        # directed arc by two crossing arcs and a chain of zero-cost arcs.
        best_delta = math.inf
        for pos, left in enumerate(cycle):
            right = cycle[(pos + 1) % len(cycle)]
            if len(cycle) > 1 and right is not None and graph.predecessor[right] == left:
                continue
            old = graph.costs[left, right] if len(cycle) > 1 else 0.0
            for index, group in enumerate(remaining):
                candidates += len(group)
                for rotation, entry in enumerate(group):
                    last = graph.predecessor[entry]
                    delta = graph.costs[left, entry] + graph.costs[last, right] - old
                    if delta < best_delta:
                        best_delta = delta
                        insertion = pos + 1, index, rotation
        if not math.isfinite(best_delta):
            raise ValueError("No finite insertion in the transformed ATSP")
        pos, index, rotation = insertion
        group = remaining.pop(index)
        cycle[pos:pos] = group[rotation:] + group[:rotation]

    inserted = perf_counter()
    states = [model.by_id[i] for i in graph.decode(cycle)]
    objective = model.evaluate(states)
    return Solution("gtsp", states, objective, [objective], {
        "atsp_arcs": len(graph.costs), "insertion_candidates": candidates,
        "transform_seconds": transformed - started, "insertion_seconds": inserted - transformed,
    })
