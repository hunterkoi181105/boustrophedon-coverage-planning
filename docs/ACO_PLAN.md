# Implementation plan for an ACO coverage solver

## Solver contract

Add an opt-in `aco` solver for the existing sweep-state GTSP. Ants sample permutations of cell IDs. For each permutation, `planners.gtsp.optimize_states` returns the minimum-cost combination of the available directed sweeps for that order. This makes the order-search strategy the experimental variable. The resulting `Solution` uses the existing trajectory, validation, plotting and report paths.

## Current path from map to tour

1. `pipeline.plan` loads the boundary, holes, start and swath, decomposes free space, then calls `sweeps.generate_states` once per cell. A cluster can contain different numbers of valid sweeps after angle checks, first-turn filtering and deduplication.
2. Each state carries a complete path with an entry, exit and unique ID. `CostModel.service` scores that path. `CostModel.edge` connects a previous exit to the next entry using the visibility router and scores distance and heading changes. The depot uses the sentinel `None`. The final edge costs zero on open tours.
3. `solve_tsp` fixes the first state of each cluster, builds a greedy order and optionally improves it by reversing subsequences. `solve_gtsp` starts from the improved TSP order, adds shuffled restarts, and reoptimizes sweep choices by layered DP for each tested reversal. `solve_exact` provides a subset-DP oracle for small instances.
4. `metrics.evaluate` measures coverage from service paths only and collision validity along the full trajectory. Visiting every cell once guarantees a complete assignment of cells. Geometric coverage still depends on the selected sweeps and footprint.

## Proposed algorithm

1. Expose `solve_aco(model, *, seed=0, ants=12, iterations=20)`. Start with positive integer ants and nonnegative integer iterations. These budgets are provisional. Use a local seeded RNG and stable candidate order.
2. Seed the incumbent with `optimize_states` on the order from `solve_tsp(model)`, matching the incumbent available to the existing GTSP heuristic. Return it immediately for one cell or zero iterations. Charge initialization to solver time.
3. Keep directed pheromone on cell pairs and depot-to-cell arcs. Initialize these trails uniformly. Learn the arcs used to construct the order and include the actual return cost when scoring a closed tour.
4. For a transition from cell i to an unvisited cell j, use an optimistic cost h(i,j) equal to the minimum obstacle-aware edge over all pairs of states in those cells. For the first choice minimize the edge from the depot over the target states. Cache each directed cell-pair estimate on first use. Sample with weight proportional to pheromone times the inverse of the floored cost (initial exponents 1 and 1). Use a positive distance floor tied to map scale and normalize weights before sampling. Mask visited cells, allowing any unvisited cell regardless of geometric adjacency. Pairwise minima can require incompatible states in intermediate cells, so only the complete DP score is eligible to rank a tour.
5. Run the DP on each sampled order. Within each iteration, reuse results for duplicate orders. Retain the global best across iterations, append strict improvements to `accepted_objectives`, and break ties deterministically. After each iteration, evaporate pheromone and reinforce directed construction arcs of the iteration winner. A simple initial rule is to initialize trails to 1, multiply all by 0.8, then add 1 to winning arcs. This rank-based update also works when objective values are zero. Treat evaporation and reinforcement as experimental defaults.
6. Return `Solution("aco", best_states, best_value, history)`. The objective must match `model.evaluate(best_states)` within numerical tolerance.

## Integration and validation

| Change | Acceptance check |
|---|---|
| Add `src/coverage_planning/planners/aco.py` and export it in `planners/__init__.py`. | Reuse the existing DP and cost interface. Tiny fixture satisfies exact optimum ≤ ACO ≤ DP-scored initial order, within tolerance. |
| Add the dispatcher branch and ACO budgets in `pipeline.Config`, and add CLI selection and flags in `cli.py`. | Existing default remains `gtsp`. A CLI run serializes algorithm, seed, budgets, selected states and objective through the existing outputs. |
| Extend `tests/test_planners.py` and `tests/test_pipeline.py`. | One cell, zero iterations, invalid budgets, repeatable fixed seeds, no duplicate cells, monotone incumbent history, open/closed depot semantics, and turn penalties with start heading. Include a directed-cost fixture and exercise the existing hole-map collision and coverage checks. |
| Use `benchmark.py` with explicit algorithm selection and expose ACO budget flags there. | Fresh model/router for each run. Record budgets, cell/state counts, objective, solver time, coverage and feasibility. |

## Runtime and experiment design

Let n be the cell count, k the maximum states per cell, A the ants and I the iterations. One DP score requires O(n k²) edge lookups. All cell-pair estimates collectively require O(n² k²) state-edge lookups. With cached cell-pair estimates, constructing one permutation costs O(n²) by scanning unvisited cells. Dense evaporation adds O(I n²). In addition to the TSP seed, the resulting lookup-based upper bound is O(n² k² + I A (n² + n k²) + I n²). A cache miss in the geometry router can be substantially more expensive than a lookup. Measure first-use routing and solver time before selecting larger budgets. The pheromone and cell-pair estimate tables each need O(n²) space.

Start with the four bundled maps. Use the exact solver where its eight-cell guard permits. For larger experiments, use AC3000 only once compatible polygon inputs are available, and stratify by resulting cell and candidate-state counts. Report median and spread across seeds, exact objective gap where available, service and transit lengths, turning, coverage and collision validity. Compare quality across overlapping measured solver times by varying both solvers' search budgets. The current benchmark has no common hard deadline. Fixed seeds and iteration counts are the reproducibility protocol.
