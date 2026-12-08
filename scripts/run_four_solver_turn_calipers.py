"""Three deterministic solvers and the matching archived ACO runs, on AC300 tuning maps."""
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import pandas as pd
from shapely import prepare
from shapely.geometry import LineString

from run_aco_turn_calipers import ANGLES, WEIGHTS, ROOT, OUT as ACO_OUT
from coverage_planning.costs import CostModel
from coverage_planning.geometry import headings, angle_difference, path_length, turn_angle
from coverage_planning.pipeline import Config, plan
from coverage_planning.planners.gtsp import solve_gtsp
from coverage_planning.planners.tsp import solve_tsp
from coverage_planning.transitions import VisibilityRouter

OUT = ROOT / "results/four_solver_turn_calipers_tuning"
SOLVERS = ("tsp-greedy", "tsp-2opt", "gtsp", "aco")


def run_map(path):
    dest = OUT / "maps" / (path.stem + ".csv")
    if dest.exists():
        return
    run = plan(path, Config(algorithm="tsp-greedy", angles=ANGLES, cell_calipers=True))
    base = run.model
    router = base.router
    prepare(router.safe)
    router.visible = lru_cache(maxsize=250000)(router.visible)
    safe = run.region.buffer(router.eps * 5)
    rows = []
    for calipers in (0, 1):
        clusters = [[s for s in group if calipers or s.angle_deg in ANGLES] for group in base.clusters]
        for weight in WEIGHTS:
            model = CostModel(clusters, router, base.start, turn_weight=weight)
            for solution in (solve_tsp(model, improve=False), solve_tsp(model), solve_gtsp(model)):
                states = solution.states
                traj = model.trajectory(states)
                hs = headings(traj)
                length, angle = path_length(traj), turn_angle(traj)
                if abs(solution.objective - length - weight * angle) > 1e-5 or not safe.covers(LineString(traj)):
                    raise ValueError((path.stem, solution.algorithm, calipers, weight))
                rows.append(dict(map=path.stem, algorithm=solution.algorithm, seed=0,
                                 weight=weight, calipers=calipers, cells=len(clusters),
                                 candidate_states=len(model.by_id),
                                 caliper_cells=sum(s.angle_deg not in ANGLES for s in states),
                                 total_length=length, absolute_turn_angle_rad=angle,
                                 objective=solution.objective,
                                 vertex_turn_count=sum(angle_difference(a,b)>math.radians(1) for a,b in zip(hs,hs[1:])),
                                 lane_reversals=sum(len(s.lanes)-1 for s in states)))
            model.edge.cache_clear()
    stage = dest.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(stage,index=False)
    stage.replace(dest)
    router.path.cache_clear()
    print(path.stem, flush=True)


if __name__=="__main__":
    (OUT/"maps").mkdir(parents=True,exist_ok=True)
    paths = sorted((ROOT/"benchmarks/ac300_tuning").glob("*.json"),key=lambda p:-int(p.stem.split("_")[0][2:]))
    assert len(paths)==30
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_map,paths))
    aco=pd.read_csv(ACO_OUT/"runs.csv").assign(algorithm="aco")
    data=pd.concat([aco,*(pd.read_csv(OUT/"maps"/(p.stem+".csv")) for p in paths)],ignore_index=True)
    keys=["map","algorithm","seed","weight","calipers"]
    expected={(p.stem,a,s,w,c) for p in paths for a in SOLVERS for s in (range(3) if a=="aco" else [0])
              for w in WEIGHTS for c in (0,1)}
    assert len(data)==len(expected) and set(data[keys].itertuples(index=False,name=None))==expected
    data.to_csv(OUT/"runs.csv",index=False)
