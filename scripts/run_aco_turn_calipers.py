"""Paired ACO turn-weight and rotating-calipers experiment on the 30 tuning maps."""
import csv
import math
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from shapely import prepare
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coverage_planning.costs import CostModel
from coverage_planning.geometry import angle_difference, headings, path_length, turn_angle
from coverage_planning.pipeline import Config, plan
from coverage_planning.planners.gtsp import optimize_states, solve_gtsp
from coverage_planning.planners.tsp import solve_tsp
from coverage_planning.transitions import VisibilityRouter

OUT = ROOT / "results/aco_turn_calipers_tuning"
ANGLES = (90, 0, 45, 135)
WEIGHTS = (0, 1, 5)


def edge_components(model):
    """Cache geometry across headings, weights, and seeds, retaining directed router paths."""
    router = model.router
    prepare(router.safe)
    router.visible = lru_cache(maxsize=250000)(router.visible)
    states = list(model.by_id.values()) + [None]
    length = np.zeros((len(states), len(states)))
    angle = np.zeros_like(length)

    @lru_cache(maxsize=200000)
    def segment(a, b):
        p = router.path(a, b)
        hs = headings(p)
        return path_length(p), turn_angle(p), hs[:1], hs[-1:]

    for i, a in enumerate(states):
        for j, b in enumerate(states):
            if a is b or (a and b and a.cell_id == b.cell_id):
                continue
            d, t, first, last = segment(a.exit if a else model.start, b.entry if b else model.start)
            before = model._headings[a.id][-1:] if a else []
            after = model._headings[b.id][:1] if b else []
            if first:
                if before:
                    t += angle_difference(before[0], first[0])
                if after:
                    t += angle_difference(last[0], after[0])
            elif before and after:
                t = angle_difference(before[0], after[0])
            length[i,j], angle[i,j] = d, t
    return length, angle


def run_map(task, output=OUT, weights=WEIGHTS, all_solvers=False):
    path, exe, draws = task
    dest = output / "maps" / (path.stem + ".csv")
    if dest.exists():
        return
    run = plan(path, Config(algorithm="tsp-greedy", angles=ANGLES, cell_calipers=True))
    base = run.model
    dist, radians = edge_components(base)
    rows = []
    with TemporaryDirectory(dir=output) as tmp:
        matrix, orders = Path(tmp)/"matrix", Path(tmp)/"orders.csv"
        for calipers in (False, True):
            clusters = [[s for s in group if calipers or s.angle_deg in ANGLES] for group in base.clusters]
            ids = [s.id for g in clusters for s in g]
            subset = np.ix_(ids + [-1], ids + [-1])
            for w in weights:
                model = CostModel(clusters, base.router, base.start, turn_weight=w)
                costs = dist + w*radians
                model.edge = lambda a,b: costs[-1 if a is None else a, -1 if b is None else b]
                tsp = solve_tsp(model)
                initial = [s.cell_id for s in tsp.states]
                solutions = []
                with matrix.open("w") as f:
                    print(len(clusters),len(ids),base.router.eps,optimize_states(initial,model)[1],file=f)
                    print(*map(len,clusters),file=f)
                    print(*(model.service(model.by_id[i]) for i in ids),file=f)
                    print(*initial,file=f)
                    np.savetxt(f,costs[subset],fmt="%.17g")
                subprocess.run([exe,matrix,orders,draws,"--turn-study"],check=True)
                with orders.open() as f:
                    for row in csv.DictReader(f):
                        states,obj = optimize_states(list(map(int,row["order"].split())),model)
                        if abs(obj-float(row["objective"])) >= 1e-6:
                            raise ValueError((path.stem, row))
                        solutions.append(("aco", int(row["seed"]), states, obj))
                if all_solvers:
                    for route in (solve_tsp(model, improve=False), tsp, solve_gtsp(model)):
                        solutions.append((route.algorithm, 0, route.states, route.objective))
                for algorithm, seed, states, obj in solutions:
                    traj = model.trajectory(states)
                    hs = headings(traj)
                    d, t = path_length(traj), turn_angle(traj)
                    if not (abs(obj-d-w*t)<1e-5
                            and base.router.safe.buffer(base.router.eps*4).covers(LineString(traj))):
                        raise ValueError((path.stem,w,calipers,obj,d,t))
                    rows.append(dict(map=path.stem, seed=seed, weight=w,
                        calipers=int(calipers), cells=len(clusters), candidate_states=len(ids),
                        caliper_cells=sum(s.angle_deg not in ANGLES for s in states),
                        total_length=d, absolute_turn_angle_rad=t, objective=obj,
                        vertex_turn_count=sum(angle_difference(a,b)>math.radians(1) for a,b in zip(hs,hs[1:])),
                        lane_reversals=sum(len(s.lanes)-1 for s in states)))
                    if all_solvers:
                        rows[-1]["algorithm"] = algorithm
    assert len(rows) == len(weights) * 2 * (6 if all_solvers else 3)
    stage=dest.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(stage,index=False)
    stage.replace(dest)
    CostModel.edge.cache_clear()
    VisibilityRouter.path.cache_clear()
    print(path.stem,flush=True)


if __name__=="__main__":
    (OUT/"maps").mkdir(parents=True,exist_ok=True)
    paths=sorted((ROOT/"benchmarks/ac300_tuning").glob("*.json"),key=lambda p:-int(p.stem.split("_")[0][2:]))
    assert len(paths)==30
    with TemporaryDirectory(dir=OUT) as tmp:
        exe,draws=Path(tmp)/"aco.exe",Path(tmp)/"draws.bin"
        subprocess.run(["g++","-O3","-std=c++17",ROOT/"scripts/aco_parameter_search.cpp","-o",exe],check=True)
        with draws.open("wb") as f:
            for seed in range(3):
                rng=random.Random(seed)
                np.array([rng.random() for _ in range(240*119)]).tofile(f)
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(run_map,[(p,exe,draws) for p in paths]))
    data=pd.concat([pd.read_csv(OUT/"maps"/(p.stem+".csv")) for p in paths],ignore_index=True)
    assert len(data)==540 and not data.duplicated(["map","seed","weight","calipers"]).any()
    data.to_csv(OUT/"runs.csv",index=False)
