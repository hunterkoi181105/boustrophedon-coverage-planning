"""Build a balanced-tree tuning model once per map and run the fixed-budget ACO grid."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import random
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coverage_planning.pipeline import Config, plan
from coverage_planning.planners.aco import solve_aco
from coverage_planning.planners.gtsp import optimize_states
from coverage_planning.planners.tsp import solve_tsp

OUT = ROOT / "results/aco_parameter_tuning"
EXE = OUT / "search.exe"
DRAWS = OUT / "draws.bin"


def run_map(path):
    target = OUT / "trials" / (path.stem + ".csv")
    if target.exists():
        return
    model = plan(path, Config(algorithm="tsp-greedy", angles=(90, 0))).model
    # Visibility predicates depend only on the endpoints and this fixed region.
    model.router.visible = lru_cache(maxsize=200000)(model.router.visible)
    groups = model.clusters
    ids = [s.id for g in groups for s in g]
    assert ids == list(range(len(ids))) and [g[0].cell_id for g in groups] == list(range(len(groups)))
    base = [s.cell_id for s in solve_tsp(model).states]
    initial = optimize_states(base, model)[1]
    with TemporaryDirectory(dir=OUT) as tmp:
        work = Path(tmp)
        with (work / "matrix").open("w") as f:
            print(len(groups), len(ids), model.router.eps, initial, file=f)
            print(*map(len, groups), file=f)
            print(*(model.service(model.by_id[i]) for i in ids), file=f)
            print(*base, file=f)
            for a in [*ids, None]:
                print(*(model.edge(a,b) if a is None or b is None or
                        model.by_id[a].cell_id != model.by_id[b].cell_id else 0
                        for b in [*ids,None]), file=f)
        out = work / "trials.csv"
        subprocess.run([EXE, work / "matrix", out, DRAWS], check=True)
        with out.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1350
        if path.stem in {"AC1_0000", "AC5_0000"}:
            for a,b,rho in [(0,1,0.05),(1,1,0.2),(2,4,0.5)]:
                row = next(r for r in rows if (int(r["alpha"]),int(r["beta"]),float(r["evaporation"]),int(r["seed"])) == (a,b,rho,0))
                value = solve_aco(model, seed=0, alpha=a, beta=b, evaporation=rho).objective
                assert abs(value-float(row["metres"])) < 1e-6, (path,a,b,rho,value,row)
        out.replace(target)
    model.edge.cache_clear()
    model.router.path.cache_clear()
    model.router.visible.cache_clear()
    print(path.stem, flush=True)


if __name__ == "__main__":
    (OUT/"trials").mkdir(parents=True, exist_ok=True)
    subprocess.run(["g++", "-O3", "-std=c++17", ROOT/"scripts/aco_parameter_search.cpp", "-o", EXE], check=True)
    with DRAWS.open("wb") as f:
        for seed in range(50):
            rng = random.Random(seed)
            np.array([rng.random() for _ in range(240*119)], dtype="float64").tofile(f)
    paths = sorted((ROOT/"benchmarks/ac300_tuning").glob("*.json"))
    assert len(paths)==30 and not {p.name for p in paths}.intersection(p.name for p in (ROOT/"benchmarks/ac300_full").glob("*.json"))
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run_map, paths))
