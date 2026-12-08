"""Extend the turn-weight tuning grid while reusing the previous four-solver trials."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from run_aco_turn_calipers import ROOT, run_map
from run_four_solver_turn_calipers import OUT as PREVIOUS, SOLVERS

OUT = ROOT / "results/four_solver_turn_weight_grid"
NEW = (0.1, 0.5, 3)
GRID = (0, 0.1, 0.5, 1, 3, 5)


def main():
    paths = sorted((ROOT/"benchmarks/ac300_tuning").glob("*.json"), key=lambda p:-int(p.stem.split("_")[0][2:]))
    assert len(paths) == 30
    (OUT/"maps").mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        exe,draws=Path(tmp)/"search.exe",Path(tmp)/"draws.bin"
        subprocess.run(["g++","-O3","-std=c++17",ROOT/"scripts/aco_parameter_search.cpp","-o",exe],check=True)
        with draws.open("wb") as f:
            for seed in range(3):
                rng=random.Random(seed)
                np.array([rng.random() for _ in range(240*119)]).tofile(f)
        worker=partial(run_map,output=OUT,weights=NEW,all_solvers=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker,[(p,exe,draws) for p in paths]))
    data=pd.concat([pd.read_csv(PREVIOUS/"runs.csv"),*(pd.read_csv(OUT/"maps"/(p.stem+".csv")) for p in paths)],ignore_index=True)
    keys=["map","algorithm","seed","weight","calipers"]
    expected={(p.stem,a,s,w,c) for p in paths for a in SOLVERS for s in (range(3) if a=="aco" else [0])
              for w in GRID for c in (0,1)}
    assert len(data)==len(expected) and set(data[keys].itertuples(index=False,name=None))==expected
    data.to_csv(OUT/"runs.csv",index=False)


if __name__=="__main__":
    main()
