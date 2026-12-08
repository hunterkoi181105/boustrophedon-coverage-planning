"""Held-out benchmark with three ACO seeds and one deterministic run per solver. Re-run the command to resume."""
import argparse
import csv
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coverage_planning import benchmark
from coverage_planning.costs import CostModel
from coverage_planning.transitions import VisibilityRouter

OUTPUT = ROOT / "results/ac300_heldout_balanced_tree_tuned_aco"
ALGORITHMS = ("tsp-greedy", "tsp-2opt", "aco", "gtsp", "gtsp-exact")
HELDOUT_SEEDS = (0, 1, 2)


def save_rows(path, rows):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / "rows.csv"
        with staging.open("w", newline="", encoding="utf8") as handle:
            writer = csv.DictWriter(handle, fieldnames=benchmark.COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        staging.replace(path)


def read_rows(path):
    with path.open(newline="", encoding="utf8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(benchmark.COLUMNS):
            raise ValueError(f"Incompatible CSV schema in {path}")
        return list(reader)


def run_trial(path, algorithm, seed, directory, baseline, experiment, turn_weight=0.0):
    checkpoint = directory / f"{algorithm}_{seed}.csv"
    reason = ""
    if algorithm == "gtsp-exact":
        if int(baseline["holes"]) >= 8:
            reason = "Requires fewer than 8 obstacles"
        elif int(baseline["num_cells"]) > 8:
            reason = "Exact solver supports at most 8 decomposed cells"

    if checkpoint.exists():
        row, = read_rows(checkpoint)
        expected = (path.stem, algorithm, str(seed), "skipped" if reason else "ok")
        if tuple(row[k] for k in ("map", "algorithm", "seed", "status")) != expected:
            raise ValueError(f"Unexpected checkpoint contents in {checkpoint}")
        return row

    if reason:
        row = {k: baseline[k] for k in ("map", "source_file", "holes", "vertices",
               "num_cells", "num_candidate_states", "max_states_per_cell", "candidate_angles_deg",
               "bcd_method", "bcd_event_count", "bcd_peak_active_edges", "bcd_sections_examined")}
        row.update(algorithm=algorithm, seed=seed, status="skipped", error=reason, turn_weight=turn_weight)
    else:
        with TemporaryDirectory(dir=directory) as tmp:
            trial = Path(tmp) / "trial.csv"
            try:
                benchmark.main([
                    "--maps", str(path), "--algorithms", algorithm, "--seeds", str(seed),
                    "--angles", "90", "0",
                    *(["45", "135"] if experiment != "baseline" else []),
                    *(["--cell-calipers"] if experiment == "calipers" else []),
                    "--turn-weight", str(turn_weight),
                    "--aco-ants", "12", "--aco-iterations", "20",
                    "--aco-alpha", "1", "--aco-beta", "2", "--aco-evaporation", "0.20",
                    "--no-save-runs", "--out", str(trial),
                ])
            finally:
                CostModel.edge.cache_clear()
                VisibilityRouter.path.cache_clear()
            row, = read_rows(trial)
            if row["status"] != "ok":
                raise RuntimeError(f"{path.stem} {algorithm} seed {seed}: {row['error']}")
    save_rows(checkpoint, [row])
    return row


def run(paths, seeds, output, experiment="baseline", turn_weight=0.0):
    maps_dir = output / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    allowed = {(a, str(s)) for s in seeds for a in ALGORITHMS}
    required = {(a, s) for a, s in allowed if s == "0" or a == "aco"}
    aggregate = []
    for index, path in enumerate(paths, 1):
        snapshot = maps_dir / f"{path.stem}.csv"
        if snapshot.exists():
            rows = read_rows(snapshot)
            keys = {(r["algorithm"], r["seed"]) for r in rows}
            # Earlier maps may also contain deterministic repeats at seeds 1 and 2.
            if (len(keys) != len(rows) or not required <= keys <= allowed
                    or any(r["map"] != path.stem for r in rows)):
                raise ValueError(f"Incomplete map checkpoint in {snapshot}")
            aggregate.extend(rows)
            continue
        directory = output / "trials" / path.stem
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        baseline = None
        for seed in seeds:
            for algorithm in ALGORITHMS:
                scheduled = (algorithm, str(seed)) in required
                if not scheduled and not (directory / f"{algorithm}_{seed}.csv").is_file():
                    continue
                row = run_trial(path, algorithm, seed, directory, baseline, experiment, turn_weight)
                rows.append(row)
                if algorithm == "tsp-greedy":
                    baseline = row
        save_rows(snapshot, rows)
        aggregate.extend(rows)
        save_rows(output / "runs.csv", aggregate)
        print(f"Map {index}/{len(paths)} complete: {path.stem}", flush=True)
    save_rows(output / "runs.csv", aggregate)
    return 0


if __name__ == "__main__":
    paths = sorted((ROOT / "benchmarks/ac300_full").glob("*.json"))
    tuning = {p.stem for p in (ROOT / "benchmarks/ac300_tuning").glob("*.json")}
    if len(paths) != 270 or len(tuning) != 30 or tuning.intersection(p.stem for p in paths):
        sys.exit("Expected disjoint AC300 splits with 270 held-out and 30 tuning maps.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["baseline", "fixed4", "calipers"], default="baseline")
    parser.add_argument("--turn-weight", type=float, default=0.0,
                        help="Metres per radian of absolute heading change (default: 0)")
    args = parser.parse_args()
    if not math.isfinite(args.turn_weight) or args.turn_weight < 0:
        parser.error("--turn-weight must be finite and nonnegative")
    experiment = args.experiment
    output = OUTPUT if experiment == "baseline" else OUTPUT.with_name(f"{OUTPUT.name}_{experiment}")
    if args.turn_weight:
        weight_tag = str(args.turn_weight).replace(".", "p")
        output = output.with_name(f"{output.name}_weight_{weight_tag}")
    sys.exit(run(paths, HELDOUT_SEEDS, output, experiment, args.turn_weight))
