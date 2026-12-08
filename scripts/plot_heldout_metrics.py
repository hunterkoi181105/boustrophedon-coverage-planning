"""Plot the complete AC300 held-out checkpoint. Run from any directory."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/ac300_heldout_balanced_tree_tuned_aco"
NAMES = {"tsp-greedy": "TSP greedy", "tsp-2opt": "TSP 2-opt", "aco": "ACO",
         "gtsp": "GTSP heuristic", "gtsp-exact": "GTSP exact"}
COLORS = ["#477399", "#c87626", "#00816d", "#825b99", "#775643"]
METRICS = {"total_length": "Route length (m)", "coverage_percent": "Coverage (%)",
           "planning_seconds": "Planning time (s)", "vertex_turn_count": "Vertex turns",
           "lane_reversal_count": "Lane reversals", "overlap_excess_percent": "Excess overlap (%)"}


def load(path):
    expected = {p.stem for p in (ROOT / "benchmarks/ac300_full").glob("*.json")}
    with path.open(newline="", encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    cells = {}
    runs = {}
    for r in rows:
        m, a, s = r["map"], r["algorithm"], int(r["seed"])
        if a != "aco" and s != 0:
            continue
        key = m, a, s
        if key in runs or a not in NAMES:
            raise ValueError(f"Unexpected row {key}")
        cells[m] = int(r["num_cells"])
        skip = a == "gtsp-exact" and (cells[m] > 8 or int(r["holes"]) >= 8)
        if r["status"] != ("skipped" if skip else "ok"):
            raise ValueError(f"Unexpected status for {key}")
        runs[key] = np.full(len(METRICS), np.nan) if skip else [float(r[k]) for k in METRICS]
    required = {(m, a, s) for m in expected for a in NAMES
                for s in (range(3) if a == "aco" else [0])}
    if len(expected) != 270 or runs.keys() != required:
        raise ValueError("A complete 270-map checkpoint is required")
    maps = sorted(expected, key=lambda m: (cells[m], m))
    seeds = np.array([[runs[m, "aco", s] for m in maps] for s in range(3)])
    values = {a: np.median(seeds, axis=0) if a == "aco" else
              np.array([runs[m, a, 0] for m in maps]) for a in NAMES}
    return maps, np.array([cells[m] for m in maps]), seeds, values


def relative(x, reference):
    return np.divide(100 * (x - reference), reference, where=reference != 0,
                     out=np.full_like(x, np.nan))


def render(source, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({"text.usetex": False, "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    maps, cells, seeds, values = load(source)
    output.mkdir(parents=True, exist_ok=False)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(output / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(5, 6, figsize=(16, 10), sharex=True, sharey="col", layout="constrained")
    for i, (a, x) in enumerate(values.items()):
        valid = np.isfinite(x[:, 0])
        for j, label in enumerate(METRICS.values()):
            ax = axes[i, j]
            ax.scatter(cells[valid], x[valid, j], s=8, alpha=.35, color=COLORS[i], linewidths=0)
            counts = np.unique(cells[valid])
            ax.plot(counts, [np.median(x[valid & (cells == c), j]) for c in counts],
                    lw=1.1, color=COLORS[i])
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.set_ylabel(NAMES[a])
            if j == 2:
                ax.set_yscale("log")
    fig.supxlabel("Decomposed cells per map")
    fig.suptitle("Performance by cell count\nDots represent maps. Lines connect medians at each observed cell count. Planning time uses a log scale.")
    save(fig, "cells_and_metrics")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, subset, title in zip(axs, [np.ones(len(maps), bool), np.isfinite(values["gtsp-exact"][:, 0])],
                                 ["All held-out maps", "Exact-eligible maps only"]):
        algs = list(NAMES) if subset.sum() < len(maps) else list(NAMES)[:-1]
        for i, a in enumerate(algs):
            x = values[a]
            y = x[subset & np.isfinite(x[:, 0]), 0]
            if not len(y):
                continue
            ax.scatter(i + np.random.default_rng(i).uniform(-.17, .17, len(y)), y,
                       s=8, alpha=.35, color=COLORS[i])
            ax.boxplot(y, positions=[i], widths=.46, showfliers=False, manage_ticks=False,
                       medianprops={"color": "black"})
        ax.set_xticks(range(len(algs)), [NAMES[a] for a in algs], rotation=18, ha="right")
        ax.set_title(f"{title} ({subset.sum()} maps)")
        ax.set_ylabel("Route length (m)")
    fig.suptitle("Route length across maps | ACO uses the median of three seeds")
    save(fig, "route_lengths")

    others = [a for a in NAMES if a != "aco"]
    paired = np.array([relative(values["aco"], values[a]) for a in others])
    variation = relative(seeds, values["aco"])
    with (output / "map_comparisons.csv").open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["map_index", "map", "num_cells", "comparison", "reference", "metric", "difference_percent"])
        for arr, labels, refs in [(paired, ["ACO median"] * len(others), others),
                                  (variation, [f"ACO seed {s}" for s in range(3)], ["ACO median"] * 3)]:
            for i, label in enumerate(labels):
                for n, m in enumerate(maps):
                    for j, metric in enumerate(METRICS):
                        v = arr[i, n, j]
                        w.writerow([n + 1, m, cells[n], label, refs[i], metric, v if np.isfinite(v) else ""])

    plot_solver_comparison(cells, values, save)


def plot_solver_comparison(cells, values, save):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    groups = [cells <= 8, (cells > 8) & (cells <= 20),
              (cells > 20) & (cells <= 40), cells > 40]
    labels = [f"{name}\n{mask.sum()} maps" for name, mask in
              zip(["≤8", "9–20", "21–40", "41+"], groups)]
    solvers = [a for a in NAMES if a != "aco"]
    titles = ["Route length", "Coverage", "Planning time", "Vertex turns",
              "Lane reversals", "Excess overlap"]
    styles = dict(zip(solvers, zip(["#346b91", "#c77128", "#825696", "#268575"],
                                   ["o", "s", "^", "D"])))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    fig.subplots_adjust(left=.085, right=.98, bottom=.16, top=.76,
                        wspace=.38, hspace=.68)
    title = "How does ACO compare with each solver on the same map?"
    subtitle = "Each map contributes one paired comparison using the median of three ACO runs and the other solver at seed 0."
    handles = [Line2D([], [], color=color, marker=marker, lw=1.5, label=NAMES[a])
               for a, (color, marker) in styles.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .875),
               ncol=4, frameon=False)
    fig.text(.085, .965, title, fontsize=18, weight="bold", va="top")
    fig.text(.085, .91, subtitle, fontsize=10, va="top")
    for j, (ax, metric) in enumerate(zip(axes.flat, titles)):
        time_ratio = metric == "Planning time"
        ax.axhline(1 if time_ratio else 0, color=".53", lw=.9, ls="--")
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
        for k, a in enumerate(solvers):
            ref = values[a][:, j]
            y = (values["aco"][:, j] / ref if time_ratio
                 else relative(values["aco"][:, j], ref))
            color, marker = styles[a]
            offset = (k - 1.5) * .17
            for i, group in enumerate(groups):
                observed = y[group & np.isfinite(y)]
                if not observed.size:
                    continue
                low, mid, high = np.percentile(observed, (25, 50, 75))
                ax.errorbar(i + offset, mid, yerr=[[mid-low], [high-mid]],
                            fmt=marker, color=color, ms=5.5, lw=1.6, capsize=3)
        ax.set_title(metric, loc="left", weight="bold", fontsize=12)
        ax.set_xticks(range(4), labels)
        ax.set_xlim(-.5, 3.5)
        ax.set_ylabel("ACO / solver" if time_ratio else
                      "ACO difference (%)")
        if time_ratio:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.text(.5, .075, "Decomposed cells per map", ha="center", fontsize=11)
    note = "Negative = lower for ACO. For time, 1× = equal (log scale). Exact GTSP was run only on eligible maps."
    fig.text(.085, .025, "Markers show group medians. Bars span the middle 50% of maps.  " + note, fontsize=9)
    save(fig, "aco_vs_solvers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args()
    with TemporaryDirectory() as cfg:
        os.environ["MPLCONFIGDIR"] = cfg
        render(args.run_dir / "runs.csv", args.out or args.run_dir / "figures")
