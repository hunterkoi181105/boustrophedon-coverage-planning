"""Show seed sensitivity of the selected ACO configuration on AC300 tuning maps."""
import os
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from plot_aco_parameters import OUT, ROOT


def plot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    runs = pd.read_csv(OUT / "runs.csv").query("alpha == 1 and beta == 2 and evaporation == 0.2")
    lengths = runs.pivot(index="map", columns="seed", values="metres")
    maps = {p.stem for p in (ROOT / "benchmarks/ac300_tuning").glob("*.json")}
    if (set(lengths.index) != maps or len(maps) != 30 or set(lengths.columns) != set(range(50))
            or not np.isfinite(lengths).all().all() or lengths.min().min() <= 0):
        raise ValueError("Expected 50 positive finite route lengths per tuning map.")
    gaps = lengths.div(lengths.min(axis=1), axis=0).sub(1).mul(100)
    order = gaps.max(axis=1).sort_values(kind="stable").index
    plt.rcdefaults()
    plt.rcParams.update({"text.usetex": False, "pdf.fonttype": 42, "font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 10))
    fig.subplots_adjust(left=.17, right=.97, bottom=.09, top=.88)
    rng = np.random.default_rng(0)
    for i, name in enumerate(order):
        row = gaps.loc[name]
        q1, med, q3 = row.quantile([.25, .5, .75])
        ax.scatter(row, i + rng.uniform(-.18, .18, len(row)), color="#608fa6",
                   s=12, alpha=.47, linewidths=0, zorder=2)
        ax.hlines(i, q1, q3, color="#104d62", lw=3, zorder=3)
        ax.scatter(med, i, marker="D", color="#132e37", s=20, zorder=4)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order)-.35, -.65)
    ax.set_xlabel("Extra route length relative to the shortest of 50 runs on that map (%)")
    ax.grid(axis="x", color=".88")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(.045,.962,"How much does the ACO seed change route length?",weight="bold",size=17)
    fig.text(.045,.928,"30 tuning maps   |   12 ants × 20 iterations   |   α = 1, β = 2, evaporation = 0.20")
    fig.text(.045,.90,"One dot per seed. Diamonds mark medians. Dark bars span the middle 50% of seeds.")
    for ext in ("pdf","png"):
        fig.savefig(OUT / f"aco_seed_effects.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    plot_geometry(gaps, lengths)
    spread = gaps.max(axis=1)
    print(f"Maps with tied lengths at 1e-8 m: {(lengths.max(axis=1)-lengths.min(axis=1) < 1e-8).sum()}")
    print(f"Median spread: {spread.median():.4f}%, maximum: {spread.max():.4f}% on {spread.idxmax()}")
    print(lengths.loc[spread.idxmax()].agg(["min", "max"]))


def plot_geometry(gaps, lengths):
    sys.path.insert(0, str(ROOT / "src"))
    from coverage_planning.geometry import load_map
    from coverage_planning.decomposition import decompose

    examples = ["AC1_0000", "AC3_0002", "AC8_0018", "AC15_0010"]
    colors = ["#287684", "#765095", "#b05a2c", "#3c629a"]
    geometries = {}
    counts = {}
    for name in gaps.index:
        path = ROOT / "benchmarks/ac300_tuning" / (name + ".json")
        poly, _ = load_map(path)
        cells = decompose(poly, 90).cells
        counts[name] = len(cells)
        if name in examples:
            geometries[name] = (poly, cells, path)
    mean = lengths.mean(axis=1)
    median = lengths.median(axis=1)
    sd = lengths.std(axis=1, ddof=1).mask(lengths.nunique(axis=1) == 1, 0)
    q1 = lengths.quantile(.25, axis=1)
    q3 = lengths.quantile(.75, axis=1)
    metrics = [
        ("spread", gaps.max(axis=1), gaps, None, None,
         "Route length above that map's shortest observed run (%)",
         "Spread measures how much longer the longest run is than the shortest on the same map."),
        ("CV", 100 * sd / mean, lengths.div(mean, axis=0).sub(1).mul(100),
         -100 * sd / mean, 100 * sd / mean,
         "Deviation from the map mean (%)",
         "CV = 100 × sample standard deviation / mean. Dark bars show one standard deviation on either side of the mean."),
        ("relative IQR", 100 * (q3 - q1) / median, lengths.div(median, axis=0).sub(1).mul(100),
         100 * (q1 - median) / median, 100 * (q3 - median) / median,
         "Deviation from the map median (%)",
         "Relative IQR = 100 × (Q3 − Q1) / median. Dark bars span the middle 50% of route lengths."),
    ]
    for metric, statistic, dots, lo, hi, xlabel, definition in metrics:
        draw_geometry(metric, statistic, dots, lo, hi, xlabel, definition, pd.Series(counts),
                      examples, colors, geometries, lengths)


def draw_geometry(metric, statistic, dots, lo, hi, xlabel, definition, n,
                  examples, colors, geometries, lengths):
    from matplotlib import pyplot as plt
    from coverage_planning.pipeline import Config, plan
    from coverage_planning.planners.gtsp import optimize_states

    rho = n.rank().corr(statistic.rank())
    fig = plt.figure(figsize=(12, 8.4))
    grid = fig.add_gridspec(2, 4, left=.07, right=.98, top=.86, bottom=.15,
                            hspace=.68, wspace=.45, height_ratios=[1.2, 1])
    ax = fig.add_subplot(grid[0, :2])
    ax.scatter(n, statistic, s=33, color="#758690")
    ax.set(xlabel="Decomposed cells", ylabel=f"Route-length {metric} (%)",
           title=f"All 30 tuning maps   |   Spearman rank correlation {rho:.2f}")
    ax.grid(axis="y", alpha=.2)
    ax = fig.add_subplot(grid[0, 2:])
    for i, (name, color) in enumerate(zip(examples, colors)):
        row = dots.loc[name].sort_values()
        ax.scatter(row, i + np.linspace(-.16, .16, len(row)), s=14, color=color, alpha=.6)
        if lo is not None:
            ax.hlines(i, lo[name], hi[name], lw=3, color=color)
    ax.set_yticks(range(4),examples)
    ax.set_ylim(3.6,-.6)
    ax.set(xlabel=xlabel,
           title="Four maps in detail   |   One dot per seed")
    ax.grid(axis="x",alpha=.2)
    fig.text(.07,.96,("Why can two maps respond differently to the same 50 ACO seeds?" if metric == "spread"
                     else f"ACO seed sensitivity across tuning maps: {metric}"),
             fontsize=18,weight="bold")
    fig.text(.07,.92,definition)
    for i,(name,color) in enumerate(zip(examples,colors)):
        poly,cells,path = geometries[name]
        ax = fig.add_subplot(grid[1,i])
        for c in cells:
            ax.fill(*c.polygon.exterior.xy, color="#e9f1ef", ec="#80a79f", lw=.8)
        for ring in poly.interiors:
            ax.fill(*ring.xy, color="#424e56")
        ax.plot(*poly.exterior.xy, color="#424e56", lw=1)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"{name}   |   {statistic[name]:.2f}% {metric}",color=color,fontsize=11,weight="bold")
        label = f"{len(poly.interiors)} obstacle{'s' if len(poly.interiors)!=1 else ''}, {len(cells)} cells"
        if metric == "CV":
            label += f"\nMean   {lengths.loc[name].mean():,.2f} m\nSample SD   {statistic[name]*lengths.loc[name].mean()/100:,.2f} m"
        elif metric == "relative IQR":
            quartiles = lengths.loc[name].quantile([.25,.5,.75])
            label += f"\nMedian   {quartiles[.5]:,.2f} m\nIQR   {quartiles[.75]-quartiles[.25]:,.2f} m"
        elif len(cells) <= 8 and lengths.loc[name].max() - lengths.loc[name].min() < 1e-8:
            init = plan(path,Config(algorithm="tsp-2opt",angles=(90,0)))
            initial = optimize_states([s.cell_id for s in init.solution.states],init.model)[1]
            exact = plan(path,Config(algorithm="gtsp-exact",angles=(90,0))).metrics["total_length"]
            label += f"\nInitial   {initial:,.2f} m\nAll seeds   {lengths.loc[name].median():,.2f} m\nExact   {exact:,.2f} m"
        else:
            label += f"\nShortest   {lengths.loc[name].min():,.2f} m\nLongest   {lengths.loc[name].max():,.2f} m"
        ax.text(.5,-.02,label,transform=ax.transAxes,ha="center",va="top",linespacing=1.4)
    fig.text(.07,.027,"Dark polygons are obstacles. Green boundaries show the 90° decomposition used for tuning. Exact lengths use the same 0°/90° sweep candidates.")
    suffix = {"spread": "", "CV": "_cv", "relative IQR": "_relative_iqr"}[metric]
    for ext in ("png","pdf"):
        fig.savefig(OUT / f"aco_seed_map_geometry{suffix}.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with TemporaryDirectory() as cfg:
        os.environ["MPLCONFIGDIR"] = cfg
        plot()
