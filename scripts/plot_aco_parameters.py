"""Summarize paired tuning trials and draw a common-scale heatmap for each evaporation rate."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/aco_parameter_tuning"
PARAMS = ["alpha", "beta", "evaporation"]


def summarize():
    paths = sorted((OUT / "trials").glob("*.csv"))
    assert {p.stem for p in paths} == {p.stem for p in (ROOT / "benchmarks/ac300_tuning").glob("*.json")}
    runs = pd.concat([pd.read_csv(p).assign(map=p.stem) for p in paths], ignore_index=True)
    keys = ["map", *PARAMS]
    assert len(runs) == 40500 and not runs.duplicated(keys + ["seed"]).any()
    assert runs.groupby(keys).seed.nunique().eq(50).all()
    assert set(runs.seed) == set(range(50)) and np.isfinite(runs.metres).all()
    runs.to_csv(OUT / "runs.csv", index=False)
    maps = runs.groupby(keys, as_index=False).agg(median_metres=("metres", "median"))
    baseline = maps.query("alpha==1 and beta==1 and evaporation==0.2").set_index("map").median_metres
    maps["change_pct"] = 100 * (maps.median_metres / maps["map"].map(baseline) - 1)
    maps.to_csv(OUT / "per_map.csv", index=False)
    summary = maps.groupby(PARAMS, as_index=False).agg(
        mean_pct=("change_pct", "mean"), median_pct=("change_pct", "median"),
        shorter=("change_pct", lambda s: (s < -1e-8).sum()),
        tied=("change_pct", lambda s: (s.abs() <= 1e-8).sum()),
        longer=("change_pct", lambda s: (s > 1e-8).sum()),
    ).sort_values(["mean_pct", *PARAMS])
    summary.to_csv(OUT / "summary.csv", index=False)
    # With alpha=0 the sampler ignores pheromones. Evaporation must have no effect.
    no_trail = runs[runs.alpha == 0].groupby(["map","beta","seed"]).metres
    assert (no_trail.max() - no_trail.min()).abs().max() < 1e-8
    return summary


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    plt.rcParams.update({"text.usetex": False, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.0), sharey=True)
    fig.subplots_adjust(left=.09, right=.88, bottom=.25, top=.76, wspace=.22)
    fig.suptitle("How ACO parameters change route length", x=.05, y=.98, ha="left", fontsize=15, weight="bold")
    fig.text(.05, .86, "Mean change from the default route length (%)  ·  lower is better", fontsize=11)
    limit = max(abs(data.mean_pct))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    for ax, (rho, group) in zip(axes, data.groupby("evaporation")):
        grid = group.pivot(index="alpha", columns="beta", values="mean_pct").sort_index(ascending=False)
        im = ax.imshow(grid, cmap="BrBG_r", norm=norm, aspect="auto")
        ax.set_title(f"Evaporation ρ = {rho:g}", fontsize=11)
        ax.set_xticks(range(3), grid.columns)
        ax.set_yticks(range(3), grid.index)
        ax.set_xlabel("Distance exponent β")
        for y, alpha in enumerate(grid.index):
            for x, beta in enumerate(grid.columns):
                v = grid.loc[alpha, beta]
                color = "white" if abs(v) > .65*limit else "#20252b"
                ax.text(x,y, f"{v:+.2f}" if abs(v) >= .005 else "0.00", ha="center",va="center",color=color)
                if (alpha,beta,rho)==(1,1,.2):
                    ax.add_patch(Rectangle((x-.48,y-.48),.96,.96,fill=False,lw=2,edgecolor="#20252b"))
    axes[0].set_ylabel("Pheromone exponent α")
    fig.colorbar(im,cax=fig.add_axes([.91,.25,.015,.51])).ax.tick_params(labelsize=9)
    fig.text(.05,.04,"30 tuning maps · median of 50 seeds per map · 12 ants × 20 iterations · outlined cell = default",fontsize=10)
    for fmt in ("png","pdf"):
        fig.savefig(OUT/f"aco_parameters.{fmt}",dpi=220,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    result = summarize()
    with TemporaryDirectory() as mpldir:
        os.environ["MPLCONFIGDIR"] = mpldir
        plot(result)
    print(result.to_string(index=False))
