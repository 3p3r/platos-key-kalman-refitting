"""Headless report figures for the PoC experiments."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np


def resolution_plot(result, output):
    """Save a two-panel PoC 1 figure from the per-subject analysis results."""
    subjects = result.get("subjects")
    if not subjects:
        raise ValueError("The resolution plot requires per-subject analysis results")

    errors = np.asarray([subject["error"] for subject in subjects], dtype=float)
    misses = np.asarray([subject["miss"] for subject in subjects], dtype=float)
    if not np.isfinite(errors).all():
        raise ValueError("The resolution plot requires finite residual errors")

    fig = Figure(figsize=(9.4, 4.8), facecolor="white")
    FigureCanvasAgg(fig)
    residual_ax, popularity_ax = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.27, top=0.75, wspace=0.22)
    fig.text(0.10, 0.94, "Student answer misses and alignment error",
             fontsize=17, weight="bold", color="#18212a")
    cohort = "Confirmation" if result.get("coverage", {}).get("eval_subjects") == 1023 else "Development pilot"
    fig.text(0.10, 0.87, f"{cohort}   ·   {len(misses):,} subjects   ·   0.5B student → 1.5B reference",
             fontsize=11, color="#354b5c")

    for ax in (residual_ax, popularity_ax):
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", color="#dce2e6", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a6b1b9")
        ax.tick_params(axis="both", colors="#354b5c", labelsize=9)

    # Keep equal residual values together, even when this collapses quintiles.
    boundaries = np.unique(np.quantile(errors, [0.2, 0.4, 0.6, 0.8]))
    bin_id = np.searchsorted(boundaries, errors, side="left")
    groups = [misses[bin_id == value] for value in np.unique(bin_id)]
    positions = np.arange(1, len(groups) + 1)
    residual_ax.axhline(misses.mean(), color="#687680", linestyle="--",
                       linewidth=1.1, label="Overall miss rate")
    residual_ax.plot(positions, [group.mean() for group in groups], marker="o",
                     linewidth=1.7, color="#0072b2", clip_on=False, zorder=3)
    residual_ax.set_xticks(positions, [f"{pos}\nN={len(group)}"
                                       for pos, group in zip(positions, groups)])
    residual_ax.set_xlim(0.55, len(groups) + 0.45)
    residual_ax.set_title("Miss rate by residual bin", loc="left", fontsize=12, pad=10)
    residual_ax.set_xlabel("Residual bin (lowest to highest)")
    residual_ax.set_ylabel("Observed student miss rate")
    residual_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25),
                       frameon=False, fontsize=8)

    popularity_ax.set_title("Miss rate by popularity quartile", loc="left", fontsize=12, pad=10)
    popularity_ax.set_xlabel("Mean normalized squared residual (unitless)")
    strata = result.get("by_popularity_quartile", {})
    for quartile, color, marker in zip(
        ("1", "2", "3", "4"), ("#0072b2", "#d55e00", "#009e73", "#7b3294"), ("o", "s", "^", "D")
    ):
        if quartile not in strata:
            continue
        summary = strata[quartile]
        popularity_ax.scatter(summary["mean_error"], summary["miss_rate"], color=color,
                              marker=marker, s=54, clip_on=False, zorder=3,
                              label=f"Q{quartile} (N={summary['n']})")
    if popularity_ax.collections:
        popularity_ax.margins(x=0.2)
        popularity_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25),
                             ncol=2, frameon=False, fontsize=8)
    else:
        popularity_ax.text(0.5, 0.5, "No assigned popularity quartiles",
                           transform=popularity_ax.transAxes, ha="center", fontsize=9)

    rates = [group.mean() for group in groups] + [
        row["miss_rate"] for row in strata.values() if row.get("miss_rate") is not None]
    if min(rates) >= 0.80:
        residual_ax.set_yticks(np.arange(0.8, 1.01, 0.05))
        residual_ax.set_ylim(0.8, 1.0)
    missing = strata.get("missing", {}).get("n", 0)
    unassigned = strata.get("unassigned", {}).get("n", 0)
    footnote = "Two-model comparison only. Change in residual with model size is unmeasured."
    if missing or unassigned:
        footnote += f"  Popularity quartile unavailable for {missing + unassigned} subjects."
    fig.text(0.10, 0.045, footnote, fontsize=8, color="#354b5c")
    fig.savefig(output, dpi=160)


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("metrics",type=Path)
    parser.add_argument("plot",type=Path)
    args=parser.parse_args()
    resolution_plot(json.loads(args.metrics.read_text()),args.plot)
