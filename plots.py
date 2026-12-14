"""Rebuild the report figures from CSV logs. No training or downloads required."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SETS = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]
NAMES = ["Amazon Grocery", "MovieLens-1M"]
TEAL, NAVY, GOLD = "#08786F", "#214366", "#B65029"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "text.color": "#223950", "axes.labelcolor": "#223950",
                     "xtick.color": "#34495e", "ytick.color": "#34495e",
                     "xtick.major.size": 0, "ytick.major.size": 0})


def plot(root, folder):
    folder.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.15), sharey=True)
    for ax, ds, name in zip(axes, SETS, NAMES):
        df = pd.read_csv(root / f"{ds}_post_grid.csv")
        ax.set_axisbelow(True)
        ax.grid(axis="y", c="#DCE4E9", lw=.8)
        ax.set_title(name, weight="bold", fontsize=11, color=NAVY)
        for density, color, marker in zip([.001, .005, .01], [GOLD, NAVY, TEAL], ["s","^","o"]):
            vals = df[df.density==density].sort_values("scans").dev_ndcg10.to_numpy()
            ax.plot([0,1,2], vals, marker=marker, color=color, ms=5, lw=1.85,
                    label=f"{density*100:.1f}%")
            dy = -.003 if density==.005 and ds==SETS[1] else 0
            ax.text(2.07, vals[-1]+dy, f"{vals[-1]:.3f}", color=color, va="center", fontsize=9)
        ax.set_xlim(-.15, 2.62)
        ax.set_ylim(.145, .321)
        ax.set_xticks([0,1,2])
        ax.set_xlabel("UMR scans")
    axes[0].set_ylabel("Dev NDCG@10")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(.5,-.005))
    fig.subplots_adjust(left=.099, right=.99, bottom=.28, top=.89, wspace=.11)
    fig.savefig(folder/"scans.png", dpi=300, facecolor="white")
    plt.close(fig)

    data = pd.read_csv(root/"segments.csv")
    fig, ax = plt.subplots(figsize=(8, 2.35))
    y = [3.25, 2.25, 1, 0]
    labels = []
    for i, (ds, name) in enumerate(zip(SETS, NAMES)):
        for j, segment in enumerate(["lower", "upper"]):
            sel = data[(data.dataset==ds) & (data.segment==segment)].iloc[0]
            diff = sel.post_SANSA_Pop - sel.post_SANSA
            yy = y[2*i+j]
            col = GOLD if diff < 0 else TEAL
            ax.barh(yy, diff, height=.52, color=col)
            labels.append(name + ("   Low" if j==0 else "   High"))
            ax.text(diff+np.sign(diff)*.0016, yy, f"{diff:+.4f}", color=col,
                    va="center", ha="right" if diff < 0 else "left", weight="bold", fontsize=9.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", c="#DCE4E9")
    ax.axvline(0, color=NAVY, lw=.9)
    ax.set_yticks(y, labels)
    ax.set_xticks([-.04, -.02, 0, .02, .04, .06])
    ax.set_xlim(-.049,.081)
    ax.set_xlabel("Change in test NDCG@10 after popularity calibration")
    fig.subplots_adjust(left=.246,right=.99,top=.98,bottom=.24)
    fig.savefig(folder/"segments.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=BASE/"results")
    p.add_argument("--output", type=Path, default=BASE/"figures")
    args = p.parse_args()
    plot(args.results, args.output)

