"""Figura: valori ApproxMC salvati vs conteggio esatto, su due run reali."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666"})
d = pd.read_csv("out/recount_detail.csv")
files = ["final_rsscount/rq1_output_selection_order1.csv", "final_rsscount/rq5_output_selection_order_run1.csv"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
for ax, f in zip(axes, files):
    for meth, col in (("greedy", BLUE), ("random", ORANGE)):
        s = d[(d.file == f) & (d.method == meth) & (d.step >= 1)]
        ax.plot(s.step, s.approx, color=col, lw=2, marker="o", ms=4, label=f"{meth} (ApproxMC salvato)")
        ax.plot(s.step, s.exact, color=col, lw=1, ls="--", label=f"{meth} (esatto)")
    ax.axhline(192, color="#999999", lw=1)
    ax.text(ax.get_xlim()[1], 192, "192 = pavimento esatto ", ha="right", va="bottom", fontsize=8, color="#666666")
    ax.set_ylim(160, 420)
    ax.set_title(os.path.basename(f), loc="left", fontsize=10)
    ax.set_xlabel("step"); ax.set_ylabel("#soluzioni (zoom vicino al pavimento)")
    ax.grid(axis="y", color="#eeeeee")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("out/fig_approx_vs_exact.png")
