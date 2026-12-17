"""Grafici dell'esperimento di training greedy vs random."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666"})
D = pd.read_csv("out/train_disent.csv"); E = pd.read_csv("out/train_entangled.csv")
panels = [(D, "and", "disent"), (D, "asym", "disent"), (D, "maj2", "disent"),
          (D, "sum_eq", "disent"), (D, "xor", "disent"), (E, "asym", "entangled"), (E, "xor", "entangled")]
fig, axes = plt.subplots(1, 7, figsize=(21, 3.6), dpi=150, sharey=True)
for ax, (d, t, arch) in zip(axes, panels):
    g = d[d.task == t]
    for m, col in (("greedy", BLUE), ("random", ORANGE)):
        s = g[g.method == m].groupby("step").concept_acc
        mu, se = s.mean(), s.std() / np.sqrt(s.count())
        ax.plot(mu.index, mu.values, color=col, lw=2, marker="o", ms=3, label=m)
        ax.fill_between(mu.index, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.18, lw=0)
    ax.set_title(f"{t} — encoder {arch}", loc="left", fontsize=9)
    ax.set_xlabel("step (mondi visti = 2*step)"); ax.grid(axis="y", color="#eeeeee"); ax.set_ylim(0.2, 1.02)
axes[0].set_ylabel("concept accuracy (test, 16 mondi)"); axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig("out/fig_train_concept_acc.png"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150, sharey=True)
for ax, (d, tasks, title) in zip(axes, [(D, ["and", "asym", "maj2"], "encoder disent, task identificabili (minimo = 1)"),
                                        (D, ["xor", "sum_eq"], "encoder disent, task con RS inevitabili (minimo > 1)"),
                                        (E, ["asym", "xor"], "encoder entangled")]):
    g = d[d.task.isin(tasks)]
    x = np.log2(g.count_disent) + np.random.RandomState(0).uniform(-0.12, 0.12, len(g))
    for m, col in (("greedy", BLUE), ("random", ORANGE)):
        s = g.method == m
        ax.scatter(x[s], g.concept_acc[s], s=10, color=col, alpha=0.5, label=m, edgecolors="none")
    r = np.corrcoef(np.log2(g.count_disent), g.concept_acc)[0, 1]
    ax.set_title(f"{title}\ncorrelazione = {r:.2f}", loc="left", fontsize=9)
    ax.set_xlabel("log2(# soluzioni) allo step"); ax.grid(color="#eeeeee")
axes[0].set_ylabel("concept accuracy"); axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig("out/fig_train_count_vs_acc.png"); plt.close(fig)
print("ok")
