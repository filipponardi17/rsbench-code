"""Grafici della griglia rq corretta (conteggio esatto, 50 run)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666"})


def curves(task, mode, rq, max_step=12):
    d = pd.read_csv(f"out/runs_{task}_{mode}.csv", keep_default_na=False)
    d = d[d.rq == rq]
    out = {}
    for m in ("greedy", "random"):
        A = []
        for run, g in d[d.method == m].groupby("run"):
            v = np.log2(g.sort_values("step")["count"].values.astype(float))
            v = np.concatenate([v, np.full(max(0, max_step + 1 - len(v)), v[-1])])[:max_step + 1]
            A.append(v)
        out[m] = np.array(A)
    return out


def panel(ax, task, mode, rq, title, max_step=12):
    c = curves(task, mode, rq, max_step)
    x = np.arange(max_step + 1)
    for m, col in (("greedy", BLUE), ("random", ORANGE)):
        mu = c[m].mean(0); se = c[m].std(0) / np.sqrt(len(c[m]))
        ax.plot(x, mu, color=col, lw=2, marker="o", ms=3, label=m)
        ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.18, lw=0)
    fl = c["random"][:, -1].min()
    ax.axhline(fl, color="#999999", lw=1, ls="--")
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlabel("step"); ax.grid(axis="y", color="#eeeeee")


rqs = ["rq1", "rq2", "rq3", "rq4", "rq5"]
names = {"rq1": "rq1: contenitori da 2", "rq2": "rq2: +8 duplicati", "rq3": "rq3: contenitori 1-3",
         "rq4": "rq4: rq1 clonati x10", "rq5": "rq5: rq3+dup, clonati x10"}
fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), dpi=150, sharey=True)
for ax, rq in zip(axes, rqs):
    panel(ax, "xor", "ao", rq, f"XOR (formula A/O) — {names[rq]}")
axes[0].set_ylabel("log2(#soluzioni esatte)"); axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig("out/fig_rq_xor_ao.png"); plt.close(fig)

tasks = [("xor", "c1^c2^c3^c4"), ("sum_eq", "c1+c2==c3+c4"), ("maj2", "somma>=2"),
         ("and_or", "(c1&c2)|(c3&c4)"), ("asym", "c1|(c2&c3&~c4)"), ("and", "c1&c2&c3&c4")]
fig, axes = plt.subplots(1, 6, figsize=(19, 3.4), dpi=150, sharey=True)
for ax, (t, desc) in zip(axes, tasks):
    panel(ax, t, "disent", "rq1", f"{t}: {desc}", max_step=8)
axes[0].set_ylabel("log2(#RS+1), conteggio disent"); axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig("out/fig_rq1_tasks_disent.png"); plt.close(fig)

# budget: esempi necessari per arrivare al minimo (rq1, disent)
b = pd.read_csv("out/budget_summary.csv"); b = b[(b["mode"] == "disent") & (b.rq == "rq1")]
order = ["xor", "notxor", "sum_eq", "maj2", "and_or", "asym", "and", "or"]
b = b.set_index("task").loc[order]
fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
x = np.arange(len(order)); w = 0.38
ax.bar(x - w / 2 - 0.01, b.examples_greedy, w, color=BLUE, label="greedy")
ax.bar(x + w / 2 + 0.01, b.examples_random, w, color=ORANGE, label="random")
for i, (g, r) in enumerate(zip(b.examples_greedy, b.examples_random)):
    ax.text(i - w / 2, g + 0.2, f"{g:.1f}", ha="center", fontsize=7, color="#191919")
    ax.text(i + w / 2, r + 0.2, f"{r:.1f}", ha="center", fontsize=7, color="#191919")
ax.set_xticks(x); ax.set_xticklabels(order)
ax.set_ylabel("# esempi per arrivare al minimo")
ax.set_title("Esempi necessari per eliminare tutti i RS eliminabili (rq1, 50 run, conteggio disent)", loc="left", fontsize=9)
ax.legend(frameon=False); ax.grid(axis="y", color="#eeeeee")
fig.tight_layout(); fig.savefig("out/fig_budget_rq1.png"); plt.close(fig)
print("ok")
