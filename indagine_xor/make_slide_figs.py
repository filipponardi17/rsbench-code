"""Figure grandi e leggibili per le slide (sfondo chiaro del deck)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BG = "#FAF8F4"; INK = "#1B2230"; SOFT = "#5B6475"; GRID = "#E6E2DA"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8A8F99"
plt.rcParams.update({"font.size": 17, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#B9B4AA", "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.labelcolor": INK, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG, "font.family": "DejaVu Sans"})
FS = (12, 5.6)

# F1: ApproxMC vs esatto (zoom sul pavimento)
d = pd.read_csv("../analisi_problemi/out/recount_detail.csv")
f = "final_rsscount/rq5_output_selection_order_run1.csv"
fig, ax = plt.subplots(figsize=FS, dpi=160)
for m, c in (("greedy", BLUE), ("random", ORANGE)):
    s = d[(d.file == f) & (d.method == m) & (d.step >= 3)]
    ax.plot(s.step, s.approx, color=c, lw=2.5, marker="o", ms=5, label=f"{m} — ApproxMC (salvato)")
ax.axhline(192, color=INK, lw=2, ls="--")
ax.text(22, 193, "valore esatto = 192 (per entrambi)", ha="left", va="bottom", color=INK, fontsize=16)
ax.set_ylim(168, 208); ax.set_xlabel("step"); ax.set_ylabel("# soluzioni riportate")
ax.legend(frameon=False, loc="lower left", fontsize=15); ax.grid(axis="y", color=GRID)
fig.tight_layout(); fig.savefig("slide_figs/f1_approx.png"); plt.close(fig)

# F2: lotteria XOR vs asym
l = pd.read_csv("out_diag_lottery.csv"); l = l[l.iters == 1500]
fig, ax = plt.subplots(figsize=FS, dpi=160)
for t, c, lab in (("asym", GREY, "asym (task identificabile)"), ("xor", ORANGE, "XOR")):
    g = l[l.task == t].groupby("n_examples").success.mean()
    ax.plot(g.index, g.values * 100, color=c, lw=3, marker="o", ms=8, label=lab)
    for x, y in g.items():
        ax.text(x, y * 100 + 4, f"{y*100:.0f}%", ha="center", color=INK, fontsize=15)
ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks([250, 500, 1000, 2000]); ax.set_xticklabels(["250", "500", "1000", "2000"])
ax.set_ylim(0, 112); ax.set_xlabel("# esempi di training (tutti i 16 mondi: conteggio già al minimo)")
ax.set_ylabel("% training riusciti (test acc > 0.9)")
ax.legend(frameon=False, loc="center right", fontsize=15); ax.grid(axis="y", color=GRID)
fig.tight_layout(); fig.savefig("slide_figs/f2_lottery.png"); plt.close(fig)

# F3: soluzione: test acc per step, plain vs kmeans, greedy/random/anti
x = pd.read_csv("out_fix_xor.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=160, sharey=True)
for ax, init, title in ((axes[0], "plain", "Prima: init casuale"), (axes[1], "kmeans", "Dopo: pre-training k-means non supervisionato")):
    g = x[x.init == init]
    for m, c, lab in (("greedy", BLUE, "greedy"), ("random", ORANGE, "random"), ("anti", GREY, "anti-greedy")):
        s = g[g["mode"] == m].groupby("step").test_acc
        ax.plot(s.mean().index, s.mean().values, color=c, lw=3, marker="o", ms=6, label=lab)
    ax.set_title(title, loc="left", fontsize=17, color=INK)
    ax.set_xlabel("step (2 mondi per step)"); ax.grid(axis="y", color=GRID); ax.set_ylim(0.4, 1.03)
axes[0].set_ylabel("label accuracy sul test (XOR)")
axes[1].legend(frameon=False, loc="lower right", fontsize=15)
fig.tight_layout(); fig.savefig("slide_figs/f3_fix.png"); plt.close(fig)

# F4: accuratezza vs conteggio
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=160, sharey=True)
for ax, init, title in ((axes[0], "plain", "init casuale"), (axes[1], "kmeans", "pre-training k-means")):
    g = x[x.init == init]
    s = g.groupby("count").test_acc
    ax.bar(range(len(s.mean())), s.mean().values, color=ORANGE if init == "plain" else BLUE, width=0.6)
    ax.set_xticks(range(len(s.mean()))); ax.set_xticklabels([str(c) for c in s.mean().index])
    for i, v in enumerate(s.mean().values):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", color=INK, fontsize=15)
    r = np.corrcoef(np.log2(g["count"]), g.test_acc)[0, 1]
    ax.set_title(f"{title}  —  correlazione {r:.2f}", loc="left", fontsize=17, color=INK)
    ax.set_xlabel("# soluzioni (conteggio esatto) allo step"); ax.grid(axis="y", color=GRID); ax.set_ylim(0, 1.12)
axes[0].set_ylabel("test acc media")
fig.tight_layout(); fig.savefig("slide_figs/f4_count_vs_acc.png"); plt.close(fig)

# F5: task identificabili (dal run precedente in rq_esatti)
t = pd.read_csv("../rq_esatti/out/train_disent.csv")
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=160, sharey=True)
for ax, task, title in zip(axes, ("and", "asym", "maj2"), ("c1∧c2∧c3∧c4", "c1∨(c2∧c3∧¬c4)", "almeno 2 su 4")):
    g = t[t.task == task]
    for m, c in (("greedy", BLUE), ("random", ORANGE)):
        s = g[g.method == m].groupby("step").concept_acc.mean()
        ax.plot(s.index, s.values, color=c, lw=3, marker="o", ms=6, label=m)
    ax.set_title(title, loc="left", fontsize=17, color=INK); ax.set_xlabel("step")
    ax.grid(axis="y", color=GRID); ax.set_ylim(0.45, 1.03)
axes[0].set_ylabel("concept accuracy"); axes[0].legend(frameon=False, loc="lower right", fontsize=15)
fig.tight_layout(); fig.savefig("slide_figs/f5_identifiable.png"); plt.close(fig)
print("ok")

# F6: asym — k-means senza verso blocca i concetti sbagliati; con il verso scelto sulle etichette funziona
a0 = pd.read_csv("out_fix_asym.csv"); a1 = pd.read_csv("out_fix_asym_or.csv")
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=160, sharey=True)
for ax, g, title in ((axes[0], a0[a0.init == "plain"], "asym · init casuale"),
                     (axes[1], a0[a0.init == "kmeans"], "asym · k-means, verso a caso"),
                     (axes[2], a1, "asym · k-means, verso da y")):
    for m, c, lab in (("greedy", BLUE, "greedy"), ("random", ORANGE, "random"), ("anti", GREY, "anti-greedy")):
        s = g[g["mode"] == m].groupby("step").concept_acc_sym.mean()
        ax.plot(s.index, s.values, color=c, lw=3, marker="o", ms=6, label=lab)
    ax.set_title(title, loc="left", fontsize=17, color=INK); ax.set_xlabel("step")
    ax.grid(axis="y", color=GRID); ax.set_ylim(0.4, 1.03)
axes[0].set_ylabel("concept accuracy"); axes[2].legend(frameon=False, loc="lower right", fontsize=15)
fig.tight_layout(); fig.savefig("slide_figs/f6_orient.png"); plt.close(fig)
print("ok f6")
