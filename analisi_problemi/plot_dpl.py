"""Figura dal mini-esperimento DPL: metriche vs #mondi visti in training."""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666"})
d = pd.read_csv("out/dpl_xor_results.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150, sharey=True)
for ax, arch, title in ((axes[0], "entangled", "Encoder entangled (immagine intera -> 4 concetti)"),
                        (axes[1], "disent", "Encoder per-cifra condiviso")):
    g = d[d.arch == arch].groupby("n_worlds")
    for col, c, lab in (("label_acc", BLUE, "label acc (test)"),
                        ("concept_acc", ORANGE, "concept acc (test)"),
                        ("concept_acc_up_to_symmetry", AQUA, "concept acc a meno delle 192 simmetrie")):
        m = g[col].mean()
        ax.plot(m.index, m.values, color=c, lw=2, marker="o", ms=4, label=lab)
    ax.axvline(5, color="#999999", lw=1, ls="--")
    ax.text(5.2, 0.05, "da qui il conteggio\nesatto e' quasi sempre\nal pavimento (192)", fontsize=8, color="#666666")
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("# mondi (pattern) distinti visti in training")
    ax.grid(axis="y", color="#eeeeee"); ax.set_ylim(-0.02, 1.02)
axes[0].set_ylabel("accuratezza")
axes[1].legend(frameon=False, fontsize=8, loc="center right")
fig.tight_layout(); fig.savefig("out/fig_dpl_xor.png")
