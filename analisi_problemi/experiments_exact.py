"""
Riproduce gli esperimenti greedy-vs-random (rq1 e rq3) con conteggio ESATTO,
molti seed, e confronta XOR con altre formule a 4 variabili.

Uscite in analisi_problemi/out/:
  - formulas_summary.csv : per ogni formula, conteggio a dataset vuoto / pieno,
    #pattern minimi per arrivare al pavimento, passi medi greedy/random, gap.
  - curves_<formula>_<setup>.csv : curve medie (in log2) per step
  - fig_*.png
"""
import itertools, csv, os, math
import numpy as np
from exact_count import pattern_mask, _maps

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
N = 4
GS = np.array(list(itertools.product([0, 1], repeat=N)))

FORMULAS = {
    # nome: (funzione sui concetti C (M,4) -> etichetta, descrizione)
    "xor": (lambda C: C.sum(1) % 2, "c1^c2^c3^c4 (usata in rq1-rq6)"),
    "alt_rq_alt": (lambda C: (((C[:, 0] == C[:, 1]) & (C[:, 2] == C[:, 3])) |
                               ((C[:, 0] != C[:, 1]) & (C[:, 2] != C[:, 3]))).astype(int),
                   "((c1==c2)&(c3==c4))|((c1!=c2)&(c3!=c4)) = NOT xor (rq*_alt)"),
    "and": (lambda C: C.all(1).astype(int), "c1&c2&c3&c4"),
    "or": (lambda C: C.any(1).astype(int), "c1|c2|c3|c4"),
    "majority>=2": (lambda C: (C.sum(1) >= 2).astype(int), "somma>=2"),
    "sum_eq": (lambda C: (C[:, 0] + C[:, 1] == C[:, 2] + C[:, 3]).astype(int), "c1+c2==c3+c4 (tipo MNMath)"),
    "and_or": (lambda C: ((C[:, 0] & C[:, 1]) | (C[:, 2] & C[:, 3])).astype(int), "(c1&c2)|(c3&c4)"),
    "asym": (lambda C: (C[:, 0] | (C[:, 1] & C[:, 2] & (1 - C[:, 3]))).astype(int), "c1|(c2&c3&~c4)"),
    "weighted": (lambda C: ((8 * C[:, 0] + 4 * C[:, 1] + 2 * C[:, 2] + C[:, 3]) % 3 == 0).astype(int),
                 "(8c1+4c2+2c3+c4) mod 3 == 0"),
}


class Counter:
    def __init__(self, fn, name):
        self.ys = fn(GS)
        self.masks = np.array([pattern_mask(g, y, N, fn, key=name) for g, y in zip(GS, self.ys)])
        self.total = len(_maps(N)[0])

    def count(self, idx):
        if len(idx) == 0:
            return self.total
        return int(np.logical_and.reduce(self.masks[list(idx)], axis=0).sum())


def containers_rq1(rng):
    perm = rng.permutation(16)
    return [list(perm[i:i + 2]) for i in range(0, 16, 2)]


def containers_rq3(rng):
    left = list(range(16)); out = []
    while left:
        k = min(rng.randint(1, 4), len(left))
        ch = list(rng.choice(left, k, replace=False)); out.append(ch)
        for c in ch: left.remove(c)
    return out


def run(counter, conts, rng, greedy):
    T = list(range(len(conts))); S = []; vals = [counter.count(S)]
    while T:
        if greedy:
            scores = [counter.count(S + conts[c]) for c in T]
            best = min(scores)
            c = T[rng.choice([i for i, s in enumerate(scores) if s == best])]  # tie-break casuale
        else:
            c = T[rng.randint(len(T))]
        S = S + conts[c]; T.remove(c); vals.append(counter.count(S))
    return vals


def min_patterns_to_floor(counter):
    floor = counter.count(range(16))
    for k in range(0, 17):
        for sub in itertools.combinations(range(16), k):
            if counter.count(sub) == floor:
                return k
    return 16


rows = []
curves = {}
R = 200
for name, (fn, desc) in FORMULAS.items():
    ctr = Counter(fn, name)
    floor = ctr.count(range(16))
    row = dict(formula=name, descr=desc, positives=int(ctr.ys.sum()),
               count_empty=ctr.total, count_full=floor,
               rs_full=floor - 1, min_patterns_to_floor=min_patterns_to_floor(ctr))
    for setup, mk in (("rq1", containers_rq1), ("rq3", containers_rq3)):
        G, Rr = [], []
        for seed in range(R):
            rng = np.random.RandomState(seed)
            conts = mk(rng)
            G.append(run(ctr, conts, np.random.RandomState(1000 + seed), True))
            Rr.append(run(ctr, conts, np.random.RandomState(2000 + seed), False))
        L = max(map(len, G + Rr))
        pad = lambda v: v + [v[-1]] * (L - len(v))
        G = np.log2(np.array([pad(v) for v in G], float)); Rr = np.log2(np.array([pad(v) for v in Rr], float))
        curves[(name, setup)] = (G, Rr)
        stf = lambda A: np.argmax(A <= np.log2(floor) + 1e-9, axis=1)
        row[f"{setup}_steps_to_floor_greedy"] = round(float(stf(G).mean()), 2)
        row[f"{setup}_steps_to_floor_random"] = round(float(stf(Rr).mean()), 2)
        row[f"{setup}_mean_gap_log2"] = round(float((Rr - G).mean()), 3)  # area tra curve / step
        row[f"{setup}_greedy_worse_somewhere"] = round(float(np.mean((G > Rr + 1e-9).any(1))), 3)
        with open(os.path.join(OUT, f"curves_{name}_{setup}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["step", "greedy_mean_log2", "greedy_std", "random_mean_log2", "random_std"])
            for s in range(L):
                w.writerow([s, G[:, s].mean(), G[:, s].std(), Rr[:, s].mean(), Rr[:, s].std()])
    rows.append(row)
    print(row, flush=True)

with open(os.path.join(OUT, "formulas_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ------------------------------- grafici ---------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def panel(ax, name, setup, title):
    G, Rr = curves[(name, setup)]
    x = np.arange(G.shape[1])
    for A, col, lab in ((G, BLUE, "greedy"), (Rr, ORANGE, "random")):
        m, sd = A.mean(0), A.std(0)
        ax.plot(x, m, color=col, lw=2, marker="o", ms=4)
        ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.annotate(lab, (x[min(2, len(x) - 1)], m[min(2, len(x) - 1)]), xytext=(6, 6 if lab == "random" else -12),
                    textcoords="offset points", color="#191919", fontsize=9)
    floor = Rr[:, -1].mean()
    ax.axhline(floor, color="#999999", lw=1, ls="--")
    ax.text(x[-1], floor, f" pavimento 2^{floor:.2f}", va="bottom", ha="right", color="#666666", fontsize=8)
    ax.set_title(title, fontsize=10, color="#191919", loc="left")
    ax.set_xlabel("step (contenitori aggiunti)")
    ax.set_ylabel("log2(#soluzioni esatte)")
    ax.grid(axis="y", color="#eeeeee")


fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
panel(axes[0], "xor", "rq1", "XOR n=4, contenitori da 2 (rq1) — conteggio esatto, 200 seed")
panel(axes[1], "xor", "rq3", "XOR n=4, contenitori da 1-3 (rq3)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_xor_exact_greedy_vs_random.png")); plt.close(fig)

sel = ["xor", "and", "sum_eq", "asym", "weighted", "majority>=2"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=150)
for ax, nm in zip(axes.ravel(), sel):
    panel(ax, nm, "rq1", f"{nm}: {FORMULAS[nm][1]}")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_formulas_exact_rq1.png")); plt.close(fig)
print("ok")
