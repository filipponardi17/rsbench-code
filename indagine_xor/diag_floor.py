"""
Diagnosi 2: allo step in cui il conteggio XOR e' al minimo (8), perche' la label acc
sui mondi non visti e' bassa? Per ogni training controllo:
  - label acc sui mondi VISTI (fit del training)
  - "purezza" di ogni encoder: per posizione k e cifra vera b, frazione di immagini
    mandate sul bit di maggioranza (1.0 = l'encoder e' una funzione del concetto)
  - la mappa per posizione stimata (id / not / const0 / const1)
"""
import sys, os, numpy as np, pandas as pd, jax, optax
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rq_esatti"))
import train_dpl_select as T
from rs_exact import TASKS, ExactCounter

Xtr, Ctr = T.load("train"); Xte, Cte = T.load("test")
wtr = Ctr @ np.array([8, 4, 2, 1]); wte = Cte @ np.array([8, 4, 2, 1])
fn = TASKS["xor"]; ytr, yte = fn(Ctr), fn(Cte)
runs = pd.read_csv("../rq_esatti/out/runs_xor_disent.csv", keep_default_na=False)
runs = runs[(runs.rq == "rq1") & (runs.method == "greedy")]
ctr = ExactCounter("xor", 4, "disent")
NAMES = {(0, 1): "id", (1, 0): "not", (0, 0): "c0", (1, 1): "c1"}
for run in (1, 2, 3):
    g = runs[runs.run == run].sort_values("step")
    seen = []
    for _, r in g.iterrows():
        if r.step == 0: continue
        seen += [int("".join(x.split(",")), 2) for x in r.added.split(";")]
        if r.step != 3: continue
        m = np.isin(wtr, seen)
        print(f"\nrun {run}: mondi visti {sorted(set(seen))} -> conteggio disent {ctr.count(seen)}")
        for seed in range(3):
            p = T.init(jax.random.PRNGKey(seed), "disent")
            loss = T.make_loss("xor", "disent"); opt = optax.adam(2e-3); st = opt.init(p)
            @jax.jit
            def step(p, st, X, y):
                l, gr = jax.value_and_grad(loss)(p, X, y); u, st = opt.update(gr, st, p)
                return optax.apply_updates(p, u), st
            rng = np.random.RandomState(seed)
            for _ in range(2000):
                i = rng.randint(0, m.sum(), 64); p, st = step(p, st, Xtr[m][i], ytr[m][i])
            Ctr_p = (np.array(T.concept_probs(p, Xtr[m], "disent")) > .5).astype(int)
            Cte_p = (np.array(T.concept_probs(p, Xte, "disent")) > .5).astype(int)
            un = ~np.isin(wte, seen)
            maps, pur = [], []
            for k in range(4):
                fk = []
                for b in (0, 1):
                    v = Cte_p[Cte[:, k] == b, k]; maj = int(v.mean() > .5); fk.append(maj)
                    pur.append(max(v.mean(), 1 - v.mean()))
                maps.append(NAMES[tuple(fk)])
            print(f"  seed {seed}: train label acc {(fn(Ctr_p)==ytr[m]).mean():.3f} | unseen label acc {(fn(Cte_p)[un]==yte[un]).mean():.3f}"
                  f" | mappe {maps} | purezza min {min(pur):.3f}")
