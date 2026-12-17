"""
Diagnosi 4: cosa predice davvero il successo del training sullo XOR?
Per molti sottoinsiemi casuali di mondi (con conteggio al minimo e non), alleno e misuro
la label acc sui mondi non visti. Candidati predittori:
  - conteggio disent dei RS (quello usato finora)
  - "correlazione spuria": max_k |corr(y, c_k)| nei mondi visti (lo XOR vero ha corr = 0
    con ogni singolo concetto; su un sottoinsieme puo' non essere cosi')
  - numero di mondi visti
Controllo extra: tutti i 16 mondi ma con pochi esempi (stesso # di esempi di 6 mondi).
"""
import sys, os, itertools, numpy as np, pandas as pd, jax, optax
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rq_esatti"))
import train_dpl_select as T
from rs_exact import TASKS, ExactCounter, worlds

Xtr, Ctr = T.load("train"); Xte, Cte = T.load("test")
wtr = Ctr @ np.array([8, 4, 2, 1]); wte = Cte @ np.array([8, 4, 2, 1])
fn = TASKS["xor"]; ytr, yte = fn(Ctr), fn(Cte)
W = worlds(4); Y = fn(W)
ctr = ExactCounter("xor", 4, "disent")


def spurious(seen):
    s = sorted(set(seen)); Cs, ys = W[s].astype(float), Y[s].astype(float)
    if ys.std() == 0: return 1.0
    return max(abs(np.corrcoef(Cs[:, k], ys)[0, 1]) if Cs[:, k].std() > 0 else 1.0 for k in range(4))


def train(mask, seed, iters=1500):
    loss = T.make_loss("xor", "disent"); p = T.init(jax.random.PRNGKey(seed), "disent")
    opt = optax.adam(2e-3); st = opt.init(p)
    @jax.jit
    def step(p, st, X, y):
        g = jax.grad(loss)(p, X, y); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st
    rng = np.random.RandomState(seed); idx = np.flatnonzero(mask)
    for _ in range(iters):
        i = idx[rng.randint(0, len(idx), 64)]; p, st = step(p, st, Xtr[i], ytr[i])
    return (np.array(T.concept_probs(p, Xte, "disent")) > .5).astype(int)


rows = []
rng = np.random.RandomState(0)
for n in (4, 6, 8, 10, 12, 14):
    for rep in range(8):
        seen = list(rng.choice(16, n, replace=False))
        m = np.isin(wtr, seen); un = ~np.isin(wte, seen)
        for seed in range(2):
            Pte = train(m, seed)
            rows.append(dict(kind="subset", n_worlds=n, seen=" ".join(map(str, sorted(seen))), seed=seed,
                             count=ctr.count(seen), spurious_corr=round(spurious(seen), 3),
                             unseen_acc=float((fn(Pte)[un] == yte[un]).mean()),
                             test_acc=float((fn(Pte) == yte).mean())))
        print(rows[-1], flush=True)
# controllo: tutti i 16 mondi ma solo 750 esempi
for seed in range(3):
    sub = np.zeros(len(wtr), bool); sub[np.random.RandomState(seed).choice(len(wtr), 750, replace=False)] = True
    Pte = train(sub, seed)
    rows.append(dict(kind="16mondi_750esempi", n_worlds=16, seen="all", seed=seed, count=8, spurious_corr=0.0,
                     unseen_acc=np.nan, test_acc=float((fn(Pte) == yte).mean())))
    print(rows[-1], flush=True)
d = pd.DataFrame(rows); d.to_csv("out_diag_corr.csv", index=False)
s = d[d.kind == "subset"]
print("\ncorr(unseen_acc, log2 count)   =", round(np.corrcoef(s.unseen_acc, np.log2(s["count"]))[0, 1], 3))
print("corr(unseen_acc, spurious_corr) =", round(np.corrcoef(s.unseen_acc, s.spurious_corr)[0, 1], 3))
print("corr(unseen_acc, n_worlds)      =", round(np.corrcoef(s.unseen_acc, s.n_worlds)[0, 1], 3))
print(s.groupby(s["count"] == 8).unseen_acc.describe())
print(s.groupby(pd.cut(s.spurious_corr, [-.01, .05, .3, .6, 1.01])).unseen_acc.agg(["mean", "count"]))
