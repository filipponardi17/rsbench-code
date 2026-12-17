"""
Diagnosi 1: la rete DPL riesce a fittare i dati di TRAINING sullo XOR?
Confronto con un task identificabile (asym). Encoder per posizione (disent).
Misuro, a vari numeri di iterazioni: label acc sui mondi VISTI, loss, norma del gradiente all'init.
"""
import sys, os, numpy as np, pandas as pd, jax, jax.numpy as jnp, optax
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rq_esatti"))
import train_dpl_select as T
from rs_exact import TASKS

Xtr, Ctr = T.load("train"); Xte, Cte = T.load("test")
wtr = Ctr @ np.array([8, 4, 2, 1]); wte = Cte @ np.array([8, 4, 2, 1])
rows = []
for task in ("xor", "asym"):
    fn = TASKS[task]; ytr = fn(Ctr); yte = fn(Cte)
    loss = T.make_loss(task, "disent")
    # gradiente all'inizializzazione
    p0 = T.init(jax.random.PRNGKey(0), "disent")
    g = jax.grad(loss)(p0, Xtr[:256], ytr[:256])
    gn = float(np.sqrt(sum(float((v ** 2).sum()) for v in jax.tree_util.tree_leaves(g))))
    print(task, "norma gradiente all'init:", gn)
    for seen in ([0, 15, 5, 10, 3, 12], list(range(16))):   # 6 mondi (rango pieno) / tutti
        m = np.isin(wtr, seen)
        for iters in (800, 3000, 10000):
            for seed in range(4):
                p = T.init(jax.random.PRNGKey(seed), "disent")
                opt = optax.adam(2e-3); st = opt.init(p)
                step = jax.jit(lambda p, st, X, y: (lambda lg: (optax.apply_updates(p, opt.update(lg[1], st, p)[0]), opt.update(lg[1], st, p)[1], lg[0]))(jax.value_and_grad(loss)(p, X, y)))
                rng = np.random.RandomState(seed); Xs, ys = Xtr[m], ytr[m]
                for _ in range(iters):
                    i = rng.randint(0, len(Xs), 64); p, st, l = step(p, st, Xs[i], ys[i])
                Cp_tr = (np.array(T.concept_probs(p, Xs, "disent")) > .5).astype(int)
                Cp_te = (np.array(T.concept_probs(p, Xte, "disent")) > .5).astype(int)
                un = ~np.isin(wte, seen)
                rows.append(dict(task=task, n_seen=len(seen), iters=iters, seed=seed,
                                 train_label_acc=float((fn(Cp_tr) == ys).mean()),
                                 test_label_acc=float((fn(Cp_te) == yte).mean()),
                                 unseen_label_acc=float((fn(Cp_te)[un] == yte[un]).mean()) if un.any() else np.nan,
                                 final_loss=float(loss(p, Xs[:512], ys[:512]))))
                print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("out_diag_fit.csv", index=False)
