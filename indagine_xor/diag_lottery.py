"""
Diagnosi 5: lo XOR via DPL e' una "lotteria" di ottimizzazione?
Tutti i 16 mondi (quindi conteggio al minimo), varia solo il NUMERO di esempi e il seed.
Successo = test label acc > 0.9. Confronto con asym. Registro anche la curva di loss.
"""
import sys, os, numpy as np, pandas as pd, jax, optax
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rq_esatti"))
import train_dpl_select as T
from rs_exact import TASKS

Xtr, Ctr = T.load("train"); Xte, Cte = T.load("test")
rows = []
for task in ("xor", "asym"):
    fn = TASKS[task]; ytr, yte = fn(Ctr), fn(Cte)
    loss = T.make_loss(task, "disent")
    for n_ex in (250, 500, 1000, 2000):
        for iters in (1500, 6000):
            if task == "asym" and iters == 6000: continue
            for seed in range(8):
                idx = np.random.RandomState(seed).choice(len(Xtr), n_ex, replace=False)
                p = T.init(jax.random.PRNGKey(seed), "disent"); opt = optax.adam(2e-3); st = opt.init(p)
                @jax.jit
                def step(p, st, X, y):
                    l, g = jax.value_and_grad(loss)(p, X, y); u, st = opt.update(g, st, p)
                    return optax.apply_updates(p, u), st, l
                rng = np.random.RandomState(seed)
                for _ in range(iters):
                    i = idx[rng.randint(0, n_ex, 64)]; p, st, l = step(p, st, Xtr[i], ytr[i])
                Pte = (np.array(T.concept_probs(p, Xte, "disent")) > .5).astype(int)
                acc = float((fn(Pte) == yte).mean())
                rows.append(dict(task=task, n_examples=n_ex, iters=iters, seed=seed, test_acc=acc, success=int(acc > .9)))
            g = pd.DataFrame(rows); g = g[(g.task == task) & (g.n_examples == n_ex) & (g.iters == iters)]
            print(f"{task} esempi={n_ex:5d} iters={iters:5d}: successo {g.success.mean():.2f}  acc media {g.test_acc.mean():.3f}", flush=True)
pd.DataFrame(rows).to_csv("out_diag_lottery.csv", index=False)
