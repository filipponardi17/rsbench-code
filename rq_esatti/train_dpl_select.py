"""
Esperimento finale: la selezione greedy (che minimizza il conteggio ESATTO dei RS)
porta a concetti appresi migliori della selezione random?

- Dati: immagini reali rsseval/rss_OG/data/mnlogic (4 cifre MNIST 0/1), etichette
  RICALCOLATE per ogni task dai concetti gt (stesse immagini, task diverso).
- Selezione: ordini greedy/random di run_rq.py (setup rq1, contenitori da 2 pattern,
  modello di conteggio "disent"), cosi' a ogni step entrambi hanno lo stesso # di mondi.
- Modello: DPL con encoder SEPARATO per posizione (come CBMNoSharing) -> lo spazio
  dei RS della rete coincide con il modello di conteggio "disent".
  Opzionale: encoder "entangled" (MLP sull'immagine intera) per confronto.
- Ogni step: training da zero con budget fisso di iterazioni (stesso calcolo per tutti).
- Metriche sul test (tutti i 16 mondi): label acc, concept acc, concept acc sui mondi
  non visti, e se la mappa appresa e' l'identita'.
"""
import os, glob, csv, sys, time, argparse
import numpy as np, pandas as pd, joblib
from PIL import Image
import jax, jax.numpy as jnp, optax
from rs_exact import ExactCounter, TASKS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "rsseval", "rss_OG", "data", "mnlogic"))
OUT = os.path.join(HERE, "out")


def load(split):
    X, C = [], []
    for p in sorted(glob.glob(os.path.join(DATA, split, "*.png"))):
        im = np.array(Image.open(p))[..., 0].astype(np.float32) / 255.0      # 28x112
        X.append(im[::2, ::2])                                                # 14x56
        C.append(np.array(joblib.load(p[:-4] + ".joblib")["meta"]["concepts"], dtype=np.int32))
    return np.stack(X), np.stack(C)


def digits(X):  # (B,14,56) -> (4,B,196)
    B = X.shape[0]
    return X.reshape(B, 14, 4, 14).transpose(2, 0, 1, 3).reshape(4, B, 196)


def init(key, arch, h=64):
    if arch == "disent":
        k1, k2 = jax.random.split(key)
        return {"W1": jax.random.normal(k1, (4, 196, h)) * np.sqrt(2 / 196), "b1": jnp.zeros((4, h)),
                "W2": jax.random.normal(k2, (4, h, 2)) * np.sqrt(1 / h), "b2": jnp.zeros((4, 2))}
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (784, 128)) * np.sqrt(2 / 784), "b1": jnp.zeros(128),
            "W2": jax.random.normal(k2, (128, 8)) * np.sqrt(1 / 128), "b2": jnp.zeros(8)}


def concept_probs(p, X, arch):
    if arch == "disent":
        D = digits(X)                                                         # (4,B,196)
        h = jax.nn.relu(jnp.einsum("kbd,kdh->kbh", D, p["W1"]) + p["b1"][:, None])
        lg = jnp.einsum("kbh,kho->kbo", h, p["W2"]) + p["b2"][:, None]        # (4,B,2)
        return jax.nn.softmax(lg, -1)[..., 1].T                               # (B,4)
    B = X.shape[0]
    lg = (jax.nn.relu(X.reshape(B, -1) @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]).reshape(B, 4, 2)
    return jax.nn.softmax(lg, -1)[..., 1]


W16 = np.array(np.meshgrid(*[[0, 1]] * 4, indexing="ij")).reshape(4, -1).T     # 16 mondi, ordine itertools


def make_loss(task, arch):
    ywq = jnp.array(TASKS[task](W16))                                         # etichetta di ogni mondo

    def world_probs(pc):  # (B,4) -> (B,16) prodotto indipendente (come DPL)
        P = jnp.ones((pc.shape[0], 1))
        for k in range(4):
            P = (P[:, :, None] * jnp.stack([1 - pc[:, k], pc[:, k]], -1)[:, None, :]).reshape(pc.shape[0], -1)
        return P

    def loss(p, X, y):
        pw = world_probs(concept_probs(p, X, arch))
        p1 = jnp.clip(pw @ ywq, 1e-6, 1 - 1e-6)
        return -jnp.mean(y * jnp.log(p1) + (1 - y) * jnp.log(1 - p1))
    return loss


def train_eval(Xtr, ytr, Xte, Cte, task, arch, seed, iters):
    loss = make_loss(task, arch)
    p = init(jax.random.PRNGKey(seed), arch)
    opt = optax.adam(2e-3); st = opt.init(p)

    @jax.jit
    def step(p, st, X, y):
        l, g = jax.value_and_grad(loss)(p, X, y)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st
    rng = np.random.RandomState(seed)
    for _ in range(iters):
        i = rng.randint(0, len(Xtr), 64)
        p, st = step(p, st, Xtr[i], ytr[i])
    Cp = (np.array(concept_probs(p, Xte, arch)) > 0.5).astype(int)
    return Cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="xor,and,maj2,asym")
    ap.add_argument("--arch", default="disent")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--rq", default="rq1")
    a = ap.parse_args()
    Xtr, Ctr = load("train"); Xte, Cte = load("test")
    widx = lambda C: C @ np.array([8, 4, 2, 1])
    wtr, wte = widx(Ctr), widx(Cte)
    out_path = os.path.join(OUT, f"train_{a.arch}.csv")
    rows = []
    t0 = time.time()
    for task in a.tasks.split(","):
        fn = TASKS[task]
        ytr, yte = fn(Ctr), fn(Cte)
        ctr = ExactCounter(task, 4, "disent")
        runs = pd.read_csv(os.path.join(OUT, f"runs_{task}_disent.csv"), keep_default_na=False)
        runs = runs[runs.rq == a.rq]
        for run in range(1, a.runs + 1):
            for meth in ("greedy", "random"):
                g = runs[(runs.run == run) & (runs.method == meth)].sort_values("step")
                seen = []
                for _, r in g.iterrows():
                    if r.step == 0:
                        continue
                    seen += [int("".join(x.split(",")), 2) for x in r.added.split(";")]
                    m = np.isin(wtr, seen)
                    unseen_te = ~np.isin(wte, seen)
                    for s in range(a.seeds):
                        Cp = train_eval(Xtr[m], ytr[m], Xte, Cte, task, a.arch, 1000 * run + s, a.iters)
                        yp = fn(Cp)
                        # mappa per posizione stimata sul test: f_k(b) = bit predetto di maggioranza
                        ident = all(np.mean(Cp[Cte[:, k] == b, k] == b) > 0.5 for k in range(4) for b in (0, 1))
                        rows.append(dict(task=task, arch=a.arch, run=run, method=meth, step=int(r.step),
                                         n_worlds=len(set(seen)), count_disent=int(r["count"]), seed=s,
                                         label_acc=float((yp == yte).mean()),
                                         concept_acc=float((Cp == Cte).mean()),
                                         concept_acc_unseen=float((Cp[unseen_te] == Cte[unseen_te]).mean()) if unseen_te.any() else np.nan,
                                         label_acc_unseen=float((yp[unseen_te] == yte[unseen_te]).mean()) if unseen_te.any() else np.nan,
                                         learned_identity=int(ident)))
                print(f"{task} run{run} {meth} fatto ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
    pd.DataFrame(rows).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
