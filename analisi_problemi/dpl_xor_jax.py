"""
Mini-esperimento DPL su MNIST-XOR (dati di rsseval/rss_OG/data/mnlogic), in JAX su CPU.
Scopo: capire se il conteggio RS (formula A/O) puo' predire cosa impara la rete.

Per ogni ordine di selezione (greedy / random, dai CSV rq3 dell'esperimento originale)
e per ogni step cumulativo, si allena da zero con la sola supervisione sull'etichetta XOR
(loss DPL: -log P(y) con P(dispari) = (1 - prod(1-2p_i))/2) e si misura sul test:
  - label acc, concept acc
  - concept acc sui mondi VISTI vs NON VISTI in training
  - "acc a meno di simmetria": max accuratezza su tutte le 192 mappe che preservano XOR
    (permutazioni + numero pari di negazioni) -> misura se la rete ha imparato UNO dei
    192 RS "inevitabili" oppure qualcosa che non e' una mappa per-variabile.
Due architetture:
  entangled : MLP sull'intera immagine 28x112 -> 4x2 logits (come la CNN in models/xordpl.py)
  disent    : stesso MLP condiviso su ognuna delle 4 cifre 28x28 (encoder per cifra)
"""
import os, glob, csv, itertools, time, sys
import numpy as np
import joblib
from PIL import Image
import jax, jax.numpy as jnp
import optax

DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "rsseval", "rss_OG", "data", "mnlogic"))
CSVDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "final_rsscount"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def load(split):
    X, C = [], []
    for p in sorted(glob.glob(os.path.join(DATA, split, "*.png"))):
        im = np.array(Image.open(p))[..., 0].astype(np.float32) / 255.0  # (28,112)
        X.append(im[::2, ::2])  # downsample a 14x56 per velocita'
        C.append(np.array(joblib.load(p[:-4] + ".joblib")["meta"]["concepts"], dtype=np.int32))
    X, C = np.stack(X), np.stack(C)
    return X, C, C.sum(1) % 2


def init(key, d_in, d_out, h=128):
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (d_in, h)) * np.sqrt(2 / d_in), "b1": jnp.zeros(h),
            "W2": jax.random.normal(k2, (h, d_out)) * np.sqrt(1 / h), "b2": jnp.zeros(d_out)}


def mlp(p, x):
    return jax.nn.relu(x @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]


def concept_probs(p, X, arch):
    B = X.shape[0]
    if arch == "entangled":
        logits = mlp(p, X.reshape(B, -1)).reshape(B, 4, 2)
    else:  # disent: 4 cifre 14x14, encoder condiviso
        digits = X.reshape(B, 14, 4, 14).transpose(0, 2, 1, 3).reshape(B * 4, 196)
        logits = mlp(p, digits).reshape(B, 4, 2)
    return jax.nn.softmax(logits, -1)[..., 1]  # P(c_i = 1)


def loss_fn(p, X, y, arch):
    pc = concept_probs(p, X, arch)
    p_odd = (1 - jnp.prod(1 - 2 * pc, axis=1)) / 2
    p_odd = jnp.clip(p_odd, 1e-6, 1 - 1e-6)
    return -jnp.mean(y * jnp.log(p_odd) + (1 - y) * jnp.log(1 - p_odd))


SYM = [(perm, flips) for perm in itertools.permutations(range(4))
       for flips in itertools.product([0, 1], repeat=4) if sum(flips) % 2 == 0]  # 24*8 = 192


def train_eval(Xtr, ytr, Xte, Cte, seen_worlds, arch, seed, epochs=40):
    key = jax.random.PRNGKey(seed)
    p = init(key, 14 * 56 if arch == "entangled" else 196, 8 if arch == "entangled" else 2)
    opt = optax.adam(1e-3); st = opt.init(p)

    @jax.jit
    def step(p, st, X, y):
        l, g = jax.value_and_grad(loss_fn)(p, X, y, arch)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l
    rng = np.random.RandomState(seed)
    bs = 64
    n_iter = max(300, epochs * int(np.ceil(len(Xtr) / bs)))  # minimo di iterazioni anche con pochi dati
    for it in range(n_iter):
        idx = rng.randint(0, len(Xtr), bs)
        p, st, l = step(p, st, Xtr[idx], ytr[idx])
    pc = np.array(concept_probs(p, Xte, arch))
    Cp = (pc > 0.5).astype(int)
    yte = Cte.sum(1) % 2
    w = Cte @ np.array([8, 4, 2, 1])
    seen = np.isin(w, list(seen_worlds))
    res = dict(label_acc=float(((Cp.sum(1) % 2) == yte).mean()),
               concept_acc=float((Cp == Cte).mean()),
               concept_acc_seen=float((Cp[seen] == Cte[seen]).mean()) if seen.any() else np.nan,
               concept_acc_unseen=float((Cp[~seen] == Cte[~seen]).mean()) if (~seen).any() else np.nan,
               label_acc_unseen=float((((Cp.sum(1) % 2) == yte)[~seen]).mean()) if (~seen).any() else np.nan)
    best = 0
    for perm, flips in SYM:
        mapped = (Cte[:, list(perm)] ^ np.array(flips))
        best = max(best, (Cp == mapped).mean())
    res["concept_acc_up_to_symmetry"] = float(best)
    return res


def parse(s):
    return [tuple(int(x) for x in p.split(",")) for p in s.split(";") if p.strip()]


if __name__ == "__main__":
    t0 = time.time()
    Xtr, Ctr, ytr = load("train"); Xte, Cte, yte = load("test")
    wtr = Ctr @ np.array([8, 4, 2, 1])
    print("caricati", Xtr.shape, Xte.shape, f"{time.time()-t0:.1f}s", flush=True)
    runs = [int(a) for a in sys.argv[1:]] or [1, 2, 3]
    rows = []
    for run in runs:
        with open(os.path.join(CSVDIR, f"rq3_output_selection_order{run}.csv")) as f:
            sel = list(csv.DictReader(f))
        for meth in ("greedy", "random"):
            seen = set()
            for k, r in enumerate(sel, start=1):
                for g in parse(r[f"selection_{meth}_patterns_expanded"]):
                    seen.add(g[0] * 8 + g[1] * 4 + g[2] * 2 + g[3])
                m = np.isin(wtr, list(seen))
                for arch in ("entangled", "disent"):
                    for s in range(2):
                        res = train_eval(Xtr[m], ytr[m], Xte, Cte, seen, arch, seed=100 * run + s)
                        row = dict(run=run, method=meth, step=k, n_worlds=len(seen), n_train=int(m.sum()),
                                   arch=arch, seed=s, **{a: round(b, 4) for a, b in res.items()})
                        rows.append(row)
                        print(row, flush=True)
    with open(os.path.join(OUT, "dpl_xor_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"tempo {time.time()-t0:.1f}s")
