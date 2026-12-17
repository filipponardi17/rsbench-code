"""
Esperimento di soluzione per lo XOR.
Selezioni (setup rq1, contenitori da 2, conteggio disent esatto):
  greedy (minimizza il conteggio), random, anti-greedy (MASSIMIZZA il conteggio: controllo).
Training DPL con encoder per posizione, due inizializzazioni:
  plain  : init casuale (come prima)
  kmeans : ogni encoder pre-allenato a riprodurre un clustering k-means (k=2) NON
           supervisionato delle cifre di quella posizione (nessuna etichetta di concetto:
           il segno del cluster e' arbitrario). Poi fine-tuning DPL solo sull'etichetta.
  kmeans_or : come kmeans, ma il verso di ciascun cluster viene scelto tra le 16 combinazioni
           guardando solo le etichette y dei dati selezionati (serve per i task non simmetrici).
Metriche: label acc su test e sui mondi non visti, concept acc a meno delle 8 simmetrie
(negazioni di un numero pari di posizioni), conteggio allo step.
"""
import sys, os, itertools, argparse, numpy as np, pandas as pd, jax, jax.numpy as jnp, optax
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rq_esatti"))
import train_dpl_select as T
from rs_exact import TASKS, ExactCounter
from run_rq import make_containers, Packed

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="xor"); ap.add_argument("--runs", type=int, default=8)
ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--rq", default="rq1")
ap.add_argument("--inits", default="plain,kmeans"); ap.add_argument("--out", default=None)
a = ap.parse_args()
TASK = a.task
Xtr, Ctr = T.load("train"); Xte, Cte = T.load("test")
wtr = Ctr @ np.array([8, 4, 2, 1]); wte = Cte @ np.array([8, 4, 2, 1])
fn = TASKS[TASK]; ytr, yte = fn(Ctr), fn(Cte)
ctr = ExactCounter(TASK, 4, "disent"); pk = Packed(ctr)


# ---------------- k-means non supervisionato per posizione (su tutte le immagini di train, senza etichette)
def kmeans2(Z, seed=0, it=30):
    r = np.random.RandomState(seed); c = Z[r.choice(len(Z), 2, replace=False)]
    for _ in range(it):
        a_ = ((Z[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c = np.stack([Z[a_ == j].mean(0) for j in (0, 1)])
    return a_
D = np.array(T.digits(Xtr))                                    # (4,B,196)
KM = np.stack([kmeans2(D[k], seed=k) for k in range(4)], 1)    # (B,4) cluster id
pur = [max((KM[:, k] == Ctr[:, k]).mean(), (KM[:, k] != Ctr[:, k]).mean()) for k in range(4)]
print("purezza k-means per posizione (solo diagnostica, non usata):", np.round(pur, 3), flush=True)


def pretrain(p, seed, iters=300, target=None):
    Z = KM if target is None else target
    opt = optax.adam(2e-3); st = opt.init(p)
    def l(p, X, z):
        pc = jnp.clip(T.concept_probs(p, X, "disent"), 1e-6, 1 - 1e-6)
        return -jnp.mean(z * jnp.log(pc) + (1 - z) * jnp.log(1 - pc))
    @jax.jit
    def step(p, st, X, z):
        g = jax.grad(l)(p, X, z); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st
    r = np.random.RandomState(seed)
    for _ in range(iters):
        i = r.randint(0, len(Xtr), 64); p, st = step(p, st, Xtr[i], Z[i])
    return p


def orient(mask):
    """kmeans_or: sceglie il verso di ogni cluster (16 combinazioni) che spiega meglio le
    ETICHETTE y dei dati selezionati. Usa solo y, la stessa supervisione di DPL."""
    sc = [(fn(KM[mask] ^ np.array(f)) == ytr[mask]).mean() for f in itertools.product([0, 1], repeat=4)]
    f = np.array(list(itertools.product([0, 1], repeat=4))[int(np.argmax(sc))])
    return KM ^ f


def train(mask, seed, init_kind, iters=800):
    p = T.init(jax.random.PRNGKey(seed), "disent")
    if init_kind == "kmeans": p = pretrain(p, seed)
    if init_kind == "kmeans_or": p = pretrain(p, seed, target=orient(mask))
    loss = T.make_loss(TASK, "disent"); opt = optax.adam(2e-3); st = opt.init(p)
    @jax.jit
    def step(p, st, X, y):
        g = jax.grad(loss)(p, X, y); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st
    r = np.random.RandomState(seed); idx = np.flatnonzero(mask)
    for _ in range(iters):
        i = idx[r.randint(0, len(idx), 64)]; p, st = step(p, st, Xtr[i], ytr[i])
    return (np.array(T.concept_probs(p, Xte, "disent")) > .5).astype(int)


SYM = [np.array(f) for f in itertools.product([0, 1], repeat=4) if sum(f) % 2 == 0] if TASK in ("xor", "notxor") else [np.zeros(4, int)]


def select(conts, rng, mode):
    cm = [pk.cmask(c) for c in conts]; cur = pk.full.copy(); Tl = list(range(len(conts))); out = []
    while Tl:
        if mode == "random": j = rng.randint(len(Tl))
        else:
            sc = np.array([pk.pc(cur & cm[t]) for t in Tl])
            best = np.flatnonzero(sc == (sc.min() if mode == "greedy" else sc.max())); j = int(rng.choice(best))
        t = Tl.pop(j); cur &= cm[t]; out.append(conts[t])
    return out


rows = []
for run in range(1, a.runs + 1):
    conts = make_containers(a.rq, np.random.RandomState(10_000 * run + int(a.rq[2])))
    for mode in ("greedy", "random", "anti"):
        order = select(conts, np.random.RandomState(run + {"greedy": 0, "random": 777, "anti": 333}[mode]), mode)
        seen = []
        for k, c in enumerate(order[:8], start=1):
            seen += list(c); m = np.isin(wtr, seen); un = ~np.isin(wte, seen)
            for init_kind in a.inits.split(","):
                for s in range(a.seeds):
                    P = train(m, 100 * run + s, init_kind)
                    rows.append(dict(task=TASK, run=run, mode=mode, step=k, init=init_kind, seed=s,
                                     n_worlds=len(set(seen)), n_examples=int(m.sum()), count=ctr.count(seen),
                                     test_acc=float((fn(P) == yte).mean()),
                                     unseen_acc=float((fn(P)[un] == yte[un]).mean()) if un.any() else np.nan,
                                     concept_acc_sym=float(max(((P ^ f) == Cte).mean() for f in SYM))))
        print(f"run {run} {mode} fatto", flush=True)
    pd.DataFrame(rows).to_csv(a.out or f"out_fix_{TASK}.csv", index=False)
