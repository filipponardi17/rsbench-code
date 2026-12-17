"""
Diagnosi 3: la rete risolve lo XOR "memorizzando immagine per immagine"?
 (a) le immagini MNIST si ripetono nel dataset?
 (b) purezza degli encoder sulle immagini di TRAINING vs TEST
 (c) se l'encoder non puo' memorizzare (lineare, o MLP con forte weight decay),
     al minimo del conteggio la label acc sui mondi non visti torna ~1?
"""
import sys, os, hashlib, numpy as np, jax, jax.numpy as jnp, optax
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rq_esatti"))
import train_dpl_select as T
from rs_exact import TASKS

Xtr, Ctr = T.load("train"); Xte, Cte = T.load("test")
# (a) duplicati: hash di ogni cifra 14x14
D = T.digits(Xtr)  # (4,B,196)
h = [hashlib.md5(np.round(d, 3).tobytes()).hexdigest() for k in range(4) for d in D[k]]
print(f"(a) cifre nel training: {len(h)}, distinte: {len(set(h))}")

wtr = Ctr @ np.array([8, 4, 2, 1]); wte = Cte @ np.array([8, 4, 2, 1])
fn = TASKS["xor"]; ytr, yte = fn(Ctr), fn(Cte)


def init_lin(key):
    return {"W": jax.random.normal(key, (4, 196, 2)) * 0.01, "b": jnp.zeros((4, 2))}


def cp_lin(p, X):
    lg = jnp.einsum("kbd,kdo->kbo", T.digits(X), p["W"]) + p["b"][:, None]
    return jax.nn.softmax(lg, -1)[..., 1].T


def run(seen, kind, seed, iters=2000, wd=0.0):
    m = np.isin(wtr, seen)
    if kind == "linear":
        p = init_lin(jax.random.PRNGKey(seed)); cp = cp_lin
    else:
        p = T.init(jax.random.PRNGKey(seed), "disent"); cp = lambda p, X: T.concept_probs(p, X, "disent")
    ywq = jnp.array(fn(T.W16))

    def loss(p, X, y):
        pc = cp(p, X); P = jnp.ones((pc.shape[0], 1))
        for k in range(4):
            P = (P[:, :, None] * jnp.stack([1 - pc[:, k], pc[:, k]], -1)[:, None, :]).reshape(pc.shape[0], -1)
        p1 = jnp.clip(P @ ywq, 1e-6, 1 - 1e-6)
        return -jnp.mean(y * jnp.log(p1) + (1 - y) * jnp.log(1 - p1))
    opt = optax.adamw(2e-3, weight_decay=wd) if wd else optax.adam(2e-3); st = opt.init(p)

    @jax.jit
    def step(p, st, X, y):
        g = jax.grad(loss)(p, X, y); u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st
    rng = np.random.RandomState(seed)
    for _ in range(iters):
        i = rng.randint(0, m.sum(), 64); p, st = step(p, st, Xtr[m][i], ytr[m][i])
    Ptr = (np.array(cp(p, Xtr[m])) > .5).astype(int); Pte = (np.array(cp(p, Xte)) > .5).astype(int)
    pur = lambda Cp, C: min(max((Cp[C[:, k] == b, k]).mean(), 1 - (Cp[C[:, k] == b, k]).mean()) for k in range(4) for b in (0, 1) if (C[:, k] == b).any())
    un = ~np.isin(wte, seen)
    return dict(train_acc=(fn(Ptr) == ytr[m]).mean(), pur_train=pur(Ptr, Ctr[m]), pur_test=pur(Pte, Cte),
                unseen_acc=(fn(Pte)[un] == yte[un]).mean(), test_acc=(fn(Pte) == yte).mean())


for seen in ([0, 2, 7, 8, 11, 15], [4, 5, 9, 10, 14, 15], [0, 1, 7, 8, 11, 13]):
    print("\nmondi visti", seen, "(conteggio disent = 8, minimo)")
    for kind, wd in (("mlp", 0.0), ("mlp", 0.1), ("linear", 0.0)):
        rs = [run(seen, kind, s, wd=wd) for s in range(3)]
        avg = {k: np.mean([r[k] for r in rs]) for k in rs[0]}
        print(f"  {kind:6s} wd={wd:<4}: " + " ".join(f"{k}={v:.3f}" for k, v in avg.items()), flush=True)
