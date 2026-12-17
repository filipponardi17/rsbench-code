"""
Conteggio ESATTO dei reasoning shortcut (RS) per task su n concetti binari.

Tre modelli di conteggio, che corrispondono a tre architetture diverse:

  "ao"      : la formula A/O di countrss_module*.py (quella usata in rq1-rq6).
              Ogni concetto gt k -> UNA variabile predetta p_k (permutazioni ammesse)
              con una funzione f_k in {id, not, 0, 1}.  (4n)^n mappe.
              Corrisponde a un encoder "entangled a livello di variabile".
  "disent"  : encoder separato per posizione (CBMNoSharing): il concetto predetto k
              dipende solo dall'immagine k -> c_k = f_k(g_k), nessuna permutazione. 4^n mappe.
  "shared"  : encoder per cifra CONDIVISO tra le posizioni: c_k = f(g_k). 4 mappe.

Il conteggio include la mappa identita': #RS = count - 1.
Il conteggio dipende solo dall'INSIEME dei pattern visti (duplicati/cloni non contano).
"""
import itertools
import numpy as np

FUNCS = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=np.int8)  # id, not, const0, const1

# ------------------------------------------------------------------ task
TASKS = {
    "xor":    lambda C: C.sum(-1) % 2,
    "notxor": lambda C: 1 - C.sum(-1) % 2,          # = formula "alternativa" di rq*_alt
    "and":    lambda C: C.all(-1).astype(int),
    "or":     lambda C: C.any(-1).astype(int),
    "maj2":   lambda C: (C.sum(-1) >= 2).astype(int),
    "sum_eq": lambda C: (C[..., 0] + C[..., 1] == C[..., 2] + C[..., 3]).astype(int),
    "and_or": lambda C: ((C[..., 0] & C[..., 1]) | (C[..., 2] & C[..., 3])).astype(int),
    "asym":   lambda C: (C[..., 0] | (C[..., 1] & C[..., 2] & (1 - C[..., 3]))).astype(int),
}
TASK_DESCR = {
    "xor": "c1^c2^c3^c4", "notxor": "not xor = ((c1==c2)&(c3==c4))|((c1!=c2)&(c3!=c4))",
    "and": "c1&c2&c3&c4", "or": "c1|c2|c3|c4", "maj2": "c1+c2+c3+c4>=2",
    "sum_eq": "c1+c2==c3+c4", "and_or": "(c1&c2)|(c3&c4)", "asym": "c1|(c2&c3&~c4)",
}


def worlds(n):
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.int8)


class ExactCounter:
    """Precalcola, per ogni mondo, la maschera delle mappe consistenti; poi conta con AND."""

    def __init__(self, task, n=4, mode="ao"):
        self.task, self.n, self.mode = task, n, mode
        fn = TASKS[task]
        self.W = worlds(n)
        self.Y = fn(self.W).astype(int)
        if mode == "shared":
            F = np.arange(4)[:, None].repeat(n, 1)          # (4, n)
            P = np.tile(np.arange(n), (4, 1))
        elif mode == "disent":
            F = np.array(list(itertools.product(range(4), repeat=n)), dtype=np.int8)
            P = np.tile(np.arange(n), (len(F), 1))
        elif mode == "ao":
            Pp = np.array(list(itertools.product(range(n), repeat=n)), dtype=np.int8)
            Ff = np.array(list(itertools.product(range(4), repeat=n)), dtype=np.int8)
            P = np.repeat(Pp, len(Ff), 0); F = np.tile(Ff, (len(Pp), 1))
        else:
            raise ValueError(mode)
        self.F, self.P, self.M = F, P, len(F)
        self.masks = np.stack([self._mask(g, y, fn) for g, y in zip(self.W, self.Y)])
        self.floor = self.count(range(len(self.W)))

    def _mask(self, g, y, fn):
        M, n = self.M, self.n
        vals = FUNCS[self.F, g[None, :]]                     # bit prodotto da ogni concetto gt
        on0 = np.zeros((M, n), np.int16); on1 = np.zeros((M, n), np.int16)
        rows = np.arange(M)
        for k in range(n):
            np.add.at(on1, (rows, self.P[:, k]), vals[:, k])
            np.add.at(on0, (rows, self.P[:, k]), 1 - vals[:, k])
        ok = (((on0 > 0).astype(int) + (on1 > 0).astype(int)) == 1).all(1)  # OneHot
        C = (on1 > 0).astype(int)
        return ok & (fn(C) == y)

    def consistent(self, world_idx):
        m = np.ones(self.M, bool)
        for w in set(int(i) for i in world_idx):
            m &= self.masks[w]
        return m

    def count(self, world_idx):
        return int(self.consistent(world_idx).sum())

    def is_identity(self):
        """maschera della mappa identita' (per verifica)."""
        return (self.F == 0).all(1) & (self.P == np.arange(self.n)).all(1)


if __name__ == "__main__":
    for mode in ("ao", "disent", "shared"):
        for t in TASKS:
            c = ExactCounter(t, 4, mode)
            print(f"{mode:7s} {t:7s} vuoto={c.count([]):6d} pieno={c.floor:4d}")
