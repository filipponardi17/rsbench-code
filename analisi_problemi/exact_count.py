"""
Contatore ESATTO delle soluzioni della formula costruita da `count_rss`
(countrss_module*.py) per task XOR-like con variabili binarie.

La formula di count_rss ammette esattamente queste soluzioni:
  - ogni variabile ground-truth k sceglie UNA variabile predetta p_k
    (vincolo OneHot sulle colonne di O) -> n^n scelte
  - i due bit di k vengono mandati su bit di p_k (colonne di A OneHot)
    -> 4 funzioni f_k: {0,1} -> {0,1} (identita', negazione, costante 0, costante 1)
  - per ogni esempio: ogni variabile predetta deve avere esattamente un bit acceso
    (OneHot su cvec) e l'etichetta deve essere rispettata (k(cvec, y)).
Quindi lo spazio totale e' (4n)^n e lo possiamo enumerare in modo esatto
(n=4 -> 65 536, n=5 -> 3 200 000).

Il conteggio include la mappa identita' (il modello "corretto"): #RS = count - 1.
"""
import itertools
import math
import numpy as np

# f(g) per le 4 funzioni: indice -> (f(0), f(1))
FUNCS = np.array([[0, 1],   # identita'
                  [1, 0],   # negazione
                  [0, 0],   # costante 0 (collasso)
                  [1, 1]])  # costante 1 (collasso)


def all_maps(n):
    """Restituisce P (M,n) e F (M,n) con tutte le (4n)^n mappe."""
    P = np.array(list(itertools.product(range(n), repeat=n)), dtype=np.int8)
    Fi = np.array(list(itertools.product(range(4), repeat=n)), dtype=np.int8)
    P = np.repeat(P, len(Fi), axis=0)
    Fi = np.tile(Fi, (len(P) // len(Fi), 1))
    return P, Fi


_CACHE = {}


def _maps(n):
    if n not in _CACHE:
        _CACHE[n] = all_maps(n)
    return _CACHE[n]


def consistent_mask(gs, ys, n, label_fn=None):
    """
    gs: (m, n) pattern binari ground-truth, ys: (m,) etichette.
    label_fn(C) -> etichetta dai concetti predetti C (M, n) binari.
    Default: XOR (parita').
    Restituisce una maschera booleana (M,) delle mappe consistenti con TUTTI gli esempi.
    """
    P, Fi = _maps(n)
    M = len(P)
    ok = np.ones(M, dtype=bool)
    for g, y in zip(np.asarray(gs), np.asarray(ys)):
        # valore del bit predetto prodotto da ogni variabile gt k
        vals = FUNCS[Fi, g[None, :]]          # (M, n)
        on0 = np.zeros((M, n), dtype=np.int16)  # quante volte il bit 0 della var predetta e' acceso
        on1 = np.zeros((M, n), dtype=np.int16)
        rows = np.arange(M)
        for k in range(n):
            np.add.at(on1, (rows, P[:, k]), vals[:, k])
            np.add.at(on0, (rows, P[:, k]), 1 - vals[:, k])
        # OneHot su ogni variabile predetta: esattamente un bit acceso
        onehot = ((on0 > 0).astype(int) + (on1 > 0).astype(int)) == 1
        ok &= onehot.all(axis=1)
        C = (on1 > 0).astype(np.int8)       # concetti predetti
        pred = C.sum(axis=1) % 2 if label_fn is None else label_fn(C)
        ok &= (pred == y)
    return ok


def exact_count(gs, ys, n, label_fn=None):
    return int(consistent_mask(gs, ys, n, label_fn).sum())


def xor_data(n):
    gs = np.array(list(itertools.product([0, 1], repeat=n)))
    ys = gs.sum(axis=1) % 2
    return gs, ys


if __name__ == "__main__":
    for n in (2, 3, 4):
        gs, ys = xor_data(n)
        print(f"n={n}: vuoto={exact_count(gs[:0], ys[:0], n)}  "
              f"pieno={exact_count(gs, ys, n)}  "
              f"atteso n!*2^(n-1)={math.factorial(n) * 2 ** (n - 1)}")


# ---------------------------------------------------------------------------
# Versione veloce: ci sono solo 2^n pattern distinti, quindi precalcoliamo la
# maschera di consistenza di ciascun (pattern, etichetta) e facciamo l'AND.
# NB: questo dimostra anche che il conteggio dipende solo dall'INSIEME dei
# pattern visti: duplicati / cloni non cambiano nulla.
# ---------------------------------------------------------------------------
_MASKS = {}


def pattern_mask(g, y, n, label_fn=None, key=None):
    k = (n, tuple(int(x) for x in g), int(y), key)
    if k not in _MASKS:
        _MASKS[k] = consistent_mask(np.array([g]), np.array([y]), n, label_fn)
    return _MASKS[k]


def fast_count(gs, ys, n, label_fn=None, key=None):
    P, _ = _maps(n)
    m = np.ones(len(P), dtype=bool)
    for g, y in zip(gs, ys):
        m &= pattern_mask(g, y, n, label_fn, key)
    return int(m.sum())


def count_rss_exact(dataset, label_fn=None):
    """
    Drop-in per `count_rss(dataset)` di countrss_module*.py, per task binari
    (ConfigurableXOR, ConfigurableCustomFormula, ...): decodifica i gvecs one-hot
    ([1,0] -> 0, [0,1] -> 1) e conta in modo ESATTO e deterministico.
    label_fn: funzione C(M,n)->etichette che implementa dataset.k (default: XOR).
    Esempio in rq1.py:
        from exact_count import count_rss_exact as count_rss
    """
    n = dataset.n_variables
    if len(dataset.gvecs) == 0:
        return fast_count([], [], n)
    gv = np.asarray(dataset.gvecs).reshape(len(dataset.gvecs), -1)
    gs = gv[:, 1::2].astype(int)
    return fast_count(gs, np.asarray(dataset.ys).astype(int), n, label_fn,
                      key=None if label_fn is None else id(label_fn))
