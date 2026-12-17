"""Valida exact_count contro count_rss originale (pyeda satisfy_all, esatto)."""
import sys, io, contextlib, itertools
import numpy as np
sys.path.insert(0, "../final_rsscount")
from countrss_module import ConfigurableXOR, count_rss as count_exact_pyeda
from exact_count import exact_count, xor_data

def onehot(gs):
    return np.array([[b for v in g for b in ([1, 0] if v == 0 else [0, 1])] for g in gs])

rng = np.random.RandomState(0)
for n, trials in ((3, 12), (4, 6)):
    gs, ys = xor_data(n)
    for t in range(trials):
        m = rng.randint(1, len(gs) + 1) if n == 3 else rng.randint(4, len(gs) + 1)
        idx = rng.choice(len(gs), m, replace=False)
        ds = ConfigurableXOR(n); ds.load_data(onehot(gs[idx]), ys[idx])
        with contextlib.redirect_stdout(io.StringIO()):
            c_py = count_exact_pyeda(ds)
        c_me = exact_count(gs[idx], ys[idx], n)
        print(f"n={n} m={m:2d} pyeda={c_py:6d} enum={c_me:6d} {'OK' if c_py == c_me else 'MISMATCH'}", flush=True)
