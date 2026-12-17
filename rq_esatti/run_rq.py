"""
Versione corretta e ESATTA degli esperimenti rq1-rq6 di final_rsscount/.

Correzioni rispetto agli originali:
  - conteggio esatto (rs_exact.ExactCounter) invece di ApproxMC eps=0.8
  - greedy: pareggi spezzati a caso (prima: sempre il primo indice)
  - rq5: i pattern duplicati entrano davvero nei contenitori (prima: mai usati)
  - rq6 era una copia di rq5 -> non rieseguito
  - stesso numero di run per tutte le rq, piu' run (default 50), ogni run salvato
  - modello di conteggio selezionabile: ao (originale) / disent / shared

Setup (come gli originali):
  rq1: contenitori da 2 pattern            rq2: 16 pattern + 8 duplicati, contenitori da 2
  rq3: contenitori da 1-3 pattern          rq4: rq1 con ogni contenitore clonato 10 volte
  rq5: rq3 + 8 duplicati, clonati 10 volte
Output: out/runs_<task>_<mode>.csv (formato lungo) e out/summary.csv
"""
import argparse, csv, os, time
import numpy as np
from rs_exact import ExactCounter, TASKS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
MAX_STEPS = 50


def make_items(rq, rng, n_worlds=16, n_dup=8):
    """lista di 'item' = indici di mondi (con eventuali duplicati)."""
    items = list(range(n_worlds))
    if rq in ("rq2", "rq5"):
        items += list(rng.choice(n_worlds, n_dup, replace=False))
    return items


def make_containers(rq, rng):
    items = make_items(rq, rng)
    perm = list(rng.permutation(len(items)))
    conts = []
    if rq in ("rq1", "rq2", "rq4"):
        while perm:
            k = 2 if len(perm) >= 2 else 1
            conts.append([items[perm.pop()] for _ in range(k)])
    else:  # rq3, rq5: dimensioni 1-3
        while perm:
            k = min(rng.randint(1, 4), len(perm))
            conts.append([items[perm.pop()] for _ in range(k)])
    if rq in ("rq4", "rq5"):
        conts = [c for c in conts for _ in range(10)]
    return conts


class Packed:
    def __init__(self, counter):
        self.c = counter
        self.wm = np.packbits(counter.masks, axis=1)       # (16, M/8)
        self.full = np.packbits(np.ones(counter.M, bool))
        self.valid_bits = counter.M

    def cmask(self, cont):
        m = self.full.copy()
        for w in set(cont):
            m &= self.wm[w]
        return m

    @staticmethod
    def pc(m):
        return int(POP[m].sum())


def run_selection(pk, conts, rng, greedy):
    cm = [pk.cmask(c) for c in conts]
    cur = pk.full.copy()
    T = list(range(len(conts)))
    vals, chosen = [min(pk.pc(cur), pk.valid_bits)], []
    while T and len(chosen) < MAX_STEPS:
        if greedy:
            sc = np.array([pk.pc(cur & cm[t]) for t in T])
            best = np.flatnonzero(sc == sc.min())
            j = int(rng.choice(best))
        else:
            j = int(rng.randint(len(T)))
        t = T.pop(j)
        cur &= cm[t]
        chosen.append(t)
        vals.append(pk.pc(cur))
    return vals, [conts[t] for t in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="xor,notxor,and,or,maj2,sum_eq,and_or,asym")
    ap.add_argument("--modes", default="ao,disent")
    ap.add_argument("--rqs", default="rq1,rq2,rq3,rq4,rq5")
    ap.add_argument("--runs", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    summ_path = os.path.join(OUT, "summary.csv")
    summary = []
    for task in a.tasks.split(","):
        for mode in a.modes.split(","):
            t0 = time.time()
            ctr = ExactCounter(task, 4, mode)
            pk = Packed(ctr)
            long_rows = []
            for rq in a.rqs.split(","):
                G, R, firstG, firstR = [], [], [], []
                for run in range(1, a.runs + 1):
                    rng = np.random.RandomState(10_000 * run + int(rq[2]))
                    conts = make_containers(rq, rng)
                    vg, sg = run_selection(pk, conts, np.random.RandomState(run), True)
                    vr, sr = run_selection(pk, conts, np.random.RandomState(run + 777), False)
                    for meth, v, s in (("greedy", vg, sg), ("random", vr, sr)):
                        for k, c in enumerate(v):
                            long_rows.append(dict(rq=rq, run=run, method=meth, step=k, count=c,
                                                  added=";".join(",".join(map(str, ctr.W[w])) for w in s[k - 1]) if k else ""))
                    L = MAX_STEPS + 1
                    pad = lambda v: v + [v[-1]] * (L - len(v))
                    G.append(pad(vg)); R.append(pad(vr))
                G = np.log2(np.array(G, float)); R = np.log2(np.array(R, float))
                fl = np.log2(ctr.floor)
                stf = lambda A: (A <= fl + 1e-9).argmax(1)
                gap = (R - G)[:, :9].sum(1)  # area tra le curve sui primi 8 step (bit*step)
                bs = np.random.RandomState(0).choice(len(gap), (2000, len(gap)))
                lo, hi = np.percentile(gap[bs].mean(1), [2.5, 97.5])
                summary.append(dict(task=task, mode=mode, rq=rq, runs=a.runs,
                                    count_empty=ctr.count([]), floor=ctr.floor,
                                    steps_to_floor_greedy=round(stf(G).mean(), 2),
                                    steps_to_floor_random=round(stf(R).mean(), 2),
                                    area_gap_bits=round(gap.mean(), 2), gap_ci95=f"[{lo:.2f},{hi:.2f}]",
                                    frac_runs_greedy_strictly_better=round(float((gap > 1e-9).mean()), 2),
                                    frac_runs_greedy_worse_somewhere=round(float((G > R + 1e-9).any(1).mean()), 2)))
                print(summary[-1], flush=True)
            with open(os.path.join(OUT, f"runs_{task}_{mode}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(long_rows[0])); w.writeheader(); w.writerows(long_rows)
            print(f"  {task}/{mode} in {time.time()-t0:.1f}s", flush=True)
    with open(summ_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)


if __name__ == "__main__":
    main()
