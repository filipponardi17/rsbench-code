"""
Ricalcola in modo ESATTO i conteggi RS per tutti i CSV salvati negli esperimenti
(ricostruendo il dataset cumulativo dai file *selection_order*.csv) e li confronta
con i valori ApproxMC salvati nei file *rs_values*.csv.
Output: analisi_problemi/out/recount_summary.csv e recount_detail.csv
"""
import csv, glob, os, re, sys
import numpy as np
from exact_count import fast_count

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

def parse(s):
    s = s.strip()
    return [] if not s else [[int(x) for x in p.split(",")] for p in s.split(";") if p.strip()]

def label(g, alt):
    if alt:  # formula "alternativa": ((c1==c2)&(c3==c4)) | ((c1!=c2)&(c3!=c4))
        return int((g[0] == g[1] and g[2] == g[3]) or (g[0] != g[1] and g[2] != g[3]))
    return int(sum(g) % 2)

def alt_fn(C):
    return (((C[:, 0] == C[:, 1]) & (C[:, 2] == C[:, 3])) |
            ((C[:, 0] != C[:, 1]) & (C[:, 2] != C[:, 3]))).astype(int)

pairs = []
for sel in glob.glob(os.path.join(ROOT, "**", "*selection_order*.csv"), recursive=True):
    if "analisi_problemi" in sel or "OLD" in sel:
        continue
    d, b = os.path.split(sel)
    cand = [c for c in (b.replace("new_output_selection_order", "output_rs_values"),
                        b.replace("selection_order", "rs_values")) if c != b]
    rs = next((os.path.join(d, c) for c in cand if os.path.exists(os.path.join(d, c))), None)
    if rs:
        pairs.append((sel, rs))
pairs.sort()

detail_rows, summary_rows = [], []
for sel, rs in pairs:
    with open(sel) as f:
        srows = list(csv.DictReader(f))
    with open(rs) as f:
        rrows = list(csv.DictReader(f))
    if not srows or "selection_random_patterns_expanded" not in srows[0]:
        continue
    alt = "_alt_" in os.path.basename(sel)
    n = len(parse(srows[0]["selection_random_patterns_expanded"] or srows[0]["selection_greedy_patterns_expanded"])[0])
    rel = os.path.relpath(sel, ROOT)
    stats = {}
    for meth in ("random", "greedy"):
        col = f"selection_{meth}_patterns_expanded"
        cum = []
        exact = [fast_count([], [], n)]
        for r in srows:
            cum += parse(r[col])
            gs = np.array(cum)
            ys = np.array([label(g, alt) for g in cum])
            exact.append(fast_count(gs, ys, n, alt_fn if alt else None, key="alt" if alt else None))
        # allineo per numero di step (alcuni file non hanno lo step 0 = dataset vuoto)
        steps = [int(r["step"]) for r in rrows if int(r["step"]) < len(exact)]
        approx = [float(r[f"rs_{meth}"]) for r in rrows if int(r["step"]) < len(exact)]
        exact = [exact[s] for s in steps]
        a, e = np.array(approx), np.array(exact, float)
        relerr = (a - e) / e
        nonmono = int(np.sum(np.diff(a) > 0))
        stats[meth] = (a, e)
        for i, (x, y) in enumerate(zip(a, e)):
            detail_rows.append(dict(file=rel, method=meth, step=steps[i], approx=int(x), exact=int(y),
                                    rel_err=round((x - y) / y, 4)))
        summary_rows.append(dict(
            file=rel, n_vars=n, method=meth, steps=len(a) - 1,
            max_abs_rel_err=round(float(np.max(np.abs(relerr))), 3),
            mean_abs_rel_err=round(float(np.mean(np.abs(relerr))), 3),
            approx_increases=nonmono,                     # impossibile con conteggio esatto
            approx_below_exact_floor=int(np.sum(a < e.min())),
            exact_final=int(e[-1]), approx_final=int(a[-1]),
            exact_first_step_at_floor=steps[int(np.argmax(e == e.min()))],
        ))
    # greedy vs random esatto: chi "vince" davvero?
    ar, er = stats["random"]; ag, eg = stats["greedy"]
    m = min(len(er), len(eg))
    summary_rows[-1]["exact_greedy_le_random_all_steps"] = bool(np.all(eg[:m] <= er[:m]))
    summary_rows[-1]["approx_greedy_le_random_all_steps"] = bool(np.all(ag[:m] <= ar[:m]))
    print(f"{rel:70s} n={n} steps={len(srows)} done", flush=True)

for name, rows in (("recount_detail.csv", detail_rows), ("recount_summary.csv", summary_rows)):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("scritti", OUT)
