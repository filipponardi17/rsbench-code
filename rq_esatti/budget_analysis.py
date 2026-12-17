"""
Confronto equo greedy vs random: quanti ESEMPI (pattern, con molteplicita') e quanti
mondi DISTINTI servono per arrivare al minimo, invece di quanti step.
In rq3/rq5 il greedy puo' preferire contenitori piu' grandi -> confronto per step distorto.
Output: out/budget_summary.csv
"""
import glob, os
import numpy as np, pandas as pd
rows = []
for f in sorted(glob.glob("out/runs_*.csv")):
    task, mode = os.path.basename(f)[5:-4].rsplit("_", 1)
    d = pd.read_csv(f, keep_default_na=False)
    d["n_added"] = d.added.apply(lambda s: 0 if s == "" else s.count(";") + 1)
    for (rq, meth, run), g in d.groupby(["rq", "method", "run"]):
        g = g.sort_values("step")
        floor = g["count"].min()
        k = int(np.argmax(g["count"].values == floor))
        added = g.added.values[1:k + 1]
        pats = [p for s in added for p in s.split(";") if p]
        rows.append(dict(task=task, mode=mode, rq=rq, method=meth, run=run, steps=k,
                         examples=len(pats), distinct=len(set(pats)),
                         size_first_container=g.n_added.values[1]))
r = pd.DataFrame(rows)
s = r.groupby(["task", "mode", "rq", "method"])[["steps", "examples", "distinct", "size_first_container"]].mean().round(2).unstack("method")
s.columns = [f"{a}_{b}" for a, b in s.columns]
s.to_csv("out/budget_summary.csv")
pd.set_option("display.width", 250)
print(s[[c for c in s.columns if c.startswith(("examples", "distinct", "size_first"))]].to_string())
