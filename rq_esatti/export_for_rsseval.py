"""
Esporta gli ordini di selezione ESATTI nello stesso formato dei CSV originali
(step, selection_random_patterns_expanded, selection_greedy_patterns_expanded e
step, rs_random, rs_greedy), cosi' rsseval/rss_OG puo' leggerli senza modifiche
(basta puntare il percorso del CSV a questa cartella).
Uso: python export_for_rsseval.py [task ...]   -> csv_rsseval/<task>_<mode>/<rq>_output_*{run}.csv
"""
import os, sys
import pandas as pd
tasks = sys.argv[1:] or ["xor", "and", "maj2", "asym"]
for task in tasks:
    for mode in ("disent", "ao"):
        d = pd.read_csv(f"out/runs_{task}_{mode}.csv", keep_default_na=False)
        od = f"csv_rsseval/{task}_{mode}"; os.makedirs(od, exist_ok=True)
        for rq in ("rq1", "rq3"):
            for run in range(1, 11):
                g = d[(d.rq == rq) & (d.run == run)]
                G = g[g.method == "greedy"].sort_values("step"); R = g[g.method == "random"].sort_values("step")
                n = min(len(G), len(R))
                pd.DataFrame({"step": range(n), "rs_random": R["count"].values[:n], "rs_greedy": G["count"].values[:n]}) \
                  .to_csv(f"{od}/{rq}_output_rs_values{run}.csv", index=False)
                pd.DataFrame({"step": range(1, n), "selection_random_patterns_expanded": R.added.values[1:n],
                              "selection_greedy_patterns_expanded": G.added.values[1:n]}) \
                  .to_csv(f"{od}/{rq}_output_selection_order{run}.csv", index=False)
print("ok")
