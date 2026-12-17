# Conclusione: perché non funzionava e come farlo funzionare

Questo documento segue [`analisi_problemi/ANALISI_PROBLEMI.md`](../analisi_problemi/ANALISI_PROBLEMI.md), dove sono descritti tutti i problemi. Qui ho rifatto gli esperimenti in modo corretto e ho verificato con un training se la selezione greedy porta davvero a concetti migliori.

## La risposta in tre righe

**L'idea funziona.** Scegliere i dati in modo da minimizzare il numero di reasoning shortcut porta la rete a imparare i concetti giusti molto prima della scelta casuale. Nel tuo setup però non poteva emergere, per tre motivi:

1. **Il task.** Lo XOR ha shortcut che nessun dato può eliminare.
2. **Il contatore.** ApproxMC con ε=0.8 è troppo rumoroso per vedere differenze così piccole.
3. **L'architettura.** La CNN entangled di `XORDPL` non corrisponde al modello che usi per contare.

Correggendo questi tre punti, il conteggio predice la concept accuracy con correlazione **−0.94**. Il greedy arriva a concetti corretti (concept acc ≥ 0.97) con circa **8 esempi invece di 14–16**.

---

## 1. Cosa ho rifatto

`run_rq.py` ripete rq1–rq5 di `final_rsscount/` con queste correzioni:

| Prima | Ora |
|---|---|
| ApproxMC ε=0.8 (rumore fino al 12%, valori impossibili) | conteggio **esatto** (`rs_exact.py`) |
| greedy: nei pareggi sceglie sempre il primo indice | pareggi spezzati a caso |
| rq5/rq6: i duplicati non entrano mai nei contenitori | i duplicati entrano davvero (rq6 era identico a rq5) |
| 9–10 run, nessun intervallo di confidenza | **50 run**, IC al 95% (bootstrap) |
| solo XOR (e la sua negazione) | 8 task: xor, notxor, and, or, maj2, sum_eq, and_or, asym |
| un solo modello di conteggio (A/O, con permutazioni) | `ao` (originale), `disent` (un encoder per posizione), `shared` (encoder condiviso) |

Il modello di conteggio deve corrispondere all'architettura, perché decide quali shortcut la rete può davvero implementare:

| task | `ao` (formula originale) | `disent` (come `CBMNoSharing`) | `shared` |
|---|---|---|---|
| xor / notxor | 192 | **8** | 2 |
| sum_eq (tipo MNMath) | 48 | **2** | 2 |
| and, or, maj2, and_or, asym | 24 / 8 / 6 | **1** (identificabile) | 1 |

I numeri sono il conteggio esatto con tutti i 16 mondi visti (il "minimo"). Con encoder separati per posizione, **lo XOR resta con 8 soluzioni anche con tutti i dati** (identità più negazioni di un numero pari di concetti). Invece AND, OR, maggioranza e `asym` diventano **completamente identificabili**: resta una sola soluzione, quella corretta.

## 2. Esperimenti di conteggio corretti (50 run per configurazione)

![rq xor](out/fig_rq_xor_ao.png)

**XOR (il tuo caso).** In rq1, rq2 e rq4 greedy e random sono praticamente uguali: arrivano al minimo in 3.0 contro 3.2–3.7 step. In rq3 e rq5 il greedy sembra migliore, ma è un effetto della dimensione dei contenitori: sceglie quelli più grandi (2.9–3.0 pattern al primo step, contro 1.8–2.1 del random). **A parità di numero di esempi** la differenza quasi sparisce: 5.5 contro 6.1 esempi per arrivare al minimo (`out/budget_summary.csv`).

![task](out/fig_rq1_tasks_disent.png)
![budget](out/fig_budget_rq1.png)

**Con task identificabili il greedy vince nettamente.** Esempi necessari per eliminare tutti i reasoning shortcut (rq1):

- **and**: 8.7 contro 15.0
- **asym**: 7.7 contro 14.3
- **maj2**: 6.1 contro 9.8
- **xor**: 6.0 contro 6.3

Il greedy è migliore in modo stretto nel 96–100% dei run, e mai peggiore. Con cloni e duplicati (rq4, rq5) il random spreca step a ripescare pattern già visti, mentre il greedy no. Per esempio su `and` in rq5 il random arriva al minimo in 19.1 step, il greedy in 4.0. Tutti i numeri sono in `out/summary.csv`.

## 3. Il test decisivo: il conteggio predice cosa impara la rete?

`train_dpl_select.py` usa le **immagini MNIST reali** di `rsseval/rss_OG/data/mnlogic`. Le etichette sono ricalcolate per ogni task a partire dai concetti veri: le immagini sono le stesse, cambia solo il task. Per ogni step degli ordini greedy e random (rq1, conteggio `disent`) alleno un modello DPL da zero:

- loss solo sull'etichetta;
- stesso numero di iterazioni per tutti, così il calcolo è uguale;
- 5 run × 2 seed;
- valutazione sui 16 mondi del test.

In tutto sono 800 training con encoder separato per posizione (come `CBMNoSharing`) e 192 con encoder entangled.

![training](out/fig_train_concept_acc.png)

| task (encoder disent) | concept acc media, greedy | concept acc media, random | step in cui si arriva a ≥ 0.97 (greedy / random) |
|---|---|---|---|
| **and** | **0.93** | 0.79 | 4 / 8 |
| **asym** | **0.91** | 0.79 | 4 / 7 |
| **maj2** | **0.94** | 0.85 | 4 / 5 |
| sum_eq | 0.42 | 0.41 | mai (minimo = 2) |
| xor | 0.48 | 0.47 | mai (minimo = 8) |

![count vs acc](out/fig_train_count_vs_acc.png)

- **Task identificabili + encoder per posizione.** Il numero di soluzioni allo step predice quasi perfettamente la concept accuracy: **correlazione −0.94** (−0.95 su and, −0.91 su asym, −0.96 su maj2). Quando il conteggio arriva a 1, la rete impara la mappa identità in 230 training su 230 (concept acc ≥ 0.995). Con conteggio > 1 succede solo nel 19% dei casi. Il greedy ci arriva prima, quindi ottiene concetti migliori con meno dati. **È esattamente l'ipotesi della tua domanda di ricerca, confermata.**
- **XOR e sum_eq.** ~~Il conteggio si ferma a 8 o a 2, quindi la rete sceglie una delle soluzioni equivalenti più o meno a caso.~~ **Corretto dopo l'indagine in [`indagine_xor/`](../indagine_xor/README.md):** la concept acc ~0.47 era misurata senza tenere conto delle 8 simmetrie, e soprattutto il training DPL sullo XOR fallisce quasi sempre (gradiente ∏(1−2pᵢ) ≈ 0 all'inizio, la rete memorizza). Con pre-training k-means degli encoder il conteggio predice l'accuratezza anche sullo XOR (correlazione −0.83) e il greedy batte il random (step 2: 0.92 contro 0.69).
- **Encoder entangled** (come la `CNN()` di `XORDPL`). Anche su `asym`, che è identificabile, la label acc arriva a 0.99 ma la concept acc resta intorno a 0.65–0.70 e la mappa corretta non viene quasi mai appresa. Il conteggio per variabile non descrive questa rete, che può usare shortcut "per mondo" che la formula non conta.

## 4. Conclusione

> **Il metodo greedy basato sul conteggio dei RS funziona, ma solo se (a) il task ha RS eliminabili dai dati, (b) il conteggio è esatto o comunque molto preciso, e (c) il modello di conteggio descrive gli shortcut che l'architettura può davvero implementare.** Nei tuoi esperimenti mancavano tutte e tre le condizioni: XOR con 192 shortcut inevitabili, ApproxMC con ε=0.8, CNN entangled contro un conteggio per variabile. Per questo greedy e random sembravano uguali, o diversi solo per rumore. Dove le tre condizioni valgono, il greedy porta a concetti corretti con circa il 40–50% di esempi in meno del random, e il conteggio predice la concept accuracy con correlazione −0.94.

> **Aggiornamento (indagine_xor):** sullo XOR la condizione mancante era una quarta, **(d) l'ottimizzazione deve riuscire a trovare le soluzioni che il conteggio ammette**. Senza pre-training DPL impara la parità solo per fortuna (12–88% dei seed a seconda del numero di esempi), quindi la differenza di conteggio tra greedy e random spariva nel rumore. Con encoder pre-allenati con k-means (verso dei cluster scelto sulle etichette) lo XOR si comporta come gli altri task. Dettagli in [`indagine_xor/README.md`](../indagine_xor/README.md).

## 5. Come rifarlo con la tua pipeline `rsseval` (sul server con GPU)

Gli ordini di selezione corretti sono già esportati nel formato dei tuoi CSV, in `csv_rsseval/<task>_<modo>/rq1_output_selection_order{run}.csv` (e rq3). Ecco cosa cambiare. **Attenzione: queste modifiche non sono testate qui, perché in questo ambiente non c'è PyTorch.** I risultati sopra vengono da una reimplementazione in JAX.

1. **Percorso del CSV**: `rsseval/rss_OG/main.py:184` e `rsseval/rss_OG/datasets/xor.py:134`. Va reso un argomento (per esempio `--sel_csv`) e puntato a `rq_esatti/csv_rsseval/asym_disent/rq1_output_selection_order{run}.csv`.
2. **Encoder**: `models/xordpl.py:106` usa sempre `encoder=CNN()`, che è entangled. Va usato l'encoder passato da `get_backbone()` (`CBMNoSharing(num_images=4, nout=2)`). Prima però l'immagine 28×112 va divisa in 4 cifre (`x.split(28, dim=-1)`), perché `CBMNoSharing.forward` fa `zip` sul primo asse, che oggi è il batch.
3. **Task**: in `XORDataset` le etichette vanno ricalcolate dai concetti con la formula scelta (per esempio `asym`). In `models/utils/utils_problog.py::create_xor` la matrice mondi→query va costruita con la stessa formula.
4. **Metriche**: la concept acc va bene per i task identificabili. Per lo XOR serve la versione "a meno di simmetria". Nel log va aggiunto il numero di run (`log_concept_f1` oggi non lo salva e scrive in append).
5. **Numero di iterazioni fisso** per step, non di epoche: altrimenti con più dati si fanno più aggiornamenti e il confronto è falsato.

## File

| File | Cosa fa |
|---|---|
| `rs_exact.py` | contatore esatto con 3 modelli (ao / disent / shared) e 8 task |
| `run_rq.py` | rq1–rq5 corretti, 50 run → `out/runs_<task>_<modo>.csv`, `out/summary.csv` |
| `budget_analysis.py` | confronto a parità di esempi → `out/budget_summary.csv` |
| `train_dpl_select.py` | training DPL (JAX) sugli ordini greedy/random → `out/train_disent.csv`, `out/train_entangled.csv` |
| `plot_rq.py`, `plot_train.py` | grafici in `out/` |
| `export_for_rsseval.py` | CSV nel formato originale → `csv_rsseval/` |

Per rieseguire tutto (Python 3.11 o 3.12; circa 2 minuti per i conteggi e 25 minuti di CPU per i training):

```bash
pip install numpy pandas matplotlib joblib pillow "jax[cpu]" optax
```

```bash
cd rq_esatti && python run_rq.py --runs 50 && python budget_analysis.py && python plot_rq.py
```

```bash
python train_dpl_select.py --tasks xor,and,maj2,asym,sum_eq --runs 5 --seeds 2
```

```bash
python train_dpl_select.py --arch entangled --tasks asym,xor --runs 3 --seeds 2 --iters 1200
```

```bash
python plot_train.py && python export_for_rsseval.py
```
