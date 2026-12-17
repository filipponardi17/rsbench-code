# Perché sullo XOR greedy e random sembravano uguali

In `rq_esatti/` il training DPL dava sullo XOR la stessa concept accuracy con greedy e con random (0.48 contro 0.47). Questa cartella cerca la causa. **Non era un limite dell'ipotesi, era il training.**

## Risultato in breve

1. **DPL sullo XOR è una lotteria.** Con tutti i 16 mondi, quindi con il conteggio già al minimo, il training riesce (test acc > 0.9) nel 12% dei seed con 250 esempi, nel 25% con 500, nel 75% con 1000 e nell'88% con 2000. Più iterazioni non aiutano. Su `asym`, con lo stesso codice, riesce il 100% delle volte. (`diag_lottery.py` → `out_diag_lottery.csv`)
2. **Causa: la parità non ha segnale al primo ordine.** ∂P(y)/∂pᵢ ∝ ∏ⱼ≠ᵢ(1−2pⱼ), che è circa 0 quando tutte le p sono circa 0.5. La norma del gradiente all'inizializzazione è 0.007 per lo XOR e 0.70 per `asym`.
3. **Al conteggio minimo la rete memorizza.** Sui set scelti dal greedy (conteggio 8) la train acc è 0.98–0.99. Però gli encoder non sono funzioni della cifra: purezza 0.55–0.78 e accuratezza circa 0.33 sui mondi non visti. Nemmeno un encoder lineare o il weight decay evitano il problema. (`diag_floor.py`, `diag_memorize.py`, `diag_fit.py`)
4. **Il conteggio non c'entrava.** Su sottoinsiemi casuali l'accuratezza sui mondi non visti non correla con il conteggio (−0.02), né con il numero di mondi. Contano solo il numero di esempi e il seed. (`diag_corr.py`)

## Soluzione: pre-training k-means degli encoder

Per ogni posizione si calcola un k-means (k=2) su tutte le cifre di training, senza etichette di concetto. Poi l'encoder viene pre-allenato per 300 passi a riprodurre i cluster, e solo dopo parte DPL sull'etichetta. La purezza dei cluster è 0.99 per posizione; è misurata con le etichette dei concetti, che servono solo per questa diagnostica.

**Variante `kmeans_or`:** il verso di ciascun cluster è arbitrario. Con il verso a caso, su `asym` la rete resta bloccata su concetti invertiti (test 0.93, concetti 0.55). Basta scegliere il verso tra le 16 combinazioni guardando solo le etichette y dei dati selezionati, cioè la stessa supervisione che usa DPL.

### XOR, setup rq1 (contenitori da 2 mondi), encoder per posizione

Test acc per step, nell'ordine greedy / random / anti-greedy (anti = sceglie il contenitore che *massimizza* il conteggio):

| init | step 2 | step 3 | step ≥ 4 | correlazione log₂(conteggio)–acc | successo al conteggio 8 |
|---|---|---|---|---|---|
| casuale (8 run × 2 seed) | 0.54 / 0.50 / 0.50 | 0.50 / 0.53 / 0.53 | sale lentamente fino a 0.93 | −0.33 | 37% |
| k-means (8 run × 2 seed) | **0.92** / 0.69 / 0.87 | **0.99** / 0.88 / 0.94 | 0.99 | **−0.83** | **100%** |
| k-means orientato (4 run × 2 seed) | **0.95** / 0.62 / 0.83 | **0.99** / 0.76 / 0.89 | 0.99 | −0.83 | 100% |

### asym (identificabile), concept accuracy, greedy / random / anti

| init | step 2 | step 3 | step 4 |
|---|---|---|---|
| casuale | 0.78 / 0.69 / 0.57 | 0.92 / 0.76 / 0.72 | 0.97 / 0.81 / 0.76 |
| k-means, verso a caso | 0.57 / 0.63 / 0.59 | 0.54 / 0.54 / 0.67 | 0.57 / 0.55 / 0.71 (bloccato) |
| k-means orientato | 0.87 / 0.78 / 0.68 | **0.96** / 0.86 / 0.81 | **1.00** / 0.84 / 0.92 |

Caveat: 4–8 run per configurazione. Nel setup rq1 l'anti-greedy non è sempre peggiore del random: i contenitori da 2 lasciano poca scelta, quindi le due curve sono vicine e il rumore pesa.

## File

| file | cosa fa |
|---|---|
| `diag_fit.py` | lo XOR riesce a fittare il training? (sì, 1.0) |
| `diag_floor.py` | set del greedy al conteggio minimo: train acc, accuratezza sui mondi non visti, purezza degli encoder |
| `diag_memorize.py` | memorizzazione: 5903 cifre distinte su 8000; encoder lineare e weight decay |
| `diag_corr.py` | correlazioni su sottoinsiemi casuali: accuratezza sui mondi non visti contro conteggio, correlazione spuria, numero di mondi |
| `diag_lottery.py` | tasso di successo contro numero di esempi, XOR e asym |
| `fix_experiment.py` | esperimento greedy / random / anti con init `plain`, `kmeans`, `kmeans_or` |
| `make_slide_figs.py` | figure delle slide (`slide_figs/`) |
| `out_*.csv`, `log_*.txt` | risultati e log |

Ambiente: Python 3.11 con jax[cpu] e optax (PyTorch non è installabile qui). I dati vengono da `rsseval/rss_OG/data/mnlogic`.

```bash
python fix_experiment.py --task xor --runs 8 --seeds 2
python fix_experiment.py --task asym --runs 4 --inits kmeans_or --out out_fix_asym_or.csv
python make_slide_figs.py
```

## Da portare in rsseval

- Pre-training k-means per posizione prima di DPL, con il verso dei cluster scelto sulle etichette.
- Concept accuracy XOR calcolata a meno delle 8 simmetrie (inversioni pari).
- Riportare il tasso di successo oltre alla media, con almeno 5 seed: con training bimodali la media su 1–2 seed inganna.
- Restano valide le correzioni già scritte in `rq_esatti/CONCLUSIONE.md`, sezione 5: percorso dei CSV, encoder per posizione, conteggio esatto.
