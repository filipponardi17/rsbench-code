# Perché gli esperimenti greedy vs random sul conteggio dei RS non danno i risultati attesi

Analisi del lavoro in `final_rsscount/` (rq1–rq6), `mio_rsscount_2/` (`rq*_alt`, `large/very_large/ultra_large`, `4var_20stepsmax`) e `rsseval/rss_OG/` (training DPL su MNIST-XOR filtrato per step).

## Cosa stavi facendo (ricostruzione)

1. **Conteggio dei RS per sottoinsiemi di dati.** Per lo XOR a 4 variabili, i 16 pattern (mondi) vengono divisi in "contenitori" (sacchetti), da 2 pattern in rq1 e da 1–3 in rq3. A ogni step si aggiunge un contenitore e si ricalcola il numero di soluzioni della formula A/O di `count_rss` con **ApproxMC** (`countrss_module_approxmc_2.py`, `epsilon=0.8`, `delta=0.2`, `seed=1`). Si confrontano due strategie:
   - **greedy**: aggiunge il contenitore che minimizza il conteggio;
   - **random**: aggiunge un contenitore a caso.
2. **Varianti delle domande di ricerca.** rq2 duplica 8 pattern; rq4 clona ogni contenitore 10 volte; rq5 e rq6 usano contenitori da 1–3 pattern, clonati, con duplicati. Le versioni `rq*_alt` usano una "formula alternativa", `((c1==c2)&(c3==c4)) | ((c1!=c2)&(c3!=c4))`.
3. **Training.** In `rsseval/rss_OG` si allena XOR-DPL step per step, solo sui mondi scelti fino a quello step (letti da `csv/rq3_output_selection_order{run}.csv`). Si misurano label acc, concept acc, F1, H(C) e concept collapse, con l'ipotesi che **greedy porti a modelli con concetti migliori di random**.

## In breve: perché i risultati non tornano

| # | Problema | Effetto sui risultati |
|---|----------|-----------------------|
| 1 | **ApproxMC è troppo rumoroso** (ε=0.8) e c'è un **bias di selezione** nel greedy | Curve non monotone, valori **sotto il minimo teorico** (176 e 184 < 192). Greedy sembra "migliore" anche quando non lo è. |
| 2 | Per lo XOR il conteggio esatto dipende **solo dal rango affine** dei pattern visti | Il conteggio assume solo 6 valori. Bastano 5 pattern per arrivare al minimo, quindi greedy e random coincidono già dopo circa 3 step. |
| 3 | Il minimo **192 = 4!·2³** è il gruppo di simmetria dello XOR | Nessun dato può scendere sotto 192. Non sono shortcut "eliminabili": danno 100% di label accuracy anche fuori distribuzione. |
| 4 | La formula "alternativa" è esattamente **NOT XOR** | rq*_alt dà risultati identici byte per byte a rq*. |
| 5 | Duplicati e cloni **non possono cambiare il conteggio** | rq2, rq4, rq5 e rq6 non misurano ciò che intendevano. Inoltre in rq5/rq6 i duplicati non vengono mai usati (bug). |
| 6 | Il modello di conteggio (A/O) **non corrisponde all'architettura allenata** | Il conteggio non predice cosa impara la rete in `rsseval`. |
| 7 | La **concept accuracy** è la metrica sbagliata sotto simmetria | Un modello perfetto (a meno di simmetria) può avere 0% di concept acc. |

I dettagli e le prove sono qui sotto. Tutto è riproducibile con gli script in questa cartella (vedi [Come riprodurre](#come-riprodurre)).

---

## 1. Il rumore di ApproxMC domina il segnale

**Verifica.** Ho scritto un contatore **esatto** (`exact_count.py`). È un'enumerazione vettorizzata di tutte le (4n)^n mappe ammesse dalla formula A/O: 65 536 per n=4. L'ho validato contro il `count_rss` originale con pyeda `satisfy_all` (esatto): 14 casi su 14 identici (`validate_vs_pyeda.py`). Poi ho **ricalcolato in modo esatto tutti i 122 run salvati** (244 curve, 4 650 step). Il dataset cumulativo di ogni step l'ho ricostruito dai file `*selection_order*.csv` (`recount_saved_csvs.py`, output in `out/recount_summary.csv` e `out/recount_detail.csv`).

Risultati:

- **L'83% dei valori salvati è diverso dal valore esatto.** L'errore relativo arriva al 12.5%, quello medio massimo per run è del 7.4%.
- **Dataset vuoto:** ApproxMC dà 64 512, il valore esatto è **65 536**.
- **A dataset completo** il valore esatto è **sempre 192**. ApproxMC riporta invece 184 (3 093 volte), 200 (870), 192 (796) e 176 (101). **184 e 176 sono impossibili**, perché sono sotto il minimo teorico.
- **Le curve salvate risalgono.** Con un conteggio esatto è impossibile: aggiungere esempi aggiunge vincoli, quindi il numero di soluzioni può solo scendere o restare uguale.
- **Bias del greedy ("winner's curse").** Il greedy sceglie il minimo tra molte stime rumorose. ApproxMC ha `seed=1` fisso e la CNF è identica, quindi il ricalcolo restituisce esattamente quel minimo fortunato. Risultato: il greedy è **sistematicamente sottostimato** (−6.5% in media prima del minimo). Al minimo, l'88% dei suoi valori è 184, contro il 38% del random. Per questo nei grafici **greedy sembra restare sotto random per 50 step**, anche quando entrambi hanno esattamente 192 soluzioni.
- **"greedy ≤ random a ogni step":** con il conteggio esatto vale nel 100% dei run, con i valori ApproxMC salvati solo nell'83%. Le inversioni sono puro rumore.

![ApproxMC vs esatto](out/fig_approx_vs_exact.png)

Nota: con `epsilon=0.8, delta=0.2`, ApproxMC garantisce solo che la stima stia in [c/1.8, 1.8·c] con probabilità ≥ 0.8. Le differenze che stai cercando sono di un fattore 2 o meno, quindi sono dentro l'errore del contatore. In più, il contatore non riceve un *sampling set* (le variabili A): conta anche le variabili ausiliarie di Tseitin. Non cambia il risultato (Tseitin con equivalenze è biiettivo), ma è più lento del necessario.

## 2. Per lo XOR il conteggio è "banale": dipende solo dal rango affine

Ho enumerato il conteggio esatto per **tutti i 2¹⁶ sottoinsiemi** dei 16 pattern (`subset_landscape.py`, output in `out/landscape_by_size.csv`):

```
valori possibili del conteggio: [192, 384, 768, 1536, 3072, 65536]
rango affine  0 (1 pattern)    -> 3072
rango affine  1                -> 1536
rango affine  2                -> 768
rango affine  3                -> 384
rango affine  4 (pieno)        -> 192
```

In generale, per lo XOR a n variabili e un insieme S non vuoto di pattern:

> **#soluzioni(S) = n!·2^(n−1) · 2^(n − rango_affine(S))**

L'ho verificato per n = 2, 3, 4, 5. Conseguenze:

- **Ogni esempio dimezza il conteggio oppure non serve a niente.** Non serve a niente se è combinazione affine (su GF(2)) di pattern già visti.
- **5 pattern affinemente indipendenti bastano a raggiungere il minimo.** In generale ne bastano n+1 su 2^n.
- **Anche il random ci arriva subito.** Con 6 pattern casuali la probabilità di essere già al minimo è dell'89.5%; con 8 pattern è del 99.8%.
- **Il greedy non ha spazio per distinguersi.** Rifacendo rq1 con il conteggio esatto e 200 seed, il greedy arriva al minimo in **3.0 step** e il random in **3.1**. La differenza media tra le curve è di 0.02 bit. In rq3 è 2.0 contro 3.2 step. **Dopo 3–4 step le due curve sono identiche.** Tutto ciò che vedi dopo (fino a 50 step!) è rumore di ApproxMC.

![XOR esatto](out/fig_xor_exact_greedy_vs_random.png)

Anche nei tuoi CSV reali, ricalcolati in modo esatto, il greedy arriva al minimo in media allo step 2.5 e il random allo step 3.4 (massimo 8).

## 3. Il minimo 192 non si può abbattere con i dati

192 = 4!·2³ = (permutazioni delle 4 variabili) × (negazioni di un numero **pari** di variabili). È esattamente il gruppo di simmetria dello XOR:

- XOR(c) non cambia permutando le variabili;
- XOR(c) non cambia negando un numero pari di variabili.

Quindi queste 192 mappe (191 RS più quella corretta) danno **100% di label accuracy su tutti i 16 mondi**, anche fuori distribuzione. **Nessuna selezione di dati senza supervisione sui concetti può eliminarle.** Aspettarsi che il conteggio scenda verso 1 (o che il greedy "converga" a un modello con concetti corretti) è impossibile per costruzione con lo XOR.

Il conteggio include anche la mappa identità: i RS veri sono `count − 1`.

## 4. La "formula alternativa" è lo XOR negato

```
((c1==c2) & (c3==c4)) | ((c1!=c2) & (c3!=c4))
  ==  (c1 XOR c2) == (c3 XOR c4)
  ==  NOT (c1 XOR c2 XOR c3 XOR c4)
```

Anche le etichette sono calcolate con la stessa formula, quindi i vincoli imposti per ogni esempio sono identici a quelli dello XOR. Infatti `rq1_alt_output_rs_values*.csv` coincide con `rq1_output_rs_values*.csv` (anche ApproxMC dà gli stessi numeri). Se l'idea era avere un task diverso, questa formula non lo è.

## 5. Duplicati e cloni non possono influenzare il conteggio (rq2, rq4, rq5, rq6)

- Il conteggio dipende solo dall'**insieme** dei pattern visti: aggiungere due volte lo stesso esempio aggiunge due volte lo stesso vincolo. Quindi:
  - **rq2** (8 pattern duplicati): il conteggio è identico a rq1. L'unico effetto è che il random spreca step pescando pattern già visti.
  - **rq4/rq5/rq6** (ogni contenitore clonato 10 volte): idem. Inoltre, quando c'è un pareggio, il greedy sceglie il primo indice. Una volta al minimo è tutto un pareggio, quindi il greedy continua a scegliere cloni dello stesso contenitore: le "50 selezioni" non aggiungono informazione.
- **Bug in rq5/rq6:** `generate_xor_patterns` aggiunge 8 duplicati agli indici 16–23. Però `define_random_containers(n_variables, ...)` costruisce i contenitori solo su `range(2**n_variables)` = 0–15, quindi **i duplicati non entrano mai in nessun contenitore**. Il parametro `duplication_count` non ha effetto.
- **rq6.py è identico a rq5.py**, a parte il nome dei file di output. rq5.py scrive `output_rs_values_run*.csv` senza prefisso: i file `rq5_*` nel repo sono stati rinominati a mano.
- rq3 e rq4 fanno 9 run (`range(1, 10)`), rq1, rq2 e rq5 ne fanno 10. Su 9–10 run, senza intervalli di confidenza e con l'errore di ApproxMC, nessuna differenza è significativa.

## 6. Il modello di conteggio non corrisponde alla rete che alleni

Ecco cosa conta la formula A/O di `count_rss`. Ogni variabile ground-truth k viene mappata **interamente** su una sola variabile predetta (colonne di O one-hot), con una funzione {0,1}→{0,1} (identità, negazione o costante). Sono mappe "per variabile", con permutazioni ammesse.

La rete allenata in `rsseval` è diversa:

- **`models/xordpl.py` ignora l'encoder passato** (`get_backbone()`, `CBMNoSharing`/`MNISTLCNN`) e usa sempre la propria `CNN()`. Questa CNN legge **l'intera immagine 28×112** e restituisce 4×2 logit: è un encoder **completamente entangled**. Lo spazio dei RS di un modello così è quello mondo per mondo: per ogni mondo, qualunque mondo con la stessa parità, cioè 8¹⁶ ≈ 2.8·10¹⁴ mappe. Il 192 della formula A/O non lo descrive.
- **Mondi non visti.** La formula A/O assume che la mappa sia per variabile, quindi una volta fissata **generalizza automaticamente** ai mondi non visti. Una rete entangled allenata su 5 mondi non ha alcun vincolo sugli altri 11. Il conteggio dice "minimo raggiunto dopo 5 pattern", ma la rete non ne sa niente.
- **Encoder per cifra condiviso.** È il caso MNIST "naturale": le stesse cifre in tutte le posizioni. Qui le mappe possibili sono solo **2** (identità e negazione di tutte e 4, che preserva lo XOR perché le negazioni sono 4, cioè pari). Basta un singolo mondo informativo.
- **`CBMNoSharing`** (encoder separati per posizione) non ammette permutazioni: il minimo sarebbe 2³ = 8, non 192.

**Mini-esperimento di verifica** (`dpl_xor_jax.py`, JAX su CPU, dati reali di `data/mnlogic`, ordini di selezione greedy/random dei tuoi `rq3_output_selection_order{1,2,3}.csv`, 2 seed). Ogni step è allenato da zero con la sola loss DPL sull'etichetta:

![DPL](out/fig_dpl_xor.png)

- **Encoder entangled.** La label acc cresce **in modo circa lineare con la frazione di mondi visti**, da 0.50 con 1 mondo a 0.99 con 16. Sui mondi **non visti** la label acc è ≈ 0.0–0.3. Non c'è nessun salto quando il conteggio arriva al minimo (circa 5 mondi). Greedy e random sono indistinguibili: label acc media 0.71 contro 0.69, concept acc a meno di simmetria 0.63 contro 0.63.
- **Encoder per cifra condiviso.** Già con 1–2 mondi la rete impara una delle 2 mappe ammesse: label acc ≈ 1 e concept acc **a meno di simmetria** ≈ 1. I cali a 3, 5 e 7 mondi sono minimi locali dell'ottimizzazione (dipendono dal seed), non effetti dei dati.
- In entrambi i casi **il conteggio A/O non predice le metriche del training**.

Limiti del mini-esperimento: l'encoder entangled è un MLP su immagini sottocampionate a 14×56, non la CNN originale. Pochi seed, nessun tuning. Serve a mostrare la tendenza, non a sostituire i tuoi run.

## 7. La concept accuracy è fuorviante con lo XOR

Nel mini-esperimento, l'encoder condiviso con **label acc 100%** ha spesso **concept acc 0.0%**: ha imparato la mappa "nega tutto", che preserva lo XOR. Con lo XOR, la concept accuracy grezza misura soprattutto **quale** dei 192 RS inevitabili è stato scelto (in pratica un lancio di moneta dell'inizializzazione), non la qualità dei concetti. Per lo XOR servono metriche **a meno di simmetria**: il massimo su permutazioni e negazioni pari, come `concept_acc_up_to_symmetry` in `dpl_xor_jax.py`. Oppure serve un po' di supervisione sui concetti (`c_sup`). Anche **concept collapse** e **H(C)** non distinguono tra queste mappe.

## 8. Altri problemi tecnici trovati

**rsseval**
- Percorso assoluto hard-coded `/home/filippo.nardi/rsbench-code/rsseval/rss_OG/csv/rq3_output_selection_order{run}.csv`, sia in `main.py` sia in `datasets/xor.py`. Qualunque esperimento (rq1, rq5, alt…) legge sempre gli ordini di **rq3**, e la cartella `csv/` non è nel repo.
- `log_concept_f1` scrive in **append** su `prova_CC_log_concept_{method}_score.csv` **senza il numero di run** nella riga (solo `step{k}`). Run diversi e lanci ripetuti finiscono mescolati nello stesso file.
- `train.py` salva `concepts_..._default.png` a ogni valutazione, sovrascrivendolo.
- La dimensione del training set cambia con lo step (125 immagini per mondo, quindi 250 per un contenitore da 2) ed è diversa tra greedy e random allo stesso step. Il confronto "allo step k" mescola l'effetto di *quali* mondi con quello di *quanti esempi*. A parità di iterazioni conviene confrontare per numero di mondi o di esempi.
- Lo split `ood` non esiste in `data/mnlogic` (ci sono solo train, val e test).
- `models/xordpl.py` stampa `"SIAMO NEL MODELLO DI MARTEDI MATTINA"` all'import, e la seconda testa `fc3` (`x2`) non viene usata.

**rsscount**
- `MAX_SELECTIONS = 50` e grafici fino a 50 step, quando l'informazione si esaurisce dopo circa 3 step.
- Nel greedy, i pareggi vanno sempre al primo indice: con il conteggio esatto ci sono moltissimi pareggi (i livelli sono solo 6).
- I CSV vengono scritti nella cartella corrente e il modulo di conteggio è copiato in 3 cartelle (`final_rsscount`, `mio_rsscount`, `mio_rsscount_2`) con piccole differenze.
- Nel repo ci sono `__pycache__/*.pyc`, `.DS_Store`, la cartella `OLD ` (con uno spazio finale nel nome) e `rsseval/rss_MIO alias` (un alias macOS).

## 9. Cosa cambierei (proposte)

1. **Usare il conteggio esatto.** Per n ≤ 5 è istantaneo: `exact_count.count_rss_exact(dataset)` è un drop-in per `ConfigurableXOR` (`from exact_count import count_rss_exact as count_rss`). Per n più grandi: ApproxMC con `epsilon` ≤ 0.1, *sampling set* sulle sole variabili A, e mai un argmin su stime rumorose (oppure ricontare con un seed diverso).
2. **Cambiare task.** Lo XOR è il caso peggiore per questa domanda di ricerca: è massimamente simmetrico e "lineare". Ecco il confronto esatto con altre formule a 4 variabili (`experiments_exact.py`, output in `out/formulas_summary.csv`, setup rq1, 200 seed):

   | formula | conteggio a dati pieni | step al minimo greedy | step al minimo random | gap medio (bit) |
   |---|---|---|---|---|
   | xor / alt (= not xor) | 192 | 3.0 | 3.1 | 0.02 |
   | c1+c2==c3+c4 (tipo MNMath) | 48 | 3.0 | 4.0 | 0.40 |
   | (8c1+4c2+2c3+c4) mod 3 == 0 | 48 | 3.0 | 4.0 | 0.39 |
   | somma ≥ 2 | 24 | 3.1 | 5.1 | 0.93 |
   | (c1&c2)\|(c3&c4) | 8 | 3.2 | 4.7 | 0.89 |
   | c1\|(c2&c3&~c4) | 6 | 4.1 | 7.0 | 1.82 |
   | c1&c2&c3&c4 (e OR) | 24 | 4.3 | 7.3–7.4 | 2.8 |

   ![formule](out/fig_formulas_exact_rq1.png)

   Con funzioni sbilanciate o asimmetriche (AND, OR, `c1|(c2&c3&~c4)`) il greedy batte nettamente il random, perché gli esempi informativi sono rari e il caso non li trova. Lì la domanda "greedy vs random" ha senso. Anche così, il conteggio a dati pieni non arriva a 1 perché la formula A/O ammette le permutazioni.
3. **Allineare il modello di conteggio all'architettura.** Se l'encoder è per cifra e condiviso, conta senza permutazioni e con la stessa mappa per tutte le posizioni. Se è entangled, il conteggio corretto è quello mondo per mondo, e lì i mondi non visti non sono mai vincolati. In alternativa, nel training usa `CBMNoSharing` o un encoder condiviso: oggi `XORDPL` ignora `--backbone`.
4. **Metriche.** Concept acc a meno di simmetria, label acc **sui mondi non visti**, almeno 5–10 seed con intervalli di confidenza, e confronto a parità di numero di esempi o iterazioni.
5. **Ridurre i passi.** Con n=4 bastano 8 step. Per avere curve con un vero margine tra greedy e random servono n più grandi (n = 5–6 con conteggio esatto, o contatore esatto proiettato) e task meno simmetrici.

## Come riprodurre

```bash
python3.11 -m venv venv && . venv/bin/activate
pip install pyeda pyapproxmc scikit-learn numpy pandas matplotlib joblib pillow "jax[cpu]" optax
cd analisi_problemi
```

Nota: pyeda non si installa con Python ≥ 3.13 (fallisce la build `install_layout`). Usa Python 3.11 o 3.12.

```bash
python exact_count.py
```
Controllo rapido: conteggio a dataset vuoto e pieno per n = 2, 3, 4.

```bash
python validate_vs_pyeda.py
```
Confronto con il `count_rss` esatto di pyeda (lento).

```bash
python recount_saved_csvs.py
```
Ricalcola in modo esatto tutti i CSV salvati.

```bash
python subset_landscape.py
```
Conteggio esatto per tutti i 2^16 sottoinsiemi, più la relazione con il rango affine.

```bash
python experiments_exact.py
```
Greedy vs random esatto, con XOR e formule alternative.

```bash
python plot_approx_vs_exact.py
```

```bash
python dpl_xor_jax.py 1 2 3 && python plot_dpl.py
```
Mini-esperimento DPL, circa 3 minuti su CPU.

Tutti gli output vanno in `analisi_problemi/out/`. Gli script originali non sono stati modificati.

---

**Seguito:** gli esperimenti rifatti in modo corretto, il test con il training e la conclusione sono in [`rq_esatti/CONCLUSIONE.md`](../rq_esatti/CONCLUSIONE.md).

> **Aggiornamento:** il motivo per cui sullo XOR greedy e random davano la stessa accuratezza è spiegato in [`indagine_xor/README.md`](../indagine_xor/README.md): il training DPL sulla parità fallisce quasi sempre, indipendentemente dal conteggio. Con pre-training k-means degli encoder il conteggio torna a predire l’accuratezza.
